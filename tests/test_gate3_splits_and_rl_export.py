"""Gate 3 tests: OOD zero-leakage, class balance, causal SFT/RL JSONL export & concurrent verifiers isolation."""

from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from cosmreg.cli import main as cli_main
from cosmreg.env import CosmRegEnv, ToolCallRecord
from cosmreg.generator import (
    ALL_OOD_FAMILIES,
    OOD_HOLDOUT_CANONICAL_INGREDIENTS,
    OOD_HOLDOUT_RULE_IDS,
    CosmRegScenarioGenerator,
    SplitManager,
    check_ood_leakage,
)
from cosmreg.harness import _build_oracle_audit
from cosmreg.rl import (
    CosmRegTaskset,
    CosmRegVerifiersRubric,
    build_verifiers_env,
    export_rl_dataset_jsonl,
    export_sft_jsonl,
    verify_trajectory_causality,
)
from cosmreg.schemas import Verdict


def test_ood_zero_leakage_in_violations_and_formula() -> None:
    """Assert 0 occurrences of all 4 OOD holdout families in BOTH violations AND formula in train/val."""
    gen = CosmRegScenarioGenerator()

    for split_name, count in (("train", 100), ("val", 30)):
        for i in range(count):
            seed = SplitManager.resolve_seed(split_name, i)
            scenario, plan = gen.generate_with_plan(seed, difficulty="small_rl", split=split_name)
            assert plan.ood_family is None
            assert check_ood_leakage(scenario) == []
            assert set(scenario.expected_summary.expected_rule_ids).isdisjoint(OOD_HOLDOUT_RULE_IDS)
            for entry in scenario.resolved_state.formula:
                assert entry.inci.upper() not in OOD_HOLDOUT_CANONICAL_INGREDIENTS
                for c1 in entry.blend_components:
                    assert c1.inci.upper() not in OOD_HOLDOUT_CANONICAL_INGREDIENTS


def test_ood_test_exercises_all_4_families_with_violations_and_compliant_decoys() -> None:
    gen = CosmRegScenarioGenerator()
    env = CosmRegEnv.gate3(difficulty="lot_indexed_hard", split="ood_test")

    family_verdicts: Counter[tuple[str, str]] = Counter()
    seen_ood_rules: set[str] = set()

    for i in range(40):
        seed = SplitManager.resolve_seed("ood_test", i)
        s, plan = gen.generate_with_plan(seed, difficulty="lot_indexed_hard", split="ood_test")
        assert plan.ood_family in ALL_OOD_FAMILIES
        family_verdicts[(str(plan.ood_family), s.expected_summary.overall_verdict.value)] += 1
        seen_ood_rules.update(s.expected_summary.expected_rule_ids)

        # Spot-check oracle replay on first 16 OOD episodes
        if i < 16:
            env._scenarios_by_id[s.scenario_id] = s
            env.reset(scenario_id=s.scenario_id)
            audit = _build_oracle_audit(s, env.rule_engine)
            _, reward, done, _, info = env.step_tool_calls(
                [
                    {
                        "id": "s1",
                        "name": "submit_audit",
                        "arguments": audit.model_dump(mode="json", exclude={"scenario_id"}),
                    }
                ]
            )
            assert done and reward == 1.0 and info["verification"].passed

    for fam in ALL_OOD_FAMILIES:
        assert family_verdicts[(fam, "NON_COMPLIANT")] >= 4, f"Missing violations for {fam}"
        assert family_verdicts[(fam, "COMPLIANT")] >= 4, f"Missing compliant decoys for {fam}"

    assert OOD_HOLDOUT_RULE_IDS.issubset(seen_ood_rules)


def test_train_class_balance_within_target_bands() -> None:
    gen = CosmRegScenarioGenerator()
    verdicts: Counter[Verdict] = Counter()
    for i in range(100):
        seed = SplitManager.resolve_seed("train", i)
        s = gen.generate(seed=seed, difficulty="small_rl", split="train")
        verdicts[s.expected_summary.overall_verdict] += 1

    assert 45 <= verdicts[Verdict.NON_COMPLIANT] <= 65
    assert 18 <= verdicts[Verdict.COMPLIANT] <= 32
    assert 12 <= verdicts[Verdict.INSUFFICIENT_EVIDENCE] <= 28


def test_sft_export_causality_check_and_replay(tmp_path: Path) -> None:
    # Negative test: verify_trajectory_causality MUST catch telepathic doc_id reads
    telepathic_history = [
        ToolCallRecord(
            turn=1,
            tool_name="read_document",
            arguments={"doc_id": "G3-TR000000-MF1"},
            result={"doc_id": "G3-TR000000-MF1", "content": "secret"},
        )
    ]
    telepathic_errors = verify_trajectory_causality(telepathic_history)
    assert any("telepathic read_document" in e for e in telepathic_errors)

    # Export 12 OpenAI SFT trajectories + 6 ChatML SFT trajectories and verify causality + replay
    openai_path = tmp_path / "sft_openai.jsonl"
    chatml_path = tmp_path / "sft_chatml.jsonl"
    s1 = export_sft_jsonl(openai_path, split="train", difficulty="lot_indexed_hard", count=12, fmt="openai")
    s2 = export_sft_jsonl(chatml_path, split="train", difficulty="small_rl", count=6, fmt="chatml")
    assert s1["count"] == 12
    assert s2["count"] == 6

    env = CosmRegEnv.gate3(difficulty="lot_indexed_hard", split="train")
    gen = CosmRegScenarioGenerator(default_difficulty="lot_indexed_hard", default_split="train")

    openai_rows = [json.loads(line) for line in openai_path.read_text(encoding="utf-8").splitlines()]
    assert len(openai_rows) == 12

    for row in openai_rows:
        assert row["format"] == "openai"
        assert row["metadata"]["reward"] == 1.0
        assert row["metadata"]["passed"] is True
        assert len(row["tools"]) == 6

        # Reconstruct ToolCallRecord sequence from exported OpenAI messages and assert zero causality violations
        seed = int(row["metadata"]["seed"])
        scenario = gen.generate(seed=seed, difficulty="lot_indexed_hard", split="train")
        env._scenarios_by_id[scenario.scenario_id] = scenario
        obs, _ = env.reset(scenario_id=scenario.scenario_id)

        done = False
        last_info: dict = {}
        for msg in row["messages"]:
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                calls = [
                    {
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "arguments": json.loads(tc["function"]["arguments"]),
                    }
                    for tc in msg["tool_calls"]
                ]
                obs, _, done, _, last_info = env.step_tool_calls(calls)

        assert done is True
        assert last_info["verification"].passed is True
        assert last_info["verification"].reward == 1.0
        causality_errs = verify_trajectory_causality(
            obs.tool_history, initial_user_prompt=obs.user_prompt
        )
        assert causality_errs == [], f"Causality failure on replayed SFT row {row['scenario_id']}: {causality_errs}"

    chatml_rows = [json.loads(line) for line in chatml_path.read_text(encoding="utf-8").splitlines()]
    assert len(chatml_rows) == 6
    for row in chatml_rows:
        assert row["format"] == "chatml"
        assert row["metadata"]["reward"] == 1.0
        assert any("<tool_call>" in m["content"] for m in row["messages"] if m["role"] == "assistant")
        assert any("<tool_response" in m["content"] for m in row["messages"] if m["role"] == "user")


def test_rl_dataset_export_and_cli_commands(tmp_path: Path) -> None:
    rl_path = tmp_path / "rl_train.jsonl"
    summary = export_rl_dataset_jsonl(rl_path, split="train", difficulty="small_rl", count=10)
    assert summary["count"] == 10
    rows = [json.loads(line) for line in rl_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 10
    assert all(len(r["tools"]) == 6 for r in rows)
    assert all("expected_verdict" in r["info"] for r in rows)

    cli_rl = tmp_path / "cli_rl.jsonl"
    cli_sft = tmp_path / "cli_sft.jsonl"
    assert cli_main(["generate-dataset", "--split", "val", "--difficulty", "small_rl", "--count", "4", "--out", str(cli_rl)]) == 0
    assert cli_main(["export-sft", "--split", "val", "--difficulty", "small_rl", "--count", "4", "--format", "openai", "--out", str(cli_sft)]) == 0
    assert cli_main(["verify-generator", "--count", "9", "--difficulty", "all"]) == 0
    assert len(cli_rl.read_text(encoding="utf-8").splitlines()) == 4
    assert len(cli_sft.read_text(encoding="utf-8").splitlines()) == 4


def test_verifiers_taskset_concurrent_rollout_isolation_and_lazy_import() -> None:
    taskset = CosmRegTaskset(split="train", difficulty="lot_indexed_hard")
    records = taskset.build_rl_records(8)
    assert len(records) == 8
    assert all(r["task"] == "cosmreg-gym" for r in records)

    # Concurrently run 8 isolated rollouts across threads and verify zero cross-episode state leakage
    def _run_isolated_rollout(idx: int) -> tuple[str, float, bool]:
        seed = SplitManager.resolve_seed("train", idx)
        rollout = taskset.setup_episode_state(seed)
        assert len(taskset.get_tool_definitions(rollout)) == 6

        listed = taskset.call_tool(rollout, "list_qms_documents", {"sku": rollout.scenario.sku})
        doc_ids = {d["doc_id"] for d in listed["documents"]}
        expected_sku_doc_ids = {
            d.doc_id for d in rollout.scenario.documents if d.sku == rollout.scenario.sku
        }
        assert doc_ids == expected_sku_doc_ids and len(doc_ids) >= 1

        first_doc = next(iter(sorted(doc_ids)))
        read_res = taskset.call_tool(rollout, "read_document", {"doc_id": first_doc})
        assert read_res["sku"] == rollout.scenario.sku
        assert rollout.scenario.sku in read_res["title"]

        audit = _build_oracle_audit(rollout.scenario, rollout.env.rule_engine)
        taskset.call_tool(
            rollout,
            "submit_audit",
            audit.model_dump(mode="json", exclude={"scenario_id"}),
        )
        score = taskset.score_rollout(rollout)
        assert CosmRegVerifiersRubric.outcome_reward(rollout) == 1.0
        assert CosmRegVerifiersRubric.safety_recall_metric(rollout) == 1.0
        assert CosmRegVerifiersRubric.tool_efficiency_metric(rollout) == 1.0
        return rollout.scenario.scenario_id, score["reward"], score["passed"]

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_run_isolated_rollout, range(8)))

    assert len({r[0] for r in results}) == 8
    assert all(rew == 1.0 and passed for _, rew, passed in results)

    # Lazy optional import guard when `verifiers` is not installed in the base venv
    with pytest.raises(ImportError, match="Optional dependency 'verifiers' is not installed"):
        build_verifiers_env(split="train", difficulty="small_rl", num_examples=4)
