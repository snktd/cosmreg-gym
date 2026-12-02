"""Stage 2A (v0.2) tests: raw_statute anti-spoiler mode, 1-retry schema feedback, and split metrics."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from cosmreg.env import CosmRegEnv
from cosmreg.harness import (
    _build_oracle_audit,
    _compute_gate2_metrics,
    evaluate_gate2_model,
    render_gate2_markdown_report,
)
from cosmreg.rules import load_rule_store
from cosmreg.rules.engine import RuleEngine
from cosmreg.sandbox.tools import LookupRegulationTool
from cosmreg.sandbox.workspace import QMSWorkspace
from cosmreg.scenarios import load_gate2_5_scenarios
from cosmreg.schemas import FailureTag

REPO_ROOT = Path(__file__).resolve().parent.parent
AGGREGATE_SCRIPT = REPO_ROOT / "scripts" / "aggregate_benchmarks.py"
V01_TRAJ_DIR = REPO_ROOT / "benchmarks" / "v0.1" / "trajectories"

_FORBIDDEN_MULTIPLIERS: tuple[str, ...] = (
    "0.7665",
    "0.7111",
    "0.8720",
    "0.5458",
    "0.8475",
    "0.9078",
    "0.8315",
)

_FORBIDDEN_SPOILER_PHRASES: tuple[str, ...] = (
    "prohibited in body lotions",
    "propyl * 0.7665",
    "butyl * 0.7111",
    "retinyl acetate * 0.8720",
    "retinyl palmitate * 0.5458",
    "sodium benzoate * 0.8475",
    "prohibited in leave-on",
    "prohibited in all eu skincare",
    "prohibited in body products",
)

_FORBIDDEN_RAW_STATUTE_KEYS: frozenset[str] = frozenset(
    {
        "title",
        "rule_summary",
        "limits_by_product_type",
        "default_max_pct",
        "min_pct",
        "max_pct",
        "max_ppm",
        "trigger_ppm",
        "trigger_pct",
        "allowed_product_types",
        "prohibited_product_types",
        "prohibited_age_groups",
    }
)


def test_all_48_rules_have_raw_statutory_text_fields() -> None:
    store = load_rule_store()
    assert len(store.ordered_rules) == 48
    for rule in store.ordered_rules:
        assert rule.raw_entry_number.strip(), f"Missing raw_entry_number on {rule.rule_id}"
        assert rule.raw_chemical_identification.strip(), f"Missing raw_chemical_identification on {rule.rule_id}"
        assert rule.raw_product_type_body_parts.strip(), f"Missing raw_product_type_body_parts on {rule.rule_id}"
        assert rule.raw_max_concentration.strip(), f"Missing raw_max_concentration on {rule.rule_id}"
        assert rule.raw_conditions_and_warnings.strip(), f"Missing raw_conditions_and_warnings on {rule.rule_id}"


def test_raw_statute_strips_all_multipliers_and_presolved_spoilers() -> None:
    """Strict anti-spoiler invariant: zero pre-computed multipliers or pre-solved hints in raw_statute mode."""
    store = load_rule_store()
    sample = load_gate2_5_scenarios()[0]
    ws = QMSWorkspace.from_scenario(sample, store)
    tool = LookupRegulationTool(ws, regulation_mode="raw_statute")

    for rule in store.ordered_rules:
        res, is_invalid = tool.execute(
            {"jurisdiction": rule.jurisdiction.value, "query": rule.rule_id}
        )
        assert not is_invalid
        assert res["regulation_mode"] == "raw_statute"
        assert res["match_count"] >= 1
        top = res["matches"][0]
        assert top["rule_id"] == rule.rule_id

        # Must expose structured raw statutory columns
        for req_key in (
            "entry_number",
            "chemical_identification",
            "product_type_body_parts",
            "max_concentration_as_written",
            "conditions_and_warnings",
        ):
            assert req_key in top and str(top[req_key]).strip()

        # Must NEVER expose pre-parsed open-book keys
        leaked_keys = _FORBIDDEN_RAW_STATUTE_KEYS.intersection(top.keys())
        assert not leaked_keys, f"Open-book keys leaked in raw_statute for {rule.rule_id}: {leaked_keys}"

        # Must NEVER expose pre-computed stoichiometric multipliers or pre-solved English hints
        blob = json.dumps(res).lower()
        for mult in _FORBIDDEN_MULTIPLIERS:
            assert mult not in blob, f"Stoichiometric multiplier {mult!r} leaked in raw_statute for {rule.rule_id}"
        for phrase in _FORBIDDEN_SPOILER_PHRASES:
            assert phrase not in blob, f"Pre-solved spoiler {phrase!r} leaked in raw_statute for {rule.rule_id}"


def test_open_book_summary_mode_preserves_legacy_v01_output() -> None:
    store = load_rule_store()
    sample = load_gate2_5_scenarios()[0]
    ws = QMSWorkspace.from_scenario(sample, store)
    tool = LookupRegulationTool(ws, regulation_mode="open_book_summary")

    res, is_invalid = tool.execute({"jurisdiction": "EU", "query": "EU_ANNEX_V_12A"})
    assert not is_invalid
    assert res["regulation_mode"] == "open_book_summary"
    top = res["matches"][0]
    assert top["rule_id"] == "EU_ANNEX_V_12A"
    assert "rule_summary" in top
    assert "0.7665" in top["rule_summary"]
    assert "default_max_pct" in top


def test_schema_retry_allows_recovery_with_penalty_and_terminates_on_second_error() -> None:
    """Verify max_schema_retries=1 feedback + -0.10 penalty, second-failure termination, and max_schema_retries=0."""
    engine = RuleEngine()
    scenario = load_gate2_5_scenarios()[0]
    gold = _build_oracle_audit(scenario, engine)
    malformed = {"scenario_id": scenario.scenario_id, "unexpected_extra_field": 123}

    gold_flat = gold.model_dump(mode="json", exclude={"scenario_id"})

    # Case A: 1-retry recovery succeeds with -0.10 penalty and passed=True (and auto-fills scenario_id!)
    env = CosmRegEnv.gate2_5(
        scenarios=[scenario],
        rule_engine=engine,
        regulation_mode="raw_statute",
        max_schema_retries=1,
    )
    env.reset(scenario_id=scenario.scenario_id)

    _, r1, done1, trunc1, info1 = env.step_tool_calls(
        [{"id": "s1", "name": "submit_audit", "arguments": malformed}]
    )
    assert done1 is False
    assert trunc1 is False
    assert r1 == 0.0
    tool_res1 = info1["tool_results"][0]["result"]
    assert tool_res1["submitted"] is False
    assert tool_res1["retry_allowed"] is True
    assert tool_res1["schema_retries_used"] == 1
    assert tool_res1["schema_retries_remaining"] == 0
    assert len(tool_res1["validation_errors"]) >= 1

    _, r2, done2, trunc2, info2 = env.step_tool_calls(
        [{"id": "s2", "name": "submit_audit", "arguments": gold_flat}]
    )
    assert done2 is True
    assert trunc2 is False
    v2 = info2["verification"]
    tm2 = info2["trajectory_metrics"]
    assert v2.passed is True
    assert tm2.schema_retries == 1
    assert tm2.invalid_tool_calls == 0
    assert tm2.trajectory_penalty == 0.10
    assert r2 == 0.90
    assert v2.reward == 0.90
    assert v2.failure_tags == []
    # Verify scenario_id was auto-injected into the stored audit result
    assert info2["tool_results"][0]["result"]["audit"]["scenario_id"] == scenario.scenario_id

    # Case B: Second invalid submission terminates with -1.0 and schema_validation_error
    env_fail = CosmRegEnv.gate2_5(
        scenarios=[scenario],
        rule_engine=engine,
        max_schema_retries=1,
    )
    env_fail.reset(scenario_id=scenario.scenario_id)
    _, _, done_a, _, _ = env_fail.step_tool_calls(
        [{"id": "s1", "name": "submit_audit", "arguments": malformed}]
    )
    assert done_a is False
    _, r_b, done_b, _, info_b = env_fail.step_tool_calls(
        [{"id": "s2", "name": "submit_audit", "arguments": malformed}]
    )
    assert done_b is True
    assert r_b == -1.0
    assert info_b["verification"].passed is False
    assert FailureTag.SCHEMA_VALIDATION_ERROR in info_b["verification"].failure_tags
    assert info_b["trajectory_metrics"].schema_retries == 1

    # Case C: max_schema_retries=0 preserves strict v0.1 one-shot termination
    env_zero = CosmRegEnv.gate2_5(
        scenarios=[scenario],
        rule_engine=engine,
        max_schema_retries=0,
    )
    env_zero.reset(scenario_id=scenario.scenario_id)
    _, r_z, done_z, _, info_z = env_zero.step_tool_calls(
        [{"id": "s1", "name": "submit_audit", "arguments": malformed}]
    )
    assert done_z is True
    assert r_z == -1.0
    assert info_z["verification"].passed is False
    assert FailureTag.SCHEMA_VALIDATION_ERROR in info_z["verification"].failure_tags
    assert info_z["trajectory_metrics"].schema_retries == 0

    # Case D: Targeted retry hints for extra 'audit' wrapper, stringified JSON, and trailing chars
    env_hints = CosmRegEnv.gate2_5(scenarios=[scenario], rule_engine=engine, max_schema_retries=3)
    env_hints.reset(scenario_id=scenario.scenario_id)

    _, _, d_wrap, _, info_wrap = env_hints.step_tool_calls(
        [{"id": "w1", "name": "submit_audit", "arguments": {"audit": gold_flat}}]
    )
    assert d_wrap is False
    assert "Remove the extra 'audit' wrapper" in info_wrap["tool_results"][0]["result"]["error"]

    _, _, d_str, _, info_str = env_hints.step_tool_calls(
        [{"id": "w2", "name": "submit_audit", "arguments": json.dumps(gold_flat)}]
    )
    assert d_str is False
    assert "Pass a JSON object, not a JSON-encoded string" in info_str["tool_results"][0]["result"]["error"]

    _, _, d_trail, _, info_trail = env_hints.step_tool_calls(
        [{"id": "w3", "name": "submit_audit", "arguments": '{"overall_verdict": "COMPLIANT"} trailing'}]
    )
    assert d_trail is False
    assert "Extra data" in info_trail["tool_results"][0]["result"]["error"]

    # Recover cleanly on retry with flat payload (no scenario_id needed)
    _, r_ok, d_ok, _, info_ok = env_hints.step_tool_calls(
        [{"id": "w4", "name": "submit_audit", "arguments": gold_flat}]
    )
    assert d_ok is True
    assert info_ok["verification"].passed is True
    assert r_ok == 0.70  # 3 retries * 0.10 = 0.30 penalty


def test_split_metrics_in_harness_and_aggregator(tmp_path: Path) -> None:
    """Verify Overall Pass, Valid-JSON Rate, Audit Pass (Given Valid JSON), Schema Retries, Compliance Failure Rate."""
    # Test aggregator --format-version v0.2 on committed v0.1 trajectories
    subprocess.run(
        [
            sys.executable,
            str(AGGREGATE_SCRIPT),
            "--trajectories-dir",
            str(V01_TRAJ_DIR),
            "--out-dir",
            str(tmp_path),
            "--format-version",
            "v0.2",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    md = (tmp_path / "leaderboard.md").read_text(encoding="utf-8")

    for col in (
        "Overall Pass Rate",
        "Valid-JSON Rate",
        "Audit Pass Rate (Given Valid JSON)",
        "Schema Retries",
        "Compliance Failure Rate",
    ):
        assert col in md

    haiku = next(m for m in summary["models"] if m["model"] == "claude-haiku-5-5")
    hm = haiku["metrics"]
    assert hm["passed_count"] == 17
    assert hm["valid_json_count"] == 19
    assert hm["valid_json_rate"] == round(19 / 30, 4)
    assert hm["audit_pass_rate_given_valid_json"] == round(17 / 19, 4)
    assert hm["compliance_failure_count"] == 2
    assert hm["compliance_failure_rate"] == round(2 / 30, 4)
    assert hm["total_schema_retries"] == 0

    # Also test harness _compute_gate2_metrics directly with a retried episode
    synthetic_records = [
        {
            "scenario_id": "S1",
            "group": "G",
            "latency_ms": 100.0,
            "usage": {"total_tokens": 500},
            "verification": {"passed": True, "reward": 0.9, "failure_tags": []},
            "trajectory_metrics": {
                "outcome_reward": 1.0,
                "turns_used": 4,
                "total_tool_calls": 6,
                "invalid_tool_calls": 0,
                "schema_retries": 1,
                "submitted": True,
            },
        },
        {
            "scenario_id": "S2",
            "group": "G",
            "latency_ms": 100.0,
            "usage": {"total_tokens": 500},
            "verification": {"passed": False, "reward": -1.0, "failure_tags": ["schema_validation_error"]},
            "trajectory_metrics": {
                "outcome_reward": -1.0,
                "turns_used": 5,
                "total_tool_calls": 7,
                "invalid_tool_calls": 0,
                "schema_retries": 1,
                "submitted": True,
            },
        },
        {
            "scenario_id": "S3",
            "group": "G",
            "latency_ms": 100.0,
            "usage": {"total_tokens": 500},
            "verification": {"passed": False, "reward": 0.2, "failure_tags": ["blend_rollup_math_error"]},
            "trajectory_metrics": {
                "outcome_reward": 0.2,
                "turns_used": 4,
                "total_tool_calls": 6,
                "invalid_tool_calls": 0,
                "schema_retries": 0,
                "submitted": True,
            },
        },
    ]
    m = _compute_gate2_metrics(synthetic_records)
    assert m["passed_count"] == 1
    assert m["valid_json_count"] == 2
    assert m["valid_json_rate"] == round(2 / 3, 4)
    assert m["audit_pass_rate_given_valid_json"] == 0.5
    assert m["total_schema_retries"] == 2
    assert m["compliance_failure_count"] == 1
    assert m["compliance_failure_rate"] == round(1 / 3, 4)

    rep = render_gate2_markdown_report(
        [
            {
                "provider": "mock",
                "model": "test",
                "suite": "gate3_ood_test_frontier_stress",
                "regulation_mode": "raw_statute",
                "max_turns": 20,
                "max_tool_calls": 40,
                "metrics": m,
            }
        ]
    )
    assert "Valid-JSON Rate" in rep
    assert "Audit Pass (Given Valid JSON)" in rep
    assert "Schema Retries" in rep
    assert "Compliance Failure Rate" in rep


def test_oracle_100pct_and_antihack_0pct_under_raw_statute() -> None:
    """Oracle achieves 100% / +1.000 under raw_statute + retries=1; anti-hack bots score 0%."""
    oracle_payload, _, _ = evaluate_gate2_model(
        provider="mock",
        model="oracle_tool_agent",
        generated_count=6,
        difficulty="frontier_stress",
        split="ood_test",
        seed_start=200000,
        regulation_mode="raw_statute",
        max_schema_retries=1,
    )
    om = oracle_payload["metrics"]
    assert oracle_payload["regulation_mode"] == "raw_statute"
    assert oracle_payload["max_schema_retries"] == 1
    assert om["pass_rate"] == 1.0
    assert om["mean_reward"] == 1.0
    assert om["valid_json_rate"] == 1.0
    assert om["audit_pass_rate_given_valid_json"] == 1.0
    assert om["total_schema_retries"] == 0
    assert om["compliance_failure_rate"] == 0.0

    for bot in ("no_retrieval_guesser", "lazy_abstainer", "tool_spammer"):
        bot_payload, _, _ = evaluate_gate2_model(
            provider="mock",
            model=bot,
            generated_count=4,
            difficulty="frontier_stress",
            split="ood_test",
            seed_start=200000,
            regulation_mode="raw_statute",
            max_schema_retries=1,
        )
        assert bot_payload["metrics"]["pass_rate"] == 0.0, f"Anti-hack bot {bot} passed!"
