"""Stage 3 (Phase 3.1) scaffolding tests: curriculum export, leakage auditor, Prime TOML templates,
and v0.2-compatible checkpoint evaluation & Phase 3.3 Branch Rule."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script_module(script_name: str) -> Any:
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name.replace(".py", ""), path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_stage3_prime_toml_configs_and_runbook_validity() -> None:
    """Validate all configs/stage3/*.toml syntax, train-only split isolation, and Prime CLI schema keys."""
    cfg_dir = REPO_ROOT / "configs" / "stage3"
    expected_files = (
        "sft_warmstart_qwen3_5_9b.toml",
        "rl_grpo_qwen3_5_9b.toml",
        "rl_grpo_qwen3_5_9b_dryrun5.toml",
        "rl_grpo_qwen3_6_35b_a3b.toml",
        "eval_hosted_val_ood.toml",
        "README.md",
    )
    for fname in expected_files:
        assert (cfg_dir / fname).is_file(), f"Missing Stage 3 file: {fname}"

    # 1. SFT config: Hosted SFT via Volumes (no retired Shared LoRA) + 32k seq_len
    sft_cfg = tomllib.loads((cfg_dir / "sft_warmstart_qwen3_5_9b.toml").read_text(encoding="utf-8"))
    assert sft_cfg["mode"] == "sft"
    assert sft_cfg["volume"] == "cosmreg-stage3"
    assert sft_cfg["model"]["name"] == "Qwen/Qwen3.5-9B"
    assert sft_cfg["data"]["name"].startswith("datasets/")
    assert sft_cfg["data"]["seq_len"] >= 32768

    # 2a. Self-hosted native prime-rl@ae84c92 RL GRPO configs (Qwen3.5-9B): train split only, seeds 4000+, raw_statute
    for rl_file, expected_steps in (
        ("rl_grpo_qwen3_5_9b.toml", 30),
        ("rl_grpo_qwen3_5_9b_dryrun5.toml", 5),
    ):
        rl_cfg = tomllib.loads((cfg_dir / rl_file).read_text(encoding="utf-8"))
        assert rl_cfg["mode"] == "rl"
        assert rl_cfg["max_steps"] == expected_steps
        assert rl_cfg["seq_len"] == 32768
        assert rl_cfg["orchestrator"]["train"]["group_size"] == 8
        assert rl_cfg["orchestrator"]["train"]["sampling"]["max_completion_tokens"] == 8192
        sources = rl_cfg["orchestrator"]["train"]["source"]
        assert len(sources) >= 1
        for src in sources:
            ts = src["env"]["taskset"]
            assert ts["split"] == "train", f"{rl_file}: RL training MUST use split='train' only!"
            assert ts["start_index"] >= 4000
            assert ts["regulation_mode"] == "raw_statute"
            assert ts["max_schema_retries"] == 1

    # 2b. Hosted Prime RL template (Qwen3.6-35B-A3B): strictly train split, raw_statute, max_schema_retries=1
    rl_cfg = tomllib.loads((cfg_dir / "rl_grpo_qwen3_6_35b_a3b.toml").read_text(encoding="utf-8"))
    assert rl_cfg["mode"] == "rl"
    assert rl_cfg["volume"] == "cosmreg-stage3"
    assert rl_cfg["model"]["name"] == "Qwen/Qwen3.6-35B-A3B"
    assert 80 <= rl_cfg["max_steps"] <= 120
    assert rl_cfg["seq_len"] == 49152
    assert rl_cfg["orchestrator"]["rollouts_per_example"] == 8
    assert rl_cfg["orchestrator"]["sampling"]["max_tokens"] == 8192
    envs = rl_cfg["orchestrator"]["env"]
    assert len(envs) >= 1
    for env_entry in envs:
        args = env_entry["args"]
        assert args["split"] == "train", "rl_grpo_qwen3_6_35b_a3b.toml: RL training MUST use split='train' only!"
        assert args["regulation_mode"] == "raw_statute"
        assert args["max_schema_retries"] == 1

    # 3. Hosted eval TOML matches prime_cli/utils/eval_config.py TOML_VALID_FIELDS + 8k max_tokens
    valid_eval_fields = {
        "env_id", "name", "args", "env_args", "taskset", "harness", "env_dir_path",
        "endpoints_path", "extra_env_kwargs", "provider", "endpoint_id", "model",
        "api_client_type", "api_key_var", "api_base_url", "header", "headers",
        "header_from_state", "headers_from_state", "sampling", "sampling_args",
        "max_tokens", "temperature", "num_examples", "rollouts_per_example",
        "shuffle", "shuffle_seed", "max_concurrent", "independent_scoring",
        "max_retries", "num_workers", "disable_env_server", "timeout", "verbose",
        "disable_tui", "output_dir", "state_columns", "save_results", "resume",
        "resume_path", "save_to_hf_hub", "hf_hub_dataset_name", "eval",
    }
    eval_cfg = tomllib.loads((cfg_dir / "eval_hosted_val_ood.toml").read_text(encoding="utf-8"))
    assert set(eval_cfg.keys()).issubset(valid_eval_fields)
    assert eval_cfg["max_tokens"] == 8192
    assert eval_cfg["rollouts_per_example"] == 4
    eval_splits = {e["env_args"]["split"] for e in eval_cfg["eval"]}
    assert eval_splits == {"val", "ood_test", "ood_heldout_only"}
    for entry in eval_cfg["eval"]:
        assert entry["num_examples"] == 120
        assert entry["env_args"]["num_examples"] == 120

    # 4. Runbook documents realistic 48k GPU budget, <$100 cost controls, prime train models, Branch Rule, Pure GRPO, & enable_thinking
    readme = (cfg_dir / "README.md").read_text(encoding="utf-8")
    assert "$110" in readme and "$190" in readme
    assert "$180" in readme and "$320" in readme
    assert "$100" in readme
    assert "$35" in readme and "$65" in readme
    assert "prime --plain train models" in readme
    assert "70.0%" in readme
    assert "Pure GRPO" in readme
    assert "enable_thinking" in readme
    assert "vLLM >= 0.17.0" in readme
    assert "--tool-call-parser qwen3_coder" in readme
    assert "--reasoning-parser qwen3" in readme
    assert "--max-model-len 49152" in readme
    assert "rl_grpo_qwen3_5_9b_dryrun5.toml" in readme
    assert "Go / No-Go Gate" in readme
    assert "benchmarks/v0.2.2/" in readme
    assert "../../benchmarks/v0.2.2/leaderboard.md" in readme
    assert "compare_checkpoints.py" in readme
    assert "ood_heldout_only" in readme
    assert "matching `benchmarks/v0.2/`" not in readme


def test_sft_warmstart_worked_arithmetic_reasoning() -> None:
    """Assert 100% of SFT warm-start assistant turns contain non-empty reasoning text and final
    submit_audit turns explicitly show worked Decimal arithmetic (both OpenAI and ChatML formats).
    """
    from cosmreg.env import CosmRegEnv
    from cosmreg.generator import CosmRegScenarioGenerator, SplitManager
    from cosmreg.rl.export import collect_oracle_trajectory, format_trajectory_for_sft
    from cosmreg.rules import RuleEngine

    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine)

    for diff in ("small_rl", "lot_indexed_hard", "messy_compound"):
        env = CosmRegEnv.gate3(difficulty=diff, split="train", rule_engine=engine)
        for idx in range(4):
            seed = SplitManager.resolve_seed("train", idx + (100 if diff == "messy_compound" else 0))
            sc, plan = gen.generate_with_plan(seed, difficulty=diff, split="train")
            traj = collect_oracle_trajectory(env, sc, plan=plan)

            openai_row = format_trajectory_for_sft(traj, fmt="openai", difficulty=diff, split="train")
            assistant_msgs = [m for m in openai_row["messages"] if m["role"] == "assistant"]
            assert len(assistant_msgs) >= 3
            for amsg in assistant_msgs:
                assert isinstance(amsg["content"], str) and len(amsg["content"].strip()) >= 25
            final_msg = assistant_msgs[-1]
            submit_tcs = [tc for tc in final_msg["tool_calls"] if tc["function"]["name"] == "submit_audit"]
            assert len(submit_tcs) == 1
            submit_args = json.loads(submit_tcs[0]["function"]["arguments"])
            assert "overall_verdict" in submit_args
            assert "audit" not in submit_args
            assert "scenario_id" not in submit_args
            assert "1. Worked Concentration & Stoichiometric Arithmetic:" in final_msg["content"]
            assert "=" in final_msg["content"]
            assert ("*" in final_msg["content"] or "/" in final_msg["content"] or "+" in final_msg["content"])

            chatml_row = format_trajectory_for_sft(traj, fmt="chatml", difficulty=diff, split="train")
            chatml_asst = [m for m in chatml_row["messages"] if m["role"] == "assistant"]
            assert len(chatml_asst) == len(assistant_msgs)
            for amsg in chatml_asst:
                assert "<reasoning>" in amsg["content"] and "</reasoning>" in amsg["content"]
            assert "1. Worked Concentration & Stoichiometric Arithmetic:" in chatml_asst[-1]["content"]


def test_stage3_export_and_leakage_auditor_positive_and_negative(tmp_path: Path) -> None:
    """Verify mini Stage 3 export passes leakage audit with 0 findings and synthetic leaks are caught."""
    exporter = _load_script_module("export_stage3_datasets.py")
    auditor = _load_script_module("audit_stage3_datasets.py")

    data_dir = tmp_path / "stage3_mini"
    exporter.export_all_stage3_datasets(
        data_dir,
        sft_spec=(("small_rl", 0, 2), ("lot_indexed_hard", 2, 2), ("messy_compound", 4, 2)),
        rl_train_spec=(("small_rl", 0, 3), ("lot_indexed_hard", 3, 3), ("messy_compound", 6, 3)),
        rl_val_120_spec=(("messy_compound", 0, 4),),
        rl_ood_count=16,
        rl_ood_heldout_only_count=16,
    )

    clean_report = auditor.audit_stage3_directory(data_dir)
    assert clean_report.passed, f"Clean mini Stage 3 export failed audit: {clean_report.errors}"
    assert clean_report.sft_trajectory_count == 6
    assert clean_report.sft_causality_checked == 6
    assert clean_report.ood_seed_count == 16
    assert clean_report.ood_heldout_only_seed_count == 16
    assert len(clean_report.ood_family_counts) == 4
    assert len(clean_report.ood_heldout_only_family_counts) == 4

    # Negative check 1: inject OOD holdout rule + OOD vendor + overlapping SKU into rl_train
    rl_train_path = data_dir / "rl_train_1000.jsonl"
    orig_train_lines = rl_train_path.read_text(encoding="utf-8").splitlines()
    ood_first = json.loads((data_dir / "rl_ood_test_120.jsonl").read_text(encoding="utf-8").splitlines()[0])

    tampered = json.loads(orig_train_lines[0])
    tampered["sku"] = ood_first["sku"]
    tampered["info"]["sku"] = ood_first["sku"]
    tampered["info"]["expected_rule_ids"] = ["EU_ANNEX_V_12A"]
    tampered["info"]["vendors"] = list(ood_first["info"]["vendors"][:1])
    rl_train_path.write_text("\n".join([json.dumps(tampered), *orig_train_lines[1:]]) + "\n", encoding="utf-8")

    bad_report = auditor.audit_stage3_directory(data_dir)
    assert not bad_report.passed
    err_blob = "\n".join(bad_report.errors)
    assert "EU_ANNEX_V_12A" in err_blob
    assert "SKU overlap" in err_blob
    assert "Vendor overlap" in err_blob

    # Restore rl_train and test negative check 2: telepathic SFT causality violation
    rl_train_path.write_text("\n".join(orig_train_lines) + "\n", encoding="utf-8")
    sft_path = data_dir / "sft_train_500_openai.jsonl"
    sft_lines = sft_path.read_text(encoding="utf-8").splitlines()
    bad_sft = json.loads(sft_lines[0])
    # Insert a telepathic read_document on Turn 1 before list_qms_documents
    bad_sft["messages"].insert(
        2,
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "telepathic_1",
                    "type": "function",
                    "function": {"name": "read_document", "arguments": json.dumps({"doc_id": "QMS-MF-9999"})},
                }
            ],
        },
    )
    bad_sft["messages"].insert(
        3,
        {"role": "tool", "tool_call_id": "telepathic_1", "name": "read_document", "content": "{}"},
    )
    sft_path.write_text("\n".join([json.dumps(bad_sft), *sft_lines[1:]]) + "\n", encoding="utf-8")
    bad_sft_report = auditor.audit_stage3_directory(data_dir)
    assert not bad_sft_report.passed
    assert any("causality" in e.lower() for e in bad_sft_report.errors)

    # Restore SFT and test negative check 3: legacy wrapped {"audit": ...} in submit_audit is caught
    wrapped_sft = json.loads(sft_lines[0])
    for msg in wrapped_sft["messages"]:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls", []):
                if tc["function"]["name"] == "submit_audit":
                    orig_args = json.loads(tc["function"]["arguments"])
                    tc["function"]["arguments"] = json.dumps({"audit": orig_args})
    sft_path.write_text("\n".join([json.dumps(wrapped_sft), *sft_lines[1:]]) + "\n", encoding="utf-8")
    wrapped_report = auditor.audit_stage3_directory(data_dir)
    assert not wrapped_report.passed
    assert any("flattened top-level fields without 'audit'" in e for e in wrapped_report.errors)

    # Restore SFT and test negative check 4: non-OOD Axis 2 rule in rl_ood_heldout_only_120.jsonl is caught
    sft_path.write_text("\n".join(sft_lines) + "\n", encoding="utf-8")
    ho_path = data_dir / "rl_ood_heldout_only_120.jsonl"
    ho_lines = ho_path.read_text(encoding="utf-8").splitlines()
    bad_ho = json.loads(ho_lines[0])
    bad_ho["info"]["expected_rule_ids"] = ["EU_ANNEX_III_ALLERGEN_DISCLOSURE"]
    ho_path.write_text("\n".join([json.dumps(bad_ho), *ho_lines[1:]]) + "\n", encoding="utf-8")
    bad_ho_report = auditor.audit_stage3_directory(data_dir)
    assert not bad_ho_report.passed
    assert any("non-heldout Axis 2/3 rule" in e for e in bad_ho_report.errors)


def test_stage3_checkpoint_evaluator_v02_compat_and_branch_rule(tmp_path: Path) -> None:
    """Verify eval_stage3_checkpoint.py emits aggregate_benchmarks-compatible JSONs and enforces Phase 3.3 Branch Rule."""
    eval_mod = _load_script_module("eval_stage3_checkpoint.py")
    eval_dir = tmp_path / "eval_runs"
    agg_dir = tmp_path / "agg"

    # Run two zero-cost mock checkpoints on messy_compound ood_test (4 eps)
    assert (
        eval_mod.main(
            [
                "eval",
                "--provider", "mock",
                "--model", "no_retrieval_guesser",
                "--checkpoint-label", "base",
                "--split", "ood_test",
                "--difficulty", "messy_compound",
                "--count", "4",
                "--out-dir", str(eval_dir),
            ]
        )
        == 0
    )
    assert (
        eval_mod.main(
            [
                "eval",
                "--provider", "mock",
                "--model", "oracle_tool_agent",
                "--checkpoint-label", "grpo",
                "--split", "ood_test",
                "--difficulty", "messy_compound",
                "--count", "4",
                "--out-dir", str(eval_dir),
            ]
        )
        == 0
    )

    # Verify compatibility with scripts/aggregate_benchmarks.py --format-version v0.2
    agg_res = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "aggregate_benchmarks.py"),
            "--trajectories-dir", str(eval_dir),
            "--out-dir", str(agg_dir),
            "--format-version", "v0.2",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert agg_res.returncode == 0
    summary = json.loads((agg_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["models"]) == 2
    assert all("valid_json_rate" in m["metrics"] for m in summary["models"])

    # Verify compare subcommand renders before/after delta table
    base_json = next(eval_dir.glob("*_base.json"))
    grpo_json = next(eval_dir.glob("*_grpo.json"))
    cmp_md = tmp_path / "comparison.md"
    assert (
        eval_mod.main(
            [
                "compare",
                "--base", str(base_json),
                "--candidates", str(grpo_json),
                "--out-md", str(cmp_md),
            ]
        )
        == 0
    )
    md_text = cmp_md.read_text(encoding="utf-8")
    assert "Δ Pass" in md_text
    assert "+100.0 pp" in md_text
    assert "Phase 3.3 Branch Rule" in md_text

    # Verify Phase 3.3 Branch Rule threshold logic directly
    high_valid = {"metrics": {"valid_json_rate": 0.7333, "pass_rate": 0.25, "audit_pass_rate_given_valid_json": 0.34}}
    low_valid = {"metrics": {"valid_json_rate": 0.5667, "pass_rate": 0.15, "audit_pass_rate_given_valid_json": 0.26}}
    assert eval_mod.evaluate_phase_3_3_branch_rule(high_valid)["recommendation"] == "pure_grpo_ablation_eligible"
    assert eval_mod.evaluate_phase_3_3_branch_rule(low_valid)["recommendation"] == "sft_warmstart_recommended"


def test_compare_checkpoints_paired_statistics(tmp_path: Path) -> None:
    """Verify scripts/compare_checkpoints.py Wilson 95% CIs, exact McNemar p-value, flips, and paired bootstrap CI."""
    import math

    import pytest

    cmp_mod = _load_script_module("compare_checkpoints.py")

    # Unit check exact McNemar two-sided p-value: b=12, c=2 -> 2 * sum_{i=0..2} C(14, i) / 2^14
    expected_p = 2.0 * (1 + 14 + 91) / (2**14)
    assert math.isclose(cmp_mod.exact_mcnemar_two_sided_p(12, 2), expected_p, rel_tol=1e-12)
    assert cmp_mod.exact_mcnemar_two_sided_p(0, 0) == 1.0
    assert cmp_mod.exact_mcnemar_two_sided_p(5, 5) == 1.0

    # Unit check Wilson 95% CI bounds sanity
    lo, hi = cmp_mod.wilson_ci(60, 120)
    assert 0.40 < lo < 0.50 < hi < 0.60

    # Build a synthetic 120-episode paired run:
    # 40 both_pass, 24 newly_passing, 4 newly_failing, 52 both_fail
    # Base: 44/120 (36.67%), Cand: 64/120 (53.33%), delta = +16.67 pp
    families = (
        "ood_kojic_acid_transition",
        "ood_paraben_acid_eq",
        "ood_bp3_spray_label",
        "ood_grouped_botanical_allergen",
    )
    base_scenarios: list[dict[str, Any]] = []
    cand_scenarios: list[dict[str, Any]] = []
    for idx in range(120):
        sid = f"G3-OD-{200000 + idx}"
        fam = families[idx % 4]
        if idx < 40:
            b_pass, c_pass = True, True
        elif idx < 64:
            b_pass, c_pass = False, True
        elif idx < 68:
            b_pass, c_pass = True, False
        else:
            b_pass, c_pass = False, False
        base_scenarios.append(
            {
                "scenario_id": sid,
                "title": f"Synthetic Case ({fam})",
                "verification": {"passed": b_pass, "reward": 1.0 if b_pass else -0.25},
            }
        )
        cand_scenarios.append(
            {
                "scenario_id": sid,
                "title": f"Synthetic Case ({fam})",
                "verification": {"passed": c_pass, "reward": 1.0 if c_pass else -0.25},
            }
        )

    base_payload = {
        "provider": "vllm",
        "model": "Qwen/Qwen3.5-9B",
        "git_commit": "abc1234",
        "git_dirty": False,
        "scenarios": base_scenarios,
    }
    cand_payload = {
        "provider": "vllm",
        "model": "Qwen/Qwen3.5-9B-GRPO",
        "git_commit": "def5678",
        "git_dirty": False,
        "scenarios": cand_scenarios,
    }

    base_path = tmp_path / "base.json"
    cand_path = tmp_path / "cand.json"
    out_json = tmp_path / "paired.json"
    out_md = tmp_path / "paired.md"
    base_path.write_text(json.dumps(base_payload), encoding="utf-8")
    cand_path.write_text(json.dumps(cand_payload), encoding="utf-8")

    rc = cmp_mod.main(
        [
            "--base", str(base_path),
            "--candidate", str(cand_path),
            "--bootstrap-samples", "2000",
            "--seed", "42",
            "--out-json", str(out_json),
            "--out-md", str(out_md),
        ]
    )
    assert rc == 0
    res = json.loads(out_json.read_text(encoding="utf-8"))
    assert res["paired_episodes"] == 120
    assert res["paired_contingency"] == {
        "both_pass": 40,
        "newly_passing": 24,
        "newly_failing": 4,
        "both_fail": 52,
    }
    assert res["base"]["passed_count"] == 44
    assert res["candidate"]["passed_count"] == 64
    assert res["accuracy_delta"]["mcnemar_exact_two_sided_p"] < 0.001
    assert res["accuracy_delta"]["paired_bootstrap_95_ci_pp"][0] > 0.0
    assert res["reward_delta"]["paired_bootstrap_95_ci"][0] > 0.0
    assert set(res["per_family"].keys()) == set(families)
    md = out_md.read_text(encoding="utf-8")
    assert "McNemar" in md and "Wilson 95% CI" in md and "Newly Passing" in md

    # Verify mismatched scenario_id sets fail loudly
    bad_cand = dict(cand_payload)
    bad_cand["scenarios"] = cand_scenarios[:-1]
    with pytest.raises(ValueError, match="identical scenario_id sets"):
        cmp_mod.compare_run_payloads(base_payload, bad_cand)


def test_compare_checkpoints_multi_rollout_avg_at_k_and_axes(tmp_path: Path) -> None:
    """Verify multi-rollout (k=4) avg@k paired bootstrap, sign-flip permutation p-value, and 3-axis lift."""
    cmp_mod = _load_script_module("compare_checkpoints.py")

    # 20 episodes x 4 rollouts = 80 rollout rows per checkpoint
    # Base fails Axis 2 (EU allergen) on 3/4 rollouts for episodes 0..9 -> avg@4 = 0.25 on 0..9, 0.50 on 10..19
    # Candidate passes 4/4 on episodes 0..9 -> avg@4 = 1.00 on 0..9, 0.50 on 10..19 -> delta = +37.5 pp
    base_rows: list[dict[str, Any]] = []
    cand_rows: list[dict[str, Any]] = []
    for ep_idx in range(20):
        sid = f"G3-OD-{200000 + ep_idx}"
        for r_idx in range(4):
            b_pass = (r_idx == 0) if ep_idx < 10 else (r_idx < 2)
            c_pass = True if ep_idx < 10 else (r_idx < 2)
            base_rows.append(
                {
                    "scenario_id": sid,
                    "title": "Synthetic Case (ood_m020_sunscreen_combo)",
                    "verification": {
                        "passed": b_pass,
                        "reward": 1.0 if b_pass else 0.25,
                        "failure_tags": [] if b_pass else ["missed_allergen_disclosure"],
                        "missed_violations": [] if b_pass else ["EU_ANNEX_III_ALLERGEN_DISCLOSURE:EU:LINALOOL"],
                        "false_positive_violations": [],
                        "diagnostics": [],
                    },
                }
            )
            cand_rows.append(
                {
                    "scenario_id": sid,
                    "title": "Synthetic Case (ood_m020_sunscreen_combo)",
                    "verification": {
                        "passed": c_pass,
                        "reward": 1.0 if c_pass else 0.25,
                        "failure_tags": [] if c_pass else ["missed_allergen_disclosure"],
                        "missed_violations": [] if c_pass else ["EU_ANNEX_III_ALLERGEN_DISCLOSURE:EU:LINALOOL"],
                        "false_positive_violations": [],
                        "diagnostics": [],
                    },
                }
            )

    report = cmp_mod.compare_run_payloads(
        {"provider": "vllm", "model": "Qwen3.5-9B", "scenarios": base_rows},
        {"provider": "vllm", "model": "Qwen3.5-9B-GRPO", "scenarios": cand_rows},
        n_bootstrap=2000,
        seed=42,
    )
    assert report["paired_episodes"] == 20
    assert report["rollouts_per_example"] == {"base": 4, "candidate": 4}
    assert "paired_contingency" not in report
    assert report["accuracy_delta"]["delta_pp"] == 37.5
    assert report["accuracy_delta"]["paired_bootstrap_95_ci_pp"][0] > 0.0
    assert report["accuracy_delta"]["sign_flip_permutation_p"] < 0.005
    # Axis 1 & Axis 3 were 100% on both; entire +37.5 pp lift is cleanly attributed to Axis 2!
    assert report["per_axis"]["axis_1_heldout_ood"]["delta_pp"] == 0.0
    assert report["per_axis"]["axis_2_eu_allergens"]["delta_pp"] == 37.5
    assert report["per_axis"]["axis_3_us_mocra_claims"]["delta_pp"] == 0.0
    md = cmp_mod.render_comparison_markdown(report)
    assert "avg@k" in md and "Sign-Flip" in md and "Per-Axis Statutory Lift Breakdown" in md


def test_aggregate_benchmarks_allow_dirty_guard(tmp_path: Path, monkeypatch: Any) -> None:
    """Verify aggregate_benchmarks.py --export-from fails fast on dirty git trees unless --allow-dirty is set."""
    agg_mod = _load_script_module("aggregate_benchmarks.py")
    monkeypatch.setattr(agg_mod, "get_git_metadata", lambda: ("abc1234", True))
    rc = agg_mod.main(
        [
            "--export-from",
            str(tmp_path),
            "--trajectories-dir",
            str(tmp_path / "out_traj"),
            "--out-dir",
            str(tmp_path / "out"),
        ]
    )
    assert rc == 2


def test_eval_stage3_mock_openai_server_resume_thinking_and_compare(tmp_path: Path) -> None:
    """End-to-end offline test with a local mock OpenAI-compatible HTTP server:
    - Verifies --enable-thinking / --no-enable-thinking chat_template_kwargs & sampling defaults
    - Verifies reasoning_content + content=None + tool_calls never increments text_only_turns
    - Verifies base_url credential redaction and git_commit/git_dirty metadata persistence
    - Verifies crash-safe resume (rollouts=2) skips already-completed (seed, rollout_idx) pairs
      and fails fast on strict fingerprint mismatch
    - Pipes base & grpo multi-rollout outputs directly into scripts/compare_checkpoints.py
    """
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from cosmreg.generator import CosmRegScenarioGenerator
    from cosmreg.harness import _build_oracle_audit
    from cosmreg.rules import RuleEngine

    eval_mod = _load_script_module("eval_stage3_checkpoint.py")
    cmp_mod = _load_script_module("compare_checkpoints.py")

    # Pre-compute oracle submit_audit payloads for ood_test seeds 200000..200002
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine)
    oracle_by_sid: dict[str, dict[str, Any]] = {}
    for seed in range(200000, 200003):
        sc = gen.generate(seed=seed, difficulty="messy_compound", split="ood_test")
        audit_dict = _build_oracle_audit(sc, engine).model_dump(mode="json")
        audit_dict.pop("scenario_id", None)
        oracle_by_sid[sc.scenario_id] = audit_dict

    state: dict[str, Any] = {
        "mode": "fail_all",  # "fail_all" for base, "oracle_all" for grpo
        "requests": [],
        "lock": threading.Lock(),
    }

    class _MockOpenAIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            body = json.loads(raw_body)
            with state["lock"]:
                state["requests"].append(body)
                mode = state["mode"]

            msgs = body.get("messages") or []
            user_text = str(msgs[1].get("content", "")) if len(msgs) > 1 else ""
            sid = next((k for k in oracle_by_sid if k in user_text), "G3-OD-200000")
            has_tool_reply = any(m.get("role") == "tool" for m in msgs)

            if not has_tool_reply:
                # Turn 1: simulate Qwen3.5 vLLM response with separate reasoning_content + content=None + tool_calls
                assistant_msg = {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "Step 1: list QMS documents before auditing.",
                    "tool_calls": [
                        {
                            "id": "call_list_1",
                            "type": "function",
                            "function": {
                                "name": "list_qms_documents",
                                "arguments": json.dumps({}),
                            },
                        }
                    ],
                }
            else:
                if mode == "oracle_all":
                    submit_args = oracle_by_sid[sid]
                else:
                    submit_args = {
                        "overall_verdict": "COMPLIANT",
                        "market_verdicts": {"EU": "COMPLIANT", "US": "COMPLIANT"},
                        "violations": [],
                        "claim_audits": [],
                        "resolved_concentrations_pct": {},
                        "missing_blocking_documents": [],
                    }
                assistant_msg = {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "Step 2: submit structured compliance audit.",
                    "tool_calls": [
                        {
                            "id": "call_submit_2",
                            "type": "function",
                            "function": {
                                "name": "submit_audit",
                                "arguments": json.dumps(submit_args),
                            },
                        }
                    ],
                }

            resp = {
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "model": body.get("model", "Qwen/Qwen3.5-9B"),
                "choices": [
                    {
                        "index": 0,
                        "message": assistant_msg,
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 120, "completion_tokens": 45, "total_tokens": 165},
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        from cosmreg.security import redact_url

        # Embed synthetic userinfo credentials in live mock URL + verify query-key redaction directly
        cred_base_url = f"http://runner:topsecret@127.0.0.1:{port}/v1"
        synth_key = "sk-" + "0123456789abcdef" + "abcd"
        redacted_q = redact_url(f"https://api.example.com/v1?api_key={synth_key}&foo=bar")
        assert redacted_q is not None and synth_key not in redacted_q and "api_key=%5BREDACTED%5D" in redacted_q
        eval_dir = tmp_path / "stage3_eval"

        # 1. Verify sampling defaults directly
        assert eval_mod.resolve_sampling_params(
            enable_thinking=True, rollouts=1, temperature=None, top_p=None
        ) == (0.6, 0.95)
        assert eval_mod.resolve_sampling_params(
            enable_thinking=False, rollouts=1, temperature=None, top_p=None
        ) == (0.0, None)
        assert eval_mod.resolve_sampling_params(
            enable_thinking=False, rollouts=4, temperature=None, top_p=None
        ) == (0.6, None)

        # 2. Run Base checkpoint (count=3, rollouts=2 -> 6 pairs, enable_thinking=True)
        state["mode"] = "fail_all"
        rc = eval_mod.main(
            [
                "eval",
                "--provider", "openai",
                "--base-url", cred_base_url,
                "--api-key-env", "NONE",
                "--model", "Qwen/Qwen3.5-9B",
                "--checkpoint-label", "base",
                "--split", "ood_test",
                "--difficulty", "messy_compound",
                "--count", "3",
                "--rollouts", "2",
                "--enable-thinking",
                "--max-tokens", "8192",
                "--max-turns", "28",
                "--max-tool-calls", "55",
                "--concurrency", "2",
                "--allow-dirty",
                "--out-dir", str(eval_dir),
            ]
        )
        assert rc == 0
        base_json = next(eval_dir.glob("*_base_k2.json"))
        base_ckpt = next(eval_dir.glob("*_base_k2.checkpoint.jsonl"))
        base_data = json.loads(base_json.read_text(encoding="utf-8"))

        # Verify request payload carried chat_template_kwargs.enable_thinking=True, temp=0.6, top_p=0.95, max_tokens=8192
        assert len(state["requests"]) == 12  # 6 pairs x 2 turns
        first_req = state["requests"][0]
        assert first_req["model"] == "Qwen/Qwen3.5-9B"
        assert first_req["max_completion_tokens"] == 8192
        assert first_req["temperature"] == 0.6
        assert first_req["top_p"] == 0.95
        assert first_req["chat_template_kwargs"] == {"enable_thinking": True}

        # Verify persisted metadata, URL redaction, and zero miscounted text_only_turns on reasoning_content turns
        assert len(base_data["scenarios"]) == 6
        assert base_data["rollouts_per_example"] == 2
        assert base_data["enable_thinking"] is True
        assert base_data["temperature"] == 0.6
        assert base_data["top_p"] == 0.95
        assert "git_commit" in base_data and "git_dirty" in base_data
        assert "topsecret" not in str(base_data["base_url"])
        assert "runner" not in str(base_data["base_url"])
        assert "[REDACTED]" in str(base_data["base_url"])
        assert base_data["metrics"]["total_text_only_turns"] == 0
        assert base_data["metrics"]["total_output_truncated_turns"] == 0
        assert base_data["metrics"]["total_invalid_tool_calls"] == 0

        # 3. Simulate crash after 3/6 pairs + truncated trailing line -> verify resume runs ONLY 3 remaining pairs
        orig_lines = base_ckpt.read_text(encoding="utf-8").splitlines()
        assert len(orig_lines) == 7  # 1 header + 6 episodes
        truncated_ledger = "\n".join(orig_lines[:4]) + '\n{"type":"episode","seed":200001,"partial'
        base_ckpt.write_text(truncated_ledger, encoding="utf-8")
        state["requests"].clear()

        rc_resume = eval_mod.main(
            [
                "eval",
                "--provider", "openai",
                "--base-url", cred_base_url,
                "--api-key-env", "NONE",
                "--model", "Qwen/Qwen3.5-9B",
                "--checkpoint-label", "base",
                "--split", "ood_test",
                "--difficulty", "messy_compound",
                "--count", "3",
                "--rollouts", "2",
                "--enable-thinking",
                "--max-tokens", "8192",
                "--max-turns", "28",
                "--max-tool-calls", "55",
                "--concurrency", "2",
                "--allow-dirty",
                "--out-dir", str(eval_dir),
            ]
        )
        assert rc_resume == 0
        assert len(state["requests"]) == 6  # ONLY 3 missing pairs x 2 turns (zero re-runs!)
        resumed_data = json.loads(base_json.read_text(encoding="utf-8"))
        assert len(resumed_data["scenarios"]) == 6

        # 4. Strict resume fingerprint guard: mismatched flag MUST fail fast (exit code 2, 0 HTTP calls)
        state["requests"].clear()
        rc_mismatch = eval_mod.main(
            [
                "eval",
                "--provider", "openai",
                "--base-url", cred_base_url,
                "--api-key-env", "NONE",
                "--model", "Qwen/Qwen3.5-9B",
                "--checkpoint-label", "base",
                "--split", "ood_test",
                "--difficulty", "messy_compound",
                "--count", "3",
                "--rollouts", "2",
                "--no-enable-thinking",
                "--max-tokens", "8192",
                "--max-turns", "28",
                "--max-tool-calls", "55",
                "--allow-dirty",
                "--out-dir", str(eval_dir),
            ]
        )
        assert rc_mismatch == 2
        assert len(state["requests"]) == 0

        # 5. Verify --no-enable-thinking sends enable_thinking=False and temperature=0.0 on rollouts=1
        state["requests"].clear()
        rc_nothink = eval_mod.main(
            [
                "eval",
                "--provider", "openai",
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--api-key-env", "NONE",
                "--model", "Qwen/Qwen3.5-9B",
                "--checkpoint-label", "nothink",
                "--split", "ood_test",
                "--difficulty", "messy_compound",
                "--count", "1",
                "--rollouts", "1",
                "--no-enable-thinking",
                "--allow-dirty",
                "--out-dir", str(eval_dir),
            ]
        )
        assert rc_nothink == 0
        assert state["requests"][0]["chat_template_kwargs"] == {"enable_thinking": False}
        assert state["requests"][0]["temperature"] == 0.0
        assert "top_p" not in state["requests"][0]

        # 6. Run GRPO candidate checkpoint (oracle_all, rollouts=2) and pipe directly into compare_checkpoints.py
        state["mode"] = "oracle_all"
        state["requests"].clear()
        rc_grpo = eval_mod.main(
            [
                "eval",
                "--provider", "openai",
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--api-key-env", "NONE",
                "--model", "Qwen/Qwen3.5-9B",
                "--checkpoint-label", "grpo",
                "--split", "ood_test",
                "--difficulty", "messy_compound",
                "--count", "3",
                "--rollouts", "2",
                "--enable-thinking",
                "--max-tokens", "8192",
                "--max-turns", "28",
                "--max-tool-calls", "55",
                "--concurrency", "2",
                "--allow-dirty",
                "--out-dir", str(eval_dir),
            ]
        )
        assert rc_grpo == 0
        grpo_json = next(eval_dir.glob("*_grpo_k2.json"))

        paired_json = tmp_path / "paired_avg2.json"
        paired_md = tmp_path / "paired_avg2.md"
        rc_cmp = cmp_mod.main(
            [
                "--base", str(base_json),
                "--candidate", str(grpo_json),
                "--bootstrap-samples", "1000",
                "--include-valid-json",
                "--out-json", str(paired_json),
                "--out-md", str(paired_md),
            ]
        )
        assert rc_cmp == 0
        paired = json.loads(paired_json.read_text(encoding="utf-8"))
        assert paired["paired_episodes"] == 3
        assert paired["rollouts_per_example"] == {"base": 2, "candidate": 2}
        assert paired["candidate"]["pass_rate"] == 1.0
        assert paired["accuracy_delta"]["delta_pp"] > 0.0
        assert "valid_json_rate" in paired["base"] and "valid_json_rate" in paired["candidate"]
        assert "valid_json_delta_pp" in paired["accuracy_delta"]
        assert set(paired["per_axis"].keys()) == {
            "axis_1_heldout_ood",
            "axis_2_eu_allergens",
            "axis_3_us_mocra_claims",
        }
        md_out = paired_md.read_text(encoding="utf-8")
        assert "avg@k" in md_out and "Valid-JSON" in md_out and "Per-Axis Statutory Lift Breakdown" in md_out
    finally:
        server.shutdown()
        server.server_close()


def test_eval_stage3_graceful_context_overflow_handling(tmp_path: Path) -> None:
    """Verify HTTP 400 maximum context length terminates ONLY that episode with output_truncated (-1.0) without aborting the batch."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from cosmreg.generator import CosmRegScenarioGenerator
    from cosmreg.harness import _build_oracle_audit
    from cosmreg.rules import RuleEngine

    eval_mod = _load_script_module("eval_stage3_checkpoint.py")
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine)
    sc1 = gen.generate(seed=200001, difficulty="messy_compound", split="ood_test")
    oracle1 = _build_oracle_audit(sc1, engine).model_dump(mode="json")
    oracle1.pop("scenario_id", None)

    class _OverflowMockHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            msgs = body.get("messages") or []
            user_text = str(msgs[1].get("content", "")) if len(msgs) > 1 else ""

            # Episode 200000 simulates vLLM HTTP 400 context overflow; 200001 succeeds cleanly
            if "G3-OD-200000" in user_text:
                err_payload = {
                    "error": {
                        "message": (
                            "This model's maximum context length is 49152 tokens. "
                            "However, your prompt contains at least 49153 input tokens."
                        ),
                        "type": "BadRequestError",
                        "param": "input_tokens",
                        "code": 400,
                    }
                }
                encoded = json.dumps(err_payload).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)
                return

            resp = {
                "id": "chatcmpl-ok",
                "object": "chat.completion",
                "model": body.get("model", "Qwen/Qwen3.5-9B"),
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_sub_1",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_audit",
                                        "arguments": json.dumps(oracle1),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
            }
            encoded = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _OverflowMockHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        out_dir = tmp_path / "overflow_eval"
        rc = eval_mod.main(
            [
                "eval",
                "--provider", "openai",
                "--base-url", f"http://127.0.0.1:{port}/v1",
                "--api-key-env", "NONE",
                "--model", "Qwen/Qwen3.5-9B",
                "--checkpoint-label", "overflow_test",
                "--split", "ood_test",
                "--difficulty", "messy_compound",
                "--count", "2",
                "--rollouts", "1",
                "--enable-thinking",
                "--concurrency", "2",
                "--allow-dirty",
                "--out-dir", str(out_dir),
            ]
        )
        assert rc == 0
        out_json = next(out_dir.glob("*_overflow_test.json"))
        data = json.loads(out_json.read_text(encoding="utf-8"))
        by_sid = {r["scenario_id"]: r for r in data["scenarios"]}
        assert by_sid["G3-OD-200000"]["verification"]["passed"] is False
        assert by_sid["G3-OD-200000"]["verification"]["reward"] == -1.0
        assert by_sid["G3-OD-200000"]["verification"]["failure_tags"] == ["output_truncated"]
        assert by_sid["G3-OD-200000"]["trajectory_metrics"]["submitted"] is False
        assert by_sid["G3-OD-200000"]["trajectory_metrics"]["output_truncated_turns"] == 1
        assert by_sid["G3-OD-200001"]["verification"]["passed"] is True
        assert data["metrics"]["total_output_truncated_turns"] == 1
    finally:
        server.shutdown()
        server.server_close()




