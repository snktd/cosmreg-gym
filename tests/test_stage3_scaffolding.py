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

    # 2. RL GRPO configs: strictly train split, raw_statute, max_schema_retries=1, 48k seq_len, 8k max_tokens
    for rl_file, expected_model in (
        ("rl_grpo_qwen3_5_9b.toml", "Qwen/Qwen3.5-9B"),
        ("rl_grpo_qwen3_6_35b_a3b.toml", "Qwen/Qwen3.6-35B-A3B"),
    ):
        rl_cfg = tomllib.loads((cfg_dir / rl_file).read_text(encoding="utf-8"))
        assert rl_cfg["mode"] == "rl"
        assert rl_cfg["volume"] == "cosmreg-stage3"
        assert rl_cfg["model"]["name"] == expected_model
        assert 80 <= rl_cfg["max_steps"] <= 120
        assert rl_cfg["seq_len"] == 49152
        assert rl_cfg["orchestrator"]["sampling"]["max_tokens"] == 8192
        envs = rl_cfg["orchestrator"]["env"]
        assert len(envs) >= 1
        for env_entry in envs:
            args = env_entry["args"]
            assert args["split"] == "train", f"{rl_file}: RL training MUST use split='train' only!"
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
    eval_splits = {e["env_args"]["split"] for e in eval_cfg["eval"]}
    assert eval_splits == {"val", "ood_test"}

    # 4. Runbook documents realistic 48k GPU budget, <$100 cost controls, prime train models, Branch Rule, Pure GRPO, & enable_thinking
    readme = (cfg_dir / "README.md").read_text(encoding="utf-8")
    assert "$110" in readme and "$190" in readme
    assert "$180" in readme and "$320" in readme
    assert "$100" in readme
    assert "prime --plain train models" in readme
    assert "70.0%" in readme
    assert "Pure GRPO" in readme
    assert "enable_thinking" in readme
    assert "benchmarks/v0.2.2/" in readme
    assert "../../benchmarks/v0.2.2/leaderboard.md" in readme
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
            assert any(tc["function"]["name"] == "submit_audit" for tc in final_msg["tool_calls"])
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
        rl_val_60_spec=(("lot_indexed_hard", 0, 2), ("messy_compound", 2, 2)),
        rl_val_messy_count=2,
        rl_ood_count=16,
    )

    clean_report = auditor.audit_stage3_directory(data_dir)
    assert clean_report.passed, f"Clean mini Stage 3 export failed audit: {clean_report.errors}"
    assert clean_report.sft_trajectory_count == 6
    assert clean_report.sft_causality_checked == 6
    assert clean_report.ood_seed_count == 16
    assert len(clean_report.ood_family_counts) == 4

    # Negative check 1: inject OOD holdout rule + OOD vendor + overlapping SKU into rl_train
    rl_train_path = data_dir / "rl_train_1000.jsonl"
    orig_train_lines = rl_train_path.read_text(encoding="utf-8").splitlines()
    ood_first = json.loads((data_dir / "rl_ood_test_30.jsonl").read_text(encoding="utf-8").splitlines()[0])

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
