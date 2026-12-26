"""Unit tests for Stage 3 Phase A tooling: A2 transcript logging + gzip, A3 honest metrics, and A4 do-nothing baseline."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from cosmreg.env import CosmRegEnv
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.harness import MultiTurnHarness, load_json_maybe_gzip, write_json_maybe_gzip
from cosmreg.metrics import (
    classify_termination_cause,
    classify_turn_truncation_counts,
    compute_stage3_honest_metrics,
    extract_submitted_violation_count,
)
from cosmreg.rules.engine import RuleEngine
from cosmreg.verifier import DeterministicVerifier

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))


def _make_row(
    *,
    scenario_id: str,
    rollout_idx: int = 0,
    is_decoy: bool,
    passed: bool,
    reward: float,
    submitted: bool = True,
    failure_tags: list[str] | None = None,
    matched_violations: list[str] | None = None,
    missed_violations: list[str] | None = None,
    false_positive_violations: list[str] | None = None,
    flagged_violations: list[dict[str, Any]] | None = None,
    tool_history: list[dict[str, Any]] | None = None,
    turn_metadata: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    tags = list(failure_tags or [])
    if tool_history is None:
        if submitted and "schema_validation_error" not in tags:
            tool_history = [
                {
                    "turn": 1,
                    "tool_name": "submit_audit",
                    "arguments": {},
                    "result": {
                        "submitted": True,
                        "audit": {"violations": list(flagged_violations or [])},
                    },
                    "is_invalid": False,
                }
            ]
        else:
            tool_history = []
    return {
        "scenario_id": scenario_id,
        "rollout_idx": rollout_idx,
        "title": f"Fixture {scenario_id}",
        "is_compliant_decoy": is_decoy,
        "latency_ms": 100.0,
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        "verification": {
            "scenario_id": scenario_id,
            "passed": passed,
            "reward": reward,
            "sub_scores": {
                "safety_recall": 1.0 if passed else 0.0,
                "precision": 1.0 if passed else 0.0,
                "math_accuracy": 1.0 if passed else 0.0,
                "citation_accuracy": 1.0 if passed else 0.0,
                "claim_classification": 1.0,
                "market_verdict_accuracy": 1.0 if passed else 0.0,
            },
            "failure_tags": tags,
            "matched_violations": list(matched_violations or []),
            "missed_violations": list(missed_violations or []),
            "false_positive_violations": list(false_positive_violations or []),
            "diagnostics": [],
        },
        "trajectory_metrics": {
            "turns_used": 2,
            "optimal_turns": 2,
            "max_turns": 28,
            "total_tool_calls": 2,
            "invalid_tool_calls": 0,
            "text_only_turns": 0,
            "output_truncated_turns": 0,
            "schema_retries": 0,
            "docs_read": [],
            "catalog_queries": 0,
            "regulation_lookups": 0,
            "outcome_reward": reward,
            "trajectory_penalty": 0.0,
            "submitted": submitted,
            "truncated": not submitted,
        },
        "turn_metadata": list(turn_metadata or []),
        "tool_history": tool_history,
    }


def test_honest_stage3_metrics_small_fixture() -> None:
    """Verify every A3 metric against a hand-calculated 4-seed x k=2 fixture."""
    rows = [
        # Seed 1 (decoy): 2/2 pass -> reward [1.0, 1.0] (zero-variance all-pass)
        _make_row(
            scenario_id="FIX-1",
            rollout_idx=0,
            is_decoy=True,
            passed=True,
            reward=1.0,
            flagged_violations=[],
        ),
        _make_row(
            scenario_id="FIX-1",
            rollout_idx=1,
            is_decoy=True,
            passed=True,
            reward=1.0,
            flagged_violations=[],
        ),
        # Seed 2 (decoy): 1/2 pass -> r0 passes (+1.0, 0 violations), r1 fails with 2 allergen FPs (-0.2)
        _make_row(
            scenario_id="FIX-2",
            rollout_idx=0,
            is_decoy=True,
            passed=True,
            reward=1.0,
            flagged_violations=[],
        ),
        _make_row(
            scenario_id="FIX-2",
            rollout_idx=1,
            is_decoy=True,
            passed=False,
            reward=-0.2,
            failure_tags=["false_positive_flag"],
            false_positive_violations=[
                "EU_ANNEX_III_ALLERGEN_DISCLOSURE:EU:LINALOOL",
                "EU_ANNEX_III_ALLERGEN_DISCLOSURE:EU:LIMONENE",
            ],
            flagged_violations=[{"rule_id": "A"}, {"rule_id": "B"}],
        ),
        # Seed 3 (real): 1/2 pass -> r0 passes (+0.8, 1 matched allergen), r1 submitted schema failure (-1.0)
        _make_row(
            scenario_id="FIX-3",
            rollout_idx=0,
            is_decoy=False,
            passed=True,
            reward=0.8,
            matched_violations=["EU_ANNEX_III_ALLERGEN_DISCLOSURE:EU:COUMARIN"],
            flagged_violations=[{"rule_id": "EU_ANNEX_III_ALLERGEN_DISCLOSURE"}],
        ),
        _make_row(
            scenario_id="FIX-3",
            rollout_idx=1,
            is_decoy=False,
            passed=False,
            reward=-1.0,
            submitted=True,
            failure_tags=["schema_validation_error"],
        ),
        # Seed 4 (real): 0/2 pass -> r0 tool_cap (-1.0), r1 context_overflow (-1.0) -> zero-variance all-fail
        _make_row(
            scenario_id="FIX-4",
            rollout_idx=0,
            is_decoy=False,
            passed=False,
            reward=-1.0,
            submitted=False,
            failure_tags=["max_tool_calls_exceeded"],
        ),
        _make_row(
            scenario_id="FIX-4",
            rollout_idx=1,
            is_decoy=False,
            passed=False,
            reward=-1.0,
            submitted=False,
            failure_tags=["output_truncated"],
            tool_history=[{"turn": 3, "tool_name": "__context_overflow__", "arguments": {}, "result": {"error": "ctx"}}],
            turn_metadata=[{"turn": 3, "stop_reason": "context_length_exceeded"}],
        ),
    ]
    # Add 1 missed allergen on FIX-3 r1? Keep missed allergen on FIX-2 r1? Better: test allergen recall on FIX-3 r0 (1 matched) + FIX-4 r0?
    # Let's add a missed allergen on a submitted row: FIX-3 r0 matched 1, missed 1 -> recall = 1/2 = 0.5
    rows[4]["verification"]["missed_violations"] = ["EU_ANNEX_III_ALLERGEN_DISCLOSURE:EU:EUGENOL"]

    dn_map = {
        "FIX-1": {"reward": 0.8, "passed": False, "is_compliant_decoy": True},
        "FIX-2": {"reward": 0.8, "passed": False, "is_compliant_decoy": True},
        "FIX-3": {"reward": -0.9, "passed": False, "is_compliant_decoy": False},
        "FIX-4": {"reward": -0.9, "passed": False, "is_compliant_decoy": False},
    }

    m = compute_stage3_honest_metrics(rows, do_nothing_by_scenario_id=dn_map)

    assert m["total_rollouts"] == 8
    assert m["unique_seeds"] == 4
    assert m["rollouts_per_example"] == 2
    assert m["submitted_count"] == 6
    assert m["submission_rate"] == 0.75
    assert m["schema_failure_count"] == 1
    assert m["schema_failure_rate"] == round(1 / 6, 4)
    assert m["termination_causes"] == {
        "submitted": 6,
        "tool_cap": 1,
        "turn_cap": 0,
        "context_overflow": 1,
    }

    dec = m["seed_type_breakdown"]["decoy"]
    real = m["seed_type_breakdown"]["real_violation"]
    assert dec["seed_count"] == 2 and dec["rollout_count"] == 4
    assert dec["passed_count"] == 3 and dec["pass_rate"] == 0.75
    assert dec["mean_reward"] == round((1.0 + 1.0 + 1.0 - 0.2) / 4, 4)
    assert dec["pass_at_k_count"] == 2 and dec["pass_at_k"] == 1.0

    assert real["seed_count"] == 2 and real["rollout_count"] == 4
    assert real["passed_count"] == 1 and real["pass_rate"] == 0.25
    assert real["mean_reward"] == round((0.8 - 1.0 - 1.0 - 1.0) / 4, 4)
    assert real["pass_at_k_count"] == 1 and real["pass_at_k"] == 0.5

    # Violations flagged per submitted valid audit:
    # decoy submitted audits: [0, 0, 0, 2] -> mean 0.5
    # real submitted valid audits: [1] (schema_validation_error excluded) -> mean 1.0
    # overall: (0+0+0+2+1)/5 = 0.6
    vflag = m["violations_flagged_per_submitted_audit"]
    assert vflag["submitted_audit_count"] == 5
    assert vflag["decoy"] == 0.5
    assert vflag["real_violation"] == 1.0
    assert vflag["overall"] == 0.6

    assert m["per_seed_pass_histogram"] == {"0/2": 1, "1/2": 2, "2/2": 1}
    assert m["zero_variance_group_count"] == 2
    assert m["zero_variance_group_rate"] == 0.5
    assert m["zero_variance_all_fail_group_count"] == 1
    # Population SDs per seed: [0.0, 0.6, 0.9, 0.0] -> mean = 0.375
    assert m["mean_within_group_reward_sd"] == 0.375

    alg = m["allergen_disclosure"]
    # FIX-3 r0 submitted (1 matched, 1 missed => 2 GT in submitted); FIX-3 has 2 GT per rollout x 2 rollouts => 4 GT all rollouts
    assert alg == {
        "matched": 1,
        "missed": 1,
        "ground_truth": 2,
        "ground_truth_submitted": 2,
        "ground_truth_all_rollouts": 4,
        "recall": 0.5,
        "recall_submitted": 0.5,
        "recall_all_rollouts": 0.25,
        "precision": round(1 / 3, 4),
        "false_positives": 2,
    }
    assert m["truncation_breakdown"] == {
        "output_cap": 0,
        "context_wall": 0,
        "context_overflow": 1,
    }

    dn = m["do_nothing_baseline"]
    assert dn is not None
    # Below do-nothing: FIX-2 r1 (-0.2 < 0.8), FIX-3 r1 (-1.0 < -0.9), FIX-4 r0 (-1.0 < -0.9), FIX-4 r1 (-1.0 < -0.9) => 4/8
    assert dn["below_do_nothing_count"] == 4
    assert dn["below_do_nothing_rate"] == 0.5
    assert dn["mean_reward"] == round((0.8 + 0.8 - 0.9 - 0.9) / 4, 4)

    # Also test turn_cap classification directly
    turn_cap_row = _make_row(
        scenario_id="FIX-5",
        is_decoy=False,
        passed=False,
        reward=-1.0,
        submitted=False,
        failure_tags=["max_turns_exceeded"],
    )
    assert classify_termination_cause(turn_cap_row) == "turn_cap"
    assert extract_submitted_violation_count(turn_cap_row) is None


def test_do_nothing_baseline_script_small_splits() -> None:
    """Verify scripts/do_nothing_baseline.py runs cleanly and matches training setup."""
    import do_nothing_baseline as dn_mod

    res = dn_mod.run_do_nothing_baseline(split="ood_test", count=8, difficulty="messy_compound")
    assert res["count"] == 8
    assert len(res["per_seed"]) == 8
    assert res["decoy_count"] + res["real_violation_count"] == 8
    assert res["decoy_count"] > 0 and res["real_violation_count"] > 0
    # Decoys get high partial reward (>0) while real-violation seeds get heavily penalized (<0)
    assert res["decoy_mean_reward"] > 0.5
    assert res["real_violation_mean_reward"] < -0.5
    # Verify exact keys saved per seed
    first = res["per_seed"][0]
    assert {"seed", "scenario_id", "is_compliant_decoy", "passed", "reward"}.issubset(first.keys())


def test_a2_per_turn_transcript_logging_does_not_alter_requests_and_supports_gzip(
    tmp_path: Path,
) -> None:
    """Verify A2 logs content, reasoning/reasoning_content, finish_reason, and tokens without mutating outbound payloads."""
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine, default_difficulty="small_rl", default_split="val")
    scenario = gen.generate(seed=100000, difficulty="small_rl", split="val")

    def _run_with_flag(log_transcripts: bool) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        captured_requests: list[dict[str, Any]] = []
        turn_counter = {"n": 0}

        def _handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            captured_requests.append(body)
            turn_counter["n"] += 1
            if turn_counter["n"] == 1:
                # Turn 1 uses `reasoning_content` (vLLM Qwen3 style)
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": "Checking documents.",
                                    "reasoning_content": "Step 1: list QMS docs first.",
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {"name": "list_qms_documents", "arguments": "{}"},
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 35, "total_tokens": 155},
                    },
                )
            # Turn 2 uses `reasoning` (OpenRouter / alt server style) and submits
            submit_args = {
                "overall_verdict": "COMPLIANT",
                "market_verdicts": {m.value: "COMPLIANT" for m in scenario.resolved_state.markets},
                "violations": [],
                "claim_audits": [
                    {"claim_id": c.claim_id, "classification": "COSMETIC_COMPLIANT", "rule_id": None}
                    for c in scenario.resolved_state.claims
                ],
                "resolved_concentrations_pct": {},
                "missing_blocking_documents": [],
            }
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Submitting audit.",
                                "reasoning": "Step 2: submit final verdict.",
                                "tool_calls": [
                                    {
                                        "id": "call_2",
                                        "type": "function",
                                        "function": {
                                            "name": "submit_audit",
                                            "arguments": json.dumps(submit_args),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 240, "completion_tokens": 80, "total_tokens": 320},
                },
            )

        env = CosmRegEnv(
            scenarios=[scenario],
            rule_engine=engine,
            gate2_mode=True,
            enable_text_search=True,
            regulation_mode="raw_statute",
            max_turns=10,
            max_tool_calls=20,
        )
        client = httpx.Client(transport=httpx.MockTransport(_handler))
        harness = MultiTurnHarness(
            provider="openai",
            model="Qwen/Qwen3.5-9B",
            api_key="test-key",
            base_url="http://127.0.0.1:8000/v1",
            log_turn_transcripts=log_transcripts,
            http_client=client,
        )
        rec = harness.run_episode(env, scenario.scenario_id)
        return rec, captured_requests

    rec_off, reqs_off = _run_with_flag(False)
    rec_on, reqs_on = _run_with_flag(True)

    # Exact invariance: what is sent to the model MUST NOT change
    assert reqs_on == reqs_off

    # Off mode keeps lean turn_metadata without transcript keys
    assert len(rec_off["turn_metadata"]) == 2
    assert "content" not in rec_off["turn_metadata"][0]
    assert "reasoning" not in rec_off["turn_metadata"][0]

    # On mode logs content, reasoning (both reasoning_content & reasoning), finish_reason, and token counts
    tm = rec_on["turn_metadata"]
    assert len(tm) == 2
    assert tm[0]["content"] == "Checking documents."
    assert tm[0]["reasoning"] == "Step 1: list QMS docs first."
    assert tm[0]["finish_reason"] == "tool_calls"
    assert tm[0]["prompt_tokens"] == 120
    assert tm[0]["completion_tokens"] == 35

    assert tm[1]["content"] == "Submitting audit."
    assert tm[1]["reasoning"] == "Step 2: submit final verdict."
    assert tm[1]["finish_reason"] == "stop"
    assert tm[1]["prompt_tokens"] == 240
    assert tm[1]["completion_tokens"] == 80

    # Gzip compression threshold test + round-trip via load_json_maybe_gzip
    out_plain = write_json_maybe_gzip(tmp_path / "small.json", rec_on, gzip_threshold_bytes=10_000_000)
    assert out_plain.suffix == ".json"
    assert load_json_maybe_gzip(out_plain) == rec_on

    out_gz = write_json_maybe_gzip(tmp_path / "large.json", rec_on, gzip_threshold_bytes=64)
    assert out_gz.name == "large.json.gz"
    with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
        assert json.load(fh) == rec_on
    assert load_json_maybe_gzip(out_gz) == rec_on


def test_gated_stage3_metrics_flags_in_aggregate_and_compare(tmp_path: Path) -> None:
    """Confirm new keys are OFF by default and populated when include_stage3_metrics=True."""
    import aggregate_benchmarks as agg_mod
    import compare_checkpoints as cmp_mod

    run_base = {
        "provider": "openai",
        "model": "Qwen/Qwen3.5-9B@base",
        "suite": "gate3_val_messy_compound",
        "timestamp_utc": "2026-12-19T00:00:00Z",
        "max_turns": 28,
        "max_tool_calls": 55,
        "regulation_mode": "raw_statute",
        "max_schema_retries": 1,
        "scenarios": [
            _make_row(scenario_id="FIX-1", is_decoy=True, passed=True, reward=1.0),
            _make_row(
                scenario_id="FIX-2",
                is_decoy=False,
                passed=False,
                reward=-0.8,
                failure_tags=["missed_allergen_disclosure"],
                missed_violations=["EU_ANNEX_III_ALLERGEN_DISCLOSURE:EU:LINALOOL"],
            ),
        ],
    }
    run_cand = {
        **run_base,
        "model": "Qwen/Qwen3.5-9B@sft",
        "scenarios": [
            _make_row(scenario_id="FIX-1", is_decoy=True, passed=True, reward=1.0),
            _make_row(
                scenario_id="FIX-2",
                is_decoy=False,
                passed=True,
                reward=0.95,
                matched_violations=["EU_ANNEX_III_ALLERGEN_DISCLOSURE:EU:LINALOOL"],
                flagged_violations=[{"rule_id": "EU_ANNEX_III_ALLERGEN_DISCLOSURE"}],
            ),
        ],
    }

    traj_dir = tmp_path / "trajs"
    traj_dir.mkdir()
    (traj_dir / "base.json").write_text(json.dumps(run_base), encoding="utf-8")

    summary_default = agg_mod.build_summary(traj_dir, format_version="v0.2")
    assert "stage3_metrics" not in summary_default["models"][0]["metrics"]
    assert "submission_rate" not in summary_default["models"][0]["metrics"]

    summary_s3 = agg_mod.build_summary(traj_dir, format_version="v0.2", include_stage3_metrics=True)
    m_s3 = summary_s3["models"][0]["metrics"]
    assert m_s3["submission_rate"] == 1.0
    assert m_s3["schema_failure_rate"] == 0.0
    assert m_s3["stage3_metrics"]["allergen_disclosure"]["recall"] == 0.0
    assert "Honest Stage 3 Diagnostics" in agg_mod.render_leaderboard_markdown(summary_s3)
    assert "Honest Stage 3 Diagnostics" not in agg_mod.render_leaderboard_markdown(summary_default)

    cmp_default = cmp_mod.compare_run_payloads(run_base, run_cand, n_bootstrap=200)
    assert "seed_type_paired" not in cmp_default
    assert "stage3_metrics" not in cmp_default["base"]

    cmp_s3 = cmp_mod.compare_run_payloads(
        run_base, run_cand, n_bootstrap=200, include_stage3_metrics=True
    )
    assert cmp_s3["seed_type_paired"]["real_violation"]["delta_pp"] == pytest.approx(100.0)
    assert cmp_s3["seed_type_paired"]["decoy"]["delta_pp"] == pytest.approx(0.0)
    assert cmp_s3["candidate"]["stage3_metrics"]["allergen_disclosure"]["recall"] == 1.0
    assert "Honest Stage 3 Seed-Type Breakdown" in cmp_mod.render_comparison_markdown(cmp_s3)


def test_a2_outbound_openai_request_bytes_identical_with_transcript_logging_on_vs_off() -> None:
    """Prove raw outbound OpenAI HTTP request bytes are byte-for-byte identical with transcript logging on vs off."""
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine, default_difficulty="small_rl", default_split="val")
    scenario = gen.generate(seed=100001, difficulty="small_rl", split="val")

    submit_args = {
        "overall_verdict": "COMPLIANT",
        "market_verdicts": {m.value: "COMPLIANT" for m in scenario.resolved_state.markets},
        "violations": [],
        "claim_audits": [
            {"claim_id": c.claim_id, "classification": "COSMETIC_COMPLIANT", "rule_id": None}
            for c in scenario.resolved_state.claims
        ],
        "resolved_concentrations_pct": {},
        "missing_blocking_documents": [],
    }

    def _run_capture_raw_bytes(log_transcripts: bool) -> tuple[list[bytes], dict[str, Any]]:
        raw_request_bodies: list[bytes] = []
        turn_counter = {"n": 0}

        def _handler(request: httpx.Request) -> httpx.Response:
            raw_request_bodies.append(bytes(request.content))
            turn_counter["n"] += 1
            if turn_counter["n"] == 1:
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "reasoning_content": "Inspect QMS documents first.",
                                    "tool_calls": [
                                        {
                                            "id": "tc_1",
                                            "type": "function",
                                            "function": {"name": "list_qms_documents", "arguments": "{}"},
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 500, "completion_tokens": 42, "total_tokens": 542},
                    },
                )
            if turn_counter["n"] == 2:
                # Text-only turn (no tool call) to exercise both branches of _run_openai_loop
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "finish_reason": "stop",
                                "message": {
                                    "role": "assistant",
                                    "content": "Reviewing document list before submitting.",
                                    "reasoning": "Double-checking label obligations.",
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 620, "completion_tokens": 25, "total_tokens": 645},
                    },
                )
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning_content": "Ready to submit audit.",
                                "tool_calls": [
                                    {
                                        "id": "tc_2",
                                        "type": "function",
                                        "function": {
                                            "name": "submit_audit",
                                            "arguments": json.dumps(submit_args),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 710, "completion_tokens": 90, "total_tokens": 800},
                },
            )

        env = CosmRegEnv(
            scenarios=[scenario],
            rule_engine=engine,
            gate2_mode=True,
            enable_text_search=True,
            regulation_mode="raw_statute",
            max_turns=10,
            max_tool_calls=20,
        )
        client = httpx.Client(transport=httpx.MockTransport(_handler))
        harness = MultiTurnHarness(
            provider="openai",
            model="Qwen/Qwen3.5-9B",
            api_key="test-key",
            base_url="http://127.0.0.1:8000/v1",
            temperature=0.6,
            top_p=0.95,
            extra_body={"chat_template_kwargs": {"enable_thinking": True}},
            log_turn_transcripts=log_transcripts,
            http_client=client,
        )
        rec = harness.run_episode(env, scenario.scenario_id)
        return raw_request_bodies, rec

    bytes_off, rec_off = _run_capture_raw_bytes(False)
    bytes_on, rec_on = _run_capture_raw_bytes(True)

    assert len(bytes_off) == 3
    assert len(bytes_on) == 3
    for idx, (b_off, b_on) in enumerate(zip(bytes_off, bytes_on, strict=True)):
        assert b_on == b_off, f"Outbound HTTP request bytes diverged on turn {idx + 1}"

    assert rec_on["turn_metadata"][0]["reasoning"] == "Inspect QMS documents first."
    assert rec_on["turn_metadata"][1]["reasoning"] == "Double-checking label obligations."
    assert rec_on["turn_metadata"][2]["prompt_tokens"] == 710
    assert "reasoning" not in rec_off["turn_metadata"][0]


def test_eval_stage3_records_server_metadata_in_results_json(tmp_path: Path) -> None:
    """Confirm vllm_version, vllm_launch_flags, and chat_template_sha256 persist in results JSON."""
    import eval_stage3_checkpoint as eval_mod

    flags = ["--host", "127.0.0.1", "--port", "8000", "--max-model-len", "49152"]
    sha = "a" * 64
    payload, json_path, _ = eval_mod.run_stage3_split_eval(
        provider="mock",
        model="oracle_tool_agent",
        split="val",
        difficulty="small_rl",
        count=1,
        rollouts=1,
        vllm_version="0.35.0",
        vllm_launch_flags=json.dumps(flags),
        chat_template_sha256=sha,
        resume=False,
        out_dir=tmp_path,
    )

    saved = load_json_maybe_gzip(json_path)
    for obj in (payload, saved):
        assert obj["server_metadata"] == {
            "vllm_version": "0.35.0",
            "vllm_launch_flags": flags,
            "chat_template_sha256": sha,
        }
        assert obj["eval_config"]["vllm_version"] == "0.35.0"
        assert obj["eval_config"]["vllm_launch_flags"] == flags
        assert obj["eval_config"]["chat_template_sha256"] == sha
    assert "_vllm0.35.0.json" in json_path.name


def test_eval_stage3_fingerprint_and_filename_guard_vllm_version(tmp_path: Path) -> None:
    """Verify vllm_version appears in filenames and fails fast on resume mismatch."""
    import eval_stage3_checkpoint as eval_mod

    _, json_path, _ = eval_mod.run_stage3_split_eval(
        provider="mock",
        model="oracle_tool_agent",
        checkpoint_label="base",
        split="val",
        difficulty="small_rl",
        count=1,
        rollouts=2,
        enable_thinking=True,
        vllm_version="0.35.0",
        resume=False,
        out_dir=tmp_path,
    )
    assert "_base_vllm0.35.0_k2.json" in json_path.name
    ckpt_path = json_path.with_name(json_path.name.replace(".json", ".checkpoint.jsonl"))
    assert ckpt_path.is_file()

    # Exact fingerprint resumes cleanly
    good_fp = eval_mod._build_resume_fingerprint(
        model="oracle_tool_agent",
        split="val",
        difficulty="small_rl",
        enable_thinking=True,
        vllm_version="0.35.0",
        temperature=0.6,
        top_p=0.95,
        max_tokens=8192,
        max_turns=28,
        max_tool_calls=55,
        regulation_mode="raw_statute",
        max_schema_retries=1,
    )
    loaded = eval_mod._load_checkpoint_ledger(ckpt_path, good_fp)
    assert len(loaded) == 2

    # Mismatched vllm_version must raise ValueError
    bad_vllm_fp = {**good_fp, "vllm_version": "0.36.0"}
    with pytest.raises(ValueError, match="vllm_version"):
        eval_mod._load_checkpoint_ledger(ckpt_path, bad_vllm_fp)


def test_export_qwen35_sft_dataset_reasoning_content_and_disjoint_val(tmp_path: Path) -> None:
    """Verify Qwen3.5 SFT exporter puts reasoning in reasoning_content with empty content and disjoint val seeds/SKUs."""
    import export_stage3_sft_qwen35 as exp_mod

    manifest = exp_mod.export_qwen35_sft_dataset(
        tmp_path,
        train_spec=[("small_rl", 0, 2), ("messy_compound", 300, 2)],
        val_count=3,
        val_start_index=2000,
        rl_train_spec=[("small_rl", 0, 4)],
        eval_split_count=5,
    )
    assert manifest["train"]["count"] == 4
    assert manifest["validation"]["count"] == 3
    assert manifest["disjointness_verified"] == {
        "train_vs_val_seed_overlap": 0,
        "rl_train_vs_val_seed_overlap": 0,
        "train_vs_val_sku_overlap": 0,
        "eval_and_rl_vs_val_sku_overlap": 0,
    }

    train_rows = [json.loads(line) for line in (tmp_path / "train.jsonl").read_text().splitlines() if line.strip()]
    val_rows = [json.loads(line) for line in (tmp_path / "validation.jsonl").read_text().splitlines() if line.strip()]
    assert len(train_rows) == 4 and len(val_rows) == 3

    train_seeds = {r["metadata"]["seed"] for r in train_rows}
    val_seeds = {r["metadata"]["seed"] for r in val_rows}
    assert not (train_seeds & val_seeds)
    assert min(val_seeds) >= 2000

    for row in train_rows + val_rows:
        assert row["format"] == "openai_reasoning_content"
        asst_msgs = [m for m in row["messages"] if m["role"] == "assistant"]
        assert len(asst_msgs) >= 2
        for amsg in asst_msgs:
            assert amsg["content"] == ""
            assert isinstance(amsg["reasoning_content"], str) and len(amsg["reasoning_content"].strip()) >= 20


def test_merge_and_verify_lora_math_mapping_and_parity_gate(tmp_path: Path) -> None:
    """Verify prime-rl mapping.json parsing, exact LoRA merge math, and parity gate pass/fail behavior."""
    import merge_and_verify_lora as mvl

    mapping = {
        "prefix": "app.model.",
        "tensors": {
            "model.embed_tokens.weight": {"from": "model.embed_tokens.weight", "index": []},
            "model.layers.0.linear_attn.in_proj_qkv.weight": {
                "base": {"from": "model.layers.0.linear_attn.in_proj_qkv.weight", "index": []},
                "lora_a": {"from": "model.layers.0.linear_attn.in_proj_qkv.lora_A", "index": []},
                "lora_b": {"from": "model.layers.0.linear_attn.in_proj_qkv.lora_B", "index": []},
                "scale": 2.0,
            },
        },
    }
    mp = tmp_path / "mapping.json"
    mp.write_text(json.dumps(mapping), encoding="utf-8")
    prefix, tensors = mvl.parse_prime_mapping(mp)
    assert prefix == "app.model."
    loras, views, concats = mvl.classify_mapping_entries(tensors)
    assert set(loras) == {"model.layers.0.linear_attn.in_proj_qkv.weight"}
    assert set(views) == {"model.embed_tokens.weight"}
    assert concats == {}

    # Verify exact algebraic identity: x @ W_merged.T == x @ W_base.T + scale * ((x @ A.T) @ B.T)
    w_base = [[1.0, -0.5, 0.25], [0.0, 2.0, -1.0]]  # [out=2, in=3]
    lora_a = [[0.5, -1.0, 0.2], [0.1, 0.3, -0.4]]   # [rank=2, in=3]
    lora_b = [[1.5, -0.5], [0.25, 2.0]]             # [out=2, rank=2]
    scale = 2.0
    w_merged = mvl.merge_lora_weight_arrays(w_base, lora_a, lora_b, scale)

    x = [0.7, -1.2, 0.4]
    y_merged = [sum(w_merged[i][j] * x[j] for j in range(3)) for i in range(2)]
    y_base = [sum(w_base[i][j] * x[j] for j in range(3)) for i in range(2)]
    ax = [sum(lora_a[r][j] * x[j] for j in range(3)) for r in range(2)]
    bax = [sum(lora_b[i][r] * ax[r] for r in range(2)) for i in range(2)]
    y_unmerged = [y_base[i] + scale * bax[i] for i in range(2)]
    assert y_merged == pytest.approx(y_unmerged, abs=1e-6)

    # Gate passes when all loss checks (adapter-vs-merged, base-vs-step0, merged-vs-ckpt) pass
    gate_pass = mvl.evaluate_parity_gate(
        adapter_val_loss=0.4120,
        merged_val_loss=0.4128,
        loss_tol=5e-3,
        base_val_loss=0.5810,
        trainer_val_loss_step0=0.5825,
        trainer_val_loss_ckpt=0.4140,
        trainer_loss_tol=1e-2,
        greedy_comparisons=[
            {"seed": 100000, "exact_match": True},
            {"seed": 100001, "exact_match": True},
            {"seed": 100002, "exact_match": True},
        ],
    )
    assert gate_pass["passed"] is True
    assert gate_pass["trainer_step0_passed"] is True
    assert gate_pass["trainer_ckpt_passed"] is True
    assert gate_pass["greedy_status"] == "exact_match"

    # Gate hard-fails if adapter vs merged loss diverges beyond tol
    gate_loss_fail = mvl.evaluate_parity_gate(
        adapter_val_loss=0.4120,
        merged_val_loss=0.4250,
        loss_tol=5e-3,
        greedy_comparisons=[{"seed": 100000, "exact_match": True}],
    )
    assert gate_loss_fail["passed"] is False and gate_loss_fail["loss_passed"] is False

    # Gate hard-fails if base_val_loss diverges from trainer step-0 logged val loss
    gate_step0_fail = mvl.evaluate_parity_gate(
        adapter_val_loss=0.4120,
        merged_val_loss=0.4121,
        loss_tol=5e-3,
        base_val_loss=0.6100,
        trainer_val_loss_step0=0.5800,
        trainer_val_loss_ckpt=0.4125,
        trainer_loss_tol=1e-2,
        greedy_comparisons=[{"seed": 100000, "exact_match": True}],
    )
    assert gate_step0_fail["passed"] is False and gate_step0_fail["trainer_step0_passed"] is False

    # Gate hard-fails if merged_val_loss diverges from trainer ckpt logged val loss
    gate_ckpt_fail = mvl.evaluate_parity_gate(
        adapter_val_loss=0.4120,
        merged_val_loss=0.4121,
        loss_tol=5e-3,
        base_val_loss=0.5810,
        trainer_val_loss_step0=0.5800,
        trainer_val_loss_ckpt=0.3800,
        trainer_loss_tol=1e-2,
        greedy_comparisons=[{"seed": 100000, "exact_match": True}],
    )
    assert gate_ckpt_fail["passed"] is False and gate_ckpt_fail["trainer_ckpt_passed"] is False

    # When ALL loss parity checks pass, greedy mismatch is logged as diagnostic warning (does not fail gate)
    div_diag = mvl.summarize_greedy_divergence(
        {
            "seed": 100001,
            "scenario_id": "G3-VL-100001",
            "generated_token_ids": [10, 20, 30],
            "generated_len": 3,
            "generated_sha256": "aaa",
            "step_top_logits": [
                [{"token_id": 10, "logit": 9.0}],
                [
                    {"token_id": 20, "logit": 5.002},
                    {"token_id": 21, "logit": 5.000},
                    {"token_id": 22, "logit": 2.0},
                ],
                [{"token_id": 30, "logit": 8.0}],
            ],
        },
        {
            "seed": 100001,
            "scenario_id": "G3-VL-100001",
            "generated_token_ids": [10, 21, 30],
            "generated_len": 3,
            "generated_sha256": "bbb",
            "step_top_logits": [
                [{"token_id": 10, "logit": 9.0}],
                [
                    {"token_id": 21, "logit": 5.003},
                    {"token_id": 20, "logit": 5.001},
                    {"token_id": 22, "logit": 1.999},
                ],
                [{"token_id": 30, "logit": 8.0}],
            ],
        },
    )
    assert div_diag["exact_match"] is False
    assert div_diag["first_diff"]["position"] == 1
    assert div_diag["first_diff"]["adapter_token_id"] == 20
    assert div_diag["first_diff"]["merged_token_id"] == 21
    assert div_diag["first_diff"]["top5_logit_delta"]["max_abs_logit_diff"] == pytest.approx(0.003, abs=1e-5)
    assert div_diag["first_diff"]["top5_logit_delta"]["adapter_top1_top2_margin"] == pytest.approx(0.002, abs=1e-5)

    gate_greedy_diag = mvl.evaluate_parity_gate(
        adapter_val_loss=0.4120,
        merged_val_loss=0.4121,
        loss_tol=5e-3,
        base_val_loss=0.5810,
        trainer_val_loss_step0=0.5800,
        trainer_val_loss_ckpt=0.4125,
        trainer_loss_tol=1e-2,
        greedy_comparisons=[
            {"seed": 100000, "exact_match": True},
            div_diag,
            {"seed": 100002, "exact_match": True},
        ],
    )
    assert gate_greedy_diag["passed"] is True
    assert gate_greedy_diag["greedy_mode"] == "informational"
    assert gate_greedy_diag["greedy_passed"] is False
    assert gate_greedy_diag["greedy_status"] == "informational_mismatch"

    # Relative merge-penalty gate: (merged - adapter) <= 10% of (base - adapter) gain
    # Example matching smoke step_2 (gain=0.0886, penalty=0.007619 -> 8.60% <= 10%): passes even though abs_diff > 0.005
    gate_rel_pass = mvl.evaluate_parity_gate(
        base_val_loss=0.560735,
        adapter_val_loss=0.472135,
        merged_val_loss=0.479754,
        max_merge_penalty_ratio=0.10,
        greedy_comparisons=[{"seed": 100000, "exact_match": False}],
    )
    assert gate_rel_pass["passed"] is True
    assert gate_rel_pass["merge_penalty_mode"] == "relative_to_adapter_gain"
    assert gate_rel_pass["merge_penalty_ratio"] == pytest.approx(0.007619 / 0.0886, abs=1e-5)
    assert gate_rel_pass["loss_abs_diff"] == pytest.approx(0.007619, abs=1e-6)
    assert gate_rel_pass["greedy_mode"] == "informational"

    # Penalty > 10% of gain hard-fails (gain=0.0886, penalty=0.0095 -> 10.72% > 10%)
    gate_rel_fail = mvl.evaluate_parity_gate(
        base_val_loss=0.560735,
        adapter_val_loss=0.472135,
        merged_val_loss=0.481635,
        max_merge_penalty_ratio=0.10,
        greedy_comparisons=[{"seed": 100000, "exact_match": True}],
    )
    assert gate_rel_fail["passed"] is False and gate_rel_fail["loss_passed"] is False

    # Full-run mode: trainer_loss_informational=True logs trainer deltas without gating, while
    # relative hooks-vs-merged parity still hard-gates
    gate_info_pass = mvl.evaluate_parity_gate(
        adapter_val_loss=0.4120,
        merged_val_loss=0.4121,
        loss_tol=5e-3,
        base_val_loss=0.5810,
        trainer_val_loss_step0=0.5800,
        trainer_val_loss_ckpt=0.3800,  # pre-update step difference
        trainer_loss_tol=1e-2,
        trainer_loss_informational=True,
        greedy_comparisons=[{"seed": 100000, "exact_match": True}],
    )
    assert gate_info_pass["passed"] is True
    assert gate_info_pass["trainer_loss_mode"] == "informational"
    assert gate_info_pass["trainer_ckpt_passed"] is False

    gate_info_hooks_fail = mvl.evaluate_parity_gate(
        adapter_val_loss=0.4120,
        merged_val_loss=0.4300,  # penalty 0.018 / gain 0.169 = 10.65% > 10%
        loss_tol=5e-3,
        base_val_loss=0.5810,
        trainer_val_loss_step0=0.5800,
        trainer_val_loss_ckpt=0.4300,
        trainer_loss_tol=1e-2,
        trainer_loss_informational=True,
        greedy_comparisons=[{"seed": 100000, "exact_match": True}],
    )
    assert gate_info_hooks_fail["passed"] is False and gate_info_hooks_fail["loss_passed"] is False


def test_runpod_lora_sft_toml_schema_and_qwen35_gdn_targets() -> None:
    """Verify RunPod prime-rl LoRA SFT full & smoke2 configs cover Qwen3.5 GDN targets, batch_size=4 x 160, VRAM guards, and steps 0/80/160 val."""
    import tomllib

    import export_stage3_sft_qwen35 as exp_mod

    cfg_path = _REPO_ROOT / "configs" / "stage3" / "sft_warmstart_qwen3_5_9b_runpod_lora.toml"
    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))

    assert cfg["mode"] == "sft"
    assert cfg["max_steps"] == 160
    assert cfg["deployment"]["num_train_gpus"] == 1
    assert cfg["model"]["name"] == "Qwen/Qwen3.5-9B"
    assert cfg["model"]["fused_lm_head_token_chunk_size"] == 4096
    assert cfg["model"]["ac"]["mode"] == "full"
    assert cfg["model"]["lora"]["rank"] == 32
    assert cfg["model"]["lora"]["alpha"] == 64.0
    assert cfg["model"]["lora"]["dropout"] == 0.0
    targets = set(cfg["model"]["lora"]["target_modules"])
    # Verify full-attn + MLP + all 5 Qwen3.5 Gated DeltaNet projections are targeted
    expected = {
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj",
    }
    assert expected.issubset(targets)
    assert cfg["renderer"] == {"name": "qwen3.5", "enable_thinking": True}
    assert cfg["optim"]["lr"] == 1e-4
    assert cfg["scheduler"]["type"] == "cosine"
    assert cfg["scheduler"]["warmup_steps"] == 16
    assert cfg["ckpt"]["interval"] == 80
    assert cfg["val"]["interval"] == 80
    assert cfg["val"]["eval_on_start"] is True
    assert cfg["data"]["seq_len"] == 32768
    assert cfg["data"]["batch_size"] == 4
    assert cfg["val"]["data"]["seq_len"] == 32768
    assert cfg["val"]["data"]["batch_size"] == 1
    assert len(exp_mod.EXPECTED_TRAIN_SHA256) == 64
    assert len(exp_mod.EXPECTED_VAL_SHA256) == 64

    # Verify 2-step smoke TOML mirrors model/LoRA/data/VRAM settings cleanly (val=1, ckpt=1 for Step 1/2 parity)
    smoke_path = _REPO_ROOT / "configs" / "stage3" / "sft_warmstart_qwen3_5_9b_runpod_lora_smoke2.toml"
    smoke = tomllib.loads(smoke_path.read_text(encoding="utf-8"))
    assert smoke["max_steps"] == 2
    assert smoke["ckpt"]["interval"] == 1
    assert smoke["val"]["interval"] == 1
    assert smoke["val"]["eval_on_start"] is True
    assert smoke["model"] == cfg["model"]
    assert smoke["renderer"] == cfg["renderer"]
    assert smoke["data"] == cfg["data"]
    assert smoke["val"]["data"] == cfg["val"]["data"]


def test_export_qwen35_sft_allergen_unit_conversions_verbatim_and_exact_math(tmp_path: Path) -> None:
    """Verify every raw value/unit in SFT allergen math appears verbatim in tool results and recomputes exactly."""
    import re
    from decimal import Decimal

    import export_stage3_sft_qwen35 as exp_mod

    from cosmreg.units import to_percent_w_w

    # Export messy_compound traces covering both violating allergen rows and compliant decoys (seeds 308..315)
    exp_mod.export_qwen35_sft_dataset(
        tmp_path,
        train_spec=[("messy_compound", 308, 6)],
        val_count=2,
        val_start_index=2000,
        rl_train_spec=[("small_rl", 0, 2)],
        eval_split_count=5,
    )

    rows = [
        json.loads(line)
        for fn in ("train.jsonl", "validation.jsonl")
        for line in (tmp_path / fn).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 8

    term_re = re.compile(
        r"([A-Za-z0-9\-\s/]+?)\s+([0-9]+(?:\.[0-9]+)?)%\s*×\s*"
        r"([0-9]+(?:\.[0-9]+)?)(†)?\s*(mg/100g|mg/kg|g/kg|ppm|%\s*w/w|%)\s*"
        r"\(=\s*([0-9]+(?:\.[0-9]+)?)%\)\s*=\s*([0-9]+(?:\.[0-9]+)?)%"
    )
    line_re = re.compile(
        r"^\s*-\s*([A-Z0-9\-\s\(\),/]+?)(?:\s*\(partial[^)]*\))?:\s*(.+?)"
        r"(?:\s*->\s*total\s*=\s*([0-9]+(?:\.[0-9]+)?)%.*)?\.$"
    )

    verified_terms = 0
    saw_violation_line = False
    saw_decoy_line = False
    units_verified: set[str] = set()

    for row in rows:
        tool_texts = [
            str(json.loads(m["content"]).get("content", ""))
            for m in row["messages"]
            if m["role"] == "tool" and m.get("name") == "read_document"
        ]
        rc = row["messages"][-2]["reasoning_content"]
        for ln in rc.splitlines():
            if "×" not in ln or "(=" not in ln:
                continue
            lm = line_re.match(ln)
            assert lm is not None, f"Unparseable allergen math line: {ln}"
            if "VIOLATION" in ln:
                saw_violation_line = True
            if "safe decoy" in ln:
                saw_decoy_line = True
            body, tot_str = lm.group(2), lm.group(3)
            terms = list(term_re.finditer(body))
            assert len(terms) >= 1
            sum_shown = Decimal(0)
            for tm in terms:
                verified_terms += 1
                oil_pct = Decimal(tm.group(2))
                raw_val = tm.group(3)
                is_dag = bool(tm.group(4))
                raw_unit = tm.group(5)
                conv_str = tm.group(6)
                prod_str = tm.group(7)
                units_verified.add(raw_unit.strip())

                # 1. Exact verbatim provenance in a read_document tool result of the SAME trace
                if is_dag:
                    assert any((f"{raw_val}†" in b and raw_unit in b) for b in tool_texts), (
                        f"Footnote value/unit {raw_val}† / {raw_unit} not found verbatim in {row['scenario_id']}"
                    )
                else:
                    assert any(
                        (f"{raw_val} {raw_unit}" in b or f"{raw_val}{raw_unit}" in b)
                        for b in tool_texts
                    ), f"Raw value/unit {raw_val} {raw_unit} not found verbatim in {row['scenario_id']}"

                # 2. Exact unit conversion & product recomputation
                u_norm = "% w/w" if raw_unit.lower().replace(" ", "") in ("%w/w", "%") else raw_unit
                conv_exact = to_percent_w_w(Decimal(raw_val), u_norm)
                assert abs(conv_exact - Decimal(conv_str)) <= Decimal("1e-6")
                prod_exact = (oil_pct / Decimal(100)) * conv_exact
                assert abs(prod_exact - Decimal(prod_str)) <= Decimal("1e-6")
                sum_shown += Decimal(prod_str)

            if tot_str is not None:
                assert sum_shown == Decimal(tot_str)

    assert verified_terms >= 50
    assert saw_violation_line, "Expected at least one violating allergen roll-up line"
    assert saw_decoy_line, "Expected at least one below-threshold/safe-decoy allergen roll-up line"
    assert {"mg/kg", "ppm", "mg/100g"}.issubset(units_verified)


def test_classify_turn_truncation_counts_separates_output_cap_context_wall_and_overflow() -> None:
    """Verify output_cap (at 8192), context_wall (< 8192), and context_overflow are counted separately."""
    rows = [
        _make_row(
            scenario_id="FIX-T1",
            is_decoy=False,
            passed=False,
            reward=-0.5,
            turn_metadata=[
                {"turn": 1, "finish_reason": "tool_calls", "completion_tokens": 600},
                {"turn": 2, "finish_reason": "length", "completion_tokens": 8192},
                {"turn": 3, "finish_reason": "length", "completion_tokens": 1240},
                {"turn": 4, "finish_reason": "length"},  # no completion_tokens -> output_cap fallback
            ],
        ),
        _make_row(
            scenario_id="FIX-T2",
            is_decoy=False,
            passed=False,
            reward=-1.0,
            submitted=False,
            turn_metadata=[
                {"turn": 1, "finish_reason": "context_length_exceeded"},
            ],
        ),
        _make_row(
            scenario_id="FIX-T3",
            is_decoy=False,
            passed=False,
            reward=-1.0,
            submitted=False,
            tool_history=[{"turn": 2, "tool_name": "__context_overflow__", "arguments": {}, "result": {}}],
            turn_metadata=[],
        ),
    ]
    counts = classify_turn_truncation_counts(rows, max_tokens=8192)
    assert counts == {
        "output_cap": 2,
        "context_wall": 1,
        "context_overflow": 2,
    }


def test_merge_safetensors_index_excludes_mtp_and_dangling_keys() -> None:
    """Assert merged safetensors index drops all mtp.* keys and contains zero dangling references."""
    import merge_and_verify_lora as mvl

    base_weight_map = {
        "model.language_model.embed_tokens.weight": "model-00001-of-00004.safetensors",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "model-00001-of-00004.safetensors",
        "model.visual.patch_embed.proj.weight": "model-00004-of-00004.safetensors",
        "mtp.fc.weight": "model-00004-of-00004.safetensors",
        "mtp.layers.0.mlp.down_proj.weight": "model-00004-of-00004.safetensors",
        "mtp.norm.weight": "model-00004-of-00004.safetensors",
    }
    emitted_keys = {
        "model.language_model.embed_tokens.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    }

    untrained = mvl.select_untrained_base_keys(base_weight_map, emitted_keys)
    # Only model.visual.* should be copied; all mtp.* keys must be excluded
    assert untrained == {
        "model-00004-of-00004.safetensors": ["model.visual.patch_embed.proj.weight"]
    }

    saved_shards = [
        (
            "model-00001-of-00002.safetensors",
            sorted(emitted_keys),
        ),
        (
            "model-00002-of-00002.safetensors",
            untrained["model-00004-of-00004.safetensors"],
        ),
    ]
    idx = mvl.build_safetensors_index(saved_shards, total_size=123456)
    saved_key_set = {k for _, ks in saved_shards for k in ks}
    assert set(idx["weight_map"].keys()) == saved_key_set
    assert not any(k.startswith("mtp.") for k in idx["weight_map"])
    assert idx["metadata"]["total_size"] == 123456

    # Attempting to include an mtp.* key in the index must raise ValueError
    with pytest.raises(ValueError, match="mtp.fc.weight"):
        mvl.build_safetensors_index(
            [("model-00001-of-00001.safetensors", ["model.language_model.embed_tokens.weight", "mtp.fc.weight"])],
            total_size=100,
        )


def test_merge_preserves_native_base_hf_dtypes() -> None:
    """Verify every non-LoRA tensor preserves its native base HF dtype (all 48 FP32 Qwen3.5 tensors)."""
    import merge_and_verify_lora as mvl

    # Simulate Qwen/Qwen3.5-9B's 24 GDN layers (48 FP32 tensors: 24 A_log + 24 linear_attn.norm.weight)
    base_hf_dtypes: dict[str, str] = {
        "model.language_model.embed_tokens.weight": "BF16",
        "model.language_model.norm.weight": "BF16",
        "lm_head.weight": "BF16",
    }
    gdn_layers = [i for i in range(32) if i % 4 != 3]
    assert len(gdn_layers) == 24
    for layer_idx in gdn_layers:
        base_hf_dtypes[f"model.language_model.layers.{layer_idx}.linear_attn.A_log"] = "F32"
        base_hf_dtypes[f"model.language_model.layers.{layer_idx}.linear_attn.norm.weight"] = "F32"
        base_hf_dtypes[f"model.language_model.layers.{layer_idx}.linear_attn.dt_bias"] = "BF16"
        base_hf_dtypes[f"model.language_model.layers.{layer_idx}.linear_attn.conv1d.weight"] = "BF16"

    # Also test a custom FP32 non-LoRA tensor outside the hardcoded fallback names
    base_hf_dtypes["model.language_model.custom_fp32_scale"] = "torch.float32"

    fp32_resolved = [
        k for k in base_hf_dtypes if mvl.resolve_non_lora_target_dtype(k, base_hf_dtypes) == "float32"
    ]
    assert len(fp32_resolved) == 49  # 48 Qwen3.5 GDN tensors + 1 custom FP32 tensor
    for layer_idx in gdn_layers:
        assert (
            mvl.resolve_non_lora_target_dtype(
                f"model.language_model.layers.{layer_idx}.linear_attn.A_log", base_hf_dtypes
            )
            == "float32"
        )
        assert (
            mvl.resolve_non_lora_target_dtype(
                f"model.language_model.layers.{layer_idx}.linear_attn.norm.weight", base_hf_dtypes
            )
            == "float32"
        )
        assert (
            mvl.resolve_non_lora_target_dtype(
                f"model.language_model.layers.{layer_idx}.linear_attn.dt_bias", base_hf_dtypes
            )
            == "bfloat16"
        )

    assert mvl.resolve_non_lora_target_dtype("model.language_model.embed_tokens.weight", base_hf_dtypes) == "bfloat16"
    # Fallback without base_hf_dtypes still protects A_log & linear_attn.norm.weight
    assert mvl.resolve_non_lora_target_dtype("model.language_model.layers.0.linear_attn.A_log", {}) == "float32"
    assert mvl.resolve_non_lora_target_dtype("model.language_model.layers.0.linear_attn.norm.weight", {}) == "float32"
    assert mvl.resolve_non_lora_target_dtype("model.language_model.layers.0.input_layernorm.weight", {}) == "bfloat16"

    # Strict key-set (base minus mtp.*) and per-key dtype equality verification
    base_with_mtp = {
        **base_hf_dtypes,
        "mtp.fc.weight": "BF16",
        "mtp.norm.weight": "BF16",
    }
    merged_ok = {
        k: mvl.resolve_non_lora_target_dtype(k, base_with_mtp)
        for k in base_with_mtp
        if not k.startswith("mtp.")
    }
    mvl.verify_merged_keys_and_dtypes(base_with_mtp, merged_ok)

    # Missing key must fail loudly
    merged_missing = dict(merged_ok)
    merged_missing.pop("model.language_model.embed_tokens.weight")
    with pytest.raises(ValueError, match="missing=1"):
        mvl.verify_merged_keys_and_dtypes(base_with_mtp, merged_missing)

    # Extra / dangling mtp.* key must fail loudly
    merged_extra = {**merged_ok, "mtp.fc.weight": "bfloat16"}
    with pytest.raises(ValueError, match="extra=1"):
        mvl.verify_merged_keys_and_dtypes(base_with_mtp, merged_extra)

    # Per-key dtype mismatch (e.g., A_log narrowed to bfloat16) must fail loudly
    merged_bad_dtype = dict(merged_ok)
    merged_bad_dtype["model.language_model.layers.0.linear_attn.A_log"] = "bfloat16"
    with pytest.raises(ValueError, match="dtype mismatch"):
        mvl.verify_merged_keys_and_dtypes(base_with_mtp, merged_bad_dtype)


def test_copy_missing_base_assets_and_multimodal_check(tmp_path: Path) -> None:
    """Assert missing multimodal processor files are synced from base without overwriting step_dir or copying shard indexes."""
    import merge_and_verify_lora as mvl

    step_dir = tmp_path / "step_2"
    base_dir = tmp_path / "base_qwen35"
    out_dir = tmp_path / "merged"
    step_dir.mkdir()
    base_dir.mkdir()

    # Step dir has config.json + tokenizer.json (no preprocessor_config.json)
    (step_dir / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3_5ForConditionalGeneration"],
                "vision_config": {"depth": 27},
                "source": "step_dir",
            }
        ),
        encoding="utf-8",
    )
    (step_dir / "tokenizer.json").write_text('{"from": "step_dir"}', encoding="utf-8")

    # Base dir has preprocessor_config.json, video_preprocessor_config.json, chat_template.jinja,
    # PLUS files that must NEVER overwrite step_dir or be copied (index/weights)
    (base_dir / "config.json").write_text('{"source": "base_dir"}', encoding="utf-8")
    (base_dir / "preprocessor_config.json").write_text('{"image_processor_type": "Qwen2VLImageProcessor"}', encoding="utf-8")
    (base_dir / "video_preprocessor_config.json").write_text('{"video_processor_type": "Qwen2VLVideoProcessor"}', encoding="utf-8")
    (base_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")
    (base_dir / "model.safetensors.index.json").write_text('{"weight_map": {"mtp.fc.weight": "s1"}}', encoding="utf-8")
    (base_dir / "model-00001-of-00004.safetensors").write_bytes(b"fake")

    copied_step = mvl.copy_missing_assets_from_dir(step_dir, out_dir)
    assert copied_step == ["config.json", "tokenizer.json"]

    # Before syncing base assets, multimodal verification MUST fail loudly on missing preprocessor_config.json
    with pytest.raises(FileNotFoundError, match="preprocessor_config.json"):
        mvl.verify_required_model_assets(out_dir)

    # Syncing from local base_dir fills only missing non-weight assets and passes verification
    copied_base = mvl.sync_missing_base_assets(str(base_dir), out_dir)
    assert copied_base == [
        "chat_template.jinja",
        "preprocessor_config.json",
        "video_preprocessor_config.json",
    ]
    # step_dir's config.json must NOT be overwritten
    assert json.loads((out_dir / "config.json").read_text(encoding="utf-8"))["source"] == "step_dir"
    # Index & weight files must NEVER be copied
    assert not (out_dir / "model.safetensors.index.json").exists()
    assert not (out_dir / "model-00001-of-00004.safetensors").exists()
    mvl.verify_required_model_assets(out_dir)


def test_verify_serving_parity_assets_and_compile_none_configs(tmp_path: Path) -> None:
    """Assert chat_template SHA-256 + generation_config.json parity gate and compile = 'None' in SFT TOMLs."""
    import tomllib

    import merge_and_verify_lora as mvl

    merged_dir = tmp_path / "merged"
    base_dir = tmp_path / "base"
    merged_dir.mkdir()
    base_dir.mkdir()

    gen_cfg = {"bos_token_id": 248044, "eos_token_id": [248044, 248046], "do_sample": True, "temperature": 0.6}
    (base_dir / "generation_config.json").write_text(json.dumps(gen_cfg), encoding="utf-8")
    (merged_dir / "generation_config.json").write_text(json.dumps(gen_cfg), encoding="utf-8")

    # Exact match passes
    res = mvl.verify_serving_parity_assets(
        merged_dir=merged_dir,
        base_generation_config_path=base_dir / "generation_config.json",
        actual_chat_template_sha=mvl.PHASE_B_CHAT_TEMPLATE_SHA256,
    )
    assert res["generation_config_matched_base"] is True
    assert res["chat_template_sha256"] == mvl.PHASE_B_CHAT_TEMPLATE_SHA256

    # Chat template SHA mismatch must fail hard
    with pytest.raises(ValueError, match="Chat template SHA-256 mismatch"):
        mvl.verify_serving_parity_assets(
            merged_dir=merged_dir,
            base_generation_config_path=base_dir / "generation_config.json",
            actual_chat_template_sha="0" * 64,
        )

    # generation_config.json value drift must fail hard
    drifted = {**gen_cfg, "temperature": 1.0}
    (merged_dir / "generation_config.json").write_text(json.dumps(drifted), encoding="utf-8")
    with pytest.raises(ValueError, match="generation_config.json mismatch"):
        mvl.verify_serving_parity_assets(
            merged_dir=merged_dir,
            base_generation_config_path=base_dir / "generation_config.json",
            actual_chat_template_sha=mvl.PHASE_B_CHAT_TEMPLATE_SHA256,
        )

    # Missing generation_config.json when base HAS one must fail hard
    (merged_dir / "generation_config.json").unlink()
    with pytest.raises(FileNotFoundError, match="generation_config.json"):
        mvl.verify_serving_parity_assets(
            merged_dir=merged_dir,
            base_generation_config_path=base_dir / "generation_config.json",
            actual_chat_template_sha=mvl.PHASE_B_CHAT_TEMPLATE_SHA256,
        )

    # Absent in BOTH base and merged (exact Qwen/Qwen3.5-9B case!) must pass
    (base_dir / "generation_config.json").unlink()
    assert mvl.resolve_base_generation_config_path(str(base_dir)) is None
    res_absent = mvl.verify_serving_parity_assets(
        merged_dir=merged_dir,
        base_generation_config_path=None,
        actual_chat_template_sha=mvl.PHASE_B_CHAT_TEMPLATE_SHA256,
    )
    assert res_absent["generation_config_matched_base"] is True
    assert res_absent["generation_config_status"] == "absent_in_both_base_and_merged"

    # Unexpected generation_config.json in merged when base has NONE must fail hard
    (merged_dir / "generation_config.json").write_text(json.dumps(gen_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="Base model has no generation_config.json"):
        mvl.verify_serving_parity_assets(
            merged_dir=merged_dir,
            base_generation_config_path=None,
            actual_chat_template_sha=mvl.PHASE_B_CHAT_TEMPLATE_SHA256,
        )

    # Confirm compile = "None" is explicitly set under [model] in both RunPod LoRA SFT TOMLs
    repo_root = Path(__file__).resolve().parents[1]
    for cfg_name in (
        "sft_warmstart_qwen3_5_9b_runpod_lora.toml",
        "sft_warmstart_qwen3_5_9b_runpod_lora_smoke2.toml",
    ):
        parsed = tomllib.loads((repo_root / "configs" / "stage3" / cfg_name).read_text(encoding="utf-8"))
        assert parsed["model"]["compile"] == "None", f"{cfg_name} must set [model].compile = 'None'"


def test_per_rule_metrics_and_compare_checkpoints_breakdown() -> None:
    """Verify per_rule_metrics tracks TP/FN/FP/recall/precision per rule ID + MISSING and renders in compare_checkpoints."""
    import compare_checkpoints as cc

    base_rows = [
        _make_row(
            scenario_id="PR-1",
            is_decoy=False,
            passed=False,
            reward=0.1,
            submitted=True,
            matched_violations=["EU_ANNEX_V_1:BENZOIC ACID"],
            missed_violations=["EU_ANNEX_III_ALLERGEN_DISCLOSURE:EUGENOL"],
            false_positive_violations=["EU_ANNEX_V_29:PHENOXYETHANOL"],
        ),
        _make_row(
            scenario_id="PR-2",
            is_decoy=False,
            passed=False,
            reward=-0.3,
            submitted=True,
            matched_violations=[],
            missed_violations=["MISSING:DOC-COA-1"],
            false_positive_violations=[],
        ),
    ]
    cand_rows = [
        _make_row(
            scenario_id="PR-1",
            is_decoy=False,
            passed=True,
            reward=1.0,
            submitted=True,
            matched_violations=[
                "EU_ANNEX_V_1:BENZOIC ACID",
                "EU_ANNEX_III_ALLERGEN_DISCLOSURE:EUGENOL",
            ],
            missed_violations=[],
            false_positive_violations=[],
        ),
        _make_row(
            scenario_id="PR-2",
            is_decoy=False,
            passed=True,
            reward=1.0,
            submitted=True,
            matched_violations=["MISSING:DOC-COA-1"],
            missed_violations=[],
            false_positive_violations=[],
        ),
    ]

    hm_base = compute_stage3_honest_metrics(base_rows)
    pr = hm_base["per_rule_metrics"]
    assert pr["EU_ANNEX_V_1"] == {
        "matched": 1,
        "missed": 0,
        "false_positives": 0,
        "ground_truth_submitted": 1,
        "recall_submitted": 1.0,
        "precision": 1.0,
    }
    assert pr["EU_ANNEX_III_ALLERGEN_DISCLOSURE"] == {
        "matched": 0,
        "missed": 1,
        "false_positives": 0,
        "ground_truth_submitted": 1,
        "recall_submitted": 0.0,
        "precision": None,
    }
    assert pr["EU_ANNEX_V_29"] == {
        "matched": 0,
        "missed": 0,
        "false_positives": 1,
        "ground_truth_submitted": 0,
        "recall_submitted": None,
        "precision": 0.0,
    }
    assert pr["MISSING"] == {
        "matched": 0,
        "missed": 1,
        "false_positives": 0,
        "ground_truth_submitted": 1,
        "recall_submitted": 0.0,
        "precision": None,
    }

    # compare_checkpoints includes per_rule_paired + markdown table when include_stage3_metrics=True
    base_payload = {"run_label": "base", "scenarios": base_rows}
    cand_payload = {"run_label": "cand", "scenarios": cand_rows}
    comp = cc.compare_run_payloads(
        base_payload, cand_payload, n_bootstrap=100, include_stage3_metrics=True
    )
    assert "per_rule_paired" in comp
    prp = comp["per_rule_paired"]
    assert prp["EU_ANNEX_III_ALLERGEN_DISCLOSURE"]["base_recall"] == 0.0
    assert prp["EU_ANNEX_III_ALLERGEN_DISCLOSURE"]["candidate_recall"] == 1.0
    assert prp["EU_ANNEX_III_ALLERGEN_DISCLOSURE"]["recall_delta_pp"] == 100.0
    assert prp["MISSING"]["recall_delta_pp"] == 100.0

    md = cc.render_comparison_markdown(comp)
    assert "## Per-Rule Recall & Precision Breakdown (Submitted Audits)" in md
    assert "`EU_ANNEX_V_1`" in md
    assert "`EU_ANNEX_III_ALLERGEN_DISCLOSURE`" in md
    assert "`MISSING`" in md

    # Default include_stage3_metrics=False preserves legacy comparison schema
    comp_default = cc.compare_run_payloads(base_payload, cand_payload, n_bootstrap=50)
    assert "per_rule_paired" not in comp_default


def test_phase_d_seed_disjointness_and_rl_configs_clean() -> None:
    """Assert RL GRPO configs use SFT-disjoint train seeds (>=3000) and zero OOD_HOLDOUT_RULE_IDS leakage."""
    import tomllib

    import verify_phase_d_preflight as pf

    from cosmreg.generator.engine import CosmRegScenarioGenerator
    from cosmreg.generator.splits import OOD_HOLDOUT_RULE_IDS
    from cosmreg.rules.engine import RuleEngine

    # 1. Pure helper catches any overlap across SFT train, SFT val50, RL train, val, or ood_test
    res = pf.assert_sft_rl_seed_disjointness(
        sft_train_seeds=range(pf.SFT_TRAIN_MAX_SEED + 1),
        sft_val_seeds=range(pf.SFT_VAL50_SEED_MIN, pf.SFT_VAL50_SEED_MAX + 1),
        rl_train_seeds=range(3000, 4000),
    )
    assert res["disjoint"] is True
    assert res["rl_train_range"] == [3000, 3999]

    with pytest.raises(ValueError, match="sft_train and rl_train"):
        pf.assert_sft_rl_seed_disjointness(
            sft_train_seeds=[0, 10, 517],
            sft_val_seeds=[2000, 2001],
            rl_train_seeds=[517, 3000],
        )
    with pytest.raises(ValueError, match="sft_val50 and rl_train"):
        pf.assert_sft_rl_seed_disjointness(
            sft_train_seeds=[0, 10],
            sft_val_seeds=[2000, 2104],
            rl_train_seeds=[2050, 2104],
        )
    with pytest.raises(ValueError, match="rl_train and val"):
        pf.assert_sft_rl_seed_disjointness(
            sft_train_seeds=[0],
            sft_val_seeds=[2000],
            rl_train_seeds=[100000],
        )

    # 2. Both native prime-rl@ae84c92 RL TOML configs must start at >= 4000
    #    (strictly disjoint from SFT train 0..517, SFT val50 2000..2104, AND fresh-train eval 3000..3029)
    repo_root = Path(__file__).resolve().parents[1]
    expected_lora_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
    ]
    for cfg_name in ("rl_grpo_qwen3_5_9b_dryrun5.toml", "rl_grpo_qwen3_5_9b.toml"):
        parsed = tomllib.loads((repo_root / "configs" / "stage3" / cfg_name).read_text(encoding="utf-8"))
        assert parsed["mode"] == "rl"
        assert parsed["model"]["name"] == "/workspace/merged/sft_v3_step160_bf16"
        assert parsed["seq_len"] == 32768
        assert parsed["trainer"]["model"]["compile"] == "None"
        lora = parsed["trainer"]["model"]["lora"]
        assert lora["rank"] == 32
        assert lora["alpha"] == 64.0
        assert lora["target_modules"] == expected_lora_modules
        assert lora["merge_for_inference"] is False
        assert parsed["weight_broadcast"]["type"] == "filesystem"
        assert parsed["deployment"]["num_train_gpus"] == 1
        assert parsed["deployment"]["num_infer_gpus"] == 1
        assert parsed["deployment"]["gpus_per_node"] == 2
        orch = parsed["orchestrator"]
        assert orch["max_staleness"] <= 2
        assert orch["strict_staleness"] is True
        assert orch["train"]["group_size"] == 8
        samp = orch["train"]["sampling"]
        assert samp["temperature"] == 0.6
        assert samp["top_p"] == 0.95
        assert samp["max_completion_tokens"] == 8192
        taskset = orch["train"]["source"][0]["env"]["taskset"]
        assert taskset["split"] == "train"
        assert taskset["difficulty"] == "messy_compound"
        start_idx = int(taskset["start_index"])
        num_ex = int(taskset["num_examples"])
        assert start_idx >= 4000, f"{cfg_name} start_index={start_idx} must be >= 4000 (disjoint from 3000..3029 eval)!"
        pf.assert_sft_rl_seed_disjointness(
            sft_train_seeds=range(pf.SFT_TRAIN_MAX_SEED + 1),
            sft_val_seeds=range(pf.SFT_VAL50_SEED_MIN, pf.SFT_VAL50_SEED_MAX + 1),
            rl_train_seeds=range(start_idx, start_idx + num_ex),
        )
        assert not (set(range(3000, 3030)) & set(range(start_idx, start_idx + num_ex)))
        assert orch["batch_size"] == 32
        assert orch["concurrency"]["max_inflight"] == 64
        assert parsed["ckpt"]["keep_last"] == 1

    # 3. Verify fresh-train eval (3000..3029) and RL train (4000..4029) have ZERO OOD_HOLDOUT_RULE_IDS leakage
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine, default_difficulty="messy_compound", default_split="train")
    for seed in list(range(3000, 3030)) + list(range(4000, 4030)):
        sc = gen.generate(seed=seed, difficulty="messy_compound", split="train")
        gt_audit = engine.evaluate(sc.resolved_state)
        gt_rule_ids = {v.rule_id for v in gt_audit.violations}
        assert not (gt_rule_ids & set(OOD_HOLDOUT_RULE_IDS)), (
            f"OOD holdout rule leaked into train seed {seed}: {gt_rule_ids & set(OOD_HOLDOUT_RULE_IDS)}"
        )


def test_phase_d_logprob_parity_stats_and_deltanet_active_guard() -> None:
    """Verify assistant-token masked parity stats (mean/p99/max/KL(vLLM||trainer)/shifts) and GRPO group variance."""
    import verify_phase_d_preflight as pf

    # First token is a prompt token with huge dummy diff (masked out); tokens 1..4 are assistant tokens
    base_lps = [-9.0, -2.0, -1.5, -0.8, -3.1]
    tr_lps = [-1.0, -1.92, -1.58, -0.75, -3.02]
    vl_lps = [-9.0, -1.925, -1.576, -0.754, -3.018]
    asst_mask = [False, True, True, True, True]

    ok = pf.compute_logprob_parity_stats(
        tr_lps,
        vl_lps,
        trainer_base_logprobs=base_lps,
        vllm_base_logprobs=base_lps,
        token_mask=asst_mask,
    )
    assert ok["tokens_compared"] == 4
    assert ok["passed"] is True
    assert ok["adapter_active_ok"] is True
    assert ok["max_abs_logp_diff"] < 0.01
    assert ok["p99_abs_logp_diff"] <= ok["max_abs_logp_diff"]
    assert ok["mean_abs_logp_diff"] <= ok["p99_abs_logp_diff"]
    assert ok["kl_vllm_to_trainer"] < 1e-4
    assert ok["trainer_shift_vs_base"]["max_abs"] >= 0.05
    assert ok["vllm_shift_vs_base"]["max_abs"] >= 0.05

    # Silently-ignored adapter in vLLM (identical to base -> 0 shift) MUST fail adapter_active_ok
    silent_drop = pf.compute_logprob_parity_stats(
        tr_lps,
        base_lps,
        trainer_base_logprobs=base_lps,
        vllm_base_logprobs=base_lps,
        token_mask=asst_mask,
    )
    assert silent_drop["adapter_active_ok"] is False
    assert silent_drop["passed"] is False

    # Divergence exceeding max_abs_tol (0.12) or mismatch_kl_tol (2e-4) MUST fail
    bad_lps = [-9.0, -1.70, -1.58, -0.75, -3.02]
    fail = pf.compute_logprob_parity_stats(
        tr_lps,
        bad_lps,
        trainer_base_logprobs=base_lps,
        vllm_base_logprobs=base_lps,
        token_mask=asst_mask,
    )
    assert fail["passed"] is False
    assert fail["max_abs_logp_diff"] > pf.DEFAULT_MAX_ABS_TOL

    # GRPO group-variance summary (pass/4 histogram + non-flat group rate)
    rows = [
        # Seed 3000 (real, mixed 2/4 -> non-flat)
        {**_make_row(scenario_id="S3000", is_decoy=False, passed=True, reward=1.0), "seed": 3000},
        {**_make_row(scenario_id="S3000", is_decoy=False, passed=True, reward=1.0), "seed": 3000},
        {**_make_row(scenario_id="S3000", is_decoy=False, passed=False, reward=0.2), "seed": 3000},
        {**_make_row(scenario_id="S3000", is_decoy=False, passed=False, reward=-0.5), "seed": 3000},
        # Seed 3001 (real, 0/4 flat all -1.0 -> flat)
        {**_make_row(scenario_id="S3001", is_decoy=False, passed=False, reward=-1.0), "seed": 3001},
        {**_make_row(scenario_id="S3001", is_decoy=False, passed=False, reward=-1.0), "seed": 3001},
        {**_make_row(scenario_id="S3001", is_decoy=False, passed=False, reward=-1.0), "seed": 3001},
        {**_make_row(scenario_id="S3001", is_decoy=False, passed=False, reward=-1.0), "seed": 3001},
        # Seed 3002 (decoy, 4/4 all +1.0 -> flat)
        {**_make_row(scenario_id="S3002", is_decoy=True, passed=True, reward=1.0), "seed": 3002},
        {**_make_row(scenario_id="S3002", is_decoy=True, passed=True, reward=1.0), "seed": 3002},
        {**_make_row(scenario_id="S3002", is_decoy=True, passed=True, reward=1.0), "seed": 3002},
        {**_make_row(scenario_id="S3002", is_decoy=True, passed=True, reward=1.0), "seed": 3002},
    ]
    gv = pf.summarize_group_variance(rows)
    assert gv["overall"]["seed_count"] == 3
    assert gv["overall"]["non_flat_groups"] == 1
    assert gv["real_violation"]["pass_histogram"] == {"0": 1, "2": 1}
    assert gv["real_violation"]["non_flat_group_rate"] == 0.5
    assert gv["real_violation"]["mixed_pass_groups"] == 1
    assert gv["real_violation"]["zero_pass_flat_groups"] == 1
    assert gv["decoy"]["all_pass_groups"] == 1


def test_sft_v2_cap_comparisons_and_verdict_invariant_benzoates(tmp_path: Path) -> None:
    """Verify SFT v2 cap comparisons recompute accurately and benzoates/Sections 2-3 are verdict-invariant."""
    import re
    from decimal import Decimal

    import export_stage3_sft_qwen35 as exp_mod

    # Export a focused v2 subset covering violating cap (315), compliant benzoate (309, 349),
    # violating benzoate (321), and missing-doc/allergen IE (307)
    manifest = exp_mod.export_qwen35_sft_dataset(
        tmp_path,
        train_spec=[
            ("messy_compound", 307, 1),  # missing-doc / allergen IE
            ("messy_compound", 309, 1),  # compliant benzoate (EU) + drug claim (US)
            ("messy_compound", 315, 1),  # violating ALPHA-ARBUTIN cap + compliant HYDROQUINONE impurity
            ("messy_compound", 321, 1),  # violating benzoate cap
            ("messy_compound", 349, 1),  # fully COMPLIANT benzoate decoy
        ],
        val_count=2,
        val_start_index=2000,
        rl_train_spec=[("small_rl", 0, 2)],
        eval_split_count=5,
        dataset_version="v2",
    )
    assert manifest["dataset_version"] == "v2"
    assert manifest["explicit_cap_comparisons_and_verdict_invariant_fields"] is True
    assert len(exp_mod.EXPECTED_V2_TRAIN_SHA256) == 64
    assert len(exp_mod.EXPECTED_V2_VAL_SHA256) == 64

    rows = [
        json.loads(line)
        for line in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 5

    cap_pct_re = re.compile(
        r"^\s*-\s*Cap check:\s+([A-Z0-9\-\s\+]+?)\s+([0-9]+(?:\.[0-9]+)?)%\s+vs\s+"
        r"([A-Z0-9_]+)\s+cap\s+([0-9]+(?:\.[0-9]+)?)%\s+\(([^)]+)\)\s+->\s+(EXCEEDS|within limit|exempt .+)\.$"
    )
    cap_ppm_re = re.compile(
        r"^\s*-\s*Cap check:\s+Impurity\s+([A-Z0-9\-\s]+?)\s+([0-9]+(?:\.[0-9]+)?)\s+ppm\s+vs\s+"
        r"([A-Z0-9_]+)\s+cap\s+([0-9]+(?:\.[0-9]+)?)\s+ppm\s+->\s+(EXCEEDS|within limit)\.$"
    )

    seen_exceeds = 0
    seen_within = 0
    seen_exempt = 0
    seen_benz_compliant = 0
    seen_benz_violating = 0

    for row in rows:
        sub = json.loads(row["messages"][-2]["tool_calls"][0]["function"]["arguments"])
        rc = row["messages"][-2]["reasoning_content"]
        rcp = sub.get("resolved_concentrations_pct") or {}
        vrules = {v["rule_id"] for v in sub["violations"]}

        # 1. Verdict-invariant Section 3 fields across ALL verdicts (COMPLIANT, NON_COMPLIANT, IE)
        assert "market_verdicts =" in rc
        assert ("Blocking evidence check:" in rc) or ("BLOCKING MISSING EVIDENCE" in rc)
        assert ("VIOLATION [" in rc) or ("Violations summary: none." in rc)

        # 2. Verdict-invariant benzoate key in BOTH submit_audit and reasoning
        if any("BENZO" in k.upper() and "PEROXIDE" not in k.upper() for k in rcp):
            assert "BENZOIC ACID EQUIVALENTS" in rcp
            assert "BENZOIC ACID EQUIVALENTS =" in rc
            assert "vs EU_ANNEX_V_1 cap" in rc
            if "EU_ANNEX_V_1" in vrules:
                seen_benz_violating += 1
                assert "vs EU_ANNEX_V_1 cap 0.5% (leave_on_face) -> EXCEEDS." in rc
            else:
                seen_benz_compliant += 1
                assert "vs EU_ANNEX_V_1 cap 0.5% (leave_on_face) -> within limit." in rc

        # 3. Parse and numerically verify EVERY Cap check line
        for ln in rc.splitlines():
            if not ln.strip().startswith("- Cap check:"):
                continue
            m_pct = cap_pct_re.match(ln)
            m_ppm = cap_ppm_re.match(ln)
            assert m_pct or m_ppm, f"Unparseable v2 Cap check line: {ln}"
            if m_pct:
                meas, cap, verdict = Decimal(m_pct.group(2)), Decimal(m_pct.group(4)), m_pct.group(6)
                if verdict == "EXCEEDS":
                    assert meas > cap
                    seen_exceeds += 1
                elif verdict == "within limit":
                    assert meas <= cap
                    seen_within += 1
                else:
                    assert verdict.startswith("exempt")
                    seen_exempt += 1
            elif m_ppm:
                meas, cap, verdict = Decimal(m_ppm.group(2)), Decimal(m_ppm.group(4)), m_ppm.group(5)
                if verdict == "EXCEEDS":
                    assert meas > cap
                    seen_exceeds += 1
                else:
                    assert meas <= cap
                    seen_within += 1

    assert seen_exceeds >= 2
    assert seen_within >= 4
    assert seen_exempt >= 1
    assert seen_benz_compliant == 2
    assert seen_benz_violating == 1


def test_sft_v2_toml_and_runner_safety_guards(tmp_path: Path) -> None:
    """Verify v2 SFT TOML differs from v1 ONLY in dataset paths/names + run name, and v2 runner safety guards work."""
    import re
    import subprocess
    import tomllib

    import export_stage3_sft_qwen35 as exp_mod

    repo_root = Path(__file__).resolve().parents[1]
    v1_cfg = tomllib.loads(
        (repo_root / "configs" / "stage3" / "sft_warmstart_qwen3_5_9b_runpod_lora.toml").read_text(
            encoding="utf-8"
        )
    )
    v2_cfg = tomllib.loads(
        (repo_root / "configs" / "stage3" / "sft_warmstart_qwen3_5_9b_runpod_lora_v2.toml").read_text(
            encoding="utf-8"
        )
    )

    assert v2_cfg["model"]["compile"] == "None"
    assert v2_cfg["run"]["name"] == "cosmreg-v024-sft-qwen35-9b-lora-v2"
    assert v2_cfg["data"]["source"][0]["dataset"] == "/root/cosmreg-gym/data_rl/stage3/sft_qwen35_reasoning_v2"
    assert v2_cfg["val"]["data"]["source"][0]["dataset"] == "/root/cosmreg-gym/data_rl/stage3/sft_qwen35_reasoning_v2"

    # Normalize the 3 intentional v2 diffs and assert EVERY other key/value is 100% identical to v1
    v2_norm = json.loads(json.dumps(v2_cfg))
    v2_norm["run"]["name"] = v1_cfg["run"]["name"]
    v2_norm["data"]["source"][0]["name"] = v1_cfg["data"]["source"][0]["name"]
    v2_norm["data"]["source"][0]["dataset"] = v1_cfg["data"]["source"][0]["dataset"]
    v2_norm["val"]["data"]["source"][0]["name"] = v1_cfg["val"]["data"]["source"][0]["name"]
    v2_norm["val"]["data"]["source"][0]["dataset"] = v1_cfg["val"]["data"]["source"][0]["dataset"]
    assert v2_norm == v1_cfg

    # Verify runpod_phase_c_sft.sh syntax, v2 pinned hashes, safe_rm_rf guard, dual-merge / step_160-only eval, 14400s cap
    runner = repo_root / "scripts" / "runpod_phase_c_sft.sh"
    runner_text = runner.read_text(encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(runner)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"

    assert exp_mod.EXPECTED_V2_TRAIN_SHA256 in runner_text
    assert exp_mod.EXPECTED_V2_VAL_SHA256 in runner_text
    assert 'MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-14400}"' in runner_text
    assert 'AUTO_STOP_POD="${AUTO_STOP_POD:-1}"' in runner_text
    assert "STEPS_TO_MERGE=(80 160)" in runner_text
    assert "STEPS_TO_EVAL=(160)" in runner_text
    assert '--val-jsonl "${VAL_JSONL_PATH}"' in runner_text
    assert "sft_qwen35_reasoning/validation.jsonl" not in runner_text

    # Every non-comment `rm -rf` command must appear strictly inside safe_rm_rf()
    non_comment_rm_rf = [
        ln.strip()
        for ln in runner_text.splitlines()
        if not ln.lstrip().startswith("#") and re.search(r"(?<![A-Za-z0-9_])rm\s+-rf\b", ln) and "echo " not in ln
    ]
    assert non_comment_rm_rf == ['rm -rf -- "${target}"']

    # Execute the exact safe_rm_rf() definition from runpod_phase_c_sft.sh in v2 mode:
    # must REFUSE a v1-like dir without "v2" and ALLOW a dir containing "v2"
    m_fn = re.search(r"(safe_rm_rf\(\)\s*\{.*?\n\})", runner_text, flags=re.DOTALL)
    assert m_fn is not None
    v1_dir = tmp_path / "sft_step160_bf16"
    v2_dir = tmp_path / "sft_v2_step160_bf16"
    v1_dir.mkdir()
    v2_dir.mkdir()

    refused = subprocess.run(
        ["bash", "-c", f"set -euo pipefail; DATASET_VERSION=v2\n{m_fn.group(1)}\nsafe_rm_rf '{v1_dir}'"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused.returncode != 0
    assert "v2" in refused.stderr
    assert v1_dir.is_dir(), "safe_rm_rf must NOT delete a path without 'v2'!"

    allowed = subprocess.run(
        ["bash", "-c", f"set -euo pipefail; DATASET_VERSION=v2\n{m_fn.group(1)}\nsafe_rm_rf '{v2_dir}'"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert allowed.returncode == 0
    assert not v2_dir.exists()


def test_sft_v3_transition_dates_allergens_and_vendor_lot_audit(tmp_path: Path) -> None:
    """Verify SFT v3 transition-date clauses, legacy-26 vs 2023/1545 tags, vendor-lot cert audit, v3 TOML & runner guards."""
    import re
    import subprocess
    import tomllib

    import export_stage3_sft_qwen35 as exp_mod

    manifest = exp_mod.export_qwen35_sft_dataset(
        tmp_path,
        train_spec=[
            ("messy_compound", 307, 1),  # missing-doc abstention (VL-25-983Q missing) + exempt alpha-arbutin/oils
            ("messy_compound", 308, 1),  # Vitamin A in-force VIOLATION + legacy-26 allergen + exempt expanded allergen
            ("messy_compound", 351, 1),  # Alpha-Arbutin in-force VIOLATION + expanded 2023/1545 in-force allergen VIOLATION
        ],
        val_count=2,
        val_start_index=2000,
        rl_train_spec=[("small_rl", 0, 2)],
        eval_split_count=5,
        dataset_version="v3",
    )
    assert manifest["dataset_version"] == "v3"
    assert manifest["verdict_invariant_transition_dates_and_lot_cert_audit"] is True
    assert len(exp_mod.EXPECTED_V3_TRAIN_SHA256) == 64
    assert len(exp_mod.EXPECTED_V3_VAL_SHA256) == 64

    rows = [
        json.loads(ln)
        for ln in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rows) == 3

    date_re = re.compile(
        r"audit_date \d{4}-\d{2}-\d{2} vs in-force \d{4}-\d{2}-\d{2} \([^)]+\) -> (in force|not yet in force)"
    )
    seen_in_force_cap = 0
    seen_not_in_force_cap = 0
    seen_legacy26 = 0
    seen_expanded_in_force = 0
    seen_expanded_not_in_force = 0
    seen_missing_lot_line = 0
    seen_all_present_lot_check = 0

    for row in rows:
        asst = [m for m in row["messages"] if m["role"] == "assistant"]
        # Turn immediately after VL-* search must list every lot -> cert or "no active signed certificate found"
        lot_blocks = [
            m["reasoning_content"]
            for m in asst
            if "Vendor-lot certificate check from search results:" in m["reasoning_content"]
        ]
        assert len(lot_blocks) == 1, f"Expected 1 vendor-lot cert check block in {row['scenario_id']}"
        sub = json.loads(asst[-1]["tool_calls"][0]["function"]["arguments"])
        final_rc = asst[-1]["reasoning_content"]
        assert "Blocking evidence check (citing vendor-lot certificate check:" in final_rc

        if sub["overall_verdict"] == "INSUFFICIENT_EVIDENCE":
            assert "-> no active signed certificate found" in lot_blocks[0]
            assert "-> no active signed certificate found" in final_rc
            seen_missing_lot_line += 1
        else:
            assert "-> no active signed certificate found" not in lot_blocks[0]
            assert "all required active-lot certificates/assays present (0 missing)." in final_rc
            seen_all_present_lot_check += 1

        for ln in final_rc.splitlines():
            s = ln.strip()
            if s.startswith("- Cap check:") and any(
                rid in s for rid in ("EU_ANNEX_III_VITAMIN_A", "EU_ANNEX_III_ALPHA_ARBUTIN")
            ):
                m = date_re.search(s)
                assert m is not None, f"Missing transition-date clause on cap line: {s}"
                if m.group(1) == "in force":
                    seen_in_force_cap += 1
                else:
                    seen_not_in_force_cap += 1
            if "-> total =" in s and "EXCEEDS " in s and "EU not in target markets" not in s:
                assert ("legacy-26 list (in force)" in s) or ("2023/1545 expanded list" in s), s
                if "legacy-26 list (in force)" in s:
                    seen_legacy26 += 1
                else:
                    m = date_re.search(s)
                    assert m is not None, f"Missing transition-date clause on expanded allergen: {s}"
                    if m.group(1) == "in force":
                        seen_expanded_in_force += 1
                    else:
                        seen_expanded_not_in_force += 1

    assert seen_in_force_cap >= 2
    assert seen_not_in_force_cap >= 1
    assert seen_legacy26 >= 2
    assert seen_expanded_in_force >= 1
    assert seen_expanded_not_in_force >= 1
    assert seen_missing_lot_line == 1
    assert seen_all_present_lot_check == 2

    # Verify v3 TOML differs from v1 ONLY in run.name and dataset name/path
    repo_root = Path(__file__).resolve().parents[1]
    v1_cfg = tomllib.loads(
        (repo_root / "configs" / "stage3" / "sft_warmstart_qwen3_5_9b_runpod_lora.toml").read_text(encoding="utf-8")
    )
    v3_cfg = tomllib.loads(
        (repo_root / "configs" / "stage3" / "sft_warmstart_qwen3_5_9b_runpod_lora_v3.toml").read_text(encoding="utf-8")
    )
    assert v3_cfg["model"]["compile"] == "None"
    assert v3_cfg["run"]["name"] == "cosmreg-v024-sft-qwen35-9b-lora-v3"
    assert v3_cfg["data"]["source"][0]["dataset"] == "/root/cosmreg-gym/data_rl/stage3/sft_qwen35_reasoning_v3"
    assert v3_cfg["val"]["data"]["source"][0]["dataset"] == "/root/cosmreg-gym/data_rl/stage3/sft_qwen35_reasoning_v3"
    v3_norm = json.loads(json.dumps(v3_cfg))
    v3_norm["run"]["name"] = v1_cfg["run"]["name"]
    v3_norm["data"]["source"][0]["name"] = v1_cfg["data"]["source"][0]["name"]
    v3_norm["data"]["source"][0]["dataset"] = v1_cfg["data"]["source"][0]["dataset"]
    v3_norm["val"]["data"]["source"][0]["name"] = v1_cfg["val"]["data"]["source"][0]["name"]
    v3_norm["val"]["data"]["source"][0]["dataset"] = v1_cfg["val"]["data"]["source"][0]["dataset"]
    assert v3_norm == v1_cfg

    # Verify runpod_phase_c_sft.sh v3 safe_rm_rf refuses BOTH v1 and v2 paths while allowing v3 paths
    runner_text = (repo_root / "scripts" / "runpod_phase_c_sft.sh").read_text(encoding="utf-8")
    assert exp_mod.EXPECTED_V3_TRAIN_SHA256 in runner_text
    assert exp_mod.EXPECTED_V3_VAL_SHA256 in runner_text
    m_fn = re.search(r"(safe_rm_rf\(\)\s*\{.*?\n\})", runner_text, flags=re.DOTALL)
    assert m_fn is not None
    v2_dir = tmp_path / "sft_v2_step160_bf16"
    v3_dir = tmp_path / "sft_v3_step160_bf16"
    v2_dir.mkdir()
    v3_dir.mkdir()
    refused_v2 = subprocess.run(
        ["bash", "-c", f"set -euo pipefail; DATASET_VERSION=v3\n{m_fn.group(1)}\nsafe_rm_rf '{v2_dir}'"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert refused_v2.returncode != 0
    assert v2_dir.is_dir(), "v3 safe_rm_rf must NEVER delete a v2 dir!"
    allowed_v3 = subprocess.run(
        ["bash", "-c", f"set -euo pipefail; DATASET_VERSION=v3\n{m_fn.group(1)}\nsafe_rm_rf '{v3_dir}'"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert allowed_v3.returncode == 0
    assert not v3_dir.exists()

    # Verify EVAL_ONLY_RESUME=1 fast-path guards (skips prime-rl, defaults to 3600s watchdog, rejects FORCE_REMERGE=1)
    assert 'EVAL_ONLY_RESUME="${EVAL_ONLY_RESUME:-0}"' in runner_text
    assert 'MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-3600}"' in runner_text
    assert "skipping prime-rl clone and mamba-ssm source build" in runner_text
    assert "REQUIRE_RESUME_VAL_LINES" in runner_text
    bad_combo = subprocess.run(
        ["bash", str(repo_root / "scripts" / "runpod_phase_c_sft.sh"), "--mode", "full", "--dataset-version", "v3", "--eval-only-resume"],
        env={**dict(__import__("os").environ), "FORCE_REMERGE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_combo.returncode == 2
    assert "cannot be combined with FORCE_REMERGE=1" in bad_combo.stderr


def test_phase_d_dryrun5_gate_verifier() -> None:
    """Verify all 5 Part C dry-run gates in scripts/verify_phase_d_dryrun5.py including 20-rollout verifier replay."""
    import verify_phase_d_dryrun5 as dr5

    from cosmreg.harness import _build_oracle_audit

    # 1. Trainer log + structured metrics parsing
    log_text = (
        "12:00:01 SUCCESS Step 1 | 4m 12.0s | Loss 0.12 | Mismatch KL 0.0002 | is_masked=0.0010 | Peak Mem. 56.4/79.2 GiB\n"
        "12:04:15 SUCCESS Step 2 | 4m 05.0s | Loss 0.11 | Mismatch KL 0.0004 | is_masked=0.0020 | Peak Mem. 56.5/79.2 GiB\n"
        "12:08:20 SUCCESS Step 3 | 3m 58.0s | Loss 0.10 | Mismatch KL 0.0003 | is_masked=0.0015 | Peak Mem. 56.5/79.2 GiB"
    )
    steps = dr5.parse_trainer_step_metrics(log_text)
    assert steps[1]["mismatch_kl"] == pytest.approx(0.0002)
    assert steps[1]["masked_token_fraction"] == pytest.approx(0.001)
    assert steps[1]["seconds"] == pytest.approx(252.0)
    assert steps[2]["trainer_peak_gib"] == pytest.approx(56.5)

    # 2. Build 20 real sampled oracle rollouts on RL train seeds 4000..4019 and replay through DeterministicVerifier
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine, default_difficulty="messy_compound", default_split="train")
    trace_rows: list[dict[str, Any]] = []
    for seed in range(4000, 4020):
        sc = gen.generate(seed=seed, difficulty="messy_compound", split="train")
        audit = _build_oracle_audit(sc, engine)
        trace_rows.append(
            {
                "seed": seed,
                "split": "train",
                "difficulty": "messy_compound",
                "reward": 1.0,
                "is_truncated": False,
                "total_tokens": 18500,
                "submitted_audit": audit.model_dump(mode="json", exclude={"scenario_id"}),
            }
        )

    trunc_ok = dr5.summarize_rollout_lengths_and_truncations(
        trace_rows, seq_len=32768, orchestrator_log_text="Truncation 0.0% | Timeout 0.0%"
    )
    assert trunc_ok["passed"] is True
    assert trunc_ok["truncated_count"] == 0
    assert trunc_ok["dropped_or_over_seq_len_count"] == 0

    replay_ok = dr5.replay_verify_rollout_rewards(trace_rows, num_rollouts=20, rule_engine=engine)
    assert replay_ok["passed"] is True
    assert replay_ok["exact_matches"] == 20

    report = dr5.evaluate_dryrun5_gates(
        trainer_steps=steps,
        truncation_summary=trunc_ok,
        replay_summary=replay_ok,
        step1_adapter_nonzero_delta=True,
        vllm_post_update_logprob_shift={"vllm_shift_vs_base_max_abs": 0.08},
        gpu_hourly_rate_usd=6.00,
        infer_peak_gib=42.1,
    )
    assert report["all_gates_passed"] is True
    assert report["gates"]["gate5_telemetry_and_cost"]["estimated_cost_per_step_usd"] > 0.0

    # A reward mismatch on even 1/20 rollouts MUST fail gate 4 and all_gates_passed
    bad_rows = [dict(r) for r in trace_rows]
    bad_rows[0]["reward"] = 0.5
    replay_bad = dr5.replay_verify_rollout_rewards(bad_rows, num_rollouts=20, rule_engine=engine)
    assert replay_bad["passed"] is False
    assert len(replay_bad["mismatches"]) == 1


def test_phase_d_dryrun5_prime_rl_filemonitor_and_launcher(tmp_path: Path) -> None:
    """Verify real prime-rl@ae84c92 trainer.log + FileMonitor metrics/Episode traces, tokens/s, and dryrun5 launcher."""
    import subprocess

    import verify_phase_d_dryrun5 as dr5

    from cosmreg.harness import _build_oracle_audit

    # 1. Exact prime-rl@ae84c92 trainer/rl/train.py log format (`Peak Mem. X GiB (allocated Y)` + `Throughput N tokens/s`)
    #    paired with separate FileMonitor metrics.jsonl rows (`producer="trainer"`, `is_masked/mean`, `perf/throughput`).
    rl_log = (
        "09:10:01 SUCCESS Step 1 | 3m 45.2s | Loss 0.0812 | Entropy 0.2104 | Mismatch KL 0.0003 "
        "| Grad. Norm 0.4210 | LR 2.00e-05 | Throughput 4120 tokens/s | MFU 16.5% | MFU 6DN 20.1% "
        "| Peak Mem. 56.6 GiB (allocated 51.3)\n"
        "09:13:50 SUCCESS Step 2 | 3m 49.0s | Loss 0.0741 | Entropy 0.2088 | Mismatch KL 0.0005 "
        "| Grad. Norm 0.3890 | LR 2.00e-05 | Throughput 4280 tokens/s | MFU 17.1% | MFU 6DN 20.8% "
        "| Peak Mem. 56.8 GiB (allocated 51.5)\n"
    )
    metrics_rows = [
        {"step": 1, "producer": "trainer", "perf/throughput": 4125.5, "perf/peak_memory": 56.6},
        {"step": 1, "producer": "trainer", "mismatch_kl/all/mean": 0.00031, "is_masked/mean": 0.0012},
        {"step": 1, "producer": "trainer", "time/step": 225.2, "payload/dropped_micro_batches": 0},
        {"step": 1, "producer": "orchestrator", "time/step": 999.0},  # must be ignored by trainer parser
        {"step": 2, "producer": "trainer", "perf/throughput": 4285.5, "perf/peak_memory": 56.8},
        {"step": 2, "producer": "trainer", "mismatch_kl/all/mean": 0.00049, "is_masked/mean": 0.0018},
        {"step": 2, "producer": "trainer", "time/step": 229.0, "payload/dropped_micro_batches": 0},
    ]
    steps = dr5.parse_trainer_step_metrics(rl_log, metrics_jsonl_rows=metrics_rows)
    assert steps[1]["seconds"] == pytest.approx(225.2)
    assert steps[1]["tokens_per_sec"] == pytest.approx(4125.5)
    assert steps[1]["mismatch_kl"] == pytest.approx(0.00031)
    assert steps[1]["masked_token_fraction"] == pytest.approx(0.0012)
    assert steps[2]["trainer_peak_gib"] == pytest.approx(56.8)
    assert steps[2]["tokens_per_sec"] == pytest.approx(4285.5)

    # 2. Parse GPU VRAM monitor log (GPU 0 = infer, GPU 1 = trainer)
    vram_log = tmp_path / "vram.log"
    vram_log.write_text("0, 41984, 81559\n1, 57958, 81559\n0, 45056, 81559\n1, 58163, 81559\n", encoding="utf-8")
    peaks = dr5.parse_gpu_vram_log(vram_log)
    assert peaks["0"] == pytest.approx(44.0, abs=0.05)
    assert peaks["1"] == pytest.approx(56.8, abs=0.05)

    # 3. Parse nested prime-rl@ae84c92 FileMonitor vf.Episode JSONL chunks
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine, default_difficulty="messy_compound", default_split="train")
    stream_dir = tmp_path / "stream"
    stream_dir.mkdir()
    ep_lines: list[str] = []
    for seed in range(4000, 4020):
        sc = gen.generate(seed=seed, difficulty="messy_compound", split="train")
        audit = _build_oracle_audit(sc, engine)
        ep = {
            "id": f"ep_{seed}",
            "num_input_tokens": 12000,
            "num_output_tokens": 4500,
            "num_turns": 7,
            "is_timeout": False,
            "task": {
                "type": "CosmRegTask",
                "data": {
                    "seed": seed,
                    "split": "train",
                    "difficulty": "messy_compound",
                    "scenario_id": sc.scenario_id,
                    "optimal_turns": sc.optimal_turns,
                },
            },
            "traces": [
                {
                    "id": f"tr_{seed}",
                    "reward": 1.0,
                    "is_truncated": False,
                    "stop_condition": "episode_terminated",
                    "num_turns": 7,
                    "info": {
                        "dispatch": {"step": 1},
                        "cosmreg_trajectory_penalty": 0.0,
                    },
                    "nodes": [
                        {
                            "parent": None,
                            "sampled": False,
                            "token_ids": [1, 2, 3],
                            "message": {"role": "user", "content": "audit"},
                        },
                        {
                            "parent": 0,
                            "sampled": True,
                            "token_ids": [4, 5, 6],
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "submit_audit",
                                            "arguments": json.dumps(
                                                audit.model_dump(mode="json", exclude={"scenario_id"})
                                            ),
                                        },
                                    }
                                ],
                            },
                        },
                    ],
                }
            ],
        }
        ep_lines.append(json.dumps(ep))
    (stream_dir / "00000.jsonl").write_text("\n".join(ep_lines) + "\n", encoding="utf-8")

    loaded = dr5.load_trace_records(stream_dir)
    assert len(loaded) == 20
    trunc = dr5.summarize_rollout_lengths_and_truncations(loaded, seq_len=32768)
    assert trunc["passed"] is True
    assert trunc["token_length_max"] == 6
    replay = dr5.replay_verify_rollout_rewards(loaded, num_rollouts=20, rule_engine=engine)
    assert replay["passed"] is True
    assert replay["seeds_replayed_min"] == 4000
    assert replay["seeds_replayed_max"] == 4019

    report = dr5.evaluate_dryrun5_gates(
        trainer_steps=steps,
        truncation_summary=trunc,
        replay_summary=replay,
        step1_adapter_nonzero_delta=True,
        vllm_post_update_logprob_shift={"vllm_shift_vs_base_max_abs": 0.04},
        gpu_hourly_rate_usd=8.75,
        infer_peak_gib=peaks["0"],
        gpu_peaks_gib=peaks,
    )
    assert report["all_gates_passed"] is True
    g1 = report["gates"]["gate1_step1_pre_update_mismatch"]
    assert g1["prime_rl_reference_mismatch_kl"] == pytest.approx(2e-4)
    assert g1["step1_vs_prime_rl_ref_ratio"] == pytest.approx(1.55)
    assert g1["step1_within_prime_rl_ref"] is False
    g2 = report["gates"]["gate2_post_step1_vllm_sync"]
    assert g2["vllm_shift_checked"] is True
    assert g2["vllm_shift_changed"] is True
    assert g2["prime_rl_reference_mismatch_kl"] == pytest.approx(2e-4)
    assert g2["step2_vs_prime_rl_ref_ratio"] == pytest.approx(2.45)
    g5 = report["gates"]["gate5_telemetry_and_cost"]
    assert g5["mean_trainer_tokens_per_sec"] == pytest.approx(4205.5)
    assert g5["infer_peak_gib"] == pytest.approx(44.0, abs=0.05)
    assert g5["gpu_hourly_rate_usd"] == pytest.approx(8.75)

    # Gate 2 MUST fail when vllm_post_update_logprob_shift is missing (None)
    report_missing_shift = dr5.evaluate_dryrun5_gates(
        trainer_steps=steps,
        truncation_summary=trunc,
        replay_summary=replay,
        step1_adapter_nonzero_delta=True,
        vllm_post_update_logprob_shift=None,
        infer_peak_gib=peaks["0"],
        gpu_peaks_gib=peaks,
    )
    assert report_missing_shift["all_gates_passed"] is False
    assert report_missing_shift["gates"]["gate2_post_step1_vllm_sync"]["passed"] is False
    assert report_missing_shift["gates"]["gate2_post_step1_vllm_sync"]["vllm_shift_checked"] is False
    assert report_missing_shift["gates"]["gate2_post_step1_vllm_sync"]["vllm_shift_changed"] is False

    # 4. Verify scripts/runpod_phase_d_grpo_dryrun5.sh syntax & mandatory launcher guarantees
    repo_root = Path(__file__).resolve().parents[1]
    launcher = repo_root / "scripts" / "runpod_phase_d_grpo_dryrun5.sh"
    launcher_text = launcher.read_text(encoding="utf-8")
    syntax = subprocess.run(["bash", "-n", str(launcher)], capture_output=True, text=True, check=False)
    assert syntax.returncode == 0, f"bash -n failed: {syntax.stderr}"
    assert 'MAX_RUNTIME_SECONDS="${MAX_RUNTIME_SECONDS:-2460}"' in launcher_text
    assert 'GPU_HOURLY_RATE_USD="${GPU_HOURLY_RATE_USD:-8.75}"' in launcher_text
    assert 'STEP1_START_DEADLINE_SECONDS="${STEP1_START_DEADLINE_SECONDS:-1200}"' in launcher_text
    assert 'AUTO_STOP_POD="${AUTO_STOP_POD:-1}"' in launcher_text
    assert 'MIN_GPUS="${MIN_GPUS:-2}"' in launcher_text
    assert 'MODEL_DIR="${MODEL_DIR:-/workspace/merged/sft_v3_step160_bf16}"' in launcher_text
    assert "merge_parity_report.json" in launcher_text
    assert "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715" in launcher_text
    assert 'PRIME_RL_COMMIT="${PRIME_RL_COMMIT:-ae84c92}"' in launcher_text
    assert 'VLLM_VERSION="${VLLM_VERSION:-0.35.0}"' in launcher_text
    assert 'REPO_COMMIT="${REPO_COMMIT:-}"' in launcher_text
    assert "git -C \"${REPO_DIR}\" checkout --detach \"${REPO_COMMIT}\"" in launcher_text
    assert "CosmRegToolset" in launcher_text
    assert "env.get_tool_definitions()" in launcher_text
    assert 'runpodctl stop pod "${RUNPOD_POD_ID}"' in launcher_text
    assert 'kill -TERM -"${MAIN_PGID}"' in launcher_text
    assert 'UV_CACHE_DIR="/root/.cache/uv_phase_d"' in launcher_text
    assert 'XDG_CACHE_HOME="/root/.cache"' in launcher_text
    assert "--extra disagg" in launcher_text
    assert "vllm-router" in launcher_text
    assert "--step1-ckpt-dir" in launcher_text
    assert "--latest-broadcast-dir" in launcher_text
    assert 'checkpoints/step_*' in launcher_text
    assert "vllm-shift-check" in launcher_text
    assert "verify_phase_d_dryrun5.py" in launcher_text
    assert "stage_all_traces_gzip" in launcher_text
    assert "timings.json" in launcher_text

    # 5. Verify lora_B-specific nonzero detection (lora_A nonzero + lora_B zero => step 0 identity)
    class _FakeTensor:
        def __init__(self, vals: list[float]) -> None:
            self._vals = vals

        def float(self) -> _FakeTensor:
            return self

        def numel(self) -> int:
            return len(self._vals)

        def abs(self) -> _FakeTensor:
            return _FakeTensor([abs(x) for x in self._vals])

        def max(self) -> _FakeTensor:
            return _FakeTensor([max(self._vals)])

        def sum(self) -> _FakeTensor:
            return _FakeTensor([sum(self._vals)])

        def item(self) -> float:
            return float(self._vals[0])

        def __mul__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor([a * b for a, b in zip(self._vals, other._vals, strict=True)])

    step0_stats = dr5._summarize_adapter_tensors(
        {
            "model.language_model.layers.0.self_attn.q_proj.lora_A.weight": _FakeTensor([0.5, -0.5]),
            "model.language_model.layers.0.self_attn.q_proj.lora_B.weight": _FakeTensor([0.0, 0.0]),
        }
    )
    assert step0_stats["nonzero_delta"] is False
    assert step0_stats["lora_b_l2_norm"] == 0.0

    step1_stats = dr5._summarize_adapter_tensors(
        {
            "model.language_model.layers.0.self_attn.q_proj.lora_A.weight": _FakeTensor([0.5, -0.5]),
            "model.language_model.layers.0.self_attn.q_proj.lora_B.weight": _FakeTensor([0.0, 0.01]),
        }
    )
    assert step1_stats["nonzero_delta"] is True
    assert step1_stats["lora_b_nonzero_tensors"] == 1
    assert step1_stats["lora_b_l2_norm"] == pytest.approx(0.01)

    # 6. Verify numeric attempt sorting (attempt_10 > attempt_2)
    ordered = dr5._sort_attempt_paths(
        [
            Path("/tmp/logs/attempt_10/trainer.log"),
            Path("/tmp/logs/attempt_2/trainer.log"),
            Path("/tmp/logs/attempt_1/trainer.log"),
        ]
    )
    assert [p.parent.name for p in ordered] == ["attempt_1", "attempt_2", "attempt_10"]

    # 7. Gate 4 regression: trace with earlier role="tool" messages ending directly on the
    #    submit_audit assistant message (exact verifiers.v1 NullHarness @vf.stop trace shape).
    from cosmreg.harness import _build_oracle_audit

    sc_4005 = gen.generate(seed=4005, difficulty="messy_compound", split="train")
    oracle_4005 = _build_oracle_audit(sc_4005, engine)
    audit_args_4005 = oracle_4005.model_dump(mode="json", exclude={"scenario_id"})

    trace_ends_on_submit = {
        "id": "ep_ends_on_submit",
        "task": {
            "data": {
                "seed": 4005,
                "split": "train",
                "difficulty": "messy_compound",
                "scenario_id": sc_4005.scenario_id,
                "optimal_turns": sc_4005.optimal_turns,
            }
        },
        "traces": [
            {
                "id": "tr_ends_on_submit",
                "reward": 1.0,
                "is_truncated": False,
                "stop_condition": "episode_terminated",
                "info": {"cosmreg_trajectory_penalty": 0.0},
                "nodes": [
                    {
                        "parent": None,
                        "sampled": False,
                        "token_ids": [1, 2],
                        "mask": [False, False],
                        "message": {"role": "user", "content": "audit"},
                    },
                    {
                        "parent": 0,
                        "sampled": True,
                        "token_ids": [3, 4],
                        "mask": [False, True],
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_list",
                                    "type": "function",
                                    "function": {"name": "list_qms_documents", "arguments": "{}"},
                                }
                            ],
                        },
                    },
                    {
                        "parent": 1,
                        "sampled": False,
                        "token_ids": [5, 6],
                        "mask": [False, False],
                        "message": {
                            "role": "tool",
                            "tool_call_id": "call_list",
                            "content": json.dumps({"documents": []}),
                        },
                    },
                    {
                        "parent": 2,
                        "sampled": True,
                        "token_ids": [7, 8, 9, 10],
                        "mask": [False, False, True, True],
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_submit_ok",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_audit",
                                        "arguments": json.dumps(audit_args_4005),
                                    },
                                }
                            ],
                        },
                    },
                ],
            }
        ],
    }
    ends_on_submit_replay = dr5.replay_verify_rollout_rewards(
        [trace_ends_on_submit], num_rollouts=1, rule_engine=engine
    )
    assert ends_on_submit_replay["passed"] is True
    assert ends_on_submit_replay["exact_matches"] == 1

    # Also verify retry trace: rejected first submit_audit + accepted second submit_audit with no final tool reply
    retry_trace = json.loads(json.dumps(trace_ends_on_submit))
    retry_nodes = retry_trace["traces"][0]["nodes"]
    retry_nodes[3]["message"]["tool_calls"][0]["id"] = "call_submit_bad"
    retry_nodes[3]["message"]["tool_calls"][0]["function"]["arguments"] = json.dumps({"overall_verdict": "BAD"})
    retry_nodes.append(
        {
            "parent": 3,
            "sampled": False,
            "token_ids": [11, 12],
            "mask": [False, False],
            "message": {
                "role": "tool",
                "tool_call_id": "call_submit_bad",
                "content": json.dumps({"submitted": False, "error": "invalid verdict"}),
            },
        }
    )
    retry_nodes.append(
        {
            "parent": 4,
            "sampled": True,
            "token_ids": [13, 14],
            "mask": [False, True],
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_submit_retry_ok",
                        "type": "function",
                        "function": {
                            "name": "submit_audit",
                            "arguments": json.dumps(audit_args_4005),
                        },
                    }
                ],
            },
        }
    )
    retry_trace["traces"][0]["info"]["cosmreg_trajectory_penalty"] = 0.1
    retry_trace["traces"][0]["reward"] = 0.9
    retry_replay = dr5.replay_verify_rollout_rewards([retry_trace], num_rollouts=1, rule_engine=engine)
    assert retry_replay["passed"] is True
    assert retry_replay["exact_matches"] == 1

    # 8. Verify exact per-token node['mask'] excludes scaffold tokens & rejected-only submit_audit -> -1.0
    norm_masked = dr5._normalize_trace_row(
        {
            "id": "ep_mask_test",
            "traces": [
                {
                    "id": "tr_mask_test",
                    "task": {"data": {"seed": 4005, "split": "train", "difficulty": "messy_compound"}},
                    "rewards": {"compliance_reward": {"value": 1.0, "weight": 1.0}},
                    "nodes": [
                        {
                            "parent": None,
                            "sampled": False,
                            "token_ids": [10, 11],
                            "mask": [False, False],
                            "message": {"role": "user", "content": "hi"},
                        },
                        {
                            "parent": 0,
                            "sampled": True,
                            "token_ids": [12, 13, 14, 15],
                            "mask": [False, False, True, True],
                            "message": {
                                "role": "assistant",
                                "content": "ok",
                                "tool_calls": [
                                    {
                                        "id": "c1",
                                        "type": "function",
                                        "function": {
                                            "name": "submit_audit",
                                            "arguments": json.dumps({"overall_verdict": "BAD_ENUM"}),
                                        },
                                    }
                                ],
                            },
                        },
                        {
                            "parent": 1,
                            "sampled": False,
                            "token_ids": [16, 17],
                            "mask": [False, False],
                            "message": {
                                "role": "tool",
                                "tool_call_id": "c1",
                                "content": json.dumps({"submitted": False, "error": "schema invalid"}),
                            },
                        },
                    ],
                }
            ],
        }
    )
    assert norm_masked["seed"] == 4005
    assert norm_masked["reward"] == 1.0
    assert norm_masked["token_ids"] == [10, 11, 12, 13, 14, 15, 16, 17]
    assert norm_masked["assistant_mask"] == [False, False, False, False, True, True, False, False]
    assert dr5._extract_submitted_audit_from_trace(norm_masked) is None

    norm_rejected = dict(norm_masked, reward=-1.0)
    rej_replay = dr5.replay_verify_rollout_rewards([norm_rejected], num_rollouts=1, rule_engine=engine)
    assert rej_replay["passed"] is True
    assert rej_replay["exact_matches"] == 1

    # 9. Verify stage_all_traces_gzip exports ALL traces and splits cleanly when over max_part_bytes
    stage_dir = tmp_path / "staged_upload"
    staged_single = dr5.stage_all_traces_gzip(stream_dir, stage_dir)
    assert staged_single["total_traces"] == 20
    assert len(staged_single["files"]) == 1
    assert Path(staged_single["files"][0]["path"]).name == "traces_all.jsonl.gz"
    assert len(dr5.load_trace_records(Path(staged_single["files"][0]["path"]))) == 20

    staged_split = dr5.stage_all_traces_gzip(stream_dir, stage_dir, max_part_bytes=100)
    assert staged_split["total_traces"] == 20
    assert len(staged_split["files"]) >= 2
    assert sum(f["rows"] for f in staged_split["files"]) == 20

    # Launcher safety checks: saved_step1_broadcast snapshot + /dev/shm staging & run dir
    assert "saved_step1_broadcast" in launcher_text
    assert "STEP1_SNAP_PID" in launcher_text
    assert "/dev/shm/phase_d_runs" in launcher_text
    assert "ninja-build" in launcher_text


def test_cosmreg_toolset_advertises_exact_env_tool_definitions() -> None:
    """Regression test: CosmRegToolset MCP list_tools() must match env.get_tool_definitions() verbatim."""
    import asyncio
    import importlib.util
    import sys
    import types
    from dataclasses import dataclass
    from typing import Generic, TypeVar

    from pydantic import BaseModel

    repo_root = Path(__file__).resolve().parents[1]
    toolset_file = repo_root / "environments" / "cosmreg_gym" / "cosmreg_gym" / "toolset.py"

    # Use real verifiers.v1 + mcp.types when installed; fall back to minimal stubs in base venv.
    injected: list[str] = []
    try:
        import verifiers.v1  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        _CT = TypeVar("_CT")
        _ST = TypeVar("_ST")

        class _StubTaskData(BaseModel):
            pass

        class _StubState(BaseModel):
            pass

        class _StubToolsetConfig(BaseModel):
            pass

        class _BaseToolset(Generic[_CT, _ST]):
            def __init__(self, config: Any) -> None:
                self.config = config
                self._state: Any = None

            @property
            def state(self) -> Any:
                return self._state

            def _with_state(self, fn: Any) -> Any:
                return fn

        vf_pkg = types.ModuleType("verifiers")
        vf_v1 = types.ModuleType("verifiers.v1")
        vf_v1.TaskData = _StubTaskData  # type: ignore[attr-defined]
        vf_v1.State = _StubState  # type: ignore[attr-defined]
        vf_v1.ToolsetConfig = _StubToolsetConfig  # type: ignore[attr-defined]
        vf_v1.Toolset = _BaseToolset  # type: ignore[attr-defined]
        vf_pkg.v1 = vf_v1  # type: ignore[attr-defined]
        sys.modules["verifiers"] = vf_pkg
        sys.modules["verifiers.v1"] = vf_v1
        injected.extend(["verifiers", "verifiers.v1"])

    try:
        import mcp.types  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        @dataclass
        class _StubTool:
            name: str
            description: str | None = None
            input_schema: dict[str, Any] | None = None

        @dataclass
        class _StubTextContent:
            type: str
            text: str

        @dataclass
        class _StubCallToolResult:
            content: list[Any]
            is_error: bool = False

        mcp_pkg = types.ModuleType("mcp")
        mcp_types = types.ModuleType("mcp.types")
        mcp_types.Tool = _StubTool  # type: ignore[attr-defined]
        mcp_types.TextContent = _StubTextContent  # type: ignore[attr-defined]
        mcp_types.CallToolResult = _StubCallToolResult  # type: ignore[attr-defined]
        mcp_pkg.types = mcp_types  # type: ignore[attr-defined]
        sys.modules["mcp"] = mcp_pkg
        sys.modules["mcp.types"] = mcp_types
        injected.extend(["mcp", "mcp.types"])

    try:
        spec = importlib.util.spec_from_file_location("_test_cosmreg_toolset_mod", toolset_file)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        injected.append(spec.name)
        spec.loader.exec_module(mod)

        data = mod.CosmRegTaskData(
            suite="procedural",
            seed=4000,
            split="train",
            difficulty="messy_compound",
            regulation_mode="raw_statute",
            max_schema_retries=1,
            max_turns=28,
            max_tool_calls=55,
        )
        toolset = mod.CosmRegToolset(sys.modules["verifiers.v1"].ToolsetConfig())
        if hasattr(toolset, "_state"):
            toolset._state = mod.CosmRegState()

        class _FakeMCPServer:
            list_tools: Any = None
            call_tool: Any = None

        fake_mcp = _FakeMCPServer()
        asyncio.run(toolset.setup_task(data))
        toolset.register(fake_mcp)
        assert fake_mcp.list_tools is not None
        assert fake_mcp.call_tool is not None

        mcp_tools = asyncio.run(fake_mcp.list_tools())
        advertised = [
            {
                "name": t.name,
                "description": t.description or "",
                "parameters": t.input_schema,
            }
            for t in mcp_tools
        ]
        env, _, _, _ = mod.build_episode_env(data)
        expected = env.get_tool_definitions()
        assert advertised == expected

        # Confirm submit_audit keeps its full detailed schema (not stripped to ~1,178 chars)
        submit_spec = next(t for t in advertised if t["name"] == "submit_audit")
        submit_json = json.dumps(submit_spec)
        assert len(submit_json) >= 3500
        assert "Violation" in submit_json
        assert "INSUFFICIENT_EVIDENCE" in submit_json
        assert "rule_id" in submit_json
    finally:
        for mod_name in injected:
            sys.modules.pop(mod_name, None)


def test_compound_missing_blocker_accepted_target_tokens_v_lot() -> None:
    """Verify compound.py:685 sets accepted_target_tokens=[v_lot] and verifier accepts alt phrasing with v_lot while rejecting missing/wrong lots."""
    from cosmreg.harness import _build_oracle_audit
    from cosmreg.schemas import MissingDocumentItem, Verdict
    from cosmreg.verifier import DeterministicVerifier

    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(
        rule_engine=engine, default_difficulty="messy_compound", default_split="val"
    )
    verifier = DeterministicVerifier(rule_engine=engine)

    # Seed 100000 is a messy_compound missing fragrance_allergen_cert scenario
    sc = gen.generate(seed=100000, difficulty="messy_compound", split="val")
    gt = engine.evaluate(sc.resolved_state)
    assert gt.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE
    assert len(gt.expected_missing_documents) == 1
    exp = gt.expected_missing_documents[0]
    v_lot = exp.canonical_target.split(" LOT ")[-1].strip()
    mat_name = exp.canonical_target.split(" LOT ")[0].strip()
    assert exp.accepted_target_tokens == [v_lot]

    oracle = _build_oracle_audit(sc, engine)
    # 1. Alternate phrasing containing the exact active lot ID -> PASS
    alt_phrase = oracle.model_copy(
        update={
            "missing_blocking_documents": [
                MissingDocumentItem(
                    doc_type=exp.doc_type,
                    jurisdiction=exp.jurisdiction,
                    target_substance_or_lot=f"{v_lot} ({mat_name})",
                    blocking_reason=exp.blocking_reason,
                )
            ]
        }
    )
    assert verifier.verify(sc, alt_phrase).passed is True

    # 2. Omitting the lot ID -> still strictly FAILS
    no_lot = oracle.model_copy(
        update={
            "missing_blocking_documents": [
                MissingDocumentItem(
                    doc_type=exp.doc_type,
                    jurisdiction=exp.jurisdiction,
                    target_substance_or_lot=f"{mat_name} (MAT-8583, RCV-4691)",
                    blocking_reason=exp.blocking_reason,
                )
            ]
        }
    )
    assert verifier.verify(sc, no_lot).passed is False

    # 3. Naming a different/expired lot -> still strictly FAILS
    wrong_lot = oracle.model_copy(
        update={
            "missing_blocking_documents": [
                MissingDocumentItem(
                    doc_type=exp.doc_type,
                    jurisdiction=exp.jurisdiction,
                    target_substance_or_lot=f"{mat_name} (VL-26-999Z)",
                    blocking_reason=exp.blocking_reason,
                )
            ]
        }
    )
    assert verifier.verify(sc, wrong_lot).passed is False


def test_phase_d_pilot30_toml_parity_and_v025_benchmark_version() -> None:
    """Verify benchmark version is 0.2.5 and rl_grpo_qwen3_5_9b.toml matches dryrun5 except max_steps & run.name."""
    import copy
    import tomllib

    import cosmreg

    repo_root = Path(__file__).resolve().parents[1]
    assert cosmreg.__version__ == "0.2.5"
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.2.5"

    dry5 = tomllib.loads(
        (repo_root / "configs" / "stage3" / "rl_grpo_qwen3_5_9b_dryrun5.toml").read_text(
            encoding="utf-8"
        )
    )
    pilot30 = tomllib.loads(
        (repo_root / "configs" / "stage3" / "rl_grpo_qwen3_5_9b.toml").read_text(encoding="utf-8")
    )

    assert pilot30["max_steps"] == 30
    assert dry5["max_steps"] == 5
    assert pilot30["run"]["name"] == "cosmreg-v025-grpo-qwen35-9b-lora-pilot30"
    assert pilot30["orchestrator"]["batch_size"] == 32
    assert pilot30["orchestrator"]["train"]["group_size"] == 8
    assert pilot30["orchestrator"]["max_staleness"] == 1
    assert pilot30["orchestrator"]["concurrency"]["max_inflight"] == 64
    assert abs(float(pilot30["trainer"]["optim"]["lr"]) - 2e-5) < 1e-12
    assert pilot30["trainer"]["model"]["compile"] == "None"
    assert pilot30["ckpt"] == {"interval": 1, "keep_last": 1}

    # Normalize the only 2 allowed differences (max_steps & run.name) and assert byte-for-byte TOML dict identity
    dry5_norm = copy.deepcopy(dry5)
    pilot30_norm = copy.deepcopy(pilot30)
    dry5_norm["max_steps"] = pilot30_norm["max_steps"] = None
    dry5_norm["run"]["name"] = pilot30_norm["run"]["name"] = None
    assert pilot30_norm == dry5_norm


def test_phase_d_pilot30_adapter_persistence_all_three_save_paths(tmp_path: Path) -> None:
    """Exercise ALL THREE real launcher adapter save paths (live watcher, watchdog, crash) on fake RAM run dirs."""
    import hashlib
    import os
    import subprocess
    import time

    repo_root = Path(__file__).resolve().parents[1]
    launcher = repo_root / "scripts" / "runpod_phase_d_grpo_dryrun5.sh"
    helper = repo_root / "scripts" / "persist_grpo_adapters.py"

    # Syntax check both launchers
    for sh_path in (launcher, repo_root / "scripts" / "runpod_phase_d_pilot_eval.sh"):
        res = subprocess.run(["bash", "-n", str(sh_path)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, f"bash -n failed on {sh_path}: {res.stderr}"

    def _write_fake_broadcast(run_dir: Path, step: int, payload: bytes, finished: bool = True) -> dict[str, str]:
        bdir = run_dir / "broadcasts" / f"step_{step}"
        bdir.mkdir(parents=True, exist_ok=True)
        model_p = bdir / "adapter_model.safetensors"
        cfg_p = bdir / "adapter_config.json"
        model_p.write_bytes(payload)
        cfg_bytes = json.dumps({"r": 32, "lora_alpha": 64.0, "step": step}).encode("utf-8")
        cfg_p.write_bytes(cfg_bytes)
        if finished:
            (bdir / ".finished").write_text("", encoding="utf-8")
        return {
            "model_sha": hashlib.sha256(payload).hexdigest(),
            "model_len": str(len(payload)),
            "cfg_sha": hashlib.sha256(cfg_bytes).hexdigest(),
        }

    def _write_fake_18gb_checkpoint(run_dir: Path, step: int) -> None:
        ck = run_dir / "checkpoints" / f"step_{step}" / "trainer"
        ck.mkdir(parents=True, exist_ok=True)
        (ck / "model.distcp").write_bytes(b"FAKE_18GB_DCP_DO_NOT_COPY" * 64)
        (ck / "mapping.json").write_text('{"tensors": {}}', encoding="utf-8")

    def _make_fake_runpodctl(bin_dir: Path, stop_log: Path) -> None:
        bin_dir.mkdir(parents=True, exist_ok=True)
        rpc = bin_dir / "runpodctl"
        rpc.write_text(
            f"#!/usr/bin/env bash\necho \"$@\" >> '{stop_log}'\nexit 0\n",
            encoding="utf-8",
        )
        rpc.chmod(0o755)

    # -----------------------------------------------------------------------
    # PATH 1: Live watcher saves steps 10, 20, 30 immediately upon .finished
    #         (even as older broadcasts are pruned like WeightSender._clean)
    #         and NEVER copies checkpoints/.
    # -----------------------------------------------------------------------
    p1_root = tmp_path / "path1_live"
    p1_ws = p1_root / "workspace"
    p1_ram = p1_root / "shm_runs"
    p1_run = p1_ram / "cosmreg-v025-grpo-qwen35-9b-lora-pilot30"
    p1_adapters = p1_ws / "adapters" / "cosmreg-v025-grpo-qwen35-9b-lora-pilot30"
    p1_ws.mkdir(parents=True)
    p1_run.mkdir(parents=True)

    env1 = os.environ.copy()
    env1.update(
        {
            "RUN_MODE": "pilot30",
            "WORKSPACE_ROOT": str(p1_ws),
            "RUN_ROOT_OVERRIDE": str(p1_ram),
            "ADAPTER_SAVE_DIR": str(p1_adapters),
            "ADAPTER_POLL_INTERVAL_S": "0.05",
            "AUTO_STOP_POD": "0",
            "RUNPOD_PHASE_D_LIB_ONLY": "1",
        }
    )
    watcher_proc = subprocess.Popen(
        [
            "bash",
            "-c",
            f"source '{launcher}'; start_adapter_watcher; wait \"$ADAPTER_WATCH_PID\"",
        ],
        env=env1,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    expected_hashes: dict[int, dict[str, str]] = {}
    try:
        for step in (1, 9, 10, 11, 12, 20, 21, 22, 30):
            payload = f"ADAPTER_BYTES_STEP_{step}_".encode() * 128
            h = _write_fake_broadcast(p1_run, step, payload, finished=True)
            _write_fake_18gb_checkpoint(p1_run, step)
            if step in (10, 20, 30):
                expected_hashes[step] = h
                # Wait until watcher persists & verifies this step, then prune it from RAM like prime-rl
                deadline = time.monotonic() + 10.0
                while not (p1_adapters / f"step_{step}" / "adapter_checksums.json").is_file():
                    assert time.monotonic() < deadline, f"Watcher timed out saving step_{step}"
                    time.sleep(0.05)
                if step in (10, 20):
                    import shutil

                    shutil.rmtree(p1_run / "broadcasts" / f"step_{step}")
        out1, err1 = watcher_proc.communicate(timeout=10)
        assert watcher_proc.returncode == 0, f"Live watcher failed: {out1}\n{err1}"
    finally:
        if watcher_proc.poll() is None:
            watcher_proc.kill()

    ver1 = subprocess.run(
        ["python3", str(helper), "verify", "--dest-dir", str(p1_adapters), "--required-steps", "10,20,30"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver1.returncode == 0, f"Adapter verify failed: {ver1.stdout}\n{ver1.stderr}"
    ver1_json = json.loads(ver1.stdout)
    assert ver1_json["passed"] is True
    assert ver1_json["verified_steps"] == [10, 20, 30]
    for step in (10, 20, 30):
        saved_m = p1_adapters / f"step_{step}" / "adapter_model.safetensors"
        assert hashlib.sha256(saved_m.read_bytes()).hexdigest() == expected_hashes[step]["model_sha"]
        assert str(saved_m.stat().st_size) == expected_hashes[step]["model_len"]
    # Non-target steps NOT copied; zero checkpoints copied anywhere under workspace
    assert not (p1_adapters / "step_9").exists()
    assert not (p1_adapters / "step_21").exists()
    assert not list(p1_ws.rglob("*.distcp")), "18 GB DCP checkpoint leaked into /workspace!"
    assert not list(p1_ws.rglob("checkpoints")), "checkpoints/ dir leaked into /workspace!"

    # Negative check: flipping 1 byte in step_20 fails SHA-256 verification loudly
    corrupt_p = p1_adapters / "step_20" / "adapter_model.safetensors"
    orig_bytes = corrupt_p.read_bytes()
    corrupt_p.write_bytes(bytes([orig_bytes[0] ^ 0xFF]) + orig_bytes[1:])
    ver_bad = subprocess.run(
        ["python3", str(helper), "verify", "--dest-dir", str(p1_adapters), "--required-steps", "10,20,30"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_bad.returncode != 0
    assert "sha256 mismatch" in ver_bad.stdout

    # -----------------------------------------------------------------------
    # PATH 2: Real watchdog path kills hung foreground command, saves newest
    #         adapter (step_17) to /workspace, skips 18 GB checkpoints, and
    #         calls runpodctl stop pod itself.
    # -----------------------------------------------------------------------
    p2_root = tmp_path / "path2_watchdog"
    p2_ws = p2_root / "workspace"
    p2_ram = p2_root / "shm_runs"
    p2_run = p2_ram / "cosmreg-v025-grpo-qwen35-9b-lora-pilot30"
    p2_adapters = p2_ws / "adapters" / "cosmreg-v025-grpo-qwen35-9b-lora-pilot30"
    p2_upload = p2_ws / "phase_d_pilot30_upload"
    p2_bin = p2_root / "fake_bin"
    p2_stops = p2_root / "stops.log"
    p2_ws.mkdir(parents=True)
    (p2_run / "logs" / "attempt_1").mkdir(parents=True)
    (p2_run / "monitors" / "file").mkdir(parents=True)
    (p2_run / "logs" / "attempt_1" / "trainer.log").write_text("Step 17 | 2m 10s |\n", encoding="utf-8")
    (p2_run / "monitors" / "file" / "metrics.jsonl").write_text('{"step": 17, "time/step": 130.0}\n', encoding="utf-8")
    _write_fake_broadcast(p2_run, 10, b"STEP10_WD" * 64, finished=True)
    h17 = _write_fake_broadcast(p2_run, 17, b"STEP17_NEWEST_WD" * 96, finished=True)
    _write_fake_18gb_checkpoint(p2_run, 17)
    _make_fake_runpodctl(p2_bin, p2_stops)

    env2 = os.environ.copy()
    env2.update(
        {
            "PATH": f"{p2_bin}:{env2.get('PATH', '')}",
            "RUN_MODE": "pilot30",
            "WORKSPACE_ROOT": str(p2_ws),
            "RUN_ROOT_OVERRIDE": str(p2_ram),
            "ADAPTER_SAVE_DIR": str(p2_adapters),
            "UPLOAD_DIR": str(p2_upload),
            "MAX_RUNTIME_SECONDS": "2",
            "STEP1_START_DEADLINE_SECONDS": "0",
            "WATCHDOG_KILL_GRACE_SECONDS": "1",
            "AUTO_STOP_POD": "1",
            "RUNPOD_POD_ID": "fake-pod-wd",
            "RUNPOD_PHASE_D_LIB_ONLY": "1",
        }
    )
    wd_res = subprocess.run(
        [
            "bash",
            "-c",
            f"source '{launcher}'; start_watchdog; sleep 60",
        ],
        env=env2,
        capture_output=True,
        text=True,
        timeout=20,
        start_new_session=True,
        check=False,
    )
    assert wd_res.returncode != 0
    # Wait briefly for watchdog tail to finish writing manifest & stopping pod
    deadline = time.monotonic() + 8.0
    while not p2_stops.is_file() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert p2_stops.is_file() and "stop pod fake-pod-wd" in p2_stops.read_text(encoding="utf-8")
    ver2 = subprocess.run(
        ["python3", str(helper), "verify", "--dest-dir", str(p2_adapters), "--required-steps", "10,17"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver2.returncode == 0, f"Watchdog adapter verify failed: {ver2.stdout}\n{ver2.stderr}"
    saved17 = p2_adapters / "step_17" / "adapter_model.safetensors"
    assert hashlib.sha256(saved17.read_bytes()).hexdigest() == h17["model_sha"]
    assert json.loads((p2_adapters / "step_17" / "adapter_checksums.json").read_text())["trigger"] == "watchdog"
    assert (p2_upload / "adapter_manifest.json").is_file()
    assert (p2_upload / "metrics.jsonl.gz").is_file()
    assert (p2_upload / "timings.json").is_file()
    assert not list(p2_ws.rglob("*.distcp")), "Watchdog leaked 18 GB DCP checkpoint into /workspace!"

    # -----------------------------------------------------------------------
    # PATH 3: Real crash path (`trap cleanup EXIT` on non-zero exit) saves
    #         newest adapter (step_23) to /workspace, skips 18 GB checkpoints,
    #         and stops pod cleanly.
    # -----------------------------------------------------------------------
    p3_root = tmp_path / "path3_crash"
    p3_ws = p3_root / "workspace"
    p3_ram = p3_root / "shm_runs"
    p3_run = p3_ram / "cosmreg-v025-grpo-qwen35-9b-lora-pilot30"
    p3_adapters = p3_ws / "adapters" / "cosmreg-v025-grpo-qwen35-9b-lora-pilot30"
    p3_upload = p3_ws / "phase_d_pilot30_upload"
    p3_bin = p3_root / "fake_bin"
    p3_stops = p3_root / "stops.log"
    p3_ws.mkdir(parents=True)
    (p3_run / "logs" / "attempt_1").mkdir(parents=True)
    (p3_run / "monitors" / "file").mkdir(parents=True)
    (p3_run / "logs" / "attempt_1" / "trainer.log").write_text("Step 23 | 2m 05s |\n", encoding="utf-8")
    (p3_run / "monitors" / "file" / "metrics.jsonl").write_text('{"step": 23, "time/step": 125.0}\n', encoding="utf-8")
    _write_fake_broadcast(p3_run, 10, b"STEP10_CRASH" * 64, finished=True)
    h23 = _write_fake_broadcast(p3_run, 23, b"STEP23_NEWEST_CRASH" * 96, finished=True)
    _write_fake_18gb_checkpoint(p3_run, 23)
    _make_fake_runpodctl(p3_bin, p3_stops)

    env3 = os.environ.copy()
    env3.update(
        {
            "PATH": f"{p3_bin}:{env3.get('PATH', '')}",
            "RUN_MODE": "pilot30",
            "WORKSPACE_ROOT": str(p3_ws),
            "RUN_ROOT_OVERRIDE": str(p3_ram),
            "ADAPTER_SAVE_DIR": str(p3_adapters),
            "UPLOAD_DIR": str(p3_upload),
            "ADAPTER_POLL_INTERVAL_S": "0.05",
            "AUTO_STOP_POD": "1",
            "RUNPOD_POD_ID": "fake-pod-crash",
            "RUNPOD_PHASE_D_LIB_ONLY": "1",
        }
    )
    crash_res = subprocess.run(
        [
            "bash",
            "-c",
            f"source '{launcher}'; trap cleanup EXIT; start_adapter_watcher; sleep 0.2; exit 42",
        ],
        env=env3,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert crash_res.returncode == 42
    assert p3_stops.is_file() and "stop pod fake-pod-crash" in p3_stops.read_text(encoding="utf-8")
    ver3 = subprocess.run(
        ["python3", str(helper), "verify", "--dest-dir", str(p3_adapters), "--required-steps", "10,23"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver3.returncode == 0, f"Crash adapter verify failed: {ver3.stdout}\n{ver3.stderr}"
    saved23 = p3_adapters / "step_23" / "adapter_model.safetensors"
    assert hashlib.sha256(saved23.read_bytes()).hexdigest() == h23["model_sha"]
    assert json.loads((p3_adapters / "step_23" / "adapter_checksums.json").read_text())["trigger"] == "crash"
    assert (p3_upload / "adapter_manifest.json").is_file()
    assert (p3_upload / "metrics.jsonl.gz").is_file()
    assert not list(p3_ws.rglob("*.distcp")), "Crash cleanup leaked 18 GB DCP checkpoint into /workspace!"


def test_phase_d_pilot_eval_dual_strict_and_fixed_report_and_launcher(tmp_path: Path) -> None:
    """Verify dual strict (v0.2.4) & fixed (v0.2.5) paired reporting, seed 5000-5199 disjointness, and enable_lora eval script."""
    import eval_phase_d_pilot_report as pilot_rep

    from cosmreg.harness import _build_oracle_audit
    from cosmreg.schemas import MissingDocumentItem, Verdict

    # 1. Seed 5000..5199 disjointness check passes and rejects overlaps
    dj = pilot_rep.assert_pilot_eval_train_seeds_disjoint(range(5000, 5200))
    assert dj["count"] == 200 and dj["min_seed"] == 5000 and dj["max_seed"] == 5199
    with pytest.raises(ValueError, match="rl_train_4000_4999"):
        pilot_rep.assert_pilot_eval_train_seeds_disjoint([4999, 5000])
    with pytest.raises(ValueError, match="ood_test_200000_plus"):
        pilot_rep.assert_pilot_eval_train_seeds_disjoint([5000, 200000])

    # 2. Verify strict vs fixed diverged scoring on an alt-phrased missing-doc seed (seed 100000) + decoy + NC
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine, default_difficulty="messy_compound", default_split="val")

    # Find 1 missing-doc seed (100000), 1 decoy seed, and 1 NC seed
    sc_ie = gen.generate(seed=100000, difficulty="messy_compound", split="val")
    sc_decoy = next(
        s
        for seed in range(100001, 100050)
        if engine.evaluate((s := gen.generate(seed=seed, difficulty="messy_compound", split="val")).resolved_state).overall_verdict
        == Verdict.COMPLIANT
    )
    sc_nc = next(
        s
        for seed in range(100001, 100050)
        if engine.evaluate((s := gen.generate(seed=seed, difficulty="messy_compound", split="val")).resolved_state).overall_verdict
        == Verdict.NON_COMPLIANT
    )
    seed_decoy = int(sc_decoy.scenario_id.split("-")[-1])
    seed_nc = int(sc_nc.scenario_id.split("-")[-1])

    def _row(seed: int, sc: Any, audit_dict: dict[str, Any]) -> dict[str, Any]:
        return {
            "seed": seed,
            "rollout_idx": 0,
            "scenario_id": sc.scenario_id,
            "trajectory_metrics": {"submitted": True, "trajectory_penalty": 0.0},
            "turn_metadata": [{"reasoning": "step-by-step audit"}],
            "tool_history": [{"tool_name": "submit_audit", "arguments": audit_dict, "result": {"submitted": True}}],
        }

    # Build alt-phrased IE submission containing v_lot (fails strict v0.2.4, passes fixed v0.2.5)
    gt_ie = engine.evaluate(sc_ie.resolved_state)
    exp_ie = gt_ie.expected_missing_documents[0]
    v_lot = exp_ie.canonical_target.split(" LOT ")[-1].strip()
    mat = exp_ie.canonical_target.split(" LOT ")[0].strip()
    alt_ie = _build_oracle_audit(sc_ie, engine).model_copy(
        update={
            "missing_blocking_documents": [
                MissingDocumentItem(
                    doc_type=exp_ie.doc_type,
                    jurisdiction=exp_ie.jurisdiction,
                    target_substance_or_lot=f"{v_lot} ({mat})",
                    blocking_reason=exp_ie.blocking_reason,
                )
            ]
        }
    )
    oracle_decoy = _build_oracle_audit(sc_decoy, engine)
    oracle_nc = _build_oracle_audit(sc_nc, engine)
    wrong_nc = oracle_nc.model_copy(update={"overall_verdict": Verdict.COMPLIANT, "violations": []})

    base_payload = {
        "scenarios": [
            _row(100000, sc_ie, alt_ie.model_dump(mode="json")),
            _row(seed_decoy, sc_decoy, oracle_decoy.model_dump(mode="json")),
            _row(seed_nc, sc_nc, wrong_nc.model_dump(mode="json")),
        ]
    }
    cand_payload = {
        "scenarios": [
            _row(100000, sc_ie, alt_ie.model_dump(mode="json")),
            _row(seed_decoy, sc_decoy, oracle_decoy.model_dump(mode="json")),
            _row(seed_nc, sc_nc, oracle_nc.model_dump(mode="json")),
        ]
    }
    compared = pilot_rep.compare_split_strict_and_fixed(
        base_payload, cand_payload, split="val", n_bootstrap=500, engine=engine
    )
    # Strict: base passes 0/2 real (alt_ie fails strict + wrong_nc fails), cand passes 1/2 real (oracle_nc)
    assert compared["strict"]["base"]["real_violation"]["passed"] == 0
    assert compared["strict"]["candidate"]["real_violation"]["passed"] == 1
    # Fixed: base passes 1/2 real (alt_ie passes fixed!), cand passes 2/2 real
    assert compared["fixed"]["base"]["real_violation"]["passed"] == 1
    assert compared["fixed"]["candidate"]["real_violation"]["passed"] == 2
    assert compared["strict"]["gates"]["decoy_within_5pp_guardrail"] is True
    assert compared["fixed"]["gates"]["submission_ge_97pct_guardrail"] is True

    md = pilot_rep.render_pilot_report_markdown(
        {
            "benchmark_version": "0.2.5",
            "splits": {"val_100000_100119": compared},
        }
    )
    assert "| **strict** |" in md and "| **fixed** |" in md
    assert "MISSING_DOC_ABSTENTION (strict)" in md and "MISSING_DOC_ABSTENTION (fixed)" in md

    # 3. Verify eval runner script enforces vLLM enable_lora (no merge), seeds 5000..5199, val, and zero ood_test
    eval_sh = (Path(__file__).resolve().parents[1] / "scripts" / "runpod_phase_d_pilot_eval.sh").read_text(
        encoding="utf-8"
    )
    assert "--enable-lora" in eval_sh
    assert "--lora-modules" in eval_sh
    assert "merge_and_verify_lora" not in eval_sh
    assert '"train" 5000 200' in eval_sh
    assert '"val" 100000 120' in eval_sh
    assert "eval_phase_d_pilot_report.py" in eval_sh
    assert "--split ood_test" not in eval_sh


def test_phase_e_find_json_pipefail_fix(tmp_path: Path) -> None:
    """Verify _find_json in BOTH pilot and Phase E eval scripts succeeds under set -euo pipefail when only .json exists."""
    repo_root = Path(__file__).resolve().parents[1]
    for rel_script in (
        "scripts/runpod_phase_d_pilot_eval.sh",
        "scripts/runpod_phase_e_ood_eval.sh",
    ):
        script_text = (repo_root / rel_script).read_text(encoding="utf-8")
        m = re.search(r"_find_json\(\)\s*\{.*?\n\}", script_text, flags=re.DOTALL)
        assert m is not None, f"_find_json() not found in {rel_script}"
        fn_def = m.group(0)
        assert "head -n 1 || true" in fn_def, f"Missing `|| true` pipefail fix in {rel_script}"

        # Case 1: ONLY .json exists (no .json.gz) — this previously crashed under set -euo pipefail with exit 2
        d_only_json = tmp_path / f"{Path(rel_script).stem}_only_json"
        d_only_json.mkdir()
        f_json = d_only_json / "gate3_val_result.json"
        f_json.write_text("{}\n", encoding="utf-8")
        res1 = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f"{fn_def}\nout=$(_find_json '{d_only_json}')\nprintf '%s' \"$out\""],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res1.returncode == 0, f"{rel_script} _find_json failed on .json-only dir: {res1.stderr}"
        assert res1.stdout == str(f_json)

        # Case 2: ONLY .json.gz exists
        d_only_gz = tmp_path / f"{Path(rel_script).stem}_only_gz"
        d_only_gz.mkdir()
        f_gz = d_only_gz / "gate3_val_result.json.gz"
        f_gz.write_bytes(b"gz")
        res2 = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f"{fn_def}\nout=$(_find_json '{d_only_gz}')\nprintf '%s' \"$out\""],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res2.returncode == 0, f"{rel_script} _find_json failed on .json.gz-only dir: {res2.stderr}"
        assert res2.stdout == str(f_gz)

        # Case 3: BOTH exist -> returns a valid match cleanly with exit 0
        d_both = tmp_path / f"{Path(rel_script).stem}_both"
        d_both.mkdir()
        f_both_json = d_both / "a.json"
        f_both_json.write_text("{}\n", encoding="utf-8")
        f_both_gz = d_both / "a.json.gz"
        f_both_gz.write_bytes(b"gz")
        res3 = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f"{fn_def}\nout=$(_find_json '{d_both}')\nprintf '%s' \"$out\""],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res3.returncode == 0
        assert res3.stdout in {str(f_both_gz), str(f_both_json)}

        # Case 4: empty dir -> exit 0, empty string (no unhandled ls exit 2)
        d_empty = tmp_path / f"{Path(rel_script).stem}_empty"
        d_empty.mkdir()
        res4 = subprocess.run(
            ["bash", "-euo", "pipefail", "-c", f"{fn_def}\nout=$(_find_json '{d_empty}')\nprintf '%s' \"$out\""],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res4.returncode == 0
        assert res4.stdout == ""


def test_phase_e_ood_report_format_and_no_pass_fail_gate(tmp_path: Path) -> None:
    """Verify report-only Phase E report structure (strict+fixed, 3 models, paired CIs, 4 OOD families, NO gate) using val seeds only."""
    import eval_phase_e_ood_report as ood_rep

    from cosmreg.generator.splits import ALL_OOD_FAMILIES, OOD_HOLDOUT_RULE_IDS
    from cosmreg.harness import _build_oracle_audit
    from cosmreg.schemas import MissingDocumentItem, Verdict

    # Static OOD family rule mapping covers the exact 5 OOD holdout rule IDs across all 4 families
    assert tuple(ood_rep.OOD_FAMILY_RULE_IDS.keys()) == ALL_OOD_FAMILIES
    mapped_rules = {rid for rids in ood_rep.OOD_FAMILY_RULE_IDS.values() for rid in rids}
    assert mapped_rules == set(OOD_HOLDOUT_RULE_IDS)

    # Use ONLY val seeds (never ood_test!) to verify 3-model scoring, paired CIs, and report-only rendering
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine, default_difficulty="messy_compound", default_split="val")
    verifier = DeterministicVerifier(engine)

    sc_ie = gen.generate(seed=100000, difficulty="messy_compound", split="val")
    sc_decoy = next(
        s
        for seed in range(100001, 100050)
        if engine.evaluate((s := gen.generate(seed=seed, difficulty="messy_compound", split="val")).resolved_state).overall_verdict
        == Verdict.COMPLIANT
    )
    sc_nc = next(
        s
        for seed in range(100001, 100050)
        if engine.evaluate((s := gen.generate(seed=seed, difficulty="messy_compound", split="val")).resolved_state).overall_verdict
        == Verdict.NON_COMPLIANT
    )
    seed_decoy = int(sc_decoy.scenario_id.split("-")[-1])
    seed_nc = int(sc_nc.scenario_id.split("-")[-1])

    gt_ie = engine.evaluate(sc_ie.resolved_state)
    exp_ie = gt_ie.expected_missing_documents[0]
    v_lot = exp_ie.canonical_target.split(" LOT ")[-1].strip()
    mat = exp_ie.canonical_target.split(" LOT ")[0].strip()

    oracle_ie = _build_oracle_audit(sc_ie, engine)
    alt_ie = oracle_ie.model_copy(
        update={
            "missing_blocking_documents": [
                MissingDocumentItem(
                    doc_type=exp_ie.doc_type,
                    jurisdiction=exp_ie.jurisdiction,
                    target_substance_or_lot=f"{v_lot} ({mat})",
                    blocking_reason=exp_ie.blocking_reason,
                )
            ]
        }
    )
    oracle_decoy = _build_oracle_audit(sc_decoy, engine)
    oracle_nc = _build_oracle_audit(sc_nc, engine)
    wrong_nc = oracle_nc.model_copy(update={"overall_verdict": Verdict.COMPLIANT, "violations": []})

    def _make_row(seed: int, sc: Any, audit: Any) -> dict[str, Any]:
        vr = verifier.verify(sc, audit)
        return {
            "seed": seed,
            "rollout_idx": 0,
            "scenario_id": sc.scenario_id,
            "trajectory_metrics": {"submitted": True, "trajectory_penalty": 0.0, "turns_used": 7, "tool_calls_used": 20},
            "turn_metadata": [{"reasoning": "audit reasoning"}],
            "usage": {"output_tokens": 1200},
            "verification": vr.model_dump(mode="json"),
            "tool_history": [{"tool_name": "submit_audit", "arguments": audit.model_dump(mode="json"), "result": {"submitted": True}}],
        }

    def _payload(model_name: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "benchmark_version": "0.2.5",
            "git_commit": "0aa1718",
            "git_dirty": False,
            "eval_config": {"model": model_name, "vllm_version": "0.35.0", "chat_template_sha256": "a4aee8af"},
            "scenarios": rows,
        }

    # base fails both real seeds; v3 passes alt_ie (fixed only) + wrong_nc fails; grpo passes all 3 (strict & fixed)
    base_p = _payload("Qwen/Qwen3.5-9B", [_make_row(100000, sc_ie, wrong_nc), _make_row(seed_decoy, sc_decoy, oracle_decoy), _make_row(seed_nc, sc_nc, wrong_nc)])
    v3_p = _payload("sft_v3_step160", [_make_row(100000, sc_ie, alt_ie), _make_row(seed_decoy, sc_decoy, oracle_decoy), _make_row(seed_nc, sc_nc, wrong_nc)])
    grpo_p = _payload("grpo_step30", [_make_row(100000, sc_ie, oracle_ie), _make_row(seed_decoy, sc_decoy, oracle_decoy), _make_row(seed_nc, sc_nc, oracle_nc)])

    rep = ood_rep.build_phase_e_ood_report(
        base_payload=base_p,
        v3_payload=v3_p,
        grpo_payload=grpo_p,
        split="val",
        base_model_revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        n_bootstrap=400,
        engine=engine,
    )
    assert rep["report_only"] is True
    assert rep["has_pass_fail_gate"] is False
    assert "all_gates_passed" not in rep
    assert "gates" not in rep["strict"] and "gates" not in rep["fixed"]
    assert rep["strict"]["models"]["base"]["real_violation"]["passed"] == 0
    assert rep["strict"]["models"]["sft_v3_step160"]["real_violation"]["passed"] == 0
    assert rep["fixed"]["models"]["sft_v3_step160"]["real_violation"]["passed"] == 1
    assert rep["strict"]["models"]["grpo_step30"]["real_violation"]["passed"] == 2
    assert rep["fixed"]["models"]["grpo_step30"]["real_violation"]["passed"] == 2
    for mode in ("strict", "fixed"):
        assert set(rep[mode]["paired_comparisons"].keys()) == {"grpo_vs_v3", "v3_vs_base", "grpo_vs_base"}
        for mkey in ("base", "sft_v3_step160", "grpo_step30"):
            assert set(rep[mode]["models"][mkey]["per_ood_family"].keys()) == set(ALL_OOD_FAMILIES)

    md = ood_rep.render_phase_e_ood_markdown(rep)
    assert "REPORT-ONLY" in md and "No Pass/Fail Gate" in md
    assert "| Gate |" not in md and "**PASS**" not in md and "**FAIL**" not in md
    assert "**GRPO step 30 vs. SFT v3**" in md
    assert "**SFT v3 vs. Base Qwen3.5-9B**" in md
    for fam in ALL_OOD_FAMILIES:
        assert f"`{fam}`" in md

    # Verify stage_trajectory_under_10mb single-file and auto-sharding (< 10 MB upload cap) round-trip cleanly
    src_json = tmp_path / "base_val_raw.json"
    src_json.write_text(json.dumps(base_p), encoding="utf-8")
    up_single = tmp_path / "up_single"
    staged_single = ood_rep.stage_trajectory_under_10mb(src_json, up_single, "base_val_k1", max_bytes=9_500_000)
    assert len(staged_single) == 1
    assert Path(staged_single[0]["path"]).name == "base_val_k1.json.gz"
    assert ood_rep.load_trajectory_payloads([Path(staged_single[0]["path"])])["scenarios"] == base_p["scenarios"]

    # Force auto-sharding below single gzip size so 3 scenarios split into >= 2 parts and round-trip identically
    single_sz = int(staged_single[0]["bytes"])
    up_sharded = tmp_path / "up_sharded"
    staged_parts = ood_rep.stage_trajectory_under_10mb(
        src_json, up_sharded, "base_val_k1", max_bytes=max(1, single_sz - 1)
    )
    assert len(staged_parts) >= 2
    assert all("_part" in Path(p["path"]).name for p in staged_parts)
    reconstructed = ood_rep.load_trajectory_payloads([Path(p["path"]) for p in staged_parts])
    assert reconstructed["scenarios"] == base_p["scenarios"]


def _build_fake_phase_e_harness(
    tmp_path: Path,
    *,
    hf_port: int,
    vllm_port: int,
    fake_delay_s: float = 0.0,
) -> dict[str, Any]:
    """Create an isolated $0 local test fixture for scripts/runpod_phase_e_ood_eval.sh."""
    repo_root = Path(__file__).resolve().parents[1]
    ws = tmp_path / "workspace"
    ws.mkdir()
    fake_bin = tmp_path / "fake_bin"
    fake_bin.mkdir()
    stop_log = tmp_path / "runpodctl_stops.log"
    server_log = tmp_path / "server_lifecycle.jsonl"

    # 1. Fake nvidia-smi (H100 80GB, driver 595, CUDA 13.2)
    fake_nv = fake_bin / "nvidia-smi"
    fake_nv.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"--query-gpu=index,name,driver_version,memory.total\"* ]]; then\n"
        "  echo '0, NVIDIA H100 80GB HBM3, 595.112.07, 81559 MiB'\n"
        "elif [[ \"$*\" == *\"--query-gpu=driver_version\"* ]]; then\n"
        "  echo '595.112.07'\n"
        "else\n"
        "  echo '| NVIDIA-SMI 595.112.07   Driver Version: 595.112.07   CUDA Version: 13.2 |'\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_nv.chmod(0o755)

    # 2. Fake runpodctl recording pod stop calls
    fake_rp = fake_bin / "runpodctl"
    fake_rp.write_text(
        f"#!/usr/bin/env bash\n"
        f"echo \"$*\" >> '{stop_log}'\n"
        f"echo \"pod \\\"$3\\\" stopped\"\n",
        encoding="utf-8",
    )
    fake_rp.chmod(0o755)

    # 3. Local bare git remote containing current working-tree scripts so git ls-remote/clone/checkout run for real
    remote_repo = tmp_path / "remote_cosmreg.git"
    seed_work = tmp_path / "seed_work"
    seed_work.mkdir()
    for rel in (
        ".gitignore",
        "pyproject.toml",
        "scripts/eval_stage3_checkpoint.py",
        "scripts/eval_phase_d_pilot_report.py",
        "scripts/eval_phase_e_ood_report.py",
        "scripts/compare_checkpoints.py",
        "scripts/persist_grpo_adapters.py",
        "scripts/runpod_phase_e_ood_eval.sh",
    ):
        dst = seed_work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(repo_root / rel, dst)
    shutil.copytree(repo_root / "src", seed_work / "src")
    shutil.copytree(repo_root / "data", seed_work / "data")
    subprocess.run(["git", "init", "-b", "stage3-phase34"], cwd=seed_work, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@local"], cwd=seed_work, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=seed_work, check=True)
    subprocess.run(["git", "add", "."], cwd=seed_work, check=True)
    subprocess.run(["git", "commit", "-m", "fixture"], cwd=seed_work, check=True, capture_output=True)
    commit_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=seed_work, text=True).strip()
    subprocess.run(["git", "clone", "--bare", str(seed_work), str(remote_repo)], check=True, capture_output=True)

    # 4. Fake merged v3 model dir + valid merge_parity_report.json
    model_dir = ws / "merged" / "sft_v3_step160_bf16"
    model_dir.mkdir(parents=True)
    (model_dir / "model.safetensors.index.json").write_text('{"weight_map": {}}\n', encoding="utf-8")
    (model_dir / "merge_parity_report.json").write_text(
        json.dumps({"parity_gate": {"passed": True, "merged_val_loss": 0.0021}}) + "\n",
        encoding="utf-8",
    )

    # 5. Fake GRPO step_30 LoRA adapter + real SHA-256 + adapter_manifest.json
    adapter_root = ws / "adapters" / "cosmreg-v025-grpo-qwen35-9b-lora-pilot30"
    step30_dir = adapter_root / "step_30"
    step30_dir.mkdir(parents=True)
    adapter_bytes = b"FAKE_GRPO_STEP30_SAFETENSORS_BYTES_0123456789" * 64
    cfg_bytes = b'{"peft_type": "LORA", "r": 32, "lora_alpha": 64.0}\n'
    (step30_dir / "adapter_model.safetensors").write_bytes(adapter_bytes)
    (step30_dir / "adapter_config.json").write_bytes(cfg_bytes)
    adapter_sha = hashlib.sha256(adapter_bytes).hexdigest()
    cfg_sha = hashlib.sha256(cfg_bytes).hexdigest()
    manifest = {
        "schema_version": 1,
        "dest_dir": str(adapter_root),
        "newest_saved_step": 30,
        "adapters": {
            "30": {
                "step": 30,
                "verified": True,
                "files": {
                    "adapter_model.safetensors": {"bytes": len(adapter_bytes), "sha256": adapter_sha, "verified": True},
                    "adapter_config.json": {"bytes": len(cfg_bytes), "sha256": cfg_sha, "verified": True},
                },
            }
        },
    }
    (adapter_root / "adapter_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    # 6. Fake vLLM venv (python returns vllm==0.35.0 & expected chat_template SHA; vllm launches real OpenAI HTTP server)
    vllm_venv = tmp_path / "fake_vllm_venv"
    vllm_bin = vllm_venv / "bin"
    vllm_bin.mkdir(parents=True)

    fake_vllm_server_py = tmp_path / "fake_vllm_server.py"
    fake_vllm_server_py.write_text(
        "import json, os, signal, sys, time\n"
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "port = 8000\n"
        "served = []\n"
        "revision = None\n"
        "tok_revision = None\n"
        "enable_lora = '--enable-lora' in args\n"
        "i = 0\n"
        "while i < len(args):\n"
        "    if args[i] == '--port': port = int(args[i+1]); i += 2\n"
        "    elif args[i] == '--served-model-name': served.append(args[i+1]); i += 2\n"
        "    elif args[i] == '--lora-modules':\n"
        "        for spec in args[i+1].split():\n"
        "            served.append(spec.split('=', 1)[0])\n"
        "        i += 2\n"
        "    elif args[i] == '--revision': revision = args[i+1]; i += 2\n"
        "    elif args[i] == '--tokenizer-revision': tok_revision = args[i+1]; i += 2\n"
        "    else: i += 1\n"
        "log_path = Path(os.environ['FAKE_SERVER_LIFECYCLE_LOG'])\n"
        "delay_s = float(os.environ.get('FAKE_SERVER_DELAY_S', '0.0'))\n"
        "def _rec(ev):\n"
        "    with log_path.open('a', encoding='utf-8') as fh:\n"
        "        fh.write(json.dumps({'event': ev, 'pid': os.getpid(), 'served': served, 'enable_lora': enable_lora, 'revision': revision, 'tokenizer_revision': tok_revision, 'args': args}) + '\\n')\n"
        "_rec('start')\n"
        "class H(BaseHTTPRequestHandler):\n"
        "    def log_message(self, fmt, *a): pass\n"
        "    def do_GET(self):\n"
        "        if self.path == '/v1/models':\n"
        "            body = json.dumps({'object': 'list', 'data': [{'id': m, 'object': 'model'} for m in served]}).encode()\n"
        "            self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)\n"
        "        else:\n"
        "            self.send_response(404); self.end_headers()\n"
        "    def do_POST(self):\n"
        "        if delay_s > 0:\n"
        "            time.sleep(delay_s)\n"
        "        n = int(self.headers.get('Content-Length', '0'))\n"
        "        req = json.loads(self.rfile.read(n).decode('utf-8'))\n"
        "        model = req.get('model', '')\n"
        "        verdict = 'COMPLIANT'\n"
        "        if 'grpo' in model:\n"
        "            verdict = 'COMPLIANT'\n"
        "        elif 'v3' in model:\n"
        "            verdict = 'COMPLIANT'\n"
        "        audit = {\n"
        "            'overall_verdict': verdict,\n"
        "            'eu_market_verdict': verdict,\n"
        "            'us_market_verdict': verdict,\n"
        "            'violations': [],\n"
        "            'missing_blocking_documents': [],\n"
        "            'resolved_ingredients': [],\n"
        "            'summary': f'Fake audit from {model}',\n"
        "        }\n"
        "        resp = {\n"
        "            'id': 'chatcmpl-fake',\n"
        "            'object': 'chat.completion',\n"
        "            'model': model,\n"
        "            'choices': [{'index': 0, 'finish_reason': 'tool_calls', 'message': {\n"
        "                'role': 'assistant', 'content': None, 'reasoning_content': f'Auditing with {model}.',\n"
        "                'tool_calls': [{'id': 'call_0', 'type': 'function', 'function': {'name': 'submit_audit', 'arguments': json.dumps(audit)}}],\n"
        "            }}],\n"
        "            'usage': {'prompt_tokens': 100, 'completion_tokens': 40, 'total_tokens': 140},\n"
        "        }\n"
        "        body = json.dumps(resp).encode()\n"
        "        self.send_response(200); self.send_header('Content-Type', 'application/json'); self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)\n"
        "srv = ThreadingHTTPServer(('127.0.0.1', port), H)\n"
        "def _stop(signum, frame):\n"
        "    _rec('stop')\n"
        "    os._exit(0)\n"
        "signal.signal(signal.SIGTERM, _stop)\n"
        "signal.signal(signal.SIGINT, _stop)\n"
        "srv.serve_forever()\n",
        encoding="utf-8",
    )

    fake_vllm_py = vllm_bin / "python"
    fake_vllm_py.write_text(
        "#!/usr/bin/env bash\n"
        "if [[ \"$*\" == *\"vllm.__version__\"* ]]; then\n"
        "  echo '0.35.0'\n"
        "elif [[ \"$*\" == *\"chat_template\"* ]]; then\n"
        "  echo 'a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715'\n"
        "else\n"
        f"  exec '{sys.executable}' \"$@\"\n"
        "fi\n",
        encoding="utf-8",
    )
    fake_vllm_py.chmod(0o755)

    fake_vllm_cli = vllm_bin / "vllm"
    fake_vllm_cli.write_text(
        f"#!/usr/bin/env bash\nexec '{sys.executable}' '{fake_vllm_server_py}' \"$@\"\n",
        encoding="utf-8",
    )
    fake_vllm_cli.chmod(0o755)

    env = os.environ.copy()
    for _tok_k in ("GITHUB_TOKEN", "GH_TOKEN", "HF_TOKEN"):
        env.pop(_tok_k, None)
    env.update(
        {
            "PATH": f"{fake_bin}:{env.get('PATH', '')}",
            "FAKE_SERVER_LIFECYCLE_LOG": str(server_log),
            "FAKE_SERVER_DELAY_S": str(fake_delay_s),
            "REPO_COMMIT": commit_sha,
            "COSMREG_REPO": f"file://{remote_repo}",
            "HF_PREFLIGHT_URL": f"http://127.0.0.1:{hf_port}/config.json",
            "WORKSPACE_ROOT": str(ws),
            "ROOT_DISK_PATH": str(tmp_path),
            "SHM_DISK_PATH": str(tmp_path / "shm"),
            "REPO_DIR": str(tmp_path / "checked_out_repo"),
            "VLLM_VENV": str(vllm_venv),
            "HF_HOME_OVERRIDE": str(tmp_path / "hf_cache"),
            "VLLM_PORT": str(vllm_port),
            "VLLM_LOG_1": str(tmp_path / "vllm1.log"),
            "VLLM_LOG_2": str(tmp_path / "vllm2.log"),
            "LOCK_FILE": str(tmp_path / "phase_e.lock"),
            "EXPECTED_ADAPTER_SHA256": adapter_sha,
            "EXPECTED_ADAPTER_BYTES": str(len(adapter_bytes)),
            "MIN_ROOT_FREE_GB": "1",
            "MIN_WORKSPACE_FREE_GB": "1",
            "MIN_SHM_FREE_GB": "1",
            "EVAL_SPLIT": "val",
            "EVAL_SEED_START": "100000",
            "EVAL_COUNT": "4",
            "ROLLOUTS": "2",
            "CONCURRENCY": "2",
            "N_BOOTSTRAP": "200",
            "SKIP_COSMREG_SYNC": "1",
            "EVAL_PYTHON": sys.executable,
            "VLLM_POLL_INTERVAL_S": "1",
            "VLLM_READY_TIMEOUT_S": "30",
            "WATCHDOG_KILL_GRACE_SECONDS": "1",
            "AUTO_STOP_POD": "1",
            "RUNPOD_POD_ID": "fake-phase-e-pod",
        }
    )
    (tmp_path / "shm").mkdir()

    return {
        "env": env,
        "ws": ws,
        "model_dir": model_dir,
        "step30_dir": step30_dir,
        "fake_bin": fake_bin,
        "stop_log": stop_log,
        "server_log": server_log,
        "upload_dir": ws / "phase_e_ood_test_upload",
        "out_root": ws / "results" / "stage3" / "phase_e_ood_test_eval",
    }


def _pick_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_phase_e_ood_runner_preflight_fast_fail_checks(tmp_path: Path) -> None:
    """Verify Phase E preflight fails in < 60s before any install when GitHub, HF, adapter SHA, model, GPU, or disk is bad."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    hf_port = _pick_free_port()

    class _HFHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/config.json":
                body = b'{"model_type": "qwen3_5"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/gh_user_401":
                self.send_response(401)
                self.end_headers()
            else:
                self.send_response(404)
                self.end_headers()

    hf_srv = ThreadingHTTPServer(("127.0.0.1", hf_port), _HFHandler)
    th = threading.Thread(target=hf_srv.serve_forever, daemon=True)
    th.start()

    try:
        script_path = Path(__file__).resolve().parents[1] / "scripts" / "runpod_phase_e_ood_eval.sh"
        fx = _build_fake_phase_e_harness(tmp_path, hf_port=hf_port, vllm_port=_pick_free_port())

        cases: list[tuple[str, dict[str, str], str]] = [
            ("bad_github_repo", {"COSMREG_REPO": f"file://{tmp_path / 'does_not_exist.git'}"}, "GitHub access check failed"),
            (
                "bad_github_token",
                {"GITHUB_TOKEN": "invalid_token_for_test", "GITHUB_AUTH_PREFLIGHT_URL": f"http://127.0.0.1:{hf_port}/gh_user_401"},
                "GitHub login/token check failed",
            ),
            ("bad_pinned_commit", {"REPO_COMMIT": "deadbeef" * 5}, "Pinned commit"),
            ("bad_hf", {"HF_PREFLIGHT_URL": f"http://127.0.0.1:{hf_port}/missing_revision"}, "Hugging Face base model revision"),
            ("bad_adapter_sha", {"EXPECTED_ADAPTER_SHA256": "0" * 64}, "Adapter SHA-256 mismatch"),
            ("bad_model_dir", {"MODEL_DIR": str(tmp_path / "missing_model")}, "Missing model.safetensors.index.json"),
            ("low_disk", {"MIN_ROOT_FREE_GB": "999999"}, "free"),
        ]
        for name, overrides, expected_err in cases:
            case_env = dict(fx["env"])
            case_env["AUTO_STOP_POD"] = "0"
            case_env["LOCK_FILE"] = str(tmp_path / f"lock_{name}.lock")
            case_env.update(overrides)
            t0 = time.monotonic()
            res = subprocess.run(
                ["bash", str(script_path)],
                env=case_env,
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            dt = time.monotonic() - t0
            assert res.returncode != 0, f"Preflight case {name} unexpectedly succeeded!"
            assert dt < 15.0, f"Preflight case {name} took too long ({dt:.1f}s >= 15s)!"
            assert expected_err in res.stderr, f"Case {name}: expected {expected_err!r} in stderr:\n{res.stderr}"
            assert not fx["server_log"].exists(), f"Case {name} launched a server despite preflight failure!"

        # Also verify missing GPU fails preflight fast
        bad_nv_bin = tmp_path / "bad_nv_bin"
        bad_nv_bin.mkdir()
        (bad_nv_bin / "nvidia-smi").write_text("#!/usr/bin/env bash\nexit 1\n", encoding="utf-8")
        (bad_nv_bin / "nvidia-smi").chmod(0o755)
        gpu_env = dict(fx["env"])
        gpu_env["AUTO_STOP_POD"] = "0"
        gpu_env["LOCK_FILE"] = str(tmp_path / "lock_bad_gpu.lock")
        gpu_env["PATH"] = f"{bad_nv_bin}:{gpu_env['PATH']}"
        res_gpu = subprocess.run(["bash", str(script_path)], env=gpu_env, capture_output=True, text=True, timeout=30, check=False)
        assert res_gpu.returncode != 0
        assert "No GPU detected" in res_gpu.stderr
    finally:
        hf_srv.shutdown()
        hf_srv.server_close()


def test_phase_e_ood_runner_full_e2e_and_timecap_watchdog_with_fake_server(tmp_path: Path) -> None:
    """Prove Phase E runner locally at $0 with fake OpenAI server on val seeds (NEVER ood_test):
    (A) Full 3-model two-server run (v3 + GRPO LoRA on Server 1, base last on Server 2, report-only output, <10 MB uploads, auto-stop)
    (B) Time-cap watchdog run (kills server + eval, preserves resumable .checkpoint.jsonl + partial_progress.json, calls runpodctl stop pod).
    """
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    hf_port = _pick_free_port()

    class _HFHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *a: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path == "/config.json":
                body = b'{"model_type": "qwen3_5"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    hf_srv = ThreadingHTTPServer(("127.0.0.1", hf_port), _HFHandler)
    th = threading.Thread(target=hf_srv.serve_forever, daemon=True)
    th.start()

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "runpod_phase_e_ood_eval.sh"

    try:
        # --- (A) Full E2E 3-model two-server run on val seeds 100000..100003 (k=2, NEVER ood_test) ---
        full_dir = tmp_path / "full_run"
        full_dir.mkdir()
        fx_full = _build_fake_phase_e_harness(full_dir, hf_port=hf_port, vllm_port=_pick_free_port(), fake_delay_s=0.0)
        fx_full["env"]["MAX_RUNTIME_SECONDS"] = "180"

        res_full = subprocess.run(
            ["bash", str(script_path)],
            env=fx_full["env"],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert res_full.returncode == 0, f"Full E2E fake run failed:\nSTDOUT:\n{res_full.stdout}\nSTDERR:\n{res_full.stderr}"

        # Assert two-server lifecycle: Server 1 (v3 + GRPO LoRA, unmerged) FIRST, stopped, then Server 2 (base @ pinned revision) LAST
        events = [json.loads(ln) for ln in fx_full["server_log"].read_text(encoding="utf-8").splitlines() if ln.strip()]
        starts = [e for e in events if e["event"] == "start"]
        assert len(starts) == 2, f"Expected exactly 2 server launches, got {events}"
        assert starts[0]["enable_lora"] is True
        assert set(starts[0]["served"]) == {"sft_v3_step160", "grpo_step30"}
        assert starts[1]["enable_lora"] is False
        assert starts[1]["served"] == ["Qwen/Qwen3.5-9B"]
        assert starts[1]["revision"] == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
        assert starts[1]["tokenizer_revision"] == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"

        # Assert report-only outputs, exact replay, no pass/fail gate, all < 10 MB, zero ood_test seeds
        up = fx_full["upload_dir"]
        rep_json = json.loads((up / "ood_test_report_only.json").read_text(encoding="utf-8"))
        rep_md = (up / "ood_test_report_only.md").read_text(encoding="utf-8")
        assert rep_json["report_only"] is True
        assert rep_json["has_pass_fail_gate"] is False
        assert rep_json["split"] == "val"
        assert rep_json["seeds"] == {"count": 4, "min_seed": 100000, "max_seed": 100003}
        assert "REPORT-ONLY" in rep_md and "| Gate |" not in rep_md
        for mkey in ("base", "sft_v3_step160", "grpo_step30"):
            m = rep_json["fixed"]["models"][mkey]
            assert m["rollouts"] == 8
            assert m["stored_replay_reward_matches"] == 8
            assert m["stored_replay_pass_matches"] == 8

        expected_uploads = {
            "ood_test_report_only.json",
            "ood_test_report_only.md",
            "v3_val_k2.json.gz",
            "grpo_step30_val_k2.json.gz",
            "base_val_k2.json.gz",
            "vllm_server1_v3_grpo.log.gz",
            "vllm_server2_base.log.gz",
            "partial_progress.json",
        }
        actual_uploads = {p.name for p in up.iterdir() if p.is_file()}
        assert expected_uploads.issubset(actual_uploads), f"Missing uploads: {expected_uploads - actual_uploads}"
        for p in up.iterdir():
            if p.is_file():
                assert p.stat().st_size < 10_000_000, f"Upload file {p.name} >= 10 MB!"
        for gz_name in ("v3_val_k2.json.gz", "grpo_step30_val_k2.json.gz", "base_val_k2.json.gz"):
            with gzip.open(up / gz_name, "rt", encoding="utf-8") as gz_fh:
                payload = json.loads(gz_fh.read())
            assert all(100000 <= int(r["seed"]) <= 100003 for r in payload["scenarios"])

        assert "stop pod fake-phase-e-pod" in fx_full["stop_log"].read_text(encoding="utf-8")

        # --- (B) Time-cap watchdog run (kills hung/slow eval, preserves resumable .checkpoint.jsonl, calls runpodctl stop pod) ---
        wd_dir = tmp_path / "watchdog_run"
        wd_dir.mkdir()
        fx_wd = _build_fake_phase_e_harness(wd_dir, hf_port=hf_port, vllm_port=_pick_free_port(), fake_delay_s=1.2)
        fx_wd["env"]["MAX_RUNTIME_SECONDS"] = "7"
        fx_wd["env"]["RUNPOD_POD_ID"] = "fake-phase-e-watchdog"
        fx_wd["env"]["EVAL_COUNT"] = "6"
        fx_wd["env"]["ROLLOUTS"] = "2"
        fx_wd["env"]["CONCURRENCY"] = "1"

        t_wd0 = time.monotonic()
        res_wd = subprocess.run(
            ["bash", str(script_path)],
            env=fx_wd["env"],
            capture_output=True,
            text=True,
            start_new_session=True,
            timeout=45,
            check=False,
        )
        wd_elapsed = time.monotonic() - t_wd0
        assert res_wd.returncode != 0, "Watchdog run should terminate non-zero on timeout!"
        assert wd_elapsed < 25.0, f"Watchdog failed to interrupt slow eval promptly ({wd_elapsed:.1f}s)!"
        assert fx_wd["stop_log"].is_file() and "stop pod fake-phase-e-watchdog" in fx_wd["stop_log"].read_text(encoding="utf-8")

        # Resumable partial .checkpoint.jsonl MUST be preserved on workspace along with partial_progress.json
        ckpt_files = list((fx_wd["out_root"] / "v3_ood_k4").glob("*.checkpoint.jsonl"))
        assert ckpt_files, f"Expected resumable .checkpoint.jsonl preserved under {fx_wd['out_root'] / 'v3_ood_k4'}"
        saved_lines = [ln for ln in ckpt_files[0].read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(saved_lines) >= 1, "Expected at least 1 completed rollout saved in .checkpoint.jsonl before timeout!"

        partial_json = json.loads((fx_wd["upload_dir"] / "partial_progress.json").read_text(encoding="utf-8"))
        assert partial_json["models"]["v3_ood_k4"]["checkpoint_rollouts_saved"] >= 1
        assert (fx_wd["upload_dir"] / "vllm_server1_v3_grpo.log.gz").is_file()
    finally:
        hf_srv.shutdown()
        hf_srv.server_close()


