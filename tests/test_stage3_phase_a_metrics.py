"""Unit tests for Stage 3 Phase A tooling: A2 transcript logging + gzip, A3 honest metrics, and A4 do-nothing baseline."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from cosmreg.env import CosmRegEnv
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.harness import MultiTurnHarness, load_json_maybe_gzip, write_json_maybe_gzip
from cosmreg.metrics import (
    classify_termination_cause,
    compute_stage3_honest_metrics,
    extract_submitted_violation_count,
)
from cosmreg.rules.engine import RuleEngine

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
    assert alg == {"matched": 1, "missed": 1, "ground_truth": 2, "recall": 0.5, "false_positives": 2}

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

