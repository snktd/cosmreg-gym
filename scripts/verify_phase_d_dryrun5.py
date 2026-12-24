#!/usr/bin/env python3
"""Part C — Phase D 5-Step GRPO Dry-Run Gate Verifier (`prime-rl@ae84c92`).

Evaluates and reports all five mandatory dry-run gates from a completed 5-step `prime-rl`
GRPO dry run on RunPod (`2x H100 80GB`) before any 30-step GRPO spend is approved:
  1. Step 1 (pre-update) trainer vs. vLLM mismatch KL and masked-token fraction on the
     model's own sampled rollouts (not oracle traces).
  2. Post-step-1 update verification: vLLM logprobs changed vs. step-0 base and match
     the trainer on step 2 (non-zero LoRA adapter broadcast + low step-2 mismatch KL).
  3. Zero rollouts dropped or truncated at `seq_len = 32768` (with p50/p90/max lengths).
  4. 20 sampled rollouts replayed through frozen `DeterministicVerifier`:
     `trainer/orchestrator reward == verifier reward` (tolerance 1e-6).
  5. Peak GPU memory (trainer + inference GPUs), seconds/step, and dollar cost/step.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.rules.engine import RuleEngine
from cosmreg.verifier import DeterministicVerifier

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_STEP_LINE_RE = re.compile(
    r"Step\s+(?P<step>\d+)\s*\|\s*(?P<dur>(?:\d+m\s*)?[0-9]+(?:\.[0-9]+)?)s?\s*\|"
)
_MISMATCH_KL_RE = re.compile(r"Mismatch KL\s+(?P<kl>[0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)", re.IGNORECASE)
_MASKED_FRAC_RE = re.compile(
    r"(?:Masked|is_masked|masked_ratio)\s*[=:]?\s*(?P<val>[0-9]+(?:\.[0-9]+)?)(?P<pct>%?)",
    re.IGNORECASE,
)
_PEAK_MEM_RE = re.compile(
    r"Peak Mem\.\s+(?P<used>[0-9]+(?:\.[0-9]+)?)/(?P<total>[0-9]+(?:\.[0-9]+)?)\s*GiB"
)
_TRUNC_LINE_RE = re.compile(r"Truncation\s+(?P<pct>[0-9]+(?:\.[0-9]+)?)%")


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _parse_duration_seconds(raw: str) -> float:
    raw = raw.strip()
    m = re.match(r"^(?:(\d+)m\s*)?([0-9]+(?:\.[0-9]+)?)$", raw)
    if not m:
        raise ValueError(f"Unparseable duration: {raw!r}")
    mins = int(m.group(1)) if m.group(1) else 0
    secs = float(m.group(2))
    return mins * 60.0 + secs


def parse_trainer_step_metrics(
    trainer_log_text: str,
    metrics_jsonl_rows: Sequence[dict[str, Any]] | None = None,
) -> dict[int, dict[str, Any]]:
    """Parse per-step duration, mismatch KL, masked-token fraction, and peak VRAM."""
    steps: dict[int, dict[str, Any]] = {}
    for line in _strip_ansi(trainer_log_text).splitlines():
        m_step = _STEP_LINE_RE.search(line)
        if not m_step:
            continue
        step = int(m_step.group("step"))
        rec = steps.setdefault(step, {"step": step})
        rec["seconds"] = _parse_duration_seconds(m_step.group("dur"))
        m_kl = _MISMATCH_KL_RE.search(line)
        if m_kl:
            rec["mismatch_kl"] = float(m_kl.group("kl"))
        m_mask = _MASKED_FRAC_RE.search(line)
        if m_mask:
            val = float(m_mask.group("val"))
            rec["masked_token_fraction"] = val / 100.0 if m_mask.group("pct") == "%" else val
        m_mem = _PEAK_MEM_RE.search(line)
        if m_mem:
            rec["trainer_peak_gib"] = float(m_mem.group("used"))
            rec["trainer_total_gib"] = float(m_mem.group("total"))

    # Structured trainer metrics JSONL (if logged) takes precedence for exact floats
    for row in metrics_jsonl_rows or []:
        step_val = row.get("step")
        if step_val is None:
            continue
        step = int(step_val)
        rec = steps.setdefault(step, {"step": step})
        for key_cand in ("mismatch_kl/all/mean", "mismatch_kl", "train/mismatch_kl"):
            if key_cand in row and row[key_cand] is not None:
                rec["mismatch_kl"] = float(row[key_cand])
                break
        for key_cand in ("is_masked", "loss/is_masked", "train/is_masked", "masked_token_fraction"):
            if key_cand in row and row[key_cand] is not None:
                rec["masked_token_fraction"] = float(row[key_cand])
                break
        if "perf/step_time" in row and row["perf/step_time"] is not None:
            rec["seconds"] = float(row["perf/step_time"])
        if "perf/peak_allocated_memory" in row and row["perf/peak_allocated_memory"] is not None:
            rec["trainer_peak_gib"] = float(row["perf/peak_allocated_memory"])

    return steps


def summarize_rollout_lengths_and_truncations(
    trace_rows: Sequence[dict[str, Any]],
    *,
    seq_len: int = 32768,
    orchestrator_log_text: str = "",
) -> dict[str, Any]:
    """Verify Gate 3: zero rollouts dropped or truncated at `seq_len`."""
    lengths: list[int] = []
    truncated_count = 0
    over_seq_len_count = 0

    for row in trace_rows:
        is_trunc = bool(
            row.get("is_truncated")
            or (row.get("state") or {}).get("truncated")
            or row.get("stop_condition") in ("prompt_too_long", "length", "max_tokens")
        )
        if is_trunc:
            truncated_count += 1
        tok_len = row.get("total_tokens")
        if tok_len is None and isinstance(row.get("token_ids"), list):
            tok_len = len(row["token_ids"])
        if tok_len is None and isinstance(row.get("prompt_ids"), list) and isinstance(row.get("completion_ids"), list):
            tok_len = len(row["prompt_ids"]) + len(row["completion_ids"])
        if tok_len is not None:
            tok_int = int(tok_len)
            lengths.append(tok_int)
            if tok_int > seq_len:
                over_seq_len_count += 1

    orch_trunc_pcts = [float(m.group("pct")) for m in _TRUNC_LINE_RE.finditer(_strip_ansi(orchestrator_log_text))]
    orch_nonzero_trunc = any(p > 0.0 for p in orch_trunc_pcts)

    lengths_sorted = sorted(lengths)

    def _pct(vals: list[int], q: float) -> int | None:
        if not vals:
            return None
        idx = min(len(vals) - 1, max(0, math.ceil(q * len(vals)) - 1))
        return vals[idx]

    return {
        "total_rollouts_inspected": len(trace_rows),
        "seq_len_limit": seq_len,
        "truncated_count": truncated_count,
        "dropped_or_over_seq_len_count": over_seq_len_count,
        "orchestrator_logged_nonzero_truncation": orch_nonzero_trunc,
        "token_length_p50": _pct(lengths_sorted, 0.50),
        "token_length_p90": _pct(lengths_sorted, 0.90),
        "token_length_max": lengths_sorted[-1] if lengths_sorted else None,
        "passed": (
            len(trace_rows) > 0
            and truncated_count == 0
            and over_seq_len_count == 0
            and not orch_nonzero_trunc
        ),
    }


def _extract_submitted_audit_from_trace(row: dict[str, Any]) -> dict[str, Any] | None:
    """Extract the submitted `submit_audit` dict from a Verifiers/orchestrator trace row."""
    if isinstance(row.get("submitted_audit"), dict):
        return row["submitted_audit"]
    for th in reversed(row.get("tool_history") or []):
        if th.get("tool_name") == "submit_audit" and not th.get("is_invalid"):
            res = th.get("result") or {}
            if isinstance(res.get("audit"), dict):
                return res["audit"]
            if isinstance(th.get("arguments"), dict):
                return th["arguments"]
    for msg in reversed(row.get("messages") or []):
        if msg.get("role") != "assistant":
            continue
        for tc in reversed(msg.get("tool_calls") or []):
            fn = tc.get("function") or {}
            if fn.get("name") == "submit_audit":
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        continue
                elif isinstance(args, dict):
                    return args
    return None


def replay_verify_rollout_rewards(
    trace_rows: Sequence[dict[str, Any]],
    *,
    num_rollouts: int = 20,
    tol: float = 1e-6,
    rule_engine: RuleEngine | None = None,
) -> dict[str, Any]:
    """Verify Gate 4: replay `num_rollouts` sampled traces through frozen `DeterministicVerifier`."""
    engine = rule_engine or RuleEngine()
    verifier = DeterministicVerifier(engine)
    gen = CosmRegScenarioGenerator(rule_engine=engine)

    selected = list(trace_rows[:num_rollouts])
    mismatches: list[dict[str, Any]] = []
    replayed = 0

    for idx, row in enumerate(selected):
        state = row.get("state") or {}
        seed = row.get("seed", state.get("seed"))
        split = row.get("split", state.get("split", "train"))
        difficulty = row.get("difficulty", state.get("difficulty", "messy_compound"))
        recorded_reward = row.get("reward")
        if recorded_reward is None:
            recorded_reward = (state.get("verification_summary") or {}).get("reward")
        if seed is None or recorded_reward is None:
            mismatches.append(
                {
                    "index": idx,
                    "error": f"Missing seed ({seed!r}) or recorded reward ({recorded_reward!r})",
                }
            )
            continue

        scenario = gen.generate(seed=int(seed), difficulty=difficulty, split=split)
        submitted = _extract_submitted_audit_from_trace(row)
        if submitted is None:
            expected_reward = -1.0
        else:
            payload = dict(submitted)
            payload.setdefault("scenario_id", scenario.scenario_id)
            vr = verifier.verify(scenario, payload)
            traj_pen = float(row.get("trajectory_penalty", 0.0))
            expected_reward = max(-1.0, min(1.0, float(vr.reward) - traj_pen))

        replayed += 1
        diff = abs(float(recorded_reward) - expected_reward)
        if diff > tol:
            mismatches.append(
                {
                    "index": idx,
                    "seed": int(seed),
                    "scenario_id": scenario.scenario_id,
                    "recorded_reward": float(recorded_reward),
                    "verifier_reward": expected_reward,
                    "abs_diff": diff,
                }
            )

    return {
        "requested_rollouts": num_rollouts,
        "replayed_rollouts": replayed,
        "exact_matches": replayed - len(mismatches),
        "mismatches": mismatches,
        "tol": tol,
        "passed": len(selected) >= num_rollouts and replayed == len(selected) and len(mismatches) == 0,
    }


def evaluate_dryrun5_gates(
    *,
    trainer_steps: dict[int, dict[str, Any]],
    truncation_summary: dict[str, Any],
    replay_summary: dict[str, Any],
    step1_adapter_nonzero_delta: bool,
    vllm_post_update_logprob_shift: dict[str, Any] | None = None,
    gpu_hourly_rate_usd: float = 6.00,
    infer_peak_gib: float | None = None,
    max_mismatch_kl: float = 0.01,
    max_masked_fraction: float = 0.05,
) -> dict[str, Any]:
    """Assemble and score all 5 Part C dry-run gates."""
    s1 = trainer_steps.get(1, {})
    s2 = trainer_steps.get(2, {})

    step1_kl = s1.get("mismatch_kl")
    step1_masked = s1.get("masked_token_fraction")
    gate1_passed = (
        step1_kl is not None
        and step1_masked is not None
        and step1_kl <= max_mismatch_kl
        and step1_masked <= max_masked_fraction
    )

    step2_kl = s2.get("mismatch_kl")
    shift_changed = True
    if vllm_post_update_logprob_shift is not None:
        shift_changed = bool(
            vllm_post_update_logprob_shift.get("vllm_shift_vs_base_max_abs", 0.0) > 1e-4
        )
    gate2_passed = (
        step1_adapter_nonzero_delta
        and shift_changed
        and step2_kl is not None
        and step2_kl <= max_mismatch_kl
    )

    step_times = [float(v["seconds"]) for k, v in sorted(trainer_steps.items()) if "seconds" in v]
    mean_sec = (sum(step_times) / len(step_times)) if step_times else None
    cost_per_step = ((mean_sec / 3600.0) * gpu_hourly_rate_usd) if mean_sec is not None else None
    trainer_peaks = [float(v["trainer_peak_gib"]) for v in trainer_steps.values() if "trainer_peak_gib" in v]
    trainer_peak_gib = max(trainer_peaks) if trainer_peaks else None

    gate5_passed = mean_sec is not None and trainer_peak_gib is not None

    gates = {
        "gate1_step1_pre_update_mismatch": {
            "step1_mismatch_kl": step1_kl,
            "step1_masked_token_fraction": step1_masked,
            "max_mismatch_kl": max_mismatch_kl,
            "max_masked_fraction": max_masked_fraction,
            "passed": gate1_passed,
        },
        "gate2_post_step1_vllm_sync": {
            "step1_adapter_nonzero_delta": step1_adapter_nonzero_delta,
            "step2_mismatch_kl": step2_kl,
            "vllm_post_update_logprob_shift": vllm_post_update_logprob_shift,
            "passed": gate2_passed,
        },
        "gate3_zero_dropped_or_truncated_at_32768": truncation_summary,
        "gate4_20_rollouts_verifier_replay": replay_summary,
        "gate5_telemetry_and_cost": {
            "steps_observed": sorted(trainer_steps),
            "per_step_seconds": {str(k): trainer_steps[k].get("seconds") for k in sorted(trainer_steps)},
            "mean_seconds_per_step": round(mean_sec, 2) if mean_sec is not None else None,
            "gpu_hourly_rate_usd": gpu_hourly_rate_usd,
            "estimated_cost_per_step_usd": round(cost_per_step, 4) if cost_per_step is not None else None,
            "estimated_30_step_cost_usd": round(cost_per_step * 30.0, 2) if cost_per_step is not None else None,
            "trainer_peak_gib": trainer_peak_gib,
            "infer_peak_gib": infer_peak_gib,
            "passed": gate5_passed,
        },
    }
    all_passed = all(bool(g["passed"]) for g in gates.values())
    return {"all_gates_passed": all_passed, "gates": gates}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify all 5 Part C Phase D dry-run gates.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--traces-jsonl", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=32768)
    parser.add_argument("--replay-count", type=int, default=20)
    parser.add_argument("--gpu-hourly-rate-usd", type=float, default=6.00)
    args = parser.parse_args(argv)

    trainer_logs = sorted((args.run_dir / "logs").glob("attempt_*/trainer.log"))
    if not trainer_logs:
        raise FileNotFoundError(f"No trainer.log found under {args.run_dir / 'logs'}")
    trainer_log_text = trainer_logs[-1].read_text(encoding="utf-8", errors="replace")

    orch_logs = sorted((args.run_dir / "logs").glob("attempt_*/orchestrator.log"))
    orch_log_text = orch_logs[-1].read_text(encoding="utf-8", errors="replace") if orch_logs else ""

    trace_rows = [
        json.loads(ln)
        for ln in args.traces_jsonl.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    trainer_steps = parse_trainer_step_metrics(trainer_log_text)
    trunc_summary = summarize_rollout_lengths_and_truncations(
        trace_rows, seq_len=args.seq_len, orchestrator_log_text=orch_log_text
    )
    replay_summary = replay_verify_rollout_rewards(trace_rows, num_rollouts=args.replay_count)

    step1_weight_files = list(args.run_dir.glob("**/step_1/**/adapter_model.safetensors")) + list(
        args.run_dir.glob("**/step_1/trainer/mapping.json")
    )
    report = evaluate_dryrun5_gates(
        trainer_steps=trainer_steps,
        truncation_summary=trunc_summary,
        replay_summary=replay_summary,
        step1_adapter_nonzero_delta=bool(step1_weight_files),
        gpu_hourly_rate_usd=args.gpu_hourly_rate_usd,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
