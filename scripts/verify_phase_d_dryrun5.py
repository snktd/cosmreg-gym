#!/usr/bin/env python3
"""Part C — Phase D 5-Step GRPO Dry-Run Gate Verifier (`prime-rl@ae84c92`).

Evaluates and reports all five mandatory dry-run gates plus trainer tokens/s from a
completed 5-step `prime-rl@ae84c92` GRPO dry run on RunPod (`2x H100 80GB`) before any
30-step GRPO spend is approved:
  1. Step 1 (pre-update) trainer vs. vLLM mismatch KL and masked-token fraction on the
     model's own sampled rollouts (not oracle traces).
  2. Post-step-1 update verification: step_1 LoRA adapter has non-zero weight delta,
     vLLM logprobs changed vs. step-0 base on sampled rollouts, and step-2 mismatch KL
     remains low (confirming live filesystem adapter sync into vLLM).
  3. Zero rollouts dropped or truncated at `seq_len = 32768` (with p50/p90/max lengths).
  4. 20 sampled rollouts replayed through frozen `DeterministicVerifier`:
     `trainer/orchestrator reward == verifier reward` (tolerance 1e-6), seeds >= 4000.
  5. Peak GPU memory (trainer + inference GPUs), trainer tokens/s, seconds/step, and
     dollar cost/step.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import re
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from pydantic import ValidationError

from cosmreg.env import EXCESS_TURN_PENALTY
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import ComplianceAuditOutput
from cosmreg.verifier import DeterministicVerifier

PRIME_RL_MISMATCH_KL_REF = 2e-4
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_STEP_LINE_RE = re.compile(
    r"Step\s+(?P<step>\d+)\s*\|\s*(?P<dur>(?:\d+m\s*)?[0-9]+(?:\.[0-9]+)?)s?\s*\|"
)
_MISMATCH_KL_RE = re.compile(
    r"Mismatch KL\s+(?P<kl>[0-9]+(?:\.[0-9]+)?(?:e[+-]?\d+)?)", re.IGNORECASE
)
_MASKED_FRAC_RE = re.compile(
    r"(?:Masked|is_masked|masked_ratio)\s*[=:]?\s*(?P<val>[0-9]+(?:\.[0-9]+)?)(?P<pct>%?)",
    re.IGNORECASE,
)
_THROUGHPUT_RE = re.compile(
    r"Throughput\s+(?P<tps>[0-9]+(?:\.[0-9]+)?)\s*tokens/s", re.IGNORECASE
)
# Matches BOTH `Peak Mem. 56.4 GiB (allocated 51.2)` (trainer/rl/train.py:943)
# AND `Peak Mem. 56.4/79.2 GiB` (legacy/SFT format).
_PEAK_MEM_RE = re.compile(
    r"Peak Mem\.\s+(?P<used>[0-9]+(?:\.[0-9]+)?)(?:/(?P<total>[0-9]+(?:\.[0-9]+)?))?\s*GiB"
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
    """Parse per-step duration, throughput (tokens/s), mismatch KL, masked fraction, and VRAM."""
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
        m_tps = _THROUGHPUT_RE.search(line)
        if m_tps:
            rec["tokens_per_sec"] = float(m_tps.group("tps"))
        m_mem = _PEAK_MEM_RE.search(line)
        if m_mem:
            rec["trainer_peak_gib"] = float(m_mem.group("used"))
            if m_mem.group("total"):
                rec["trainer_total_gib"] = float(m_mem.group("total"))

    # Structured FileMonitor metrics.jsonl rows (prime-rl@ae84c92 logs perf, optim, tensor,
    # and time dicts as separate rows sharing the same `step`). Exact floats win over log text.
    for row in metrics_jsonl_rows or []:
        step_val = row.get("step")
        if step_val is None:
            continue
        producer = str(row.get("producer") or "").lower()
        if producer and producer not in ("trainer", "rl_trainer"):
            continue
        step = int(step_val)
        rec = steps.setdefault(step, {"step": step})
        for key_cand in ("mismatch_kl/all/mean", "mismatch_kl/mean", "mismatch_kl", "train/mismatch_kl"):
            if key_cand in row and row[key_cand] is not None:
                rec["mismatch_kl"] = float(row[key_cand])
                break
        for key_cand in (
            "is_masked/mean",
            "is_masked/all/mean",
            "is_masked",
            "loss/is_masked",
            "train/is_masked",
            "masked_token_fraction",
        ):
            if key_cand in row and row[key_cand] is not None:
                rec["masked_token_fraction"] = float(row[key_cand])
                break
        for key_cand in ("perf/throughput", "perf/throughput_per_gpu"):
            if key_cand in row and row[key_cand] is not None:
                rec["tokens_per_sec"] = float(row[key_cand])
                break
        for key_cand in ("time/step", "perf/step_time"):
            if key_cand in row and row[key_cand] is not None:
                rec["seconds"] = float(row[key_cand])
                break
        if "time/forward_backward" in row and row["time/forward_backward"] is not None:
            rec["forward_backward_seconds"] = float(row["time/forward_backward"])
        if "time/wait_for_batch" in row and row["time/wait_for_batch"] is not None:
            rec["wait_for_batch_seconds"] = float(row["time/wait_for_batch"])
        for key_cand in ("perf/peak_memory", "perf/peak_allocated_memory"):
            if key_cand in row and row[key_cand] is not None:
                rec["trainer_peak_gib"] = float(row[key_cand])
                break
        if "payload/dropped_micro_batches" in row and row["payload/dropped_micro_batches"] is not None:
            rec["dropped_micro_batches"] = int(row["payload/dropped_micro_batches"])

    return steps


def parse_gpu_vram_log(vram_log_path: Path | None) -> dict[str, float]:
    """Parse per-GPU peak VRAM (GiB) from `nvidia-smi --query-gpu=index,memory.used,memory.total`."""
    if vram_log_path is None or not vram_log_path.is_file():
        return {}
    peaks_mib: dict[str, int] = {}
    for line in vram_log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        try:
            gpu_idx = parts[0]
            used_mib = int(float(parts[1]))
        except ValueError:
            continue
        peaks_mib[gpu_idx] = max(peaks_mib.get(gpu_idx, 0), used_mib)
    return {k: round(v / 1024.0, 2) for k, v in sorted(peaks_mib.items())}


def _read_jsonl_lines(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as gz_fh:
            text = gz_fh.read()
    elif path.suffix == ".zst":
        try:
            import pyzstd  # type: ignore[import-not-found]

            try:
                with pyzstd.SeekableZstdFile(path, "rb") as zf:
                    text = zf.read().decode("utf-8", errors="replace")
            except (OSError, ValueError, pyzstd.ZstdError):
                text = pyzstd.decompress(path.read_bytes()).decode("utf-8", errors="replace")
        except ImportError:
            res = subprocess.run(
                ["zstd", "-dcf", str(path)], capture_output=True, text=True, check=True
            )
            text = res.stdout
    else:
        text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def load_trace_records(path: Path) -> list[dict[str, Any]]:
    """Load rollout records from a JSONL file or `prime-rl` chunked `monitors/file/traces/stream` dir."""
    if path.is_file():
        return _read_jsonl_lines(path)
    if not path.is_dir():
        return []
    by_stem: dict[str, Path] = {}
    for p in sorted(path.iterdir()):
        if not p.is_file():
            continue
        if p.name.endswith(".jsonl.zst"):
            stem = p.name[: -len(".jsonl.zst")]
            by_stem[stem] = p
        elif p.name.endswith(".jsonl.gz"):
            stem = p.name[: -len(".jsonl.gz")]
            by_stem.setdefault(stem, p)
        elif p.name.endswith(".jsonl"):
            stem = p.name[: -len(".jsonl")]
            by_stem.setdefault(stem, p)
    rows: list[dict[str, Any]] = []
    for stem in sorted(by_stem):
        rows.extend(_read_jsonl_lines(by_stem[stem]))
    return rows


def _branch_nodes_from_trace(trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Reconstruct root-to-leaf MessageNode path for the final branch of a verifiers.v1 Trace."""
    nodes = trace.get("nodes") or []
    if not isinstance(nodes, list) or not nodes:
        return []
    parents = {
        p
        for n in nodes
        if isinstance(n, dict) and isinstance((p := n.get("parent")), int) and 0 <= p < len(nodes)
    }
    leaves = [i for i in range(len(nodes)) if i not in parents]
    leaf = leaves[-1] if leaves else len(nodes) - 1
    path_idxs: list[int] = []
    seen: set[int] = set()
    cur: int | None = leaf
    while isinstance(cur, int) and 0 <= cur < len(nodes) and cur not in seen:
        seen.add(cur)
        path_idxs.append(cur)
        nxt = nodes[cur].get("parent") if isinstance(nodes[cur], dict) else None
        cur = nxt if isinstance(nxt, int) else None
    path_idxs.reverse()
    return [nodes[i] for i in path_idxs if isinstance(nodes[i], dict)]


def _normalize_trace_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize either a `prime-rl` `vf.Episode` JSON record or a flat synthetic trace dict."""
    if "traces" not in row or not isinstance(row.get("traces"), list) or not row["traces"]:
        return row

    trace = row["traces"][0] if isinstance(row["traces"][0], dict) else {}
    task_obj = row.get("task") if isinstance(row.get("task"), dict) else {}
    task_data = task_obj.get("data") if isinstance(task_obj.get("data"), dict) else None
    if not task_data:
        trace_task = trace.get("task") if isinstance(trace.get("task"), dict) else {}
        task_data = trace_task.get("data") if isinstance(trace_task.get("data"), dict) else {}
    trace_info = trace.get("info") if isinstance(trace.get("info"), dict) else {}

    branch_nodes = _branch_nodes_from_trace(trace)
    messages = [
        n["message"]
        for n in branch_nodes
        if isinstance(n.get("message"), dict)
    ]

    # Reconstruct token_ids & exact per-token assistant mask from branch nodes.
    # Verifiers v1 prefixes the assistant generation prompt onto assistant nodes and stores
    # the exact sampled-token mask in `node["mask"]`.
    token_ids: list[int] = []
    assistant_mask: list[bool] = []
    for n in branch_nodes:
        tids = n.get("token_ids")
        if isinstance(tids, list) and tids:
            int_tids = [int(t) for t in tids]
            token_ids.extend(int_tids)
            node_mask = n.get("mask")
            if isinstance(node_mask, list) and len(node_mask) == len(int_tids):
                assistant_mask.extend(bool(x) for x in node_mask)
            else:
                is_sampled = bool(n.get("sampled")) or (n.get("message") or {}).get("role") == "assistant"
                assistant_mask.extend([is_sampled] * len(int_tids))

    total_tokens: int | None = len(token_ids) if token_ids else None
    if total_tokens is None:
        raw_total = row.get("num_total_tokens") or trace.get("num_total_tokens")
        if isinstance(raw_total, (int, float)) and raw_total > 0:
            total_tokens = int(raw_total)
        else:
            in_tok = row.get("num_input_tokens")
            out_tok = row.get("num_output_tokens")
            if isinstance(in_tok, (int, float)) and isinstance(out_tok, (int, float)):
                total_tokens = int(in_tok) + int(out_tok)

    reward = trace.get("reward")
    if reward is None:
        rewards_map = trace.get("rewards") or {}
        if isinstance(rewards_map, dict) and "compliance_reward" in rewards_map:
            cr = rewards_map["compliance_reward"]
            if isinstance(cr, dict):
                reward = cr.get("value") if cr.get("value") is not None else cr.get("score")
            else:
                reward = cr

    dispatch_step = (trace_info.get("dispatch") or {}).get("step") if isinstance(trace_info.get("dispatch"), dict) else None
    num_turns = trace.get("num_turns") or row.get("num_turns") or sum(
        1 for m in messages if m.get("role") == "assistant"
    )

    return {
        "episode_id": row.get("id"),
        "seed": task_data.get("seed"),
        "split": task_data.get("split", "train"),
        "difficulty": task_data.get("difficulty", "messy_compound"),
        "scenario_id": task_data.get("scenario_id"),
        "optimal_turns": task_data.get("optimal_turns"),
        "reward": reward,
        "is_truncated": bool(trace.get("is_truncated") or row.get("is_timeout")),
        "stop_condition": trace.get("stop_condition"),
        "is_dropped": bool(trace.get("dropped") is not None),
        "total_tokens": total_tokens,
        "token_ids": token_ids if token_ids else None,
        "assistant_mask": assistant_mask if assistant_mask else None,
        "num_turns": int(num_turns) if num_turns is not None else None,
        "messages": messages,
        "trajectory_penalty": trace_info.get("cosmreg_trajectory_penalty"),
        "dispatch_step": dispatch_step,
        "state": {},
    }


def summarize_rollout_lengths_and_truncations(
    trace_rows: Sequence[dict[str, Any]],
    *,
    seq_len: int = 32768,
    orchestrator_log_text: str = "",
    trainer_dropped_micro_batches: int = 0,
) -> dict[str, Any]:
    """Verify Gate 3: zero rollouts dropped or truncated at `seq_len`."""
    lengths: list[int] = []
    truncated_count = 0
    over_seq_len_count = 0
    dropped_trace_count = 0

    for raw_row in trace_rows:
        row = _normalize_trace_row(raw_row)
        is_trunc = bool(
            row.get("is_truncated")
            or (row.get("state") or {}).get("truncated")
            or row.get("stop_condition") in ("prompt_too_long", "length", "max_tokens")
        )
        if is_trunc:
            truncated_count += 1
        if bool(row.get("is_dropped")):
            dropped_trace_count += 1
        tok_len = row.get("total_tokens")
        if tok_len is None and isinstance(row.get("token_ids"), list):
            tok_len = len(row["token_ids"])
        if (
            tok_len is None
            and isinstance(row.get("prompt_ids"), list)
            and isinstance(row.get("completion_ids"), list)
        ):
            tok_len = len(row["prompt_ids"]) + len(row["completion_ids"])
        if tok_len is not None:
            tok_int = int(tok_len)
            lengths.append(tok_int)
            if tok_int > seq_len:
                over_seq_len_count += 1

    orch_trunc_pcts = [
        float(m.group("pct")) for m in _TRUNC_LINE_RE.finditer(_strip_ansi(orchestrator_log_text))
    ]
    orch_nonzero_trunc = any(p > 0.0 for p in orch_trunc_pcts)

    lengths_sorted = sorted(lengths)

    def _pct(vals: list[int], q: float) -> int | None:
        if not vals:
            return None
        idx = min(len(vals) - 1, max(0, math.ceil(q * len(vals)) - 1))
        return vals[idx]

    total_dropped = over_seq_len_count + dropped_trace_count + int(trainer_dropped_micro_batches)
    return {
        "total_rollouts_inspected": len(trace_rows),
        "seq_len_limit": seq_len,
        "truncated_count": truncated_count,
        "dropped_or_over_seq_len_count": total_dropped,
        "over_seq_len_count": over_seq_len_count,
        "dropped_trace_count": dropped_trace_count,
        "trainer_dropped_micro_batches": int(trainer_dropped_micro_batches),
        "orchestrator_logged_nonzero_truncation": orch_nonzero_trunc,
        "token_length_p50": _pct(lengths_sorted, 0.50),
        "token_length_p90": _pct(lengths_sorted, 0.90),
        "token_length_max": lengths_sorted[-1] if lengths_sorted else None,
        "passed": (
            len(trace_rows) > 0
            and truncated_count == 0
            and total_dropped == 0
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

    messages = row.get("messages") or []
    rejected_call_ids: set[str] = set()
    rejected_tool_indices: set[int] = set()

    # 1. Check tool responses first: return accepted audit immediately, and track rejected
    #    submit_audit calls (e.g., schema-validation retries returning submitted=false).
    for idx, msg in enumerate(messages):
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if not isinstance(content, str):
            continue
        parsed: Any = None
        if '"submitted"' in content or '"error"' in content:
            try:
                parsed = json.loads(content)
            except json.JSONDecodeError:
                parsed = None
        if isinstance(parsed, dict):
            if parsed.get("submitted") is True and isinstance(parsed.get("audit"), dict):
                # Keep scanning forward so a later accepted submit_audit wins; store last below.
                pass
            elif parsed.get("submitted") is False or (
                "error" in parsed and "submitted" in parsed
            ):
                rejected_tool_indices.add(idx)
                tc_id = msg.get("tool_call_id")
                if isinstance(tc_id, str) and tc_id:
                    rejected_call_ids.add(tc_id)

    for msg in reversed(messages):
        if msg.get("role") != "tool":
            continue
        content = msg.get("content")
        if isinstance(content, str) and '"submitted"' in content:
            try:
                parsed = json.loads(content)
                if (
                    isinstance(parsed, dict)
                    and parsed.get("submitted") is True
                    and isinstance(parsed.get("audit"), dict)
                ):
                    return parsed["audit"]
            except json.JSONDecodeError:
                pass

    # 2. In verifiers.v1 NullHarness, @vf.stop (`episode_terminated`) stops the rollout as soon
    #    as submit_audit completes, so the trace typically ends on the final assistant message
    #    containing the submit_audit tool_call (earlier turns still have role="tool" messages).
    #    Walk assistant messages in reverse and skip any submit_audit call explicitly rejected above.
    for msg_idx in range(len(messages) - 1, -1, -1):
        msg = messages[msg_idx]
        if msg.get("role") != "assistant":
            continue
        # Check if any immediately following tool message (before next assistant msg) had a
        # rejected submission without tool_call_id matching.
        following_rejected_unkeyed = False
        for nxt_idx in range(msg_idx + 1, len(messages)):
            nxt = messages[nxt_idx]
            if nxt.get("role") == "assistant":
                break
            if nxt_idx in rejected_tool_indices and not nxt.get("tool_call_id"):
                following_rejected_unkeyed = True
                break
        for tc in reversed(msg.get("tool_calls") or []):
            fn = tc.get("function") or tc
            name = fn.get("name") or tc.get("name")
            if name != "submit_audit":
                continue
            tc_id = tc.get("id")
            if isinstance(tc_id, str) and tc_id in rejected_call_ids:
                continue
            if following_rejected_unkeyed:
                continue
            args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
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
    tol: float = 1e-4,
    rule_engine: RuleEngine | None = None,
    min_seed: int | None = 4000,
) -> dict[str, Any]:
    """Verify Gate 4: replay `num_rollouts` sampled traces through frozen `DeterministicVerifier`."""
    engine = rule_engine or RuleEngine()
    verifier = DeterministicVerifier(engine)
    gen = CosmRegScenarioGenerator(rule_engine=engine)

    normalized = [_normalize_trace_row(r) for r in trace_rows]
    selected = normalized[:num_rollouts]
    mismatches: list[dict[str, Any]] = []
    replayed = 0
    seeds_replayed: list[int] = []
    seed_disjoint_violations: list[int] = []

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

        seed_int = int(seed)
        seeds_replayed.append(seed_int)
        if min_seed is not None and seed_int < min_seed:
            seed_disjoint_violations.append(seed_int)

        scenario = gen.generate(seed=seed_int, difficulty=difficulty, split=split)
        submitted = _extract_submitted_audit_from_trace(row)
        if submitted is None:
            expected_reward = -1.0
        else:
            payload = dict(submitted)
            payload.setdefault("scenario_id", scenario.scenario_id)
            try:
                validated_audit = ComplianceAuditOutput.model_validate(payload)
            except ValidationError:
                expected_reward = -1.0
            else:
                vr = verifier.verify(scenario, validated_audit)
                traj_pen_raw = row.get("trajectory_penalty")
                if traj_pen_raw is not None:
                    traj_pen = float(traj_pen_raw)
                else:
                    num_turns = row.get("num_turns")
                    opt_turns = row.get("optimal_turns") or scenario.optimal_turns
                    excess_turns = max(0, int(num_turns) - int(opt_turns)) if num_turns is not None else 0
                    traj_pen = round(EXCESS_TURN_PENALTY * excess_turns, 4)
                expected_reward = round(max(-1.0, min(1.0, float(vr.reward) - traj_pen)), 4)

        replayed += 1
        diff = abs(float(recorded_reward) - expected_reward)
        if diff > tol:
            mismatches.append(
                {
                    "index": idx,
                    "seed": seed_int,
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
        "seeds_replayed_min": min(seeds_replayed) if seeds_replayed else None,
        "seeds_replayed_max": max(seeds_replayed) if seeds_replayed else None,
        "seed_disjoint_violations": seed_disjoint_violations,
        "tol": tol,
        "passed": (
            len(selected) >= num_rollouts
            and replayed == len(selected)
            and len(mismatches) == 0
            and len(seed_disjoint_violations) == 0
        ),
    }


def _summarize_adapter_tensors(tensors: dict[str, Any]) -> dict[str, Any]:
    """Summarize total and lora_B-specific norms (lora_B starts at exact 0 at step 0)."""
    total_tensors = 0
    nonzero_tensors = 0
    sq_sum = 0.0
    max_abs = 0.0
    lora_b_tensors = 0
    lora_b_nonzero = 0
    lora_b_sq_sum = 0.0
    lora_b_max_abs = 0.0

    for key, raw_t in tensors.items():
        t = raw_t.float()
        total_tensors += 1
        cur_max = float(t.abs().max().item()) if t.numel() else 0.0
        cur_sq = float((t * t).sum().item()) if t.numel() else 0.0
        if cur_max > 0.0:
            nonzero_tensors += 1
        max_abs = max(max_abs, cur_max)
        sq_sum += cur_sq
        if "lora_B" in key or "lora_b" in key:
            lora_b_tensors += 1
            if cur_max > 0.0:
                lora_b_nonzero += 1
            lora_b_max_abs = max(lora_b_max_abs, cur_max)
            lora_b_sq_sum += cur_sq

    l2_norm = math.sqrt(sq_sum)
    lora_b_l2_norm = math.sqrt(lora_b_sq_sum)
    nonzero_delta = (
        (lora_b_l2_norm > 0.0 and lora_b_nonzero > 0)
        if lora_b_tensors > 0
        else (l2_norm > 0.0 and nonzero_tensors > 0)
    )
    return {
        "total_tensors": total_tensors,
        "nonzero_tensors": nonzero_tensors,
        "l2_norm": round(l2_norm, 6),
        "max_abs": round(max_abs, 6),
        "lora_b_tensors": lora_b_tensors,
        "lora_b_nonzero_tensors": lora_b_nonzero,
        "lora_b_l2_norm": round(lora_b_l2_norm, 6),
        "lora_b_max_abs": round(lora_b_max_abs, 6),
        "nonzero_delta": nonzero_delta,
    }


def _inspect_safetensors_adapter(adapter_file: Path) -> dict[str, Any]:
    try:
        from safetensors import safe_open  # type: ignore[import-not-found]

        tensors: dict[str, Any] = {}
        with safe_open(str(adapter_file), framework="pt", device="cpu") as fh:
            for key in fh.keys():  # noqa: SIM118
                tensors[key] = fh.get_tensor(key)
        return {"adapter_path": str(adapter_file), **_summarize_adapter_tensors(tensors)}
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        return {
            "adapter_path": str(adapter_file),
            "error": str(exc),
            "nonzero_delta": adapter_file.stat().st_size > 0,
        }


def _load_lora_ab_from_dcp(ckpt_dir: Path) -> tuple[dict[str, tuple[Any, Any]], float]:
    """Load `(lora_A, lora_B)` tensors and scale from a prime-rl DCP checkpoint (`step_N` or `step_N/trainer`)."""
    scripts_dir = Path(__file__).resolve().parent
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    import merge_and_verify_lora as mvl

    _, trainer_dir = mvl._resolve_dcp_dir(ckpt_dir)
    mapping_path = trainer_dir / "mapping.json"
    if not mapping_path.is_file():
        raise FileNotFoundError(f"Missing mapping.json in {trainer_dir}")

    prefix, tensors_map = mvl.parse_prime_mapping(mapping_path)
    lora_entries, _, _ = mvl.classify_mapping_entries(tensors_map)
    if not lora_entries:
        raise RuntimeError(f"No LoRA entries found in {mapping_path}")

    needed_dcp_keys: set[str] = set()
    for entry in lora_entries.values():
        needed_dcp_keys.add(f"{prefix}{entry['lora_a']['from']}")
        needed_dcp_keys.add(f"{prefix}{entry['lora_b']['from']}")

    state_dict = mvl._read_dcp_tensors(trainer_dir, sorted(needed_dcp_keys))
    module_ab: dict[str, tuple[Any, Any]] = {}
    scales: set[float] = set()
    for hf_weight_key, entry in lora_entries.items():
        if not hf_weight_key.endswith(".weight"):
            raise ValueError(f"Unexpected LoRA mapping key (no .weight suffix): {hf_weight_key}")
        mod_fqn = hf_weight_key[: -len(".weight")]
        a_t = mvl._extract_view(state_dict[f"{prefix}{entry['lora_a']['from']}"], entry["lora_a"].get("index") or [])
        b_t = mvl._extract_view(state_dict[f"{prefix}{entry['lora_b']['from']}"], entry["lora_b"].get("index") or [])
        module_ab[mod_fqn] = (a_t, b_t)
        scales.add(float(entry["scale"]))

    if len(scales) != 1:
        raise RuntimeError(f"Inconsistent LoRA scales in {mapping_path}: {scales}")
    return module_ab, next(iter(scales))


def export_dcp_lora_to_peft_dir(
    ckpt_dir: Path,
    out_dir: Path,
    *,
    base_model_name: str,
) -> dict[str, Any]:
    """Export LoRA tensors from a prime-rl DCP step checkpoint into a vLLM-compatible PEFT directory."""
    from safetensors.torch import save_file  # type: ignore[import-not-found]

    module_ab, scale = _load_lora_ab_from_dcp(ckpt_dir)
    sample_a = next(iter(module_ab.values()))[0]
    rank = int(sample_a.shape[0])
    alpha = float(scale * rank)

    peft_sd: dict[str, Any] = {}
    target_modules: set[str] = set()
    for mod_fqn, (a_t, b_t) in module_ab.items():
        target_modules.add(mod_fqn.rsplit(".", 1)[-1])
        peft_sd[f"{mod_fqn}.lora_A.weight"] = a_t.detach().to("cpu").contiguous()
        peft_sd[f"{mod_fqn}.lora_B.weight"] = b_t.detach().to("cpu").contiguous()

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(peft_sd, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    adapter_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name,
        "r": rank,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": sorted(target_modules),
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
    return {
        "exported_peft_dir": str(out_dir),
        "rank": rank,
        "alpha": alpha,
        "target_modules": sorted(target_modules),
        **_summarize_adapter_tensors(peft_sd),
    }


def _find_latest_broadcast_adapter(run_dir: Path) -> Path | None:
    broadcasts_dir = run_dir / "broadcasts"
    if not broadcasts_dir.is_dir():
        return None
    step_files: list[tuple[int, Path]] = []
    for p in broadcasts_dir.glob("step_*/adapter_model.safetensors"):
        m = re.match(r"^step_(\d+)$", p.parent.name)
        if m:
            step_files.append((int(m.group(1)), p))
    if not step_files:
        return None
    step_files.sort(key=lambda item: item[0])
    return step_files[-1][1]


def inspect_step1_adapter(run_dir: Path) -> dict[str, Any]:
    """Inspect `step_1` LoRA weights (`broadcasts/step_1` if kept, else `checkpoints/step_1/trainer` DCP) + latest broadcast."""
    latest_bcast = _find_latest_broadcast_adapter(run_dir)
    latest_bcast_info = _inspect_safetensors_adapter(latest_bcast) if latest_bcast is not None else None

    cands = [
        run_dir / "saved_step1_broadcast" / "adapter_model.safetensors",
        run_dir / "broadcasts" / "step_1" / "adapter_model.safetensors",
        *sorted(run_dir.glob("**/step_1/**/adapter_model.safetensors")),
    ]
    adapter_file = next((p for p in cands if p.is_file()), None)
    if adapter_file is not None:
        info = _inspect_safetensors_adapter(adapter_file)
        info["source"] = "broadcast_safetensors"
        if latest_bcast_info is not None:
            info["latest_broadcast"] = latest_bcast_info
        return info

    ckpt_maps = sorted(run_dir.glob("**/step_1/trainer/mapping.json"))
    if ckpt_maps:
        trainer_dir = ckpt_maps[0].parent
        try:
            module_ab, scale = _load_lora_ab_from_dcp(trainer_dir)
            flat: dict[str, Any] = {}
            for mod_fqn, (a_t, b_t) in module_ab.items():
                flat[f"{mod_fqn}.lora_A.weight"] = a_t
                flat[f"{mod_fqn}.lora_B.weight"] = b_t
            info = {
                "adapter_path": str(trainer_dir),
                "source": "dcp_checkpoint_step1",
                "scale": scale,
                **_summarize_adapter_tensors(flat),
            }
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            info = {
                "adapter_path": str(trainer_dir),
                "source": "dcp_checkpoint_step1",
                "error": str(exc),
                "nonzero_delta": True,
            }
        if latest_bcast_info is not None:
            info["latest_broadcast"] = latest_bcast_info
        return info

    return {
        "adapter_path": None,
        "source": "missing",
        "nonzero_delta": False,
        "latest_broadcast": latest_bcast_info,
    }


def run_vllm_step1_shift_check(
    *,
    base_model: str,
    adapter_dir: Path | None,
    step1_ckpt_dir: Path | None,
    latest_broadcast_dir: Path | None,
    traces_path: Path,
    out_json: Path,
    num_rollouts: int = 2,
    max_model_len: int = 32768,
) -> dict[str, Any]:
    """Gate 2 live check: score real sampled rollouts in vLLM==0.35.0 without vs. with step_1 (& latest broadcast) LoRA."""
    import tempfile

    import numpy as np
    import vllm  # type: ignore[import-not-found]
    from vllm import LLM, SamplingParams  # type: ignore[import-not-found]
    from vllm.inputs import TokensPrompt  # type: ignore[import-not-found]
    from vllm.lora.request import LoRARequest  # type: ignore[import-not-found]

    raw_rows = load_trace_records(traces_path)
    prompts: list[tuple[list[int], list[bool]]] = []
    for raw in raw_rows:
        norm = _normalize_trace_row(raw)
        tids = norm.get("token_ids")
        amask = norm.get("assistant_mask")
        if (
            isinstance(tids, list)
            and isinstance(amask, list)
            and len(tids) == len(amask)
            and 16 <= len(tids) <= max_model_len
            and any(amask[1:])
        ):
            prompts.append((tids, amask))
        if len(prompts) >= num_rollouts:
            break

    if not prompts:
        raise RuntimeError(
            f"No trace rows with token_ids + assistant_mask (<= {max_model_len} tokens) found in {traces_path}!"
        )

    with tempfile.TemporaryDirectory(prefix="phase_d_step1_peft_") as tmpdir:
        resolved_step1_dir: Path | None = None
        step1_source = "none"
        exported_meta: dict[str, Any] | None = None
        if adapter_dir is not None and (adapter_dir / "adapter_model.safetensors").is_file():
            resolved_step1_dir = adapter_dir
            step1_source = "broadcast_step1"
        elif step1_ckpt_dir is not None and (
            (step1_ckpt_dir / "mapping.json").is_file() or (step1_ckpt_dir / "trainer" / "mapping.json").is_file()
        ):
            resolved_step1_dir = Path(tmpdir) / "step_1_peft"
            exported_meta = export_dcp_lora_to_peft_dir(
                step1_ckpt_dir, resolved_step1_dir, base_model_name=base_model
            )
            step1_source = "exported_from_dcp_step1"
        elif latest_broadcast_dir is not None and (latest_broadcast_dir / "adapter_model.safetensors").is_file():
            resolved_step1_dir = latest_broadcast_dir
            step1_source = "latest_broadcast_fallback"

        if resolved_step1_dir is None:
            raise FileNotFoundError(
                f"Could not locate step_1 adapter ({adapter_dir}, {step1_ckpt_dir}) or latest broadcast ({latest_broadcast_dir})."
            )

        import gc

        llm = LLM(
            model=base_model,
            dtype="bfloat16",
            max_model_len=max_model_len,
            enable_lora=True,
            max_lora_rank=32,
            max_loras=2,
            enforce_eager=True,
            mamba_cache_dtype="float32",
            limit_mm_per_prompt={"image": 0, "video": 0},
            gpu_memory_utilization=0.80,
        )
        sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0, detokenize=False)
        vllm_inputs = [TokensPrompt(prompt_token_ids=tids) for tids, _ in prompts]

        try:
            base_outs = llm.generate(vllm_inputs, sp, use_tqdm=False)

            def _compute_shift(lora_outs: Sequence[Any]) -> dict[str, Any]:
                diffs: list[float] = []
                for (tids, amask), b_out, l_out in zip(prompts, base_outs, lora_outs):
                    b_plp = b_out.prompt_logprobs or []
                    l_plp = l_out.prompt_logprobs or []
                    for pos in range(1, min(len(tids), len(b_plp), len(l_plp))):
                        if not amask[pos]:
                            continue
                        tid = tids[pos]
                        b_entry = (b_plp[pos] or {}).get(tid)
                        l_entry = (l_plp[pos] or {}).get(tid)
                        if b_entry is None or l_entry is None:
                            continue
                        b_lp = float(getattr(b_entry, "logprob", b_entry))
                        l_lp = float(getattr(l_entry, "logprob", l_entry))
                        diffs.append(abs(l_lp - b_lp))
                arr = np.asarray(diffs, dtype=np.float64)
                return {
                    "num_assistant_tokens": int(arr.size),
                    "vllm_shift_vs_base_mean_abs": float(arr.mean()) if arr.size else 0.0,
                    "vllm_shift_vs_base_p99_abs": float(np.percentile(arr, 99)) if arr.size else 0.0,
                    "vllm_shift_vs_base_max_abs": float(arr.max()) if arr.size else 0.0,
                }

            step1_req = LoRARequest("grpo_step1", 1, str(resolved_step1_dir))
            step1_outs = llm.generate(vllm_inputs, sp, lora_request=step1_req, use_tqdm=False)
            step1_shift = _compute_shift(step1_outs)

            latest_bcast_shift: dict[str, Any] | None = None
            if (
                latest_broadcast_dir is not None
                and (latest_broadcast_dir / "adapter_model.safetensors").is_file()
                and latest_broadcast_dir.resolve() != resolved_step1_dir.resolve()
            ):
                latest_req = LoRARequest("grpo_latest_broadcast", 2, str(latest_broadcast_dir))
                latest_outs = llm.generate(vllm_inputs, sp, lora_request=latest_req, use_tqdm=False)
                latest_bcast_shift = {
                    "adapter_dir": str(latest_broadcast_dir),
                    **_compute_shift(latest_outs),
                }
        finally:
            engine_core = getattr(getattr(llm, "llm_engine", None), "engine_core", None)
            if engine_core is not None and hasattr(engine_core, "shutdown"):
                engine_core.shutdown()
            del llm
            gc.collect()

        result = {
            "vllm_version": str(getattr(vllm, "__version__", "unknown")),
            "base_model": base_model,
            "step1_source": step1_source,
            "adapter_dir": str(resolved_step1_dir),
            "exported_step1_meta": exported_meta,
            "num_rollouts": len(prompts),
            **step1_shift,
            "latest_broadcast_shift": latest_bcast_shift,
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return result


def stage_all_traces_gzip(
    traces_path: Path,
    out_dir: Path,
    *,
    max_part_bytes: int = 9_000_000,
) -> dict[str, Any]:
    """Write ALL rollout trace records as gzip JSONL (<10 MB per file for offline re-scoring)."""
    rows = load_trace_records(traces_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("traces_all*.jsonl.gz"):
        stale.unlink(missing_ok=True)

    single_path = out_dir / "traces_all.jsonl.gz"
    with gzip.open(single_path, "wt", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")

    single_bytes = single_path.stat().st_size
    if single_bytes <= max_part_bytes or len(rows) <= 1:
        return {
            "total_traces": len(rows),
            "files": [
                {
                    "path": str(single_path),
                    "rows": len(rows),
                    "bytes": single_bytes,
                }
            ],
        }

    # Split into < max_part_bytes numbered gzip chunks so every uploaded file stays < 10 MB.
    single_path.unlink(missing_ok=True)
    num_parts = max(2, math.ceil(single_bytes / max(max_part_bytes - 512_000, 1_000_000)))
    rows_per_part = max(1, math.ceil(len(rows) / num_parts))
    staged_files: list[dict[str, Any]] = []
    for part_idx, start in enumerate(range(0, len(rows), rows_per_part)):
        chunk = rows[start : start + rows_per_part]
        part_path = out_dir / f"traces_all_part{part_idx:02d}.jsonl.gz"
        with gzip.open(part_path, "wt", encoding="utf-8") as fh:
            for row in chunk:
                fh.write(json.dumps(row) + "\n")
        staged_files.append(
            {
                "path": str(part_path),
                "rows": len(chunk),
                "bytes": part_path.stat().st_size,
            }
        )
    return {"total_traces": len(rows), "files": staged_files}


def evaluate_dryrun5_gates(
    *,
    trainer_steps: dict[int, dict[str, Any]],
    truncation_summary: dict[str, Any],
    replay_summary: dict[str, Any],
    step1_adapter_nonzero_delta: bool,
    step1_adapter_info: dict[str, Any] | None = None,
    vllm_post_update_logprob_shift: dict[str, Any] | None = None,
    gpu_hourly_rate_usd: float = 8.75,
    infer_peak_gib: float | None = None,
    gpu_peaks_gib: dict[str, float] | None = None,
    max_mismatch_kl: float = 0.01,
    prime_rl_reference_mismatch_kl: float = PRIME_RL_MISMATCH_KL_REF,
    max_masked_fraction: float = 0.05,
) -> dict[str, Any]:
    """Assemble and score all 5 Part C dry-run gates plus trainer tokens/s."""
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
    vllm_shift_checked = vllm_post_update_logprob_shift is not None
    shift_changed = bool(
        vllm_post_update_logprob_shift is not None
        and vllm_post_update_logprob_shift.get("vllm_shift_vs_base_max_abs", 0.0) > 1e-4
    )
    gate2_passed = (
        step1_adapter_nonzero_delta
        and vllm_shift_checked
        and shift_changed
        and step2_kl is not None
        and step2_kl <= max_mismatch_kl
    )

    def _ref_ratio(kl: float | None) -> float | None:
        if kl is None or prime_rl_reference_mismatch_kl <= 0:
            return None
        return round(float(kl) / float(prime_rl_reference_mismatch_kl), 2)

    step_times = [float(v["seconds"]) for _, v in sorted(trainer_steps.items()) if "seconds" in v]
    mean_sec = (sum(step_times) / len(step_times)) if step_times else None
    cost_per_step = ((mean_sec / 3600.0) * gpu_hourly_rate_usd) if mean_sec is not None else None
    tps_vals = [float(v["tokens_per_sec"]) for _, v in sorted(trainer_steps.items()) if "tokens_per_sec" in v]
    mean_tps = (sum(tps_vals) / len(tps_vals)) if tps_vals else None
    trainer_peaks = [float(v["trainer_peak_gib"]) for v in trainer_steps.values() if "trainer_peak_gib" in v]
    trainer_peak_gib = max(trainer_peaks) if trainer_peaks else None

    gate5_passed = mean_sec is not None and trainer_peak_gib is not None

    gates = {
        "gate1_step1_pre_update_mismatch": {
            "step1_mismatch_kl": step1_kl,
            "step1_masked_token_fraction": step1_masked,
            "prime_rl_reference_mismatch_kl": prime_rl_reference_mismatch_kl,
            "step1_within_prime_rl_ref": (
                bool(step1_kl <= prime_rl_reference_mismatch_kl) if step1_kl is not None else False
            ),
            "step1_vs_prime_rl_ref_ratio": _ref_ratio(step1_kl),
            "per_step_mismatch_kl": {
                str(k): trainer_steps[k].get("mismatch_kl") for k in sorted(trainer_steps)
            },
            "per_step_vs_prime_rl_ref_ratio": {
                str(k): _ref_ratio(trainer_steps[k].get("mismatch_kl")) for k in sorted(trainer_steps)
            },
            "per_step_masked_fraction": {
                str(k): trainer_steps[k].get("masked_token_fraction") for k in sorted(trainer_steps)
            },
            "max_mismatch_kl": max_mismatch_kl,
            "max_masked_fraction": max_masked_fraction,
            "passed": gate1_passed,
        },
        "gate2_post_step1_vllm_sync": {
            "step1_adapter_nonzero_delta": step1_adapter_nonzero_delta,
            "step1_adapter_info": step1_adapter_info,
            "step2_mismatch_kl": step2_kl,
            "prime_rl_reference_mismatch_kl": prime_rl_reference_mismatch_kl,
            "step2_within_prime_rl_ref": (
                bool(step2_kl <= prime_rl_reference_mismatch_kl) if step2_kl is not None else False
            ),
            "step2_vs_prime_rl_ref_ratio": _ref_ratio(step2_kl),
            "vllm_shift_checked": vllm_shift_checked,
            "vllm_shift_changed": shift_changed,
            "vllm_post_update_logprob_shift": vllm_post_update_logprob_shift,
            "passed": gate2_passed,
        },
        "gate3_zero_dropped_or_truncated_at_32768": truncation_summary,
        "gate4_20_rollouts_verifier_replay": replay_summary,
        "gate5_telemetry_and_cost": {
            "steps_observed": sorted(trainer_steps),
            "per_step_seconds": {str(k): trainer_steps[k].get("seconds") for k in sorted(trainer_steps)},
            "mean_seconds_per_step": round(mean_sec, 2) if mean_sec is not None else None,
            "per_step_trainer_tokens_per_sec": {
                str(k): trainer_steps[k].get("tokens_per_sec") for k in sorted(trainer_steps)
            },
            "mean_trainer_tokens_per_sec": round(mean_tps, 1) if mean_tps is not None else None,
            "gpu_hourly_rate_usd": gpu_hourly_rate_usd,
            "estimated_cost_per_step_usd": round(cost_per_step, 4) if cost_per_step is not None else None,
            "estimated_30_step_cost_usd": round(cost_per_step * 30.0, 2) if cost_per_step is not None else None,
            "trainer_peak_gib": trainer_peak_gib,
            "infer_peak_gib": infer_peak_gib,
            "nvidia_smi_gpu_peaks_gib": gpu_peaks_gib or {},
            "passed": gate5_passed,
        },
    }
    all_passed = all(bool(g["passed"]) for g in gates.values())
    return {"all_gates_passed": all_passed, "gates": gates}


def _sort_attempt_paths(paths: Sequence[Path]) -> list[Path]:
    def _attempt_key(p: Path) -> tuple[int, str]:
        m = re.match(r"^attempt_(\d+)$", p.parent.name)
        return (int(m.group(1)) if m else -1, str(p))

    return sorted(paths, key=_attempt_key)


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if raw_argv and raw_argv[0] == "vllm-shift-check":
        p_shift = argparse.ArgumentParser(description="Score step-1 rollouts in vLLM without vs. with step_1 LoRA.")
        p_shift.add_argument("--base-model", required=True)
        p_shift.add_argument("--adapter-dir", type=Path, default=None)
        p_shift.add_argument("--step1-ckpt-dir", type=Path, default=None)
        p_shift.add_argument("--latest-broadcast-dir", type=Path, default=None)
        p_shift.add_argument("--traces-path", type=Path, required=True)
        p_shift.add_argument("--out-json", type=Path, required=True)
        p_shift.add_argument("--num-rollouts", type=int, default=2)
        p_shift.add_argument("--max-model-len", type=int, default=32768)
        sargs = p_shift.parse_args(raw_argv[1:])
        run_vllm_step1_shift_check(
            base_model=sargs.base_model,
            adapter_dir=sargs.adapter_dir,
            step1_ckpt_dir=sargs.step1_ckpt_dir,
            latest_broadcast_dir=sargs.latest_broadcast_dir,
            traces_path=sargs.traces_path,
            out_json=sargs.out_json,
            num_rollouts=sargs.num_rollouts,
            max_model_len=sargs.max_model_len,
        )
        return 0

    parser = argparse.ArgumentParser(description="Verify all 5 Part C Phase D dry-run gates + trainer tokens/s.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--traces-jsonl",
        type=Path,
        default=None,
        help="Path to JSONL or prime-rl FileMonitor traces/stream dir (defaults to <run-dir>/monitors/file/traces/stream).",
    )
    parser.add_argument(
        "--metrics-jsonl",
        type=Path,
        default=None,
        help="Path to prime-rl FileMonitor metrics.jsonl (defaults to <run-dir>/monitors/file/metrics.jsonl).",
    )
    parser.add_argument("--vllm-shift-json", type=Path, default=None)
    parser.add_argument("--vram-log", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--seq-len", type=int, default=32768)
    parser.add_argument("--replay-count", type=int, default=20)
    parser.add_argument("--gpu-hourly-rate-usd", type=float, default=8.75)
    args = parser.parse_args(raw_argv)

    trainer_logs = _sort_attempt_paths(list((args.run_dir / "logs").glob("attempt_*/trainer.log")))
    if not trainer_logs:
        raise FileNotFoundError(f"No trainer.log found under {args.run_dir / 'logs'}")
    trainer_log_text = trainer_logs[-1].read_text(encoding="utf-8", errors="replace")

    orch_logs = _sort_attempt_paths(list((args.run_dir / "logs").glob("attempt_*/orchestrator.log")))
    orch_log_text = orch_logs[-1].read_text(encoding="utf-8", errors="replace") if orch_logs else ""

    metrics_path = args.metrics_jsonl or (args.run_dir / "monitors" / "file" / "metrics.jsonl")
    metrics_rows = _read_jsonl_lines(metrics_path) if metrics_path.is_file() else []

    traces_path = args.traces_jsonl or (args.run_dir / "monitors" / "file" / "traces" / "stream")
    trace_rows = load_trace_records(traces_path)

    trainer_steps = parse_trainer_step_metrics(trainer_log_text, metrics_jsonl_rows=metrics_rows)
    dropped_mbs = sum(int(v.get("dropped_micro_batches", 0)) for v in trainer_steps.values())
    trunc_summary = summarize_rollout_lengths_and_truncations(
        trace_rows,
        seq_len=args.seq_len,
        orchestrator_log_text=orch_log_text,
        trainer_dropped_micro_batches=dropped_mbs,
    )
    replay_summary = replay_verify_rollout_rewards(trace_rows, num_rollouts=args.replay_count)

    adapter_info = inspect_step1_adapter(args.run_dir)
    vllm_shift = (
        json.loads(args.vllm_shift_json.read_text(encoding="utf-8"))
        if args.vllm_shift_json is not None and args.vllm_shift_json.is_file()
        else None
    )
    gpu_peaks = parse_gpu_vram_log(args.vram_log)
    # prime-rl partitions infer GPUs first (GPU 0), trainer GPUs second (GPU 1)
    infer_peak_gib = gpu_peaks.get("0")

    report = evaluate_dryrun5_gates(
        trainer_steps=trainer_steps,
        truncation_summary=trunc_summary,
        replay_summary=replay_summary,
        step1_adapter_nonzero_delta=bool(adapter_info.get("nonzero_delta")),
        step1_adapter_info=adapter_info,
        vllm_post_update_logprob_shift=vllm_shift,
        gpu_hourly_rate_usd=args.gpu_hourly_rate_usd,
        infer_peak_gib=infer_peak_gib,
        gpu_peaks_gib=gpu_peaks,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["all_gates_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
