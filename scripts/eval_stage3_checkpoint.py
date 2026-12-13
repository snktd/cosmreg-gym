#!/usr/bin/env python3
"""Stage 3 Vendor-Neutral Checkpoint Evaluator & Paired Delta Comparator for CosmReg-Gym.

Evaluates Base, SFT-only, Pure-GRPO, and SFT+GRPO checkpoints against **any** OpenAI-compatible
server (local vLLM on RunPod, OpenRouter, Together, Prime Inference, or `mock` baselines) and emits
sanitized trajectory JSONs directly readable by both `scripts/compare_checkpoints.py` (k=1 and
multi-rollout `avg@k` with 3-axis lift) and `scripts/aggregate_benchmarks.py --format-version v0.2`.

Key capabilities:
- Explicit `--enable-thinking / --no-enable-thinking` control forwarding
  `extra_body={"chat_template_kwargs": {"enable_thinking": <bool>}}` for Qwen3.5-9B.
- Smart sampling defaults: `temperature=0.6` (and `top_p=0.95` when thinking is enabled) whenever
  `--enable-thinking` is True OR `--rollouts > 1`; `temperature=0.0` only when `--rollouts 1` and
  thinking is off/unset (always overridable via `--temperature` / `--top-p`).
- Multi-rollout `avg@k` (`--rollouts 4`) and multi-split (`--splits val ood_test ood_heldout_only`)
  execution with crash-safe incremental `.checkpoint.jsonl` resumability and strict fingerprint
  verification to prevent mixed-setting `avg@k` outputs.
- Enforces the explicit **Phase 3.3 Branch Rule** (`Valid-JSON >= 70.0%` -> Pure GRPO; `< 70.0%` ->
  SFT warm-start on `data_rl/stage3/sft_train_500_openai.jsonl` first).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cosmreg.axis_attribution import AXIS_KEYS, aggregate_axis_stats
from cosmreg.env import CosmRegEnv
from cosmreg.generator.config import get_difficulty_preset
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.generator.splits import SplitManager
from cosmreg.harness import (
    MultiTurnHarness,
    _compute_gate2_metrics,
    _is_local_base_url,
    get_git_metadata,
    render_gate2_markdown_report,
)
from cosmreg.providers import ProviderName
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import FailureTag, RegulationMode
from cosmreg.security import redact_obj, redact_url

PHASE_3_3_VALID_JSON_THRESHOLD = 0.70

_FINGERPRINT_KEYS: tuple[str, ...] = (
    "model",
    "split",
    "difficulty",
    "enable_thinking",
    "temperature",
    "top_p",
    "max_tokens",
    "max_turns",
    "max_tool_calls",
    "regulation_mode",
    "max_schema_retries",
)


def resolve_sampling_params(
    *,
    enable_thinking: bool | None,
    rollouts: int,
    temperature: float | None,
    top_p: float | None,
) -> tuple[float, float | None]:
    """Resolve effective ``(temperature, top_p)`` with Qwen3.5 thinking-mode & multi-rollout defaults.

    - Whenever ``enable_thinking is True`` OR ``rollouts > 1``: default ``temperature = 0.6``.
    - Whenever ``enable_thinking is True``: default ``top_p = 0.95``.
    - Only default ``temperature = 0.0`` when ``rollouts == 1`` and thinking is off/unset.
    - Explicit ``temperature`` / ``top_p`` overrides always win.
    """
    if temperature is not None:
        eff_temp = float(temperature)
    elif enable_thinking is True or rollouts > 1:
        eff_temp = 0.6
    else:
        eff_temp = 0.0

    if top_p is not None:
        eff_top_p: float | None = float(top_p)
    elif enable_thinking is True:
        eff_top_p = 0.95
    else:
        eff_top_p = None

    return eff_temp, eff_top_p


def evaluate_phase_3_3_branch_rule(run_payload: dict[str, Any]) -> dict[str, Any]:
    """Apply the Phase 3.3 Branch Rule to a base-model validation or smoke-test run.

    If ``valid_json_rate >= 0.70``, recommend **Pure GRPO (skip SFT)**;
    if ``< 0.70``, recommend an SFT warm-start on `data_rl/stage3/sft_train_500_openai.jsonl` first.
    """
    m = run_payload.get("metrics", {})
    valid_json_rate = float(m.get("valid_json_rate", 0.0))
    audit_given_valid = m.get("audit_pass_rate_given_valid_json")
    pass_rate = float(m.get("pass_rate", 0.0))

    if valid_json_rate >= PHASE_3_3_VALID_JSON_THRESHOLD:
        recommendation = "pure_grpo_ablation_eligible"
        rationale = (
            f"Base model Valid-JSON Rate is {valid_json_rate * 100:.1f}% (>= 70.0% threshold). "
            "Proceed with Pure GRPO (skip SFT warm-start; optionally run SFT+GRPO ablation only if budget remains)."
        )
    else:
        recommendation = "sft_warmstart_recommended"
        rationale = (
            f"Base model Valid-JSON Rate is {valid_json_rate * 100:.1f}% (< 70.0% threshold). "
            "Run a short SFT warm-start on data_rl/stage3/sft_train_500_openai.jsonl first to stabilize "
            "tool-call / submit_audit schema formatting before GRPO."
        )

    return {
        "threshold": PHASE_3_3_VALID_JSON_THRESHOLD,
        "valid_json_rate": round(valid_json_rate, 4),
        "pass_rate": round(pass_rate, 4),
        "audit_pass_rate_given_valid_json": (
            round(float(audit_given_valid), 4) if audit_given_valid is not None else None
        ),
        "recommendation": recommendation,
        "rationale": rationale,
    }


def _extract_tag_counts(run_payload: dict[str, Any]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in run_payload.get("scenarios", []):
        for tag in row.get("verification", {}).get("failure_tags", []):
            counts[str(tag)] += 1
    return counts


def _extract_v02_metrics(run_payload: dict[str, Any]) -> dict[str, Any]:
    """Compute canonical v0.2 split metrics directly from per-scenario rows."""
    scenarios = run_payload.get("scenarios", [])
    n = len(scenarios)
    if n == 0:
        raise ValueError("Run payload contains 0 scenarios")

    schema_tag = FailureTag.SCHEMA_VALIDATION_ERROR.value
    passed = 0
    valid_json = 0
    compliance_fail = 0
    total_retries = 0
    rewards: list[float] = []
    calls: list[int] = []
    turns: list[int] = []

    for row in scenarios:
        v = row["verification"]
        tm = row["trajectory_metrics"]
        is_passed = bool(v["passed"])
        tags = list(v.get("failure_tags", []))
        is_valid = bool(tm.get("submitted", True)) and schema_tag not in tags
        if is_passed:
            passed += 1
        if is_valid:
            valid_json += 1
            if not is_passed:
                compliance_fail += 1
        total_retries += int(tm.get("schema_retries", 0))
        rewards.append(float(v["reward"]))
        calls.append(int(tm["total_tool_calls"]))
        turns.append(int(tm["turns_used"]))

    return {
        "n": n,
        "passed_count": passed,
        "pass_rate": round(passed / n, 4),
        "valid_json_rate": round(valid_json / n, 4),
        "audit_pass_rate_given_valid_json": round(passed / valid_json, 4) if valid_json > 0 else None,
        "total_schema_retries": total_retries,
        "compliance_failure_rate": round(compliance_fail / n, 4),
        "mean_reward": round(sum(rewards) / n, 4),
        "mean_turns": round(sum(turns) / n, 2),
        "mean_tool_calls": round(sum(calls) / n, 2),
        "failure_tags": dict(_extract_tag_counts(run_payload)),
    }


def _build_resume_fingerprint(
    *,
    model: str,
    split: str,
    difficulty: str,
    enable_thinking: bool | None,
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    max_turns: int,
    max_tool_calls: int,
    regulation_mode: str,
    max_schema_retries: int,
) -> dict[str, Any]:
    return {
        "model": model,
        "split": split,
        "difficulty": difficulty,
        "enable_thinking": enable_thinking,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "max_turns": max_turns,
        "max_tool_calls": max_tool_calls,
        "regulation_mode": regulation_mode,
        "max_schema_retries": max_schema_retries,
    }


def _load_checkpoint_ledger(
    checkpoint_path: Path,
    expected_fingerprint: dict[str, Any],
) -> dict[tuple[int, int], dict[str, Any]]:
    """Load completed ``(seed, rollout_idx) -> record`` rows and verify exact fingerprint parity.

    Safely ignores a truncated trailing line if a prior run crashed mid-write, but raises
    ``ValueError`` immediately if the checkpoint ledger's run fingerprint does not match
    ``expected_fingerprint``.
    """
    completed: dict[tuple[int, int], dict[str, Any]] = {}
    if not checkpoint_path.is_file():
        return completed

    stored_fp: dict[str, Any] | None = None
    lines = checkpoint_path.read_text(encoding="utf-8").splitlines()
    for idx, raw_line in enumerate(lines):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError:
            # Tolerate a partial trailing line from an abrupt crash; fail on mid-file corruption
            if idx == len(lines) - 1:
                continue
            raise ValueError(
                f"Corrupted JSON on line {idx + 1} of checkpoint ledger {checkpoint_path}"
            ) from None

        if not isinstance(obj, dict):
            continue
        row_type = obj.get("type")
        if row_type == "header" and isinstance(obj.get("fingerprint"), dict):
            stored_fp = obj["fingerprint"]
            continue
        if stored_fp is None and isinstance(obj.get("fingerprint"), dict):
            stored_fp = obj["fingerprint"]
        if row_type == "episode" and isinstance(obj.get("record"), dict):
            seed = int(obj["seed"])
            rollout_idx = int(obj["rollout_idx"])
            completed[(seed, rollout_idx)] = obj["record"]

    if stored_fp is not None:
        mismatches: list[str] = []
        for k in _FINGERPRINT_KEYS:
            if stored_fp.get(k) != expected_fingerprint.get(k):
                mismatches.append(
                    f"{k}: checkpoint={stored_fp.get(k)!r} vs current={expected_fingerprint.get(k)!r}"
                )
        if mismatches:
            raise ValueError(
                f"Refusing to resume {checkpoint_path.name} due to mismatched eval settings "
                f"(prevents mixed-setting avg@k files): {'; '.join(mismatches)}. "
                "Use matching flags or pass --no-resume to start a fresh run."
            )

    return completed


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, path)


def run_stage3_split_eval(
    *,
    provider: ProviderName,
    model: str,
    split: str,
    difficulty: str,
    count: int,
    rollouts: int = 1,
    seed_start: int | None = None,
    checkpoint_label: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    regulation_mode: RegulationMode = "raw_statute",
    max_schema_retries: int = 1,
    max_tokens: int = 8192,
    max_turns: int | None = 28,
    max_tool_calls: int | None = 55,
    temperature: float | None = None,
    top_p: float | None = None,
    enable_thinking: bool | None = None,
    concurrency: int = 4,
    resume: bool = True,
    out_dir: Path = Path("results/stage3/eval"),
) -> tuple[dict[str, Any], Path, Path]:
    """Run a vendor-neutral multi-rollout Stage 3 split evaluation with crash-safe resumability."""
    if count < 1:
        raise ValueError(f"count must be >= 1, got {count}")
    if rollouts < 1:
        raise ValueError(f"rollouts must be >= 1, got {rollouts}")

    engine = RuleEngine()
    preset = get_difficulty_preset(difficulty)
    eff_max_turns = max_turns if max_turns is not None else preset.max_turns
    eff_max_calls = max_tool_calls if max_tool_calls is not None else preset.max_tool_calls
    eff_temp, eff_top_p = resolve_sampling_params(
        enable_thinking=enable_thinking,
        rollouts=rollouts,
        temperature=temperature,
        top_p=top_p,
    )
    extra_body: dict[str, Any] | None = (
        {"chat_template_kwargs": {"enable_thinking": enable_thinking}}
        if enable_thinking is not None
        else None
    )

    start_seed = (
        seed_start
        if seed_start is not None
        else SplitManager.resolve_seed(split, 0)  # type: ignore[arg-type]
    )
    gen = CosmRegScenarioGenerator(
        rule_engine=engine,
        default_difficulty=preset.name,
        default_split=split,  # type: ignore[arg-type]
    )
    seed_scenarios: list[tuple[int, Any]] = [
        (start_seed + i, gen.generate(seed=start_seed + i, difficulty=preset.name, split=split))
        for i in range(count)
    ]

    safe_model = model.replace("/", "_").replace(":", "_")
    label_suffix = f"_{checkpoint_label}" if checkpoint_label else ""
    rollout_suffix = f"_k{rollouts}" if rollouts > 1 else ""
    eff_suite = f"gate3_{split}_{preset.name}"
    stem = f"{eff_suite}_{provider}_{safe_model}{label_suffix}{rollout_suffix}"

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    md_path = out_dir / f"{stem}.md"
    checkpoint_path = out_dir / f"{stem}.checkpoint.jsonl"

    fingerprint = _build_resume_fingerprint(
        model=model,
        split=split,
        difficulty=preset.name,
        enable_thinking=enable_thinking,
        temperature=eff_temp,
        top_p=eff_top_p,
        max_tokens=max_tokens,
        max_turns=eff_max_turns,
        max_tool_calls=eff_max_calls,
        regulation_mode=regulation_mode,
        max_schema_retries=max_schema_retries,
    )

    completed: dict[tuple[int, int], dict[str, Any]] = {}
    if resume and checkpoint_path.is_file():
        completed = _load_checkpoint_ledger(checkpoint_path, fingerprint)
    else:
        header_line = json.dumps(
            {
                "type": "header",
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "fingerprint": fingerprint,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        )
        _atomic_write_text(checkpoint_path, header_line + "\n")

    all_tasks: list[tuple[int, int, Any]] = [
        (seed, r_idx, scenario)
        for seed, scenario in seed_scenarios
        for r_idx in range(rollouts)
    ]
    pending_tasks = [t for t in all_tasks if (t[0], t[1]) not in completed]

    write_lock = threading.Lock()

    def _execute_task(seed: int, rollout_idx: int, scenario: Any) -> tuple[int, int, dict[str, Any]]:
        env = CosmRegEnv(
            scenarios=[scenario],
            rule_engine=engine,
            gate2_mode=True,
            enable_text_search=True,
            workspace_difficulty="auto",
            regulation_mode=regulation_mode,
            max_turns=eff_max_turns,
            max_tool_calls=eff_max_calls,
            max_schema_retries=max_schema_retries,
        )
        harness = MultiTurnHarness(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=eff_temp,
            top_p=eff_top_p,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        rec = harness.run_episode(env, scenario.scenario_id)
        rec["seed"] = seed
        rec["rollout_idx"] = rollout_idx
        safe_rec = redact_obj(rec)

        entry_line = json.dumps(
            {
                "type": "episode",
                "seed": seed,
                "rollout_idx": rollout_idx,
                "scenario_id": safe_rec["scenario_id"],
                "fingerprint": fingerprint,
                "record": safe_rec,
            },
            separators=(",", ":"),
            ensure_ascii=False,
        )
        with write_lock, checkpoint_path.open("a", encoding="utf-8") as fh:
            fh.write(entry_line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return seed, rollout_idx, safe_rec

    effective_concurrency = max(1, concurrency) if provider != "mock" else 1
    if effective_concurrency == 1:
        for seed, r_idx, sc in pending_tasks:
            s_done, r_done, rec_done = _execute_task(seed, r_idx, sc)
            completed[(s_done, r_done)] = rec_done
    else:
        with ThreadPoolExecutor(max_workers=effective_concurrency) as pool:
            futs = [pool.submit(_execute_task, seed, r_idx, sc) for seed, r_idx, sc in pending_tasks]
            for fut in as_completed(futs):
                s_done, r_done, rec_done = fut.result()
                completed[(s_done, r_done)] = rec_done

    records: list[dict[str, Any]] = [
        completed[(seed, r_idx)]
        for seed, r_idx, _ in all_tasks
    ]
    records.sort(key=lambda r: (str(r["scenario_id"]), int(r.get("rollout_idx", 0))))

    git_commit, git_dirty = get_git_metadata()
    safe_base_url = redact_url(base_url)
    display_model = f"{model}@{checkpoint_label}" if (checkpoint_label and provider != "mock") else model

    eval_cfg: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "checkpoint_label": checkpoint_label,
        "base_url": safe_base_url,
        "enable_thinking": enable_thinking,
        "temperature": eff_temp,
        "top_p": eff_top_p,
        "rollouts_per_example": rollouts,
        "max_tokens": max_tokens,
        "regulation_mode": regulation_mode,
        "max_schema_retries": max_schema_retries,
        "max_turns": eff_max_turns,
        "max_tool_calls": eff_max_calls,
        "split": split,
        "difficulty": preset.name,
        "count": count,
        "seed_start": start_seed,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }

    metrics = _compute_gate2_metrics(records)
    axis_stats = aggregate_axis_stats(records)
    metrics["axis_attribution"] = axis_stats

    payload: dict[str, Any] = {
        "benchmark": "CosmReg-Gym",
        "gate": (
            f"Stage 3 Procedural Evaluation ({split} / {preset.name}, "
            f"seeds {start_seed}..{start_seed + count - 1}, rollouts={rollouts})"
        ),
        "suite": eff_suite,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "provider": provider,
        "model": display_model,
        "base_model": model,
        "checkpoint_label": checkpoint_label,
        "base_url": safe_base_url,
        "enable_thinking": enable_thinking,
        "temperature": eff_temp,
        "top_p": eff_top_p,
        "rollouts_per_example": rollouts,
        "reasoning_effort": None,
        "max_tokens": max_tokens,
        "regulation_mode": regulation_mode,
        "max_schema_retries": max_schema_retries,
        "max_turns": eff_max_turns,
        "max_tool_calls": eff_max_calls,
        "eval_config": eval_cfg,
        "metrics": metrics,
        "scenarios": records,
    }

    safe_payload = redact_obj(payload)
    _atomic_write_text(json_path, json.dumps(safe_payload, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(md_path, render_gate2_markdown_report([safe_payload]))
    return safe_payload, json_path, md_path


def render_comparison_markdown(
    base_payload: dict[str, Any],
    candidate_payloads: Sequence[dict[str, Any]],
) -> str:
    """Render an apples-to-apples v0.2 before/after delta Markdown report + paired avg@k/3-axis stats."""
    import compare_checkpoints as cmp_mod

    base_m = _extract_v02_metrics(base_payload)
    base_tags = Counter(base_m["failure_tags"])
    branch = evaluate_phase_3_3_branch_rule(base_payload)

    def _fmt_pct(val: float | None) -> str:
        return "—" if val is None else f"{val * 100:.1f}%"

    def _fmt_delta_pp(cur: float | None, ref: float | None) -> str:
        if cur is None or ref is None:
            return "—"
        diff = (cur - ref) * 100.0
        return f"{diff:+.1f} pp"

    lines = [
        "# CosmReg-Gym Stage 3 (`v0.3`) — Checkpoint Comparison Report",
        "",
        (
            f"- **Suite:** `{base_payload.get('suite')}` ({base_m['n']} rollouts) | "
            f"**Regulation Mode:** `{base_payload.get('regulation_mode', 'raw_statute')}` | "
            f"**Max Schema Retries:** `{base_payload.get('max_schema_retries', 1)}`"
        ),
        f"- **Phase 3.3 Branch Rule (`{branch['recommendation']}`):** {branch['rationale']}",
        "",
        "| Checkpoint / Model | Overall Pass | Δ Pass | Valid-JSON | Audit Pass \\| Valid | Δ Audit\\|Valid | Retries | Compliance Failure | Mean Reward | Δ Reward | Mean Calls | Top Failure-Tag Deltas vs Base |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    all_runs = [("BASE", base_payload, base_m)] + [
        (str(p.get("checkpoint_label") or p.get("model")), p, _extract_v02_metrics(p))
        for p in candidate_payloads
    ]

    for idx, (tag_prefix, payload, m) in enumerate(all_runs):
        label = str(payload.get("checkpoint_label") or payload.get("model") or tag_prefix)
        if idx == 0:
            d_pass = "—"
            d_audit = "—"
            d_rew = "—"
            tag_delta_str = ", ".join(
                f"`{k}` ({v})"
                for k, v in sorted(base_tags.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            ) or "—"
        else:
            d_pass = _fmt_delta_pp(m["pass_rate"], base_m["pass_rate"])
            d_audit = _fmt_delta_pp(
                m["audit_pass_rate_given_valid_json"], base_m["audit_pass_rate_given_valid_json"]
            )
            d_rew = f"{m['mean_reward'] - base_m['mean_reward']:+.3f}"
            cand_tags = Counter(m["failure_tags"])
            all_tag_keys = sorted(set(base_tags) | set(cand_tags))
            deltas = [
                (k, cand_tags[k] - base_tags[k])
                for k in all_tag_keys
                if cand_tags[k] != base_tags[k]
            ]
            deltas.sort(key=lambda kv: (-abs(kv[1]), kv[0]))
            tag_delta_str = ", ".join(f"`{k}` ({d:+d})" for k, d in deltas[:4]) or "no change"

        lines.append(
            f"| `{label}` | **{m['pass_rate'] * 100:.1f}%** ({m['passed_count']}/{m['n']}) | "
            f"{d_pass} | {_fmt_pct(m['valid_json_rate'])} | "
            f"{_fmt_pct(m['audit_pass_rate_given_valid_json'])} | {d_audit} | "
            f"{m['total_schema_retries']} | {_fmt_pct(m['compliance_failure_rate'])} | "
            f"**{m['mean_reward']:+.3f}** | {d_rew} | {m['mean_tool_calls']:.1f} | {tag_delta_str} |"
        )

    # Append paired bootstrap / sign-flip / 3-axis lift blocks when scenario_ids match
    for cand_payload in candidate_payloads:
        try:
            paired_report = cmp_mod.compare_run_payloads(
                base_payload,
                cand_payload,
                base_label=str(base_payload.get("checkpoint_label") or base_payload.get("model") or "base"),
                cand_label=str(cand_payload.get("checkpoint_label") or cand_payload.get("model") or "candidate"),
                include_valid_json=True,
            )
        except ValueError:
            continue
        lines.extend(["", "---", "", cmp_mod.render_comparison_markdown(paired_report).rstrip()])

    lines.append("")
    return "\n".join(lines)


def _cmd_eval(args: argparse.Namespace) -> int:
    api_key: str | None = None
    if args.provider != "mock":
        if not getattr(args, "allow_dirty", False):
            git_commit, git_dirty = get_git_metadata()
            if git_dirty is True:
                print(
                    f"ERROR: Refusing live checkpoint eval on a dirty git working tree "
                    f"(HEAD={git_commit}, git_dirty=True). Commit changes first or pass --allow-dirty.",
                    file=sys.stderr,
                )
                return 2
        env_var = args.api_key_env or "OPENAI_API_KEY"
        api_key = os.environ.get(env_var) if env_var.upper() != "NONE" else None
        if not api_key:
            if _is_local_base_url(args.base_url):
                api_key = "EMPTY"
            else:
                print(
                    f"ERROR: Environment variable {env_var!r} is not set for provider={args.provider!r}.",
                    file=sys.stderr,
                )
                return 2

    target_splits = list(args.splits) if args.splits else [args.split]
    provider: ProviderName = args.provider  # type: ignore[assignment]

    for split_name in target_splits:
        try:
            payload, json_path, _ = run_stage3_split_eval(
                provider=provider,
                model=args.model,
                split=split_name,
                difficulty=args.difficulty,
                count=args.count,
                rollouts=args.rollouts,
                seed_start=args.seed_start if len(target_splits) == 1 else None,
                checkpoint_label=args.checkpoint_label,
                base_url=args.base_url,
                api_key=api_key,
                regulation_mode=args.regulation_mode,
                max_schema_retries=args.max_schema_retries,
                max_tokens=args.max_tokens,
                max_turns=args.max_turns,
                max_tool_calls=args.max_tool_calls,
                temperature=args.temperature,
                top_p=args.top_p,
                enable_thinking=args.enable_thinking,
                concurrency=args.concurrency,
                resume=args.resume,
                out_dir=args.out_dir,
            )
        except ValueError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

        branch = evaluate_phase_3_3_branch_rule(payload)
        m = payload["metrics"]
        axes = m.get("axis_attribution") or {}
        axis_summary = " | ".join(
            f"{k.split('_')[0]}_{k.split('_')[1]}={axes[k]['pass_rate'] * 100:.1f}%"
            for k in AXIS_KEYS
            if k in axes
        )
        print(
            f"Evaluated {payload['model']} on {split_name}/{args.difficulty} "
            f"({args.count} eps x {args.rollouts} rollouts, temp={payload['temperature']}, "
            f"thinking={payload['enable_thinking']}): "
            f"pass={m['pass_rate'] * 100:.1f}%, valid_json={m['valid_json_rate'] * 100:.1f}%, "
            f"audit|valid={m['audit_pass_rate_given_valid_json']}, reward={m['mean_reward']:+.3f}, "
            f"calls={m['mean_tool_calls']:.1f}, "
            f"inv/txt/trunc={m['total_invalid_tool_calls']}/{m['total_text_only_turns']}/{m['total_output_truncated_turns']}"
            + (f" [{axis_summary}]" if axis_summary else "")
        )
        if split_name == "val" or args.count <= 15:
            print(f"Phase 3.3 Branch Rule [{branch['recommendation']}]: {branch['rationale']}")
        print(f"Saved compare_checkpoints-compatible JSON: {json_path}")

    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    base_payload = json.loads(args.base.read_text(encoding="utf-8"))
    cands = [json.loads(p.read_text(encoding="utf-8")) for p in args.candidates]
    md = render_comparison_markdown(base_payload, cands)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
        print(f"Wrote Stage 3 comparison report -> {args.out_md}")
    print(md)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate Stage 3 checkpoints against any OpenAI-compatible server and render paired comparisons."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a base or trained checkpoint on val/ood_test/ood_heldout_only")
    p_eval.add_argument("--provider", choices=["openai", "anthropic", "gemini", "mock"], default="openai")
    p_eval.add_argument("--model", required=True, help="Model ID (e.g., Qwen/Qwen3.5-9B) or mock baseline name")
    p_eval.add_argument("--checkpoint-label", default=None, help="Optional label (e.g., base, sft, grpo, sft_grpo)")
    p_eval.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible endpoint URL (e.g., http://127.0.0.1:8000/v1, OpenRouter, Together, Prime)",
    )
    p_eval.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="Env var holding the API key (never printed; optional on local loopback vLLM servers).",
    )
    p_eval.add_argument(
        "--split", choices=["train", "val", "ood_test", "ood_heldout_only"], default="val"
    )
    p_eval.add_argument(
        "--splits",
        choices=["train", "val", "ood_test", "ood_heldout_only"],
        nargs="+",
        default=None,
        help="Optional list of splits to evaluate sequentially (e.g., --splits val ood_test ood_heldout_only).",
    )
    p_eval.add_argument(
        "--difficulty",
        choices=["small_rl", "lot_indexed_hard", "frontier_stress", "messy_compound"],
        default="messy_compound",
    )
    p_eval.add_argument("--count", type=int, default=30, help="Episodes per split (e.g., 10 for smoke test, 120 for full eval)")
    p_eval.add_argument("--rollouts", type=int, default=1, help="Rollouts per episode (e.g., 4 for avg@4)")
    p_eval.add_argument("--seed-start", type=int, default=None)
    p_eval.add_argument("--regulation-mode", choices=["raw_statute", "open_book_summary"], default="raw_statute")
    p_eval.add_argument("--max-schema-retries", type=int, default=1)
    p_eval.add_argument("--max-tokens", type=int, default=8192, help="Max output tokens per turn (default: 8192)")
    p_eval.add_argument("--max-turns", type=int, default=28, help="Max assistant turns per episode (default: 28)")
    p_eval.add_argument("--max-tool-calls", type=int, default=55, help="Max tool calls per episode (default: 55)")
    p_eval.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (defaults to 0.6 when --enable-thinking or --rollouts > 1, else 0.0).",
    )
    p_eval.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling top_p (defaults to 0.95 when --enable-thinking is set, else unset).",
    )
    p_eval.add_argument(
        "--enable-thinking",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Explicitly pass extra_body={'chat_template_kwargs': {'enable_thinking': <bool>}} for Qwen3.5.",
    )
    p_eval.add_argument("--concurrency", type=int, default=4)
    p_eval.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Resume from incremental .checkpoint.jsonl ledger when present (default: True; strict fingerprint check).",
    )
    p_eval.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow live checkpoint evaluations on a dirty git working tree (git_dirty=True).",
    )
    p_eval.add_argument("--out-dir", type=Path, default=Path("results/stage3/eval"))
    p_eval.set_defaults(func=_cmd_eval)

    p_cmp = sub.add_parser("compare", help="Compare base vs. candidate checkpoint JSON trajectories")
    p_cmp.add_argument("--base", type=Path, required=True, help="Base model trajectory JSON")
    p_cmp.add_argument("--candidates", type=Path, nargs="+", required=True, help="Trained checkpoint JSON(s)")
    p_cmp.add_argument("--out-md", type=Path, default=None, help="Optional Markdown report output path")
    p_cmp.set_defaults(func=_cmd_compare)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
