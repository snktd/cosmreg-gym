#!/usr/bin/env python3
"""Stage 3 Checkpoint Evaluator & Before/After Delta Comparator for CosmReg-Gym v0.2.0.

Evaluates Base, SFT-only, Pure-GRPO, and SFT+GRPO checkpoints (via Prime Inference,
`prime train deploy` OpenAI-compatible endpoints, local vLLM, or `mock` baselines) and emits
sanitized trajectory JSONs 100% compatible with `scripts/aggregate_benchmarks.py --format-version v0.2`.

Also enforces the explicit **Phase 3.3 Branch Rule**:
- If the base model already achieves `>= 70.0% Valid-JSON Rate` on `val`, flags **Pure GRPO (no SFT)**
  alongside **SFT + GRPO** as a clean ablation option before spending GPU credits in Phase 3.4.
- If `Valid-JSON Rate < 70.0%`, recommends a short SFT warm-start on the 500 causal trajectories first.

Usage:
    # Evaluate an OpenAI-compatible deployed Prime checkpoint on val or ood_test:
    uv run python scripts/eval_stage3_checkpoint.py eval \\
        --provider openai \\
        --base-url https://api.pinference.ai/api/v1 \\
        --api-key-env PRIME_API_KEY \\
        --model Qwen/Qwen3.5-9B \\
        --checkpoint-label base \\
        --split val \\
        --difficulty messy_compound \\
        --count 30 \\
        --out-dir results/stage3/eval_val

    # Compare base vs. SFT vs. GRPO trajectories apples-to-apples (with failure-tag deltas):
    uv run python scripts/eval_stage3_checkpoint.py compare \\
        --base results/stage3/eval_ood/base.json \\
        --candidates results/stage3/eval_ood/sft.json results/stage3/eval_ood/grpo.json \\
        --out-md results/stage3/eval_ood/comparison.md
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cosmreg.harness import evaluate_gate2_model
from cosmreg.providers import ProviderName
from cosmreg.schemas import FailureTag
from cosmreg.security import redact_obj

PHASE_3_3_VALID_JSON_THRESHOLD = 0.70


def evaluate_phase_3_3_branch_rule(run_payload: dict[str, Any]) -> dict[str, Any]:
    """Apply the Phase 3.3 Branch Rule to a base-model validation run.

    If `valid_json_rate >= 0.70`, recommend evaluating Pure GRPO (no SFT) alongside
    SFT+GRPO as a clean ablation before committing Phase 3.4 GPU spend.
    """
    m = run_payload.get("metrics", {})
    valid_json_rate = float(m.get("valid_json_rate", 0.0))
    audit_given_valid = m.get("audit_pass_rate_given_valid_json")
    pass_rate = float(m.get("pass_rate", 0.0))

    if valid_json_rate >= PHASE_3_3_VALID_JSON_THRESHOLD:
        recommendation = "pure_grpo_ablation_eligible"
        rationale = (
            f"Base model Valid-JSON Rate is {valid_json_rate * 100:.1f}% (>= 70.0% threshold). "
            "Flag Pure GRPO (no SFT warm-start) alongside SFT+GRPO as a clean ablation option "
            "before spending Phase 3.4 GPU credits."
        )
    else:
        recommendation = "sft_warmstart_recommended"
        rationale = (
            f"Base model Valid-JSON Rate is {valid_json_rate * 100:.1f}% (< 70.0% threshold). "
            "Run a short SFT warm-start on the 500 causal train trajectories first to stabilize "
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


def render_comparison_markdown(
    base_payload: dict[str, Any],
    candidate_payloads: Sequence[dict[str, Any]],
) -> str:
    """Render an apples-to-apples v0.2 before/after delta Markdown report."""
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
            f"- **Suite:** `{base_payload.get('suite')}` ({base_m['n']} episodes) | "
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
    lines.append("")
    return "\n".join(lines)


def _cmd_eval(args: argparse.Namespace) -> int:
    api_key: str | None = None
    if args.provider != "mock":
        if not getattr(args, "allow_dirty", False):
            from cosmreg.harness import get_git_metadata

            git_commit, git_dirty = get_git_metadata()
            if git_dirty is True:
                print(
                    f"ERROR: Refusing live checkpoint eval on a dirty git working tree "
                    f"(HEAD={git_commit}, git_dirty=True). Commit changes first or pass --allow-dirty.",
                    file=sys.stderr,
                )
                return 2
        env_var = args.api_key_env or "OPENAI_API_KEY"
        api_key = os.environ.get(env_var)
        if not api_key:
            print(
                f"ERROR: Environment variable {env_var!r} is not set for provider={args.provider!r}.",
                file=sys.stderr,
            )
            return 2

    provider: ProviderName = args.provider  # type: ignore[assignment]
    payload, json_path, _ = evaluate_gate2_model(
        provider=provider,
        model=args.model,
        generated_count=args.count,
        difficulty=args.difficulty,
        split=args.split,
        seed_start=args.seed_start,
        regulation_mode=args.regulation_mode,
        max_schema_retries=args.max_schema_retries,
        concurrency=args.concurrency,
        out_dir=args.out_dir,
        api_key=api_key,
        base_url=args.base_url,
    )

    if args.checkpoint_label:
        payload["checkpoint_label"] = args.checkpoint_label
        if args.provider != "mock":
            # Distinguish checkpoints cleanly in aggregate_benchmarks.py display tables
            payload["model"] = f"{args.model}@{args.checkpoint_label}"
        if json_path is not None:
            safe_payload = redact_obj(payload)
            labeled_path = args.out_dir / (
                f"gate3_{args.split}_{args.difficulty}_{args.provider}_"
                f"{args.model.replace('/', '_').replace(':', '_')}_{args.checkpoint_label}.json"
            )
            labeled_path.write_text(json.dumps(safe_payload, indent=2) + "\n", encoding="utf-8")
            if labeled_path != json_path and json_path.exists():
                json_path.unlink()
            json_path = labeled_path

    branch = evaluate_phase_3_3_branch_rule(payload)
    m = payload["metrics"]
    print(
        f"Evaluated {payload['model']} on {args.split}/{args.difficulty} ({args.count} eps): "
        f"pass={m['pass_rate'] * 100:.1f}%, valid_json={m['valid_json_rate'] * 100:.1f}%, "
        f"audit|valid={m['audit_pass_rate_given_valid_json']}, reward={m['mean_reward']:+.3f}, "
        f"calls={m['mean_tool_calls']:.1f}"
    )
    if args.split == "val":
        print(f"Phase 3.3 Branch Rule [{branch['recommendation']}]: {branch['rationale']}")
    if json_path:
        print(f"Saved aggregate_benchmarks-compatible JSON: {json_path}")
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
        description="Evaluate Stage 3 checkpoints and render v0.2-compatible before/after delta comparisons."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("eval", help="Evaluate a base or trained checkpoint on val or ood_test")
    p_eval.add_argument("--provider", choices=["openai", "anthropic", "gemini", "mock"], default="openai")
    p_eval.add_argument("--model", required=True, help="Model ID or mock baseline name")
    p_eval.add_argument("--checkpoint-label", default=None, help="Optional label (e.g., base, sft, grpo, sft_grpo)")
    p_eval.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint URL (e.g., Prime deploy URL)")
    p_eval.add_argument("--api-key-env", default="PRIME_API_KEY", help="Env var holding the API key (never printed)")
    p_eval.add_argument(
        "--split", choices=["train", "val", "ood_test", "ood_heldout_only"], default="val"
    )
    p_eval.add_argument(
        "--difficulty",
        choices=["small_rl", "lot_indexed_hard", "frontier_stress", "messy_compound"],
        default="messy_compound",
    )
    p_eval.add_argument("--count", type=int, default=30)
    p_eval.add_argument("--seed-start", type=int, default=None)
    p_eval.add_argument("--regulation-mode", choices=["raw_statute", "open_book_summary"], default="raw_statute")
    p_eval.add_argument("--max-schema-retries", type=int, default=1)
    p_eval.add_argument("--concurrency", type=int, default=4)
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
