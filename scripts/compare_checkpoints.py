#!/usr/bin/env python3
"""Paired statistical checkpoint comparison for CosmReg-Gym (Wilson CIs, exact McNemar, paired bootstrap).

Compares two evaluation run JSON files evaluated over the EXACT same episode set (paired by
``scenario_id``) and reports:
- Per-model pass count, accuracy, and Wilson score 95% confidence interval
- Paired contingency table: both_pass, newly_passing (base fail -> candidate pass),
  newly_failing (base pass -> candidate fail), both_fail
- Exact two-sided McNemar's test p-value (exact binomial tail sum on discordant pairs)
- Paired bootstrap 95% confidence interval for accuracy delta (percentage points) and mean reward delta
- Optional per-family breakdown when scenario titles carry ``(<family>)``

Usage:
    uv run python scripts/compare_checkpoints.py \
      --base results/stage3/eval_ood/base.json \
      --candidate results/stage3/eval_ood/grpo_step100.json \
      --out-md results/stage3/eval_ood/paired_stats.md \
      --out-json results/stage3/eval_ood/paired_stats.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_Z_95 = 1.959963984540054
_FAMILY_RE = re.compile(r"\(([a-z0-9_]+)\)")


def wilson_ci(successes: int, total: int, z: float = _Z_95) -> tuple[float, float]:
    """Compute the Wilson score confidence interval ``(lo, hi)`` in ``[0.0, 1.0]``."""
    if total <= 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def exact_mcnemar_two_sided_p(newly_passing: int, newly_failing: int) -> float:
    """Compute exact two-sided McNemar p-value via exact Binomial(n=b+c, p=0.5) tail sum."""
    n = newly_passing + newly_failing
    if n == 0:
        return 1.0
    k = min(newly_passing, newly_failing)
    # Exact integer tail sum / 2^n avoids floating-point underflow even for large n
    tail_sum = sum(math.comb(n, i) for i in range(k + 1))
    p_val = 2.0 * (tail_sum / (2**n))
    return min(1.0, p_val)


def paired_bootstrap_ci(
    deltas: Sequence[float],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Compute percentile paired bootstrap ``(lo, hi)`` CI for the mean of paired episode deltas."""
    n = len(deltas)
    if n == 0:
        return (0.0, 0.0)
    if all(d == deltas[0] for d in deltas):
        return (float(deltas[0]), float(deltas[0]))
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_bootstrap):
        total = 0.0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo_idx = max(0, min(n_bootstrap - 1, math.floor((alpha / 2.0) * n_bootstrap)))
    hi_idx = max(0, min(n_bootstrap - 1, math.ceil((1.0 - alpha / 2.0) * n_bootstrap) - 1))
    return (means[lo_idx], means[hi_idx])


def _extract_episodes(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw_list = payload.get("scenarios")
    if not isinstance(raw_list, list) or not raw_list:
        raise ValueError("Run JSON must contain a non-empty 'scenarios' list.")
    by_id: dict[str, dict[str, Any]] = {}
    for row in raw_list:
        sid = str(row["scenario_id"])
        if sid in by_id:
            raise ValueError(f"Duplicate scenario_id {sid!r} found in run JSON.")
        by_id[sid] = row
    return by_id


def _infer_family(row: dict[str, Any]) -> str | None:
    title = str(row.get("title", ""))
    match = _FAMILY_RE.search(title)
    return match.group(1) if match else None


def _run_label(payload: dict[str, Any], fallback: str) -> str:
    provider = payload.get("provider", "")
    model = payload.get("model", fallback)
    effort = payload.get("reasoning_effort")
    base = f"{provider}/{model}" if provider else str(model)
    return f"{base} ({effort})" if effort else base


def compare_run_payloads(
    base_payload: dict[str, Any],
    cand_payload: dict[str, Any],
    *,
    base_label: str | None = None,
    cand_label: str | None = None,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two run JSON dicts paired strictly by scenario_id."""
    base_eps = _extract_episodes(base_payload)
    cand_eps = _extract_episodes(cand_payload)

    base_ids = set(base_eps.keys())
    cand_ids = set(cand_eps.keys())
    if base_ids != cand_ids:
        only_base = sorted(base_ids - cand_ids)[:5]
        only_cand = sorted(cand_ids - base_ids)[:5]
        raise ValueError(
            "Paired comparison requires identical scenario_id sets. "
            f"only_in_base={only_base}, only_in_candidate={only_cand} "
            f"(base_n={len(base_ids)}, cand_n={len(cand_ids)})."
        )

    ordered_ids = sorted(base_ids)
    n = len(ordered_ids)

    both_pass = 0
    newly_passing = 0
    newly_failing = 0
    both_fail = 0

    acc_deltas: list[float] = []
    reward_deltas: list[float] = []
    base_rewards: list[float] = []
    cand_rewards: list[float] = []
    per_family: dict[str, dict[str, Any]] = {}

    for sid in ordered_ids:
        b_row = base_eps[sid]
        c_row = cand_eps[sid]
        b_pass = bool(b_row["verification"]["passed"])
        c_pass = bool(c_row["verification"]["passed"])
        b_rew = float(b_row["verification"]["reward"])
        c_rew = float(c_row["verification"]["reward"])

        if b_pass and c_pass:
            both_pass += 1
        elif (not b_pass) and c_pass:
            newly_passing += 1
        elif b_pass and (not c_pass):
            newly_failing += 1
        else:
            both_fail += 1

        acc_deltas.append((1.0 if c_pass else 0.0) - (1.0 if b_pass else 0.0))
        reward_deltas.append(c_rew - b_rew)
        base_rewards.append(b_rew)
        cand_rewards.append(c_rew)

        fam = _infer_family(b_row) or _infer_family(c_row)
        if fam:
            bucket = per_family.setdefault(
                fam, {"n": 0, "base_pass": 0, "cand_pass": 0, "newly_passing": 0, "newly_failing": 0}
            )
            bucket["n"] += 1
            if b_pass:
                bucket["base_pass"] += 1
            if c_pass:
                bucket["cand_pass"] += 1
            if (not b_pass) and c_pass:
                bucket["newly_passing"] += 1
            elif b_pass and (not c_pass):
                bucket["newly_failing"] += 1

    base_pass_count = both_pass + newly_failing
    cand_pass_count = both_pass + newly_passing
    base_acc = base_pass_count / n
    cand_acc = cand_pass_count / n
    acc_delta = cand_acc - base_acc

    base_ci = wilson_ci(base_pass_count, n)
    cand_ci = wilson_ci(cand_pass_count, n)
    mcnemar_p = exact_mcnemar_two_sided_p(newly_passing, newly_failing)
    acc_boot_ci = paired_bootstrap_ci(acc_deltas, n_bootstrap=n_bootstrap, seed=seed)
    rew_boot_ci = paired_bootstrap_ci(reward_deltas, n_bootstrap=n_bootstrap, seed=seed + 1)

    base_mean_rew = sum(base_rewards) / n
    cand_mean_rew = sum(cand_rewards) / n

    fam_summary: dict[str, dict[str, Any]] = {}
    for fam, b in sorted(per_family.items()):
        fn = b["n"]
        fam_summary[fam] = {
            "n": fn,
            "base_pass_count": b["base_pass"],
            "base_pass_rate": round(b["base_pass"] / fn, 4),
            "candidate_pass_count": b["cand_pass"],
            "candidate_pass_rate": round(b["cand_pass"] / fn, 4),
            "delta_pass_rate": round((b["cand_pass"] - b["base_pass"]) / fn, 4),
            "newly_passing": b["newly_passing"],
            "newly_failing": b["newly_failing"],
            "mcnemar_p_value": round(
                exact_mcnemar_two_sided_p(b["newly_passing"], b["newly_failing"]), 6
            ),
        }

    return {
        "paired_episodes": n,
        "base": {
            "label": base_label or _run_label(base_payload, "base"),
            "git_commit": base_payload.get("git_commit"),
            "passed_count": base_pass_count,
            "pass_rate": round(base_acc, 4),
            "wilson_95_ci": [round(base_ci[0], 4), round(base_ci[1], 4)],
            "mean_reward": round(base_mean_rew, 4),
        },
        "candidate": {
            "label": cand_label or _run_label(cand_payload, "candidate"),
            "git_commit": cand_payload.get("git_commit"),
            "passed_count": cand_pass_count,
            "pass_rate": round(cand_acc, 4),
            "wilson_95_ci": [round(cand_ci[0], 4), round(cand_ci[1], 4)],
            "mean_reward": round(cand_mean_rew, 4),
        },
        "paired_contingency": {
            "both_pass": both_pass,
            "newly_passing": newly_passing,
            "newly_failing": newly_failing,
            "both_fail": both_fail,
        },
        "accuracy_delta": {
            "delta": round(acc_delta, 4),
            "delta_pp": round(acc_delta * 100.0, 2),
            "paired_bootstrap_95_ci": [round(acc_boot_ci[0], 4), round(acc_boot_ci[1], 4)],
            "paired_bootstrap_95_ci_pp": [
                round(acc_boot_ci[0] * 100.0, 2),
                round(acc_boot_ci[1] * 100.0, 2),
            ],
            "mcnemar_exact_two_sided_p": round(mcnemar_p, 6),
        },
        "reward_delta": {
            "delta": round(cand_mean_rew - base_mean_rew, 4),
            "paired_bootstrap_95_ci": [round(rew_boot_ci[0], 4), round(rew_boot_ci[1], 4)],
        },
        "bootstrap_samples": n_bootstrap,
        "bootstrap_seed": seed,
        "per_family": fam_summary,
    }


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Render paired statistical comparison report as Markdown."""
    n = report["paired_episodes"]
    b = report["base"]
    c = report["candidate"]
    ct = report["paired_contingency"]
    ad = report["accuracy_delta"]
    rd = report["reward_delta"]

    lines = [
        f"# CosmReg-Gym Paired Checkpoint Comparison (n = {n} episodes)",
        "",
        "## Model Summary (with Wilson 95% CIs)",
        "",
        "| Role | Model | Pass Count | Accuracy | Wilson 95% CI | Mean Reward | Git Commit |",
        "|---|---|---:|---:|---|---:|---|",
        (
            f"| Base | `{b['label']}` | {b['passed_count']}/{n} | **{b['pass_rate']*100:.1f}%** | "
            f"`[{b['wilson_95_ci'][0]*100:.1f}%, {b['wilson_95_ci'][1]*100:.1f}%]` | "
            f"{b['mean_reward']:+.3f} | `{b['git_commit'] or '—'}` |"
        ),
        (
            f"| Candidate | `{c['label']}` | {c['passed_count']}/{n} | **{c['pass_rate']*100:.1f}%** | "
            f"`[{c['wilson_95_ci'][0]*100:.1f}%, {c['wilson_95_ci'][1]*100:.1f}%]` | "
            f"{c['mean_reward']:+.3f} | `{c['git_commit'] or '—'}` |"
        ),
        "",
        "## Paired Significance & Flip Breakdown",
        "",
        (
            f"- **Accuracy Delta:** **{ad['delta_pp']:+.2f} pp** "
            f"(paired bootstrap 95% CI: `[{ad['paired_bootstrap_95_ci_pp'][0]:+.2f} pp, "
            f"{ad['paired_bootstrap_95_ci_pp'][1]:+.2f} pp]`, {report['bootstrap_samples']:,} resamples)"
        ),
        f"- **Exact Two-Sided McNemar p-value:** **`{ad['mcnemar_exact_two_sided_p']:.6f}`**",
        (
            f"- **Mean Reward Delta:** **{rd['delta']:+.4f}** "
            f"(paired bootstrap 95% CI: `[{rd['paired_bootstrap_95_ci'][0]:+.4f}, "
            f"{rd['paired_bootstrap_95_ci'][1]:+.4f}]`)"
        ),
        (
            f"- **Paired Flips:** `both_pass={ct['both_pass']}`, "
            f"**`newly_passing={ct['newly_passing']}`** (base fail → candidate pass), "
            f"**`newly_failing={ct['newly_failing']}`** (base pass → candidate fail), "
            f"`both_fail={ct['both_fail']}`"
        ),
    ]

    if report["per_family"]:
        lines.extend(
            [
                "",
                "## Per-Family Breakdown",
                "",
                "| Family | n | Base Pass | Candidate Pass | Delta | Newly Passing | Newly Failing | McNemar p |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for fam, fdata in report["per_family"].items():
            lines.append(
                f"| `{fam}` | {fdata['n']} | "
                f"{fdata['base_pass_count']}/{fdata['n']} ({fdata['base_pass_rate']*100:.1f}%) | "
                f"{fdata['candidate_pass_count']}/{fdata['n']} ({fdata['candidate_pass_rate']*100:.1f}%) | "
                f"{fdata['delta_pass_rate']*100:+.1f} pp | {fdata['newly_passing']} | "
                f"{fdata['newly_failing']} | {fdata['mcnemar_p_value']:.4f} |"
            )

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Paired statistical comparison of two CosmReg-Gym evaluation runs over identical seeds."
    )
    parser.add_argument("--base", type=Path, required=True, help="Baseline run JSON path")
    parser.add_argument("--candidate", type=Path, required=True, help="Candidate run JSON path")
    parser.add_argument("--base-label", type=str, default=None, help="Optional display label for base")
    parser.add_argument("--candidate-label", type=str, default=None, help="Optional display label for candidate")
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(argv)

    base_payload = json.loads(args.base.read_text(encoding="utf-8"))
    cand_payload = json.loads(args.candidate.read_text(encoding="utf-8"))
    report = compare_run_payloads(
        base_payload,
        cand_payload,
        base_label=args.base_label,
        cand_label=args.candidate_label,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
    )
    md = render_comparison_markdown(report)
    print(md)

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
