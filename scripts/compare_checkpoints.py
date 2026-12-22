#!/usr/bin/env python3
"""Paired statistical checkpoint comparison for CosmReg-Gym (k=1 & multi-rollout avg@k).

Compares two evaluation checkpoints over the EXACT same episode set (paired by ``scenario_id``)
supporting both single-rollout (``k = 1``) and multi-rollout (``k >= 1``, e.g.
``rollouts_per_example = 4``) inputs:
- Single-rollout (``k = 1``): per-model Wilson score 95% CIs, paired flip counts
  (``both_pass``, ``newly_passing``, ``newly_failing``, ``both_fail``), and exact two-sided
  McNemar's test p-value.
- Multi-rollout (``k >= 1``): per-episode average pass rate (``avg@k``), paired episode-level
  bootstrap 95% CI on ``mean(avg@k_after - avg@k_before)`` and mean reward delta, and paired
  two-sided sign-flip permutation p-value (exact for ``m <= 16`` nonzero deltas, Monte Carlo
  otherwise).
- Statutory 3-axis lift breakdown:
  * ``Axis 1 (Held-Out OOD Rule)``
  * ``Axis 2 (EU 2023/1545 Allergens & Grouping Names)``
  * ``Axis 3 (US MoCRA / Cosmetic-vs-Drug Claims)``
- Per-family breakdown when scenario titles carry ``(<family>)``.

Multi-rollout inputs may be supplied in any of three formats:
1. Multiple JSON files per side: ``--base r0.json r1.json r2.json r3.json``
2. Repeated ``scenario_id`` entries inside one run JSON's ``scenarios`` list
3. Nested ``row["rollouts"] = [{"verification": ...}, ...]`` per episode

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
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Ensure `src/` is importable when invoked directly as `python scripts/compare_checkpoints.py`
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from cosmreg.axis_attribution import AXIS_KEYS, AXIS_LABELS, attribute_episode_axes
from cosmreg.harness import load_json_maybe_gzip
from cosmreg.metrics import compute_do_nothing_for_scenarios, compute_stage3_honest_metrics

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


def paired_sign_flip_p(
    deltas: Sequence[float],
    *,
    n_permutations: int = 10_000,
    seed: int = 42,
    exact_threshold: int = 16,
) -> float:
    """Compute two-sided paired sign-flip permutation p-value for paired episode deltas.

    Uses exact enumeration over all ``2^m`` sign assignments when the number of non-zero paired
    deltas ``m <= exact_threshold``, and deterministic Monte Carlo sign-flip resampling otherwise.
    """
    nz = [float(d) for d in deltas if abs(float(d)) > 1e-12]
    m = len(nz)
    if m == 0:
        return 1.0
    obs = abs(sum(nz))
    tol = 1e-12

    if m <= exact_threshold:
        extreme = 0
        total = 1 << m
        for mask in range(total):
            s = 0.0
            for idx in range(m):
                s += nz[idx] if ((mask >> idx) & 1) else -nz[idx]
            if abs(s) >= obs - tol:
                extreme += 1
        return min(1.0, extreme / total)

    rng = random.Random(seed)
    extreme = 0
    for _ in range(n_permutations):
        s = 0.0
        for d in nz:
            s += d if rng.getrandbits(1) else -d
        if abs(s) >= obs - tol:
            extreme += 1
    return min(1.0, (extreme + 1) / (n_permutations + 1))


def _extract_grouped_episodes(
    payloads: Sequence[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    """Group rollout rows by ``scenario_id`` across one or more run JSON payloads."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for payload in payloads:
        raw_list = payload.get("scenarios")
        if not isinstance(raw_list, list) or not raw_list:
            raise ValueError("Run JSON must contain a non-empty 'scenarios' list.")
        for row in raw_list:
            sid = str(row["scenario_id"])
            nested = row.get("rollouts")
            if isinstance(nested, list) and nested:
                for sub in nested:
                    merged = dict(row)
                    merged.pop("rollouts", None)
                    merged.update(sub)
                    grouped.setdefault(sid, []).append(merged)
            else:
                grouped.setdefault(sid, []).append(row)
    return grouped


def _infer_family(rows: Sequence[dict[str, Any]]) -> str | None:
    for row in rows:
        title = str(row.get("title", ""))
        match = _FAMILY_RE.search(title)
        if match:
            return match.group(1)
    return None


def _run_label(payload: dict[str, Any], fallback: str) -> str:
    provider = payload.get("provider", "")
    model = payload.get("model", fallback)
    effort = payload.get("reasoning_effort")
    base = f"{provider}/{model}" if provider else str(model)
    return f"{base} ({effort})" if effort else base


def _is_valid_json_row(row: dict[str, Any]) -> bool:
    tm = row.get("trajectory_metrics") or {}
    tags = (row.get("verification") or {}).get("failure_tags") or []
    return bool(tm.get("submitted", True)) and "schema_validation_error" not in tags


def compare_run_payloads(
    base_payload: dict[str, Any] | Sequence[dict[str, Any]],
    cand_payload: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    base_label: str | None = None,
    cand_label: str | None = None,
    n_bootstrap: int = 10_000,
    seed: int = 42,
    include_valid_json: bool = False,
    include_stage3_metrics: bool = False,
) -> dict[str, Any]:
    """Compare two checkpoints (``k = 1`` or multi-rollout ``k >= 1``) paired strictly by ``scenario_id``."""
    base_list = [base_payload] if isinstance(base_payload, dict) else list(base_payload)
    cand_list = [cand_payload] if isinstance(cand_payload, dict) else list(cand_payload)
    if not base_list or not cand_list:
        raise ValueError("Both base and candidate payloads must be non-empty.")

    base_grouped = _extract_grouped_episodes(base_list)
    cand_grouped = _extract_grouped_episodes(cand_list)

    base_ids = set(base_grouped.keys())
    cand_ids = set(cand_grouped.keys())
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

    base_ks = {len(base_grouped[sid]) for sid in ordered_ids}
    cand_ks = {len(cand_grouped[sid]) for sid in ordered_ids}
    base_k = max(base_ks)
    cand_k = max(cand_ks)
    is_single_rollout = (base_ks == {1}) and (cand_ks == {1})

    both_pass = 0
    newly_passing = 0
    newly_failing = 0
    both_fail = 0

    base_ep_acc: list[float] = []
    cand_ep_acc: list[float] = []
    base_ep_vj: list[float] = []
    cand_ep_vj: list[float] = []
    base_pass_total = 0
    cand_pass_total = 0
    base_vj_total = 0
    cand_vj_total = 0
    acc_deltas: list[float] = []
    reward_deltas: list[float] = []
    base_rewards: list[float] = []
    cand_rewards: list[float] = []

    axis_base_acc: dict[str, list[float]] = {ax: [] for ax in AXIS_KEYS}
    axis_cand_acc: dict[str, list[float]] = {ax: [] for ax in AXIS_KEYS}
    axis_deltas: dict[str, list[float]] = {ax: [] for ax in AXIS_KEYS}
    axis_flips: dict[str, dict[str, int]] = {
        ax: {"newly_passing": 0, "newly_failing": 0} for ax in AXIS_KEYS
    }

    per_family: dict[str, dict[str, Any]] = {}

    for sid in ordered_ids:
        b_rows = base_grouped[sid]
        c_rows = cand_grouped[sid]

        b_pass_vals = [1.0 if bool(r["verification"]["passed"]) else 0.0 for r in b_rows]
        c_pass_vals = [1.0 if bool(r["verification"]["passed"]) else 0.0 for r in c_rows]
        b_avg = sum(b_pass_vals) / len(b_pass_vals)
        c_avg = sum(c_pass_vals) / len(c_pass_vals)

        if include_valid_json:
            b_vj_vals = [1.0 if _is_valid_json_row(r) else 0.0 for r in b_rows]
            c_vj_vals = [1.0 if _is_valid_json_row(r) else 0.0 for r in c_rows]
            base_ep_vj.append(sum(b_vj_vals) / len(b_vj_vals))
            cand_ep_vj.append(sum(c_vj_vals) / len(c_vj_vals))
            base_pass_total += int(sum(b_pass_vals))
            cand_pass_total += int(sum(c_pass_vals))
            base_vj_total += int(sum(b_vj_vals))
            cand_vj_total += int(sum(c_vj_vals))

        b_rew = sum(float(r["verification"]["reward"]) for r in b_rows) / len(b_rows)
        c_rew = sum(float(r["verification"]["reward"]) for r in c_rows) / len(c_rows)

        base_ep_acc.append(b_avg)
        cand_ep_acc.append(c_avg)
        acc_deltas.append(c_avg - b_avg)
        base_rewards.append(b_rew)
        cand_rewards.append(c_rew)
        reward_deltas.append(c_rew - b_rew)

        if is_single_rollout:
            b_pass = b_pass_vals[0] > 0.5
            c_pass = c_pass_vals[0] > 0.5
            if b_pass and c_pass:
                both_pass += 1
            elif (not b_pass) and c_pass:
                newly_passing += 1
            elif b_pass and (not c_pass):
                newly_failing += 1
            else:
                both_fail += 1

        # Per-axis attribution averaged across rollouts for this episode
        b_axis_attrs = [attribute_episode_axes(r) for r in b_rows]
        c_axis_attrs = [attribute_episode_axes(r) for r in c_rows]
        for ax in AXIS_KEYS:
            b_ax = sum(1.0 if a[ax]["passed"] else 0.0 for a in b_axis_attrs) / len(b_axis_attrs)
            c_ax = sum(1.0 if a[ax]["passed"] else 0.0 for a in c_axis_attrs) / len(c_axis_attrs)
            axis_base_acc[ax].append(b_ax)
            axis_cand_acc[ax].append(c_ax)
            axis_deltas[ax].append(c_ax - b_ax)
            if is_single_rollout:
                if b_ax < 0.5 and c_ax > 0.5:
                    axis_flips[ax]["newly_passing"] += 1
                elif b_ax > 0.5 and c_ax < 0.5:
                    axis_flips[ax]["newly_failing"] += 1

        fam = _infer_family(b_rows) or _infer_family(c_rows)
        if fam:
            bucket = per_family.setdefault(
                fam,
                {
                    "n": 0,
                    "base_acc_sum": 0.0,
                    "cand_acc_sum": 0.0,
                    "deltas": [],
                    "newly_passing": 0,
                    "newly_failing": 0,
                },
            )
            bucket["n"] += 1
            bucket["base_acc_sum"] += b_avg
            bucket["cand_acc_sum"] += c_avg
            bucket["deltas"].append(c_avg - b_avg)
            if is_single_rollout:
                if b_pass_vals[0] < 0.5 and c_pass_vals[0] > 0.5:
                    bucket["newly_passing"] += 1
                elif b_pass_vals[0] > 0.5 and c_pass_vals[0] < 0.5:
                    bucket["newly_failing"] += 1

    base_acc = sum(base_ep_acc) / n
    cand_acc = sum(cand_ep_acc) / n
    acc_delta = cand_acc - base_acc
    base_mean_rew = sum(base_rewards) / n
    cand_mean_rew = sum(cand_rewards) / n

    acc_boot_ci = paired_bootstrap_ci(acc_deltas, n_bootstrap=n_bootstrap, seed=seed)
    rew_boot_ci = paired_bootstrap_ci(reward_deltas, n_bootstrap=n_bootstrap, seed=seed + 1)
    sign_flip_p = paired_sign_flip_p(acc_deltas, n_permutations=n_bootstrap, seed=seed + 2)

    base_pass_count: int | None = (both_pass + newly_failing) if is_single_rollout else None
    cand_pass_count: int | None = (both_pass + newly_passing) if is_single_rollout else None
    base_ci = (
        wilson_ci(base_pass_count, n)
        if base_pass_count is not None
        else paired_bootstrap_ci(base_ep_acc, n_bootstrap=n_bootstrap, seed=seed + 3)
    )
    cand_ci = (
        wilson_ci(cand_pass_count, n)
        if cand_pass_count is not None
        else paired_bootstrap_ci(cand_ep_acc, n_bootstrap=n_bootstrap, seed=seed + 4)
    )
    mcnemar_p = exact_mcnemar_two_sided_p(newly_passing, newly_failing) if is_single_rollout else None

    per_axis_summary: dict[str, dict[str, Any]] = {}
    for ax_idx, ax in enumerate(AXIS_KEYS):
        b_ax_mean = sum(axis_base_acc[ax]) / n
        c_ax_mean = sum(axis_cand_acc[ax]) / n
        ax_delta = c_ax_mean - b_ax_mean
        ax_boot = paired_bootstrap_ci(
            axis_deltas[ax], n_bootstrap=n_bootstrap, seed=seed + 20 + ax_idx
        )
        ax_sf_p = paired_sign_flip_p(
            axis_deltas[ax], n_permutations=n_bootstrap, seed=seed + 40 + ax_idx
        )
        ax_entry: dict[str, Any] = {
            "label": AXIS_LABELS[ax],
            "n": n,
            "base_pass_rate": round(b_ax_mean, 4),
            "candidate_pass_rate": round(c_ax_mean, 4),
            "delta_pp": round(ax_delta * 100.0, 2),
            "paired_bootstrap_95_ci_pp": [round(ax_boot[0] * 100.0, 2), round(ax_boot[1] * 100.0, 2)],
            "sign_flip_permutation_p": round(ax_sf_p, 6),
        }
        if is_single_rollout:
            ax_entry["base_pass_count"] = round(sum(axis_base_acc[ax]))
            ax_entry["candidate_pass_count"] = round(sum(axis_cand_acc[ax]))
            ax_entry["newly_passing"] = axis_flips[ax]["newly_passing"]
            ax_entry["newly_failing"] = axis_flips[ax]["newly_failing"]
            ax_entry["mcnemar_exact_two_sided_p"] = round(
                exact_mcnemar_two_sided_p(
                    axis_flips[ax]["newly_passing"], axis_flips[ax]["newly_failing"]
                ),
                6,
            )
        per_axis_summary[ax] = ax_entry

    fam_summary: dict[str, dict[str, Any]] = {}
    for fam_idx, (fam, b) in enumerate(sorted(per_family.items())):
        fn = b["n"]
        b_rate = b["base_acc_sum"] / fn
        c_rate = b["cand_acc_sum"] / fn
        f_entry: dict[str, Any] = {
            "n": fn,
            "base_pass_rate": round(b_rate, 4),
            "candidate_pass_rate": round(c_rate, 4),
            "delta_pass_rate": round(c_rate - b_rate, 4),
            "sign_flip_permutation_p": round(
                paired_sign_flip_p(b["deltas"], n_permutations=n_bootstrap, seed=seed + 60 + fam_idx),
                6,
            ),
        }
        if is_single_rollout:
            f_entry["base_pass_count"] = round(b["base_acc_sum"])
            f_entry["candidate_pass_count"] = round(b["cand_acc_sum"])
            f_entry["newly_passing"] = b["newly_passing"]
            f_entry["newly_failing"] = b["newly_failing"]
            f_entry["mcnemar_p_value"] = round(
                exact_mcnemar_two_sided_p(b["newly_passing"], b["newly_failing"]), 6
            )
        fam_summary[fam] = f_entry

    base_info: dict[str, Any] = {
        "label": base_label or _run_label(base_list[0], "base"),
        "git_commit": base_list[0].get("git_commit"),
        "rollouts_per_example": base_k,
        "pass_rate": round(base_acc, 4),
        "mean_reward": round(base_mean_rew, 4),
    }
    cand_info: dict[str, Any] = {
        "label": cand_label or _run_label(cand_list[0], "candidate"),
        "git_commit": cand_list[0].get("git_commit"),
        "rollouts_per_example": cand_k,
        "pass_rate": round(cand_acc, 4),
        "mean_reward": round(cand_mean_rew, 4),
    }
    if is_single_rollout:
        base_info["passed_count"] = base_pass_count
        base_info["wilson_95_ci"] = [round(base_ci[0], 4), round(base_ci[1], 4)]
        cand_info["passed_count"] = cand_pass_count
        cand_info["wilson_95_ci"] = [round(cand_ci[0], 4), round(cand_ci[1], 4)]
    else:
        base_info["avg_at_k_bootstrap_95_ci"] = [round(base_ci[0], 4), round(base_ci[1], 4)]
        cand_info["avg_at_k_bootstrap_95_ci"] = [round(cand_ci[0], 4), round(cand_ci[1], 4)]

    if include_valid_json:
        base_vj_rate = sum(base_ep_vj) / n
        cand_vj_rate = sum(cand_ep_vj) / n
        base_info["valid_json_rate"] = round(base_vj_rate, 4)
        cand_info["valid_json_rate"] = round(cand_vj_rate, 4)
        base_info["audit_pass_rate_given_valid_json"] = (
            round(base_pass_total / base_vj_total, 4) if base_vj_total > 0 else None
        )
        cand_info["audit_pass_rate_given_valid_json"] = (
            round(cand_pass_total / cand_vj_total, 4) if cand_vj_total > 0 else None
        )

    acc_delta_dict: dict[str, Any] = {
        "delta": round(acc_delta, 4),
        "delta_pp": round(acc_delta * 100.0, 2),
        "paired_bootstrap_95_ci": [round(acc_boot_ci[0], 4), round(acc_boot_ci[1], 4)],
        "paired_bootstrap_95_ci_pp": [
            round(acc_boot_ci[0] * 100.0, 2),
            round(acc_boot_ci[1] * 100.0, 2),
        ],
        "sign_flip_permutation_p": round(sign_flip_p, 6),
    }
    if include_valid_json:
        acc_delta_dict["valid_json_delta_pp"] = round(
            (cand_info["valid_json_rate"] - base_info["valid_json_rate"]) * 100.0, 2
        )
    if mcnemar_p is not None:
        acc_delta_dict["mcnemar_exact_two_sided_p"] = round(mcnemar_p, 6)

    out: dict[str, Any] = {
        "paired_episodes": n,
        "rollouts_per_example": {"base": base_k, "candidate": cand_k},
        "base": base_info,
        "candidate": cand_info,
        "accuracy_delta": acc_delta_dict,
        "reward_delta": {
            "delta": round(cand_mean_rew - base_mean_rew, 4),
            "paired_bootstrap_95_ci": [round(rew_boot_ci[0], 4), round(rew_boot_ci[1], 4)],
        },
        "bootstrap_samples": n_bootstrap,
        "bootstrap_seed": seed,
        "per_axis": per_axis_summary,
        "per_family": fam_summary,
    }
    if is_single_rollout:
        out["paired_contingency"] = {
            "both_pass": both_pass,
            "newly_passing": newly_passing,
            "newly_failing": newly_failing,
            "both_fail": both_fail,
        }

    if include_stage3_metrics:
        flat_base = [r for sid in ordered_ids for r in base_grouped[sid]]
        flat_cand = [r for sid in ordered_ids for r in cand_grouped[sid]]
        eval_cfg = base_list[0].get("eval_config") or {}
        diff_name = str(eval_cfg.get("difficulty") or "messy_compound")
        reg_mode = str(base_list[0].get("regulation_mode") or "raw_statute")
        max_retries = int(base_list[0].get("max_schema_retries", 1))
        dn_map = compute_do_nothing_for_scenarios(
            flat_base,
            difficulty=diff_name,  # type: ignore[arg-type]
            regulation_mode=reg_mode,  # type: ignore[arg-type]
            max_schema_retries=max_retries,
        )
        base_s3 = compute_stage3_honest_metrics(
            flat_base,
            do_nothing_by_scenario_id=dn_map or None,
            auto_compute_do_nothing=False,
        )
        cand_s3 = compute_stage3_honest_metrics(
            flat_cand,
            do_nothing_by_scenario_id=dn_map or None,
            auto_compute_do_nothing=False,
        )
        base_info["stage3_metrics"] = base_s3
        cand_info["stage3_metrics"] = cand_s3

        seed_type_paired: dict[str, Any] = {}
        for st_idx, (st_key, want_decoy) in enumerate((("decoy", True), ("real_violation", False))):
            st_indices = [
                i
                for i, sid in enumerate(ordered_ids)
                if bool(base_grouped[sid][0].get("is_compliant_decoy", False)) is want_decoy
            ]
            if not st_indices:
                seed_type_paired[st_key] = {"n_seeds": 0}
                continue
            st_b = [base_ep_acc[i] for i in st_indices]
            st_c = [cand_ep_acc[i] for i in st_indices]
            st_d = [acc_deltas[i] for i in st_indices]
            st_rb = [base_rewards[i] for i in st_indices]
            st_rc = [cand_rewards[i] for i in st_indices]
            st_rd = [reward_deltas[i] for i in st_indices]
            st_boot = paired_bootstrap_ci(st_d, n_bootstrap=n_bootstrap, seed=seed + 100 + st_idx)
            st_p = paired_sign_flip_p(st_d, n_permutations=n_bootstrap, seed=seed + 120 + st_idx)
            st_rboot = paired_bootstrap_ci(st_rd, n_bootstrap=n_bootstrap, seed=seed + 140 + st_idx)
            b_mean = sum(st_b) / len(st_b)
            c_mean = sum(st_c) / len(st_c)
            seed_type_paired[st_key] = {
                "n_seeds": len(st_indices),
                "base_pass_rate": round(b_mean, 4),
                "candidate_pass_rate": round(c_mean, 4),
                "delta_pp": round((c_mean - b_mean) * 100.0, 2),
                "paired_bootstrap_95_ci_pp": [round(st_boot[0] * 100.0, 2), round(st_boot[1] * 100.0, 2)],
                "sign_flip_permutation_p": round(st_p, 6),
                "base_mean_reward": round(sum(st_rb) / len(st_rb), 4),
                "candidate_mean_reward": round(sum(st_rc) / len(st_rc), 4),
                "reward_delta": round((sum(st_rc) - sum(st_rb)) / len(st_rb), 4),
                "reward_bootstrap_95_ci": [round(st_rboot[0], 4), round(st_rboot[1], 4)],
            }
        out["seed_type_paired"] = seed_type_paired

        base_rules = base_s3.get("per_rule_metrics") or {}
        cand_rules = cand_s3.get("per_rule_metrics") or {}
        per_rule_paired: dict[str, dict[str, Any]] = {}
        for rid in sorted(set(base_rules) | set(cand_rules)):
            br = base_rules.get(rid) or {}
            cr = cand_rules.get(rid) or {}
            b_rec = br.get("recall_submitted")
            c_rec = cr.get("recall_submitted")
            b_prec = br.get("precision")
            c_prec = cr.get("precision")
            per_rule_paired[rid] = {
                "base_matched": int(br.get("matched", 0)),
                "base_gt_submitted": int(br.get("ground_truth_submitted", 0)),
                "base_fp": int(br.get("false_positives", 0)),
                "base_recall": b_rec,
                "base_precision": b_prec,
                "candidate_matched": int(cr.get("matched", 0)),
                "candidate_gt_submitted": int(cr.get("ground_truth_submitted", 0)),
                "candidate_fp": int(cr.get("false_positives", 0)),
                "candidate_recall": c_rec,
                "candidate_precision": c_prec,
                "recall_delta_pp": (
                    round((float(c_rec) - float(b_rec)) * 100.0, 2)
                    if (b_rec is not None and c_rec is not None)
                    else None
                ),
            }
        out["per_rule_paired"] = per_rule_paired

    return out


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Render paired statistical comparison report as Markdown."""
    n = report["paired_episodes"]
    b = report["base"]
    c = report["candidate"]
    ad = report["accuracy_delta"]
    rd = report["reward_delta"]
    is_single = "paired_contingency" in report

    has_vj = "valid_json_rate" in b and "valid_json_rate" in c

    def _fmt_opt_pct(val: float | None) -> str:
        return "—" if val is None else f"{val * 100:.1f}%"

    if is_single:
        if has_vj:
            header_cols = "| Role | Model | Pass Count | Accuracy | Valid-JSON | Audit Pass \\| Valid | Wilson 95% CI | Mean Reward | Git Commit |"
            sep_cols = "|---|---|---:|---:|---:|---:|---|---:|---|"
            b_row = (
                f"| Base | `{b['label']}` | {b['passed_count']}/{n} | **{b['pass_rate']*100:.1f}%** | "
                f"{b['valid_json_rate']*100:.1f}% | {_fmt_opt_pct(b.get('audit_pass_rate_given_valid_json'))} | "
                f"`[{b['wilson_95_ci'][0]*100:.1f}%, {b['wilson_95_ci'][1]*100:.1f}%]` | "
                f"{b['mean_reward']:+.3f} | `{b['git_commit'] or '—'}` |"
            )
            c_row = (
                f"| Candidate | `{c['label']}` | {c['passed_count']}/{n} | **{c['pass_rate']*100:.1f}%** | "
                f"{c['valid_json_rate']*100:.1f}% | {_fmt_opt_pct(c.get('audit_pass_rate_given_valid_json'))} | "
                f"`[{c['wilson_95_ci'][0]*100:.1f}%, {c['wilson_95_ci'][1]*100:.1f}%]` | "
                f"{c['mean_reward']:+.3f} | `{c['git_commit'] or '—'}` |"
            )
        else:
            header_cols = "| Role | Model | Pass Count | Accuracy | Wilson 95% CI | Mean Reward | Git Commit |"
            sep_cols = "|---|---|---:|---:|---|---:|---|"
            b_row = (
                f"| Base | `{b['label']}` | {b['passed_count']}/{n} | **{b['pass_rate']*100:.1f}%** | "
                f"`[{b['wilson_95_ci'][0]*100:.1f}%, {b['wilson_95_ci'][1]*100:.1f}%]` | "
                f"{b['mean_reward']:+.3f} | `{b['git_commit'] or '—'}` |"
            )
            c_row = (
                f"| Candidate | `{c['label']}` | {c['passed_count']}/{n} | **{c['pass_rate']*100:.1f}%** | "
                f"`[{c['wilson_95_ci'][0]*100:.1f}%, {c['wilson_95_ci'][1]*100:.1f}%]` | "
                f"{c['mean_reward']:+.3f} | `{c['git_commit'] or '—'}` |"
            )
        lines = [
            f"# CosmReg-Gym Paired Checkpoint Comparison (n = {n} episodes)",
            "",
            "## Model Summary (with Wilson 95% CIs)",
            "",
            header_cols,
            sep_cols,
            b_row,
            c_row,
            "",
            "## Paired Significance & Flip Breakdown",
            "",
            (
                f"- **Accuracy Delta:** **{ad['delta_pp']:+.2f} pp** "
                f"(paired bootstrap 95% CI: `[{ad['paired_bootstrap_95_ci_pp'][0]:+.2f} pp, "
                f"{ad['paired_bootstrap_95_ci_pp'][1]:+.2f} pp]`, {report['bootstrap_samples']:,} resamples)"
            ),
            f"- **Exact Two-Sided McNemar p-value:** **`{ad['mcnemar_exact_two_sided_p']:.6f}`**",
            f"- **Paired Sign-Flip Permutation p-value:** **`{ad['sign_flip_permutation_p']:.6f}`**",
            (
                f"- **Mean Reward Delta:** **{rd['delta']:+.4f}** "
                f"(paired bootstrap 95% CI: `[{rd['paired_bootstrap_95_ci'][0]:+.4f}, "
                f"{rd['paired_bootstrap_95_ci'][1]:+.4f}]`)"
            ),
        ]
        if has_vj:
            lines.append(f"- **Valid-JSON Delta:** **{ad['valid_json_delta_pp']:+.2f} pp**")
        ct = report["paired_contingency"]
        lines.append(
            f"- **Paired Flips:** `both_pass={ct['both_pass']}`, "
            f"**`newly_passing={ct['newly_passing']}`** (base fail → candidate pass), "
            f"**`newly_failing={ct['newly_failing']}`** (base pass → candidate fail), "
            f"`both_fail={ct['both_fail']}`"
        )
    else:
        bk = b["rollouts_per_example"]
        ck = c["rollouts_per_example"]
        if has_vj:
            header_cols = "| Role | Model | Rollouts/Ep (k) | `avg@k` Accuracy | Valid-JSON | Audit Pass \\| Valid | Bootstrap 95% CI | Mean Reward | Git Commit |"
            sep_cols = "|---|---|---:|---:|---:|---:|---|---:|---|"
            b_row = (
                f"| Base | `{b['label']}` | {bk} | **{b['pass_rate']*100:.1f}%** | "
                f"{b['valid_json_rate']*100:.1f}% | {_fmt_opt_pct(b.get('audit_pass_rate_given_valid_json'))} | "
                f"`[{b['avg_at_k_bootstrap_95_ci'][0]*100:.1f}%, {b['avg_at_k_bootstrap_95_ci'][1]*100:.1f}%]` | "
                f"{b['mean_reward']:+.3f} | `{b['git_commit'] or '—'}` |"
            )
            c_row = (
                f"| Candidate | `{c['label']}` | {ck} | **{c['pass_rate']*100:.1f}%** | "
                f"{c['valid_json_rate']*100:.1f}% | {_fmt_opt_pct(c.get('audit_pass_rate_given_valid_json'))} | "
                f"`[{c['avg_at_k_bootstrap_95_ci'][0]*100:.1f}%, {c['avg_at_k_bootstrap_95_ci'][1]*100:.1f}%]` | "
                f"{c['mean_reward']:+.3f} | `{c['git_commit'] or '—'}` |"
            )
        else:
            header_cols = "| Role | Model | Rollouts/Ep (k) | `avg@k` Accuracy | Bootstrap 95% CI | Mean Reward | Git Commit |"
            sep_cols = "|---|---|---:|---:|---|---:|---|"
            b_row = (
                f"| Base | `{b['label']}` | {bk} | **{b['pass_rate']*100:.1f}%** | "
                f"`[{b['avg_at_k_bootstrap_95_ci'][0]*100:.1f}%, {b['avg_at_k_bootstrap_95_ci'][1]*100:.1f}%]` | "
                f"{b['mean_reward']:+.3f} | `{b['git_commit'] or '—'}` |"
            )
            c_row = (
                f"| Candidate | `{c['label']}` | {ck} | **{c['pass_rate']*100:.1f}%** | "
                f"`[{c['avg_at_k_bootstrap_95_ci'][0]*100:.1f}%, {c['avg_at_k_bootstrap_95_ci'][1]*100:.1f}%]` | "
                f"{c['mean_reward']:+.3f} | `{c['git_commit'] or '—'}` |"
            )
        lines = [
            f"# CosmReg-Gym Multi-Rollout Paired Checkpoint Comparison (n = {n} episodes, base k={bk}, cand k={ck})",
            "",
            "## Model Summary (`avg@k` with Episode-Level Bootstrap 95% CIs)",
            "",
            header_cols,
            sep_cols,
            b_row,
            c_row,
            "",
            "## Paired Episode-Level Significance (`mean(avg@k_after - avg@k_before)`)",
            "",
            (
                f"- **`avg@k` Accuracy Delta:** **{ad['delta_pp']:+.2f} pp** "
                f"(paired bootstrap 95% CI: `[{ad['paired_bootstrap_95_ci_pp'][0]:+.2f} pp, "
                f"{ad['paired_bootstrap_95_ci_pp'][1]:+.2f} pp]`, {report['bootstrap_samples']:,} resamples)"
            ),
            f"- **Paired Sign-Flip Permutation p-value:** **`{ad['sign_flip_permutation_p']:.6f}`**",
            (
                f"- **Mean Reward Delta:** **{rd['delta']:+.4f}** "
                f"(paired bootstrap 95% CI: `[{rd['paired_bootstrap_95_ci'][0]:+.4f}, "
                f"{rd['paired_bootstrap_95_ci'][1]:+.4f}]`)"
            ),
        ]
        if has_vj:
            lines.append(f"- **Valid-JSON Delta:** **{ad['valid_json_delta_pp']:+.2f} pp**")

    if report.get("per_axis"):
        lines.extend(
            [
                "",
                "## Per-Axis Statutory Lift Breakdown",
                "",
                "| Statutory Axis | Base | Candidate | Delta | Bootstrap 95% CI | Sign-Flip p |",
                "|---|---:|---:|---:|---|---:|",
            ]
        )
        for ax in AXIS_KEYS:
            axd = report["per_axis"][ax]
            lines.append(
                f"| {axd['label']} | {axd['base_pass_rate']*100:.1f}% "
                f"| {axd['candidate_pass_rate']*100:.1f}% | **{axd['delta_pp']:+.1f} pp** "
                f"| `[{axd['paired_bootstrap_95_ci_pp'][0]:+.1f}, {axd['paired_bootstrap_95_ci_pp'][1]:+.1f}]` "
                f"| {axd['sign_flip_permutation_p']:.4f} |"
            )

    if report.get("per_family"):
        lines.extend(
            [
                "",
                "## Per-Family Breakdown",
                "",
            ]
        )
        if is_single:
            lines.extend(
                [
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
        else:
            lines.extend(
                [
                    "| Family | n | Base `avg@k` | Candidate `avg@k` | Delta | Sign-Flip p |",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for fam, fdata in report["per_family"].items():
                lines.append(
                    f"| `{fam}` | {fdata['n']} | {fdata['base_pass_rate']*100:.1f}% | "
                    f"{fdata['candidate_pass_rate']*100:.1f}% | {fdata['delta_pass_rate']*100:+.1f} pp | "
                    f"{fdata['sign_flip_permutation_p']:.4f} |"
                )

    if report.get("seed_type_paired"):
        lines.extend(
            [
                "",
                "## Honest Stage 3 Seed-Type Breakdown (Decoy vs. Real-Violation)",
                "",
                "| Seed Type | Seeds | Base Pass | Candidate Pass | Delta | Bootstrap 95% CI | Sign-Flip p | Base Rew | Cand Rew | Δ Rew |",
                "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
            ]
        )
        for st_key, st_label in (("real_violation", "Real-Violation (Decision Metric)"), ("decoy", "Compliant Decoys (Guardrail)")):
            sd = report["seed_type_paired"].get(st_key) or {}
            if not sd.get("n_seeds"):
                continue
            lines.append(
                f"| {st_label} | {sd['n_seeds']} | {sd['base_pass_rate']*100:.1f}% | "
                f"{sd['candidate_pass_rate']*100:.1f}% | **{sd['delta_pp']:+.2f} pp** | "
                f"`[{sd['paired_bootstrap_95_ci_pp'][0]:+.2f}, {sd['paired_bootstrap_95_ci_pp'][1]:+.2f}]` | "
                f"{sd['sign_flip_permutation_p']:.6f} | {sd['base_mean_reward']:+.4f} | "
                f"{sd['candidate_mean_reward']:+.4f} | {sd['reward_delta']:+.4f} |"
            )

    if report.get("per_rule_paired"):
        lines.extend(
            [
                "",
                "## Per-Rule Recall & Precision Breakdown (Submitted Audits)",
                "",
                "| Rule ID | Base Recall | Cand Recall | Δ Recall | Base Prec (FP) | Cand Prec (FP) |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for rid, rd_rule in report["per_rule_paired"].items():
            b_rec_str = (
                f"{rd_rule['base_recall']*100:.1f}% ({rd_rule['base_matched']}/{rd_rule['base_gt_submitted']})"
                if rd_rule["base_recall"] is not None
                else "—"
            )
            c_rec_str = (
                f"{rd_rule['candidate_recall']*100:.1f}% ({rd_rule['candidate_matched']}/{rd_rule['candidate_gt_submitted']})"
                if rd_rule["candidate_recall"] is not None
                else "—"
            )
            d_rec_str = (
                f"**{rd_rule['recall_delta_pp']:+.1f} pp**"
                if rd_rule["recall_delta_pp"] is not None
                else "—"
            )
            b_prec_str = (
                f"{rd_rule['base_precision']*100:.1f}% ({rd_rule['base_fp']})"
                if rd_rule["base_precision"] is not None
                else f"— ({rd_rule['base_fp']})"
            )
            c_prec_str = (
                f"{rd_rule['candidate_precision']*100:.1f}% ({rd_rule['candidate_fp']})"
                if rd_rule["candidate_precision"] is not None
                else f"— ({rd_rule['candidate_fp']})"
            )
            lines.append(
                f"| `{rid}` | {b_rec_str} | {c_rec_str} | {d_rec_str} | {b_prec_str} | {c_prec_str} |"
            )

    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Paired statistical comparison of two CosmReg-Gym checkpoints over identical seeds "
            "(supports k=1 McNemar/Wilson and multi-rollout avg@k bootstrap + sign-flip permutation)."
        )
    )
    parser.add_argument(
        "--base",
        type=Path,
        nargs="+",
        required=True,
        help="Baseline run JSON path(s) (.json or .json.gz; pass multiple files to aggregate multi-rollout k>1).",
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        nargs="+",
        required=True,
        help="Candidate run JSON path(s) (.json or .json.gz; pass multiple files to aggregate multi-rollout k>1).",
    )
    parser.add_argument("--base-label", type=str, default=None, help="Optional display label for base model.")
    parser.add_argument(
        "--candidate-label", type=str, default=None, help="Optional display label for candidate model."
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10_000,
        help="Number of paired bootstrap / sign-flip Monte Carlo resamples (default: 10000).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument(
        "--include-valid-json",
        action="store_true",
        help="Include Valid-JSON Rate and Audit Pass | Valid metrics in JSON and Markdown output.",
    )
    parser.add_argument(
        "--include-stage3-metrics",
        action="store_true",
        help="Include honest Stage 3 metrics and paired decoy vs. real-violation significance tables (default off for frozen v0.2.* parity).",
    )
    parser.add_argument("--out-json", type=Path, default=None, help="Optional output path for JSON stats.")
    parser.add_argument("--out-md", type=Path, default=None, help="Optional output path for Markdown table.")
    args = parser.parse_args(argv)

    base_payloads = [load_json_maybe_gzip(p) for p in args.base]
    cand_payloads = [load_json_maybe_gzip(p) for p in args.candidate]
    report = compare_run_payloads(
        base_payloads,
        cand_payloads,
        base_label=args.base_label,
        cand_label=args.candidate_label,
        n_bootstrap=args.bootstrap_samples,
        seed=args.seed,
        include_valid_json=args.include_valid_json,
        include_stage3_metrics=args.include_stage3_metrics,
    )
    md = render_comparison_markdown(report)
    print(md, end="")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
