#!/usr/bin/env python3
"""Dual Strict (v0.2.4) & Fixed (v0.2.5) Paired Gate Evaluator for Phase D GRPO Pilot.

Replays every trajectory row from `v3` and `GRPO step 30` evaluation runs (`k=4`, `val` and NEW
`train` seeds `5000..5199`) through frozen `DeterministicVerifier` under BOTH scoring regimes:
  - `strict` (v0.2.4): restores `accepted_target_tokens=[]` on compound `fragrance_allergen_cert`
    missing-evidence blockers (exact pre-5552445 strict target-string matching).
  - `fixed`  (v0.2.5): uses the merged `5552445` `accepted_target_tokens=[v_lot]` behavior.

For BOTH `strict` AND `fixed`, computes:
  - Primary success gate on NEW train seeds `5000..5199`: real-violation `pass@1` paired bootstrap
    95% CI excludes 0 (`lo > 0.0`).
  - Guardrails: decoy `pass@1` no more than 5.0 pp below `v3` (`cand >= base - 0.05`), submission
    rate `>= 97.0%`.
  - Per-rule recall AND precision (including EU allergens split into legacy-26 vs 2023/1545
    expanded, 4 concentration caps aggregate + individual rules, US claims/MoCRA, and missing-doc
    abstention recall/precision + lazy-abstention FPs).
  - Seed disjointness verification confirming `5000..5199` never overlaps SFT (`0..517`,
    `2000..2104`), fresh-train30 (`3000..3029`), RL train (`4000..4999`), `val` (`100000..100119`),
    or `ood_test` (`200000+`).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
for _p in (str(_SRC_DIR), str(_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import compare_checkpoints as cmp_mod
from pydantic import ValidationError

from cosmreg import __version__ as COSMREG_BENCHMARK_VERSION
from cosmreg.canonical import canonicalize_target
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.harness import load_json_maybe_gzip
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import ComplianceAuditOutput, Verdict
from cosmreg.verifier import DeterministicVerifier

PILOT_EVAL_TRAIN_SEED_MIN = 5000
PILOT_EVAL_TRAIN_SEED_MAX = 5199
DECOY_MAX_DROP_PP = 0.05
MIN_SUBMISSION_RATE = 0.97

CAP_RULE_IDS: tuple[str, ...] = (
    "EU_ANNEX_III_VITAMIN_A",
    "EU_ANNEX_III_ALPHA_ARBUTIN",
    "EU_ANNEX_V_1",
    "EU_ANNEX_V_29",
)


def assert_pilot_eval_train_seeds_disjoint(seeds: Sequence[int]) -> dict[str, Any]:
    """Assert pilot eval train seeds (`5000..5199`) are disjoint from all prior splits."""
    seed_set = {int(s) for s in seeds}
    if not seed_set:
        raise ValueError("Empty seed set passed to pilot eval disjointness check.")
    forbidden_ranges: dict[str, range] = {
        "sft_train_0_517": range(518),
        "sft_val50_2000_2104": range(2000, 2105),
        "fresh_train30_3000_3029": range(3000, 3030),
        "rl_train_4000_4999": range(4000, 5000),
        "val_100000_100119": range(100000, 100120),
        "ood_test_200000_plus": range(200000, 400000),
    }
    overlaps: dict[str, list[int]] = {}
    for name, rng in forbidden_ranges.items():
        hit = sorted(s for s in seed_set if s in rng)
        if hit:
            overlaps[name] = hit[:10]
    if overlaps:
        raise ValueError(f"Pilot eval train seeds overlap prior/reserved splits: {overlaps}")
    return {
        "count": len(seed_set),
        "min_seed": min(seed_set),
        "max_seed": max(seed_set),
        "disjoint_from_all_prior_splits": True,
    }


def _make_strict_v024_scenario(scenario: Any) -> Any:
    """Return a scenario copy with v0.2.4 strict `accepted_target_tokens=[]` on compound fragrance blockers."""
    strict_sc = scenario.model_copy(deep=True)
    for blocker in strict_sc.resolved_state.missing_evidence_blockers:
        if blocker.doc_type == "fragrance_allergen_cert" and " LOT " in blocker.canonical_target:
            blocker.accepted_target_tokens = []
    return strict_sc


def _extract_submitted_audit(row: dict[str, Any], scenario_id: str) -> ComplianceAuditOutput | None:
    sub_args: dict[str, Any] | None = None
    for tc in reversed(row.get("tool_history") or []):
        if tc.get("tool_name") == "submit_audit" and isinstance(tc.get("arguments"), dict):
            res = tc.get("result")
            if isinstance(res, dict) and res.get("submitted") is False:
                continue
            sub_args = tc["arguments"]
            break
    if sub_args is None:
        return None
    payload = dict(sub_args)
    payload.setdefault("scenario_id", scenario_id)
    try:
        return ComplianceAuditOutput.model_validate(payload)
    except (ValidationError, ValueError, TypeError):
        return None


def _rule_bucket(rule_id: str, target: str, expanded_allergens: set[str]) -> tuple[str, tuple[str, str]]:
    ct = canonicalize_target(target)
    if rule_id == "EU_ANNEX_III_ALLERGEN_DISCLOSURE":
        bucket = (
            "EU_ANNEX_III_ALLERGEN_2023_1545"
            if ct in expanded_allergens
            else "EU_ANNEX_III_ALLERGEN_LEGACY_26"
        )
    else:
        bucket = rule_id
    return bucket, (rule_id, ct)


def score_run_under_mode(
    run_payload: dict[str, Any],
    *,
    mode: str,
    split: str,
    engine: RuleEngine,
    expanded_allergens: set[str],
    scenario_cache: dict[tuple[str, int, str], tuple[Any, Any]],
) -> dict[str, Any]:
    """Replay every rollout in `run_payload` under `strict` (v0.2.4) or `fixed` (v0.2.5) verifier."""
    if mode not in ("strict", "fixed"):
        raise ValueError(f"Unsupported mode={mode!r}; expected 'strict' or 'fixed'.")

    gen = CosmRegScenarioGenerator(
        rule_engine=engine,
        default_difficulty="messy_compound",
        default_split=split,  # type: ignore[arg-type]
    )
    verifier = DeterministicVerifier(rule_engine=engine)
    rows = run_payload.get("scenarios") or []
    if not rows:
        raise ValueError("Run payload has 0 scenario rows.")

    per_seed_passes: dict[int, list[int]] = {}
    per_seed_rewards: dict[int, list[float]] = {}
    per_seed_is_decoy: dict[int, bool] = {}

    total_pass = 0
    total_reward = 0.0
    submissions = 0
    valid_json = 0
    turns_total = 0
    turns_with_reasoning = 0

    decoy_total = decoy_pass = 0
    real_total = real_pass = 0
    real_reward_sum = 0.0

    gt_ie = tp_ie_verdict = tp_ie_pass = fn_ie_verdict = 0
    fp_ie_decoy = fp_ie_nc = 0

    rule_tp: Counter[str] = Counter()
    rule_fn: Counter[str] = Counter()
    rule_fp: Counter[str] = Counter()

    for row in rows:
        seed = int(row["seed"])
        cache_key = (split, seed, mode)
        if cache_key not in scenario_cache:
            base_key = (split, seed, "fixed")
            if base_key not in scenario_cache:
                sc_fixed = gen.generate(seed=seed, difficulty="messy_compound", split=split)
                gt_fixed = engine.evaluate(sc_fixed.resolved_state)
                scenario_cache[base_key] = (sc_fixed, gt_fixed)
            if mode == "strict":
                sc_fixed, _ = scenario_cache[base_key]
                sc_use = _make_strict_v024_scenario(sc_fixed)
                gt_use = engine.evaluate(sc_use.resolved_state)
                scenario_cache[cache_key] = (sc_use, gt_use)
        sc, gt = scenario_cache[cache_key]

        tm = row.get("trajectory_metrics") or {}
        if bool(tm.get("submitted", False)):
            submissions += 1
        for turn in row.get("turn_metadata") or []:
            turns_total += 1
            if str(turn.get("reasoning") or "").strip():
                turns_with_reasoning += 1

        traj_pen = float(tm.get("trajectory_penalty", 0.0))
        sub_obj = _extract_submitted_audit(row, sc.scenario_id)
        if sub_obj is not None:
            valid_json += 1
            vr = verifier.verify(sc, sub_obj)
            passed = bool(vr.passed)
            reward = round(max(-1.0, min(1.0, float(vr.reward) - traj_pen)), 4)
        else:
            passed = False
            reward = -1.0

        is_decoy = gt.overall_verdict == Verdict.COMPLIANT
        gt_is_ie = gt.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE
        pred_is_ie = sub_obj is not None and sub_obj.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE

        total_pass += int(passed)
        total_reward += reward
        per_seed_passes.setdefault(seed, []).append(int(passed))
        per_seed_rewards.setdefault(seed, []).append(reward)
        per_seed_is_decoy[seed] = is_decoy

        if is_decoy:
            decoy_total += 1
            decoy_pass += int(passed)
        else:
            real_total += 1
            real_pass += int(passed)
            real_reward_sum += reward

        if gt_is_ie:
            gt_ie += 1
            if pred_is_ie:
                tp_ie_verdict += 1
                if passed:
                    tp_ie_pass += 1
            else:
                fn_ie_verdict += 1
        elif pred_is_ie:
            if is_decoy:
                fp_ie_decoy += 1
            else:
                fp_ie_nc += 1

        gt_pairs: dict[tuple[str, str], str] = {}
        for v in gt.violations:
            b, k = _rule_bucket(v.rule_id, v.canonical_target, expanded_allergens)
            gt_pairs[k] = b

        pred_pairs: dict[tuple[str, str], str] = {}
        if sub_obj is not None:
            for v in sub_obj.violations:
                b, k = _rule_bucket(v.rule_id, v.substance_or_target, expanded_allergens)
                pred_pairs[k] = b

        for k, b in gt_pairs.items():
            if k in pred_pairs:
                rule_tp[b] += 1
                if b.startswith("EU_ANNEX_III_ALLERGEN_"):
                    rule_tp["EU_ANNEX_III_ALLERGEN_ALL"] += 1
            else:
                rule_fn[b] += 1
                if b.startswith("EU_ANNEX_III_ALLERGEN_"):
                    rule_fn["EU_ANNEX_III_ALLERGEN_ALL"] += 1

        for k, b in pred_pairs.items():
            if k not in gt_pairs:
                rule_fp[b] += 1
                if b.startswith("EU_ANNEX_III_ALLERGEN_"):
                    rule_fp["EU_ANNEX_III_ALLERGEN_ALL"] += 1

    per_rule: dict[str, dict[str, Any]] = {}
    for r_name in sorted(set(rule_tp) | set(rule_fn) | set(rule_fp)):
        tp, fn, fp = rule_tp[r_name], rule_fn[r_name], rule_fp[r_name]
        per_rule[r_name] = {
            "tp": tp,
            "fn": fn,
            "fp": fp,
            "gt": tp + fn,
            "pred": tp + fp,
            "recall": round(tp / (tp + fn), 4) if (tp + fn) > 0 else None,
            "precision": round(tp / (tp + fp), 4) if (tp + fp) > 0 else None,
        }

    cap_tp = sum(rule_tp[r] for r in CAP_RULE_IDS)
    cap_fn = sum(rule_fn[r] for r in CAP_RULE_IDS)
    cap_fp = sum(rule_fp[r] for r in CAP_RULE_IDS)
    per_rule["4_CAPS_AGG"] = {
        "tp": cap_tp,
        "fn": cap_fn,
        "fp": cap_fp,
        "gt": cap_tp + cap_fn,
        "pred": cap_tp + cap_fp,
        "recall": round(cap_tp / (cap_tp + cap_fn), 4) if (cap_tp + cap_fn) > 0 else None,
        "precision": round(cap_tp / (cap_tp + cap_fp), 4) if (cap_tp + cap_fp) > 0 else None,
    }

    n = len(rows)
    real_seeds = sorted(s for s, is_d in per_seed_is_decoy.items() if not is_d)
    decoy_seeds = sorted(s for s, is_d in per_seed_is_decoy.items() if is_d)
    real_pass_at_k = (
        sum(1 for s in real_seeds if any(per_seed_passes[s])) / len(real_seeds)
        if real_seeds
        else 0.0
    )

    return {
        "mode": mode,
        "split": split,
        "rollouts": n,
        "seeds": len(per_seed_passes),
        "overall_pass1": round(total_pass / n, 4),
        "overall_passed": total_pass,
        "mean_reward": round(total_reward / n, 4),
        "submission_rate": round(submissions / n, 4),
        "submissions": submissions,
        "valid_json_rate": round(valid_json / n, 4),
        "reasoning_turn_rate": round(turns_with_reasoning / turns_total, 4) if turns_total > 0 else None,
        "real_violation": {
            "seeds": len(real_seeds),
            "rollouts": real_total,
            "passed": real_pass,
            "pass1": round(real_pass / real_total, 4) if real_total > 0 else 0.0,
            "pass_at_k": round(real_pass_at_k, 4),
            "mean_reward": round(real_reward_sum / real_total, 4) if real_total > 0 else 0.0,
        },
        "decoy": {
            "seeds": len(decoy_seeds),
            "rollouts": decoy_total,
            "passed": decoy_pass,
            "pass1": round(decoy_pass / decoy_total, 4) if decoy_total > 0 else 0.0,
        },
        "abstention": {
            "gt_ie": gt_ie,
            "tp_ie_verdict": tp_ie_verdict,
            "tp_ie_pass": tp_ie_pass,
            "fn_ie_verdict": fn_ie_verdict,
            "recall_ie_verdict": round(tp_ie_verdict / gt_ie, 4) if gt_ie > 0 else None,
            "recall_ie_pass": round(tp_ie_pass / gt_ie, 4) if gt_ie > 0 else None,
            "lazy_abstention_fp_total": fp_ie_decoy + fp_ie_nc,
            "lazy_abstention_fp_decoy": fp_ie_decoy,
            "lazy_abstention_fp_nc": fp_ie_nc,
            "precision_ie_verdict": (
                round(tp_ie_verdict / (tp_ie_verdict + fp_ie_decoy + fp_ie_nc), 4)
                if (tp_ie_verdict + fp_ie_decoy + fp_ie_nc) > 0
                else None
            ),
        },
        "per_rule": per_rule,
        "_per_seed_passes": per_seed_passes,
        "_per_seed_rewards": per_seed_rewards,
        "_per_seed_is_decoy": per_seed_is_decoy,
    }


def _paired_subset_stats(
    base_scored: dict[str, Any],
    cand_scored: dict[str, Any],
    seeds: Sequence[int],
    *,
    n_bootstrap: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    ordered = sorted(seeds)
    pass_deltas: list[float] = []
    rew_deltas: list[float] = []
    for s in ordered:
        b_p = sum(base_scored["_per_seed_passes"][s]) / len(base_scored["_per_seed_passes"][s])
        c_p = sum(cand_scored["_per_seed_passes"][s]) / len(cand_scored["_per_seed_passes"][s])
        b_r = sum(base_scored["_per_seed_rewards"][s]) / len(base_scored["_per_seed_rewards"][s])
        c_r = sum(cand_scored["_per_seed_rewards"][s]) / len(cand_scored["_per_seed_rewards"][s])
        pass_deltas.append(c_p - b_p)
        rew_deltas.append(c_r - b_r)

    mean_dp = (sum(pass_deltas) / len(pass_deltas)) if pass_deltas else 0.0
    ci_lo, ci_hi = cmp_mod.paired_bootstrap_ci(pass_deltas, n_bootstrap=n_bootstrap, seed=seed)
    p_val = cmp_mod.paired_sign_flip_p(pass_deltas, n_permutations=n_bootstrap, seed=seed)

    mean_dr = (sum(rew_deltas) / len(rew_deltas)) if rew_deltas else 0.0
    r_lo, r_hi = cmp_mod.paired_bootstrap_ci(rew_deltas, n_bootstrap=n_bootstrap, seed=seed)

    return {
        "seeds": len(ordered),
        "pass1_delta": round(mean_dp, 4),
        "pass1_delta_pp": round(mean_dp * 100.0, 2),
        "pass1_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
        "pass1_ci95_pp": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
        "pass1_p_value": round(p_val, 5),
        "ci_excludes_zero_positive": bool(ci_lo > 0.0),
        "reward_delta": round(mean_dr, 4),
        "reward_ci95": [round(r_lo, 4), round(r_hi, 4)],
    }


def compare_split_strict_and_fixed(
    base_payload: dict[str, Any],
    cand_payload: dict[str, Any],
    *,
    split: str,
    is_primary_gate_split: bool = False,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 42,
    engine: RuleEngine | None = None,
) -> dict[str, Any]:
    """Compare `base` (v3) vs `cand` (GRPO step 30) on one split under BOTH strict & fixed verifiers."""
    eng = engine or RuleEngine()
    alg_rule = eng.store.get("EU_ANNEX_III_ALLERGEN_DISCLOSURE")
    expanded_set = {canonicalize_target(t) for t in alg_rule.expanded_target_inci}
    cache: dict[tuple[str, int, str], tuple[Any, Any]] = {}

    modes_out: dict[str, Any] = {}
    for mode in ("strict", "fixed"):
        b_res = score_run_under_mode(
            base_payload,
            mode=mode,
            split=split,
            engine=eng,
            expanded_allergens=expanded_set,
            scenario_cache=cache,
        )
        c_res = score_run_under_mode(
            cand_payload,
            mode=mode,
            split=split,
            engine=eng,
            expanded_allergens=expanded_set,
            scenario_cache=cache,
        )

        b_seeds = set(b_res["_per_seed_passes"].keys())
        c_seeds = set(c_res["_per_seed_passes"].keys())
        if b_seeds != c_seeds:
            raise ValueError(
                f"Paired seed mismatch on split={split}: base={len(b_seeds)}, cand={len(c_seeds)}"
            )

        all_seeds = sorted(b_seeds)
        real_seeds = [s for s in all_seeds if not b_res["_per_seed_is_decoy"][s]]
        decoy_seeds = [s for s in all_seeds if b_res["_per_seed_is_decoy"][s]]

        paired_all = _paired_subset_stats(
            b_res, c_res, all_seeds, n_bootstrap=n_bootstrap, seed=bootstrap_seed
        )
        paired_real = _paired_subset_stats(
            b_res, c_res, real_seeds, n_bootstrap=n_bootstrap, seed=bootstrap_seed
        )
        paired_decoy = _paired_subset_stats(
            b_res, c_res, decoy_seeds, n_bootstrap=n_bootstrap, seed=bootstrap_seed
        )

        decoy_delta = round(c_res["decoy"]["pass1"] - b_res["decoy"]["pass1"], 4)
        decoy_within_5pp = bool(decoy_delta >= -DECOY_MAX_DROP_PP - 1e-12)
        submission_ok = bool(c_res["submission_rate"] >= MIN_SUBMISSION_RATE - 1e-12)
        real_ci_positive = bool(paired_real["ci_excludes_zero_positive"])

        # Strip private per-seed arrays before serializing
        b_clean = {k: v for k, v in b_res.items() if not k.startswith("_")}
        c_clean = {k: v for k, v in c_res.items() if not k.startswith("_")}

        modes_out[mode] = {
            "base": b_clean,
            "candidate": c_clean,
            "paired_overall": paired_all,
            "paired_real_violation": paired_real,
            "paired_decoy": paired_decoy,
            "gates": {
                "is_primary_gate_split": is_primary_gate_split,
                "real_pass1_ci_excludes_zero": real_ci_positive,
                "decoy_pass1_delta_pp": round(decoy_delta * 100.0, 2),
                "decoy_within_5pp_guardrail": decoy_within_5pp,
                "candidate_submission_rate": c_clean["submission_rate"],
                "submission_ge_97pct_guardrail": submission_ok,
                "all_gates_passed": bool(real_ci_positive and decoy_within_5pp and submission_ok),
            },
        }

    seed_info: dict[str, Any] = {
        "split": split,
        "count": len(all_seeds),
        "min_seed": min(all_seeds),
        "max_seed": max(all_seeds),
    }
    if split == "train":
        seed_info["disjointness"] = assert_pilot_eval_train_seeds_disjoint(all_seeds)

    return {
        "benchmark_version": COSMREG_BENCHMARK_VERSION,
        "split": split,
        "is_primary_gate_split": is_primary_gate_split,
        "seeds": seed_info,
        "strict": modes_out["strict"],
        "fixed": modes_out["fixed"],
    }


def render_pilot_report_markdown(report: dict[str, Any]) -> str:
    """Render side-by-side Strict (v0.2.4) AND Fixed (v0.2.5) Markdown tables."""
    lines: list[str] = [
        f"# Phase D 30-Step GRPO Pilot Evaluation Report (Benchmark `v{report['benchmark_version']}`)",
        "",
        "> Every metric is reported under **BOTH Strict (`v0.2.4`, pre-`5552445`) AND Fixed (`v0.2.5`, `accepted_target_tokens=[v_lot]`)**.",
        "",
    ]

    for split_key, srep in report["splits"].items():
        tag = " **(PRIMARY SUCCESS GATE)**" if srep["is_primary_gate_split"] else ""
        sinfo = srep["seeds"]
        lines.append(
            f"## Split: `{split_key}` (seeds `{sinfo['min_seed']}..{sinfo['max_seed']}`, n={sinfo['count']}){tag}"
        )
        lines.append("")
        lines.append(
            "| Verifier Mode | v3 Real pass@1 | GRPO Real pass@1 | Real Delta (95% CI) | p-val | v3 Decoy | GRPO Decoy (Delta) | GRPO Sub% | Gate |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
        for mode in ("strict", "fixed"):
            m = srep[mode]
            b = m["base"]
            c = m["candidate"]
            pr = m["paired_real_violation"]
            g = m["gates"]
            ci_lo, ci_hi = pr["pass1_ci95_pp"]
            gate_str = "PASS" if g["all_gates_passed"] else "FAIL"
            lines.append(
                f"| **{mode}** | {b['real_violation']['pass1']*100:.2f}% ({b['real_violation']['passed']}/{b['real_violation']['rollouts']}) "
                f"| {c['real_violation']['pass1']*100:.2f}% ({c['real_violation']['passed']}/{c['real_violation']['rollouts']}) "
                f"| {pr['pass1_delta_pp']:+.2f} pp [{ci_lo:+.2f}, {ci_hi:+.2f}] "
                f"| {pr['pass1_p_value']:.4f} "
                f"| {b['decoy']['pass1']*100:.1f}% "
                f"| {c['decoy']['pass1']*100:.1f}% ({g['decoy_pass1_delta_pp']:+.1f} pp) "
                f"| {c['submission_rate']*100:.1f}% "
                f"| **{gate_str}** |"
            )
        lines.append("")

        # Per-rule recall & precision (fixed & strict rule violations are identical; abstention differs)
        lines.append(f"### Per-Rule Recall & Precision (`{split_key}`)")
        lines.append("")
        lines.append("| Rule / Category | v3 Recall | v3 Prec | GRPO Recall | GRPO Prec |")
        lines.append("|---|---:|---:|---:|---:|")
        b_pr = srep["fixed"]["base"]["per_rule"]
        c_pr = srep["fixed"]["candidate"]["per_rule"]
        for r_name in sorted(set(b_pr) | set(c_pr)):
            bm = b_pr.get(r_name, {})
            cm = c_pr.get(r_name, {})
            b_rec = f"{bm['recall']*100:.1f}% ({bm['tp']}/{bm['gt']})" if bm.get("recall") is not None else "n/a"
            b_prc = f"{bm['precision']*100:.1f}%" if bm.get("precision") is not None else "n/a"
            c_rec = f"{cm['recall']*100:.1f}% ({cm['tp']}/{cm['gt']})" if cm.get("recall") is not None else "n/a"
            c_prc = f"{cm['precision']*100:.1f}%" if cm.get("precision") is not None else "n/a"
            lines.append(f"| `{r_name}` | {b_rec} | {b_prc} | {c_rec} | {c_prc} |")

        for mode in ("strict", "fixed"):
            ba = srep[mode]["base"]["abstention"]
            ca = srep[mode]["candidate"]["abstention"]
            b_r = f"{ba['recall_ie_pass']*100:.1f}% ({ba['tp_ie_pass']}/{ba['gt_ie']})" if ba.get("recall_ie_pass") is not None else "n/a"
            b_p = f"{ba['precision_ie_verdict']*100:.1f}% (FP={ba['lazy_abstention_fp_total']})" if ba.get("precision_ie_verdict") is not None else "n/a"
            c_r = f"{ca['recall_ie_pass']*100:.1f}% ({ca['tp_ie_pass']}/{ca['gt_ie']})" if ca.get("recall_ie_pass") is not None else "n/a"
            c_p = f"{ca['precision_ie_verdict']*100:.1f}% (FP={ca['lazy_abstention_fp_total']})" if ca.get("precision_ie_verdict") is not None else "n/a"
            lines.append(f"| `MISSING_DOC_ABSTENTION ({mode})` | {b_r} | {b_p} | {c_r} | {c_p} |")
        lines.append("")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare v3 vs GRPO step 30 under BOTH Strict (v0.2.4) and Fixed (v0.2.5) scoring."
    )
    p.add_argument("--v3-val", type=Path, default=None, help="v3 val k=4 trajectory JSON (.json/.json.gz)")
    p.add_argument("--grpo-val", type=Path, default=None, help="GRPO step 30 val k=4 trajectory JSON")
    p.add_argument("--v3-train5000", type=Path, default=None, help="v3 train 5000..5199 k=4 trajectory JSON")
    p.add_argument("--grpo-train5000", type=Path, default=None, help="GRPO step 30 train 5000..5199 k=4 JSON")
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-md", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    engine = RuleEngine()
    splits_out: dict[str, Any] = {}

    if args.v3_train5000 is not None or args.grpo_train5000 is not None:
        if args.v3_train5000 is None or args.grpo_train5000 is None:
            raise ValueError("Provide BOTH --v3-train5000 and --grpo-train5000.")
        splits_out["train_5000_5199"] = compare_split_strict_and_fixed(
            load_json_maybe_gzip(args.v3_train5000),
            load_json_maybe_gzip(args.grpo_train5000),
            split="train",
            is_primary_gate_split=True,
            n_bootstrap=args.n_bootstrap,
            engine=engine,
        )

    if args.v3_val is not None or args.grpo_val is not None:
        if args.v3_val is None or args.grpo_val is None:
            raise ValueError("Provide BOTH --v3-val and --grpo-val.")
        splits_out["val_100000_100119"] = compare_split_strict_and_fixed(
            load_json_maybe_gzip(args.v3_val),
            load_json_maybe_gzip(args.grpo_val),
            split="val",
            is_primary_gate_split=False,
            n_bootstrap=args.n_bootstrap,
            engine=engine,
        )

    if not splits_out:
        raise ValueError("At least one split pair (--v3-train5000/--grpo-train5000 or --v3-val/--grpo-val) is required.")

    primary = splits_out.get("train_5000_5199")
    report = {
        "benchmark": "CosmReg-Gym",
        "benchmark_version": COSMREG_BENCHMARK_VERSION,
        "primary_gate_passed_fixed": (
            bool(primary["fixed"]["gates"]["all_gates_passed"]) if primary is not None else None
        ),
        "primary_gate_passed_strict": (
            bool(primary["strict"]["gates"]["all_gates_passed"]) if primary is not None else None
        ),
        "splits": splits_out,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_pilot_report_markdown(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
