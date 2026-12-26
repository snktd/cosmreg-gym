#!/usr/bin/env python3
"""Phase E Final OOD Evaluation Report — REPORT-ONLY (No Pass/Fail Gate).

Replays every trajectory row for all three models (`base`, `sft_v3_step160`, `grpo_step30`)
on `ood_test` (`seeds 200000..200119`, `k=4`) through frozen `DeterministicVerifier` under
BOTH Strict (`v0.2.4`, pre-`5552445`) AND Fixed (`v0.2.5`, `accepted_target_tokens=[v_lot]`).

This script is strictly REPORT-ONLY:
  - Contains NO pass/fail gate and NO model-selection logic.
  - Reports real-violation pass@1, decoy pass@1, overall pass@1, real pass@4, and telemetry
    for all three models.
  - Reports paired 95% bootstrap CIs (and sign-flip p-values) for:
      * GRPO step 30 vs. SFT v3 step_160
      * SFT v3 step_160 vs. Base Qwen/Qwen3.5-9B
      * GRPO step 30 vs. Base Qwen/Qwen3.5-9B
  - Reports per-rule recall and precision (all 4 OOD held-out rule families + aggregate,
    EU allergens split legacy-26 vs. 2023/1545 expanded, 4 concentration caps, US rules,
    and strict/fixed missing-doc abstention + lazy-abstention FPs).
  - Reports dedicated per-family breakdowns for EACH of the 4 held-out OOD families:
      1. `ood_paraben_acid_eq`       (`EU_ANNEX_V_12A`)
      2. `ood_bp3_spray_label`       (`EU_ANNEX_VI_4`, `EU_ANNEX_VI_4_LABEL`)
      3. `ood_m020_sunscreen_combo`  (`US_FDA_M020_COMBO`)
      4. `ood_kojic_acid_transition` (`EU_ANNEX_III_KOJIC_ACID`)
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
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
import eval_phase_d_pilot_report as pilot_rep

from cosmreg import __version__ as COSMREG_BENCHMARK_VERSION
from cosmreg.axis_attribution import attribute_episode_axes
from cosmreg.canonical import canonicalize_target
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.generator.splits import ALL_OOD_FAMILIES, OOD_HOLDOUT_RULE_IDS, SplitManager
from cosmreg.harness import load_json_maybe_gzip
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import Verdict
from cosmreg.verifier import DeterministicVerifier

MODEL_ORDER: tuple[str, str, str] = ("base", "sft_v3_step160", "grpo_step30")
MODEL_DISPLAY_NAMES: dict[str, str] = {
    "base": "Base (`Qwen/Qwen3.5-9B`)",
    "sft_v3_step160": "SFT v3 (`step_160`)",
    "grpo_step30": "GRPO (`step_30` LoRA)",
}

OOD_FAMILY_RULE_IDS: dict[str, tuple[str, ...]] = {
    "ood_paraben_acid_eq": ("EU_ANNEX_V_12A",),
    "ood_bp3_spray_label": ("EU_ANNEX_VI_4", "EU_ANNEX_VI_4_LABEL"),
    "ood_m020_sunscreen_combo": ("US_FDA_M020_COMBO",),
    "ood_kojic_acid_transition": ("EU_ANNEX_III_KOJIC_ACID",),
}

OOD_FAMILY_DESCRIPTIONS: dict[str, str] = {
    "ood_paraben_acid_eq": "Propyl/Butylparaben Acid-Eq Sum (`EU_ANNEX_V_12A`)",
    "ood_bp3_spray_label": "Benzophenone-3 Cap & Spray/Warning Label (`EU_ANNEX_VI_4` / `_LABEL`)",
    "ood_m020_sunscreen_combo": "US FDA OTC M020 Avobenzone Combo (`US_FDA_M020_COMBO`)",
    "ood_kojic_acid_transition": "Kojic Acid Transition Cutoff & Cap (`EU_ANNEX_III_KOJIC_ACID`)",
}

REPORT_ONLY_POLICY_NOTE = (
    "REPORT-ONLY final ood_test evaluation. No pass/fail gate; no training, tuning, "
    "checkpoint selection, or reruns based on this result."
)


def _extract_provenance(payload: dict[str, Any]) -> dict[str, Any]:
    ec = payload.get("eval_config") or {}
    sm = payload.get("server_metadata") or {}
    return {
        "benchmark_version": payload.get("benchmark_version") or ec.get("benchmark_version"),
        "model": ec.get("model") or payload.get("model"),
        "checkpoint_label": ec.get("checkpoint_label") or payload.get("checkpoint_label"),
        "vllm_version": ec.get("vllm_version") or sm.get("vllm_version"),
        "chat_template_sha256": ec.get("chat_template_sha256") or sm.get("chat_template_sha256"),
        "git_commit": payload.get("git_commit") or ec.get("git_commit"),
        "git_dirty": payload.get("git_dirty") if "git_dirty" in payload else ec.get("git_dirty"),
        "split": ec.get("split"),
        "difficulty": ec.get("difficulty"),
        "seed_start": ec.get("seed_start"),
        "count": ec.get("count"),
        "rollouts_per_example": ec.get("rollouts_per_example") or payload.get("rollouts_per_example"),
        "temperature": ec.get("temperature") if "temperature" in ec else payload.get("temperature"),
        "top_p": ec.get("top_p") if "top_p" in ec else payload.get("top_p"),
        "enable_thinking": (
            ec.get("enable_thinking") if "enable_thinking" in ec else payload.get("enable_thinking")
        ),
    }


def _score_model_for_ood(
    run_payload: dict[str, Any],
    *,
    mode: str,
    split: str,
    engine: RuleEngine,
    expanded_allergens: set[str],
    scenario_cache: dict[tuple[str, int, str], tuple[Any, Any]],
) -> dict[str, Any]:
    """Replay every rollout under `strict` (v0.2.4) or `fixed` (v0.2.5) and collect OOD family stats."""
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
    per_seed_ood_family: dict[int, str | None] = {}
    per_seed_axis1_passes: dict[int, list[int]] = {}
    per_seed_plan_is_violation: dict[int, bool] = {}

    total_pass = 0
    total_reward = 0.0
    stored_replay_reward_matches = 0
    stored_replay_pass_matches = 0
    submissions = 0
    valid_json = 0
    turns_sum = 0
    calls_sum = 0
    out_tok_sum = 0
    inv_calls = 0
    txt_only = 0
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

    fam_rule_tp: dict[str, int] = {f: 0 for f in ALL_OOD_FAMILIES}
    fam_rule_fn: dict[str, int] = {f: 0 for f in ALL_OOD_FAMILIES}
    fam_rule_fp: dict[str, int] = {f: 0 for f in ALL_OOD_FAMILIES}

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
                sc_use = pilot_rep._make_strict_v024_scenario(sc_fixed)
                gt_use = engine.evaluate(sc_use.resolved_state)
                scenario_cache[cache_key] = (sc_use, gt_use)
        sc, gt = scenario_cache[cache_key]

        plan = SplitManager.plan_episode(split, seed)  # type: ignore[arg-type]
        fam = plan.ood_family
        per_seed_ood_family[seed] = fam
        per_seed_plan_is_violation[seed] = plan.target_verdict != Verdict.COMPLIANT

        tm = row.get("trajectory_metrics") or {}
        if bool(tm.get("submitted", False)):
            submissions += 1
        turns_sum += int(tm.get("turns_used") or len(row.get("turn_metadata") or []))
        calls_sum += int(tm.get("tool_calls_used") or len(row.get("tool_history") or []))
        inv_calls += int(tm.get("invalid_tool_calls") or 0)
        txt_only += int(tm.get("text_only_turns") or 0)
        u_row = row.get("usage") or {}
        out_tok_sum += int(u_row.get("output_tokens") or u_row.get("completion_tokens") or 0)
        for turn in row.get("turn_metadata") or []:
            turns_total += 1
            if str(turn.get("reasoning") or "").strip():
                turns_with_reasoning += 1

        traj_pen = float(tm.get("trajectory_penalty", 0.0))
        sub_obj = pilot_rep._extract_submitted_audit(row, sc.scenario_id)
        if sub_obj is not None:
            valid_json += 1
            vr = verifier.verify(sc, sub_obj)
            passed = bool(vr.passed)
            reward = round(max(-1.0, min(1.0, float(vr.reward) - traj_pen)), 4)
            replay_row_for_axes = {
                "verification": vr.model_dump(mode="json"),
                "tool_history": row.get("tool_history") or [],
            }
            axis1_ok = bool(attribute_episode_axes(replay_row_for_axes)["axis_1_heldout_ood"]["passed"])
        else:
            passed = False
            reward = -1.0
            axis1_ok = False

        # Compare fixed-mode replay against stored verification block (if present)
        if mode == "fixed":
            stored_ver = row.get("verification") or {}
            if "reward" in stored_ver and abs(float(stored_ver["reward"]) - reward) <= 1e-4:
                stored_replay_reward_matches += 1
            if "passed" in stored_ver and bool(stored_ver["passed"]) == passed:
                stored_replay_pass_matches += 1

        is_decoy = gt.overall_verdict == Verdict.COMPLIANT
        gt_is_ie = gt.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE
        pred_is_ie = sub_obj is not None and sub_obj.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE

        total_pass += int(passed)
        total_reward += reward
        per_seed_passes.setdefault(seed, []).append(int(passed))
        per_seed_rewards.setdefault(seed, []).append(reward)
        per_seed_axis1_passes.setdefault(seed, []).append(int(axis1_ok))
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
            b, k = pilot_rep._rule_bucket(v.rule_id, v.canonical_target, expanded_allergens)
            gt_pairs[k] = b

        pred_pairs: dict[tuple[str, str], str] = {}
        if sub_obj is not None:
            for v in sub_obj.violations:
                b, k = pilot_rep._rule_bucket(v.rule_id, v.substance_or_target, expanded_allergens)
                pred_pairs[k] = b

        fam_rules = set(OOD_FAMILY_RULE_IDS.get(fam or "", ()))
        for k, b in gt_pairs.items():
            rid = k[0]
            if k in pred_pairs:
                rule_tp[b] += 1
                if b.startswith("EU_ANNEX_III_ALLERGEN_"):
                    rule_tp["EU_ANNEX_III_ALLERGEN_ALL"] += 1
                if rid in OOD_HOLDOUT_RULE_IDS:
                    rule_tp["OOD_HOLDOUT_RULES_AGG"] += 1
                if fam is not None and rid in fam_rules:
                    fam_rule_tp[fam] += 1
            else:
                rule_fn[b] += 1
                if b.startswith("EU_ANNEX_III_ALLERGEN_"):
                    rule_fn["EU_ANNEX_III_ALLERGEN_ALL"] += 1
                if rid in OOD_HOLDOUT_RULE_IDS:
                    rule_fn["OOD_HOLDOUT_RULES_AGG"] += 1
                if fam is not None and rid in fam_rules:
                    fam_rule_fn[fam] += 1

        for k, b in pred_pairs.items():
            if k not in gt_pairs:
                rid = k[0]
                rule_fp[b] += 1
                if b.startswith("EU_ANNEX_III_ALLERGEN_"):
                    rule_fp["EU_ANNEX_III_ALLERGEN_ALL"] += 1
                if rid in OOD_HOLDOUT_RULE_IDS:
                    rule_fp["OOD_HOLDOUT_RULES_AGG"] += 1
                if fam is not None and rid in fam_rules:
                    fam_rule_fp[fam] += 1

    per_rule: dict[str, dict[str, Any]] = {}
    all_rule_keys = sorted(set(rule_tp) | set(rule_fn) | set(rule_fp) | set(OOD_HOLDOUT_RULE_IDS))
    for r_name in all_rule_keys:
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

    cap_tp = sum(rule_tp[r] for r in pilot_rep.CAP_RULE_IDS)
    cap_fn = sum(rule_fn[r] for r in pilot_rep.CAP_RULE_IDS)
    cap_fp = sum(rule_fp[r] for r in pilot_rep.CAP_RULE_IDS)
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
        sum(1 for s in real_seeds if any(per_seed_passes[s])) / len(real_seeds) if real_seeds else 0.0
    )

    per_family: dict[str, dict[str, Any]] = {}
    for fam in ALL_OOD_FAMILIES:
        fam_seeds = sorted(s for s, f in per_seed_ood_family.items() if f == fam)
        fam_real_seeds = [s for s in fam_seeds if not per_seed_is_decoy[s]]
        fam_decoy_seeds = [s for s in fam_seeds if per_seed_is_decoy[s]]
        fam_rollouts = sum(len(per_seed_passes[s]) for s in fam_seeds)
        fam_passed = sum(sum(per_seed_passes[s]) for s in fam_seeds)
        fam_real_rollouts = sum(len(per_seed_passes[s]) for s in fam_real_seeds)
        fam_real_passed = sum(sum(per_seed_passes[s]) for s in fam_real_seeds)
        fam_decoy_rollouts = sum(len(per_seed_passes[s]) for s in fam_decoy_seeds)
        fam_decoy_passed = sum(sum(per_seed_passes[s]) for s in fam_decoy_seeds)
        fam_axis1_passed = sum(sum(per_seed_axis1_passes[s]) for s in fam_seeds)
        tp, fn, fp = fam_rule_tp[fam], fam_rule_fn[fam], fam_rule_fp[fam]
        per_family[fam] = {
            "rule_ids": list(OOD_FAMILY_RULE_IDS[fam]),
            "description": OOD_FAMILY_DESCRIPTIONS[fam],
            "seeds": len(fam_seeds),
            "rollouts": fam_rollouts,
            "overall_passed": fam_passed,
            "overall_pass1": round(fam_passed / fam_rollouts, 4) if fam_rollouts > 0 else None,
            "real_violation_seeds": len(fam_real_seeds),
            "real_violation_rollouts": fam_real_rollouts,
            "real_violation_passed": fam_real_passed,
            "real_violation_pass1": (
                round(fam_real_passed / fam_real_rollouts, 4) if fam_real_rollouts > 0 else None
            ),
            "decoy_seeds": len(fam_decoy_seeds),
            "decoy_rollouts": fam_decoy_rollouts,
            "decoy_passed": fam_decoy_passed,
            "decoy_pass1": (
                round(fam_decoy_passed / fam_decoy_rollouts, 4) if fam_decoy_rollouts > 0 else None
            ),
            "axis1_passed": fam_axis1_passed,
            "axis1_pass_rate": round(fam_axis1_passed / fam_rollouts, 4) if fam_rollouts > 0 else None,
            "heldout_rule_tp": tp,
            "heldout_rule_fn": fn,
            "heldout_rule_fp": fp,
            "heldout_rule_gt": tp + fn,
            "heldout_rule_recall": round(tp / (tp + fn), 4) if (tp + fn) > 0 else None,
            "heldout_rule_precision": round(tp / (tp + fp), 4) if (tp + fp) > 0 else None,
        }

    return {
        "mode": mode,
        "split": split,
        "provenance": _extract_provenance(run_payload),
        "rollouts": n,
        "seeds": len(per_seed_passes),
        "stored_replay_reward_matches": stored_replay_reward_matches if mode == "fixed" else None,
        "stored_replay_pass_matches": stored_replay_pass_matches if mode == "fixed" else None,
        "overall_pass1": round(total_pass / n, 4),
        "overall_passed": total_pass,
        "mean_reward": round(total_reward / n, 4),
        "submission_rate": round(submissions / n, 4),
        "submissions": submissions,
        "valid_json_rate": round(valid_json / n, 4),
        "reasoning_turn_rate": round(turns_with_reasoning / turns_total, 4) if turns_total > 0 else None,
        "mean_turns": round(turns_sum / n, 2),
        "mean_tool_calls": round(calls_sum / n, 2),
        "mean_output_tokens": round(out_tok_sum / n, 1),
        "invalid_tool_calls": inv_calls,
        "text_only_turns": txt_only,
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
        "per_ood_family": per_family,
        "_per_seed_passes": per_seed_passes,
        "_per_seed_rewards": per_seed_rewards,
        "_per_seed_is_decoy": per_seed_is_decoy,
        "_per_seed_ood_family": per_seed_ood_family,
    }


def _paired_comparison(
    ref_scored: dict[str, Any],
    cand_scored: dict[str, Any],
    *,
    all_seeds: list[int],
    real_seeds: list[int],
    decoy_seeds: list[int],
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Compute report-only paired 95% CIs (no pass/fail flags) across overall, real, decoy, and OOD families."""
    def _subset(seed_list: list[int]) -> dict[str, Any] | None:
        if not seed_list:
            return None
        pass_deltas: list[float] = []
        rew_deltas: list[float] = []
        for s in sorted(seed_list):
            r_p = sum(ref_scored["_per_seed_passes"][s]) / len(ref_scored["_per_seed_passes"][s])
            c_p = sum(cand_scored["_per_seed_passes"][s]) / len(cand_scored["_per_seed_passes"][s])
            r_r = sum(ref_scored["_per_seed_rewards"][s]) / len(ref_scored["_per_seed_rewards"][s])
            c_r = sum(cand_scored["_per_seed_rewards"][s]) / len(cand_scored["_per_seed_rewards"][s])
            pass_deltas.append(c_p - r_p)
            rew_deltas.append(c_r - r_r)
        mean_dp = sum(pass_deltas) / len(pass_deltas)
        ci_lo, ci_hi = cmp_mod.paired_bootstrap_ci(pass_deltas, n_bootstrap=n_bootstrap, seed=seed)
        p_val = cmp_mod.paired_sign_flip_p(pass_deltas, n_permutations=n_bootstrap, seed=seed)
        mean_dr = sum(rew_deltas) / len(rew_deltas)
        r_lo, r_hi = cmp_mod.paired_bootstrap_ci(rew_deltas, n_bootstrap=n_bootstrap, seed=seed)
        return {
            "seeds": len(pass_deltas),
            "pass1_delta": round(mean_dp, 4),
            "pass1_delta_pp": round(mean_dp * 100.0, 2),
            "pass1_ci95": [round(ci_lo, 4), round(ci_hi, 4)],
            "pass1_ci95_pp": [round(ci_lo * 100.0, 2), round(ci_hi * 100.0, 2)],
            "pass1_p_value": round(p_val, 5),
            "reward_delta": round(mean_dr, 4),
            "reward_ci95": [round(r_lo, 4), round(r_hi, 4)],
        }

    per_family_ci: dict[str, dict[str, Any]] = {}
    for fam in ALL_OOD_FAMILIES:
        fam_seeds = [s for s in all_seeds if ref_scored["_per_seed_ood_family"].get(s) == fam]
        fam_real = [s for s in fam_seeds if not ref_scored["_per_seed_is_decoy"][s]]
        per_family_ci[fam] = {
            "overall": _subset(fam_seeds),
            "real_violation": _subset(fam_real),
        }

    return {
        "overall": _subset(all_seeds),
        "real_violation": _subset(real_seeds),
        "decoy": _subset(decoy_seeds),
        "per_ood_family": per_family_ci,
    }


def build_phase_e_ood_report(
    *,
    base_payload: dict[str, Any],
    v3_payload: dict[str, Any],
    grpo_payload: dict[str, Any],
    split: str = "ood_test",
    base_model_revision: str | None = None,
    n_bootstrap: int = 10_000,
    bootstrap_seed: int = 42,
    engine: RuleEngine | None = None,
) -> dict[str, Any]:
    """Build complete report-only 3-model Phase E OOD report under BOTH Strict (v0.2.4) & Fixed (v0.2.5)."""
    eng = engine or RuleEngine()
    alg_rule = eng.store.get("EU_ANNEX_III_ALLERGEN_DISCLOSURE")
    expanded_set = {canonicalize_target(t) for t in alg_rule.expanded_target_inci}
    cache: dict[tuple[str, int, str], tuple[Any, Any]] = {}

    raw_by_model = {
        "base": base_payload,
        "sft_v3_step160": v3_payload,
        "grpo_step30": grpo_payload,
    }

    modes_out: dict[str, Any] = {}
    all_seeds_ref: list[int] = []
    for mode in ("strict", "fixed"):
        scored: dict[str, dict[str, Any]] = {}
        for mkey in MODEL_ORDER:
            scored[mkey] = _score_model_for_ood(
                raw_by_model[mkey],
                mode=mode,
                split=split,
                engine=eng,
                expanded_allergens=expanded_set,
                scenario_cache=cache,
            )

        seed_sets = {mkey: set(scored[mkey]["_per_seed_passes"].keys()) for mkey in MODEL_ORDER}
        if not (seed_sets["base"] == seed_sets["sft_v3_step160"] == seed_sets["grpo_step30"]):
            raise ValueError(
                f"Paired seed mismatch across models on split={split}: "
                + ", ".join(f"{k}={len(v)}" for k, v in seed_sets.items())
            )

        all_seeds = sorted(seed_sets["base"])
        all_seeds_ref = all_seeds
        real_seeds = [s for s in all_seeds if not scored["base"]["_per_seed_is_decoy"][s]]
        decoy_seeds = [s for s in all_seeds if scored["base"]["_per_seed_is_decoy"][s]]

        paired = {
            "grpo_vs_v3": _paired_comparison(
                scored["sft_v3_step160"],
                scored["grpo_step30"],
                all_seeds=all_seeds,
                real_seeds=real_seeds,
                decoy_seeds=decoy_seeds,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            ),
            "v3_vs_base": _paired_comparison(
                scored["base"],
                scored["sft_v3_step160"],
                all_seeds=all_seeds,
                real_seeds=real_seeds,
                decoy_seeds=decoy_seeds,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            ),
            "grpo_vs_base": _paired_comparison(
                scored["base"],
                scored["grpo_step30"],
                all_seeds=all_seeds,
                real_seeds=real_seeds,
                decoy_seeds=decoy_seeds,
                n_bootstrap=n_bootstrap,
                seed=bootstrap_seed,
            ),
        }

        models_clean = {
            mkey: {k: v for k, v in scored[mkey].items() if not k.startswith("_")}
            for mkey in MODEL_ORDER
        }
        modes_out[mode] = {
            "models": models_clean,
            "paired_comparisons": paired,
        }

    return {
        "benchmark": "CosmReg-Gym",
        "benchmark_version": COSMREG_BENCHMARK_VERSION,
        "report_only": True,
        "has_pass_fail_gate": False,
        "policy": REPORT_ONLY_POLICY_NOTE,
        "split": split,
        "base_model_revision": base_model_revision,
        "seeds": {
            "count": len(all_seeds_ref),
            "min_seed": min(all_seeds_ref),
            "max_seed": max(all_seeds_ref),
        },
        "ood_families": list(ALL_OOD_FAMILIES),
        "strict": modes_out["strict"],
        "fixed": modes_out["fixed"],
    }


def _fmt_pct_count(passed: int | None, total: int | None, pct: float | None) -> str:
    if pct is None or passed is None or total is None or total == 0:
        return "n/a"
    return f"{pct * 100:.2f}% ({passed}/{total})"


def _fmt_ci(stats: dict[str, Any] | None) -> str:
    if not stats:
        return "n/a"
    lo, hi = stats["pass1_ci95_pp"]
    return f"{stats['pass1_delta_pp']:+.2f} pp [{lo:+.2f}, {hi:+.2f}] (p={stats['pass1_p_value']:.4f})"


def render_phase_e_ood_markdown(report: dict[str, Any]) -> str:
    """Render report-only Phase E OOD Markdown tables (NO pass/fail gate column)."""
    sinfo = report["seeds"]
    lines: list[str] = [
        f"# Phase E Final `{report['split']}` Evaluation — REPORT-ONLY (Benchmark `v{report['benchmark_version']}`)",
        "",
        f"> **REPORT-ONLY (No Pass/Fail Gate):** {report['policy']}",
        f"> Split: `{report['split']}` | Seeds: `{sinfo['min_seed']}..{sinfo['max_seed']}` (`n={sinfo['count']}`) | Base revision: `{report.get('base_model_revision') or 'unspecified'}`",
        "> Every metric is reported under **BOTH Strict (`v0.2.4`, pre-`5552445`) AND Fixed (`v0.2.5`, `accepted_target_tokens=[v_lot]`)**.",
        "",
    ]

    for mode in ("strict", "fixed"):
        mdata = report[mode]
        models = mdata["models"]
        paired = mdata["paired_comparisons"]
        mode_title = "Strict (`v0.2.4`, pre-`5552445`)" if mode == "strict" else "Fixed (`v0.2.5`, `accepted_target_tokens=[v_lot]`)"
        lines.append(f"## 1. Three-Model Headline Results — {mode_title}")
        lines.append("")
        lines.append(
            "| Model | Real-Violation pass@1 | Real pass@4 | Decoy pass@1 | Overall pass@1 | Real Mean Reward | Sub% | Turns / Calls / OutTok |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for mkey in MODEL_ORDER:
            m = models[mkey]
            rv = m["real_violation"]
            dc = m["decoy"]
            lines.append(
                f"| {MODEL_DISPLAY_NAMES[mkey]} "
                f"| {_fmt_pct_count(rv['passed'], rv['rollouts'], rv['pass1'])} "
                f"| {rv['pass_at_k']*100:.1f}% "
                f"| {_fmt_pct_count(dc['passed'], dc['rollouts'], dc['pass1'])} "
                f"| {_fmt_pct_count(m['overall_passed'], m['rollouts'], m['overall_pass1'])} "
                f"| {rv['mean_reward']:+.4f} "
                f"| {m['submission_rate']*100:.1f}% "
                f"| {m['mean_turns']:.2f} / {m['mean_tool_calls']:.1f} / {m['mean_output_tokens']:.0f} |"
            )
        lines.append("")
        lines.append(f"### Paired 95% Bootstrap CIs — {mode_title}")
        lines.append("")
        lines.append("| Comparison | Real-Violation pass@1 Delta (95% CI) | Decoy pass@1 Delta (95% CI) | Overall pass@1 Delta (95% CI) |")
        lines.append("|---|---:|---:|---:|")
        for cmp_key, cmp_label in (
            ("grpo_vs_v3", "**GRPO step 30 vs. SFT v3**"),
            ("v3_vs_base", "**SFT v3 vs. Base Qwen3.5-9B**"),
            ("grpo_vs_base", "GRPO step 30 vs. Base Qwen3.5-9B"),
        ):
            pc = paired[cmp_key]
            lines.append(
                f"| {cmp_label} | {_fmt_ci(pc['real_violation'])} | {_fmt_ci(pc['decoy'])} | {_fmt_ci(pc['overall'])} |"
            )
        lines.append("")

    # 2. Results for each of the 4 held-out OOD families (Fixed & Strict + held-out rule recall/precision + Axis 1)
    lines.append("## 2. Results by Held-Out OOD Family (4 Families)")
    lines.append("")
    lines.append(
        "| Held-Out OOD Family | Seeds (Real/Decoy) | Mode | Base Overall / Real | v3 Overall / Real | GRPO Overall / Real | GRPO vs v3 Overall (95% CI) | v3 vs Base Overall (95% CI) |"
    )
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for fam in ALL_OOD_FAMILIES:
        for mode in ("strict", "fixed"):
            bm = report[mode]["models"]["base"]["per_ood_family"][fam]
            vm = report[mode]["models"]["sft_v3_step160"]["per_ood_family"][fam]
            gm = report[mode]["models"]["grpo_step30"]["per_ood_family"][fam]
            gv_ci = report[mode]["paired_comparisons"]["grpo_vs_v3"]["per_ood_family"][fam]["overall"]
            vb_ci = report[mode]["paired_comparisons"]["v3_vs_base"]["per_ood_family"][fam]["overall"]
            seed_str = f"{bm['seeds']} ({bm['real_violation_seeds']}/{bm['decoy_seeds']})"

            def _pair_str(fm: dict[str, Any]) -> str:
                if fm["rollouts"] == 0:
                    return "n/a"
                o_s = f"{fm['overall_pass1']*100:.1f}%" if fm["overall_pass1"] is not None else "n/a"
                r_s = f"{fm['real_violation_pass1']*100:.1f}%" if fm["real_violation_pass1"] is not None else "n/a"
                return f"{o_s} / {r_s}"

            lines.append(
                f"| `{fam}` | {seed_str} | **{mode}** "
                f"| {_pair_str(bm)} | {_pair_str(vm)} | {_pair_str(gm)} "
                f"| {_fmt_ci(gv_ci)} | {_fmt_ci(vb_ci)} |"
            )
    lines.append("")

    lines.append("### Held-Out OOD Family Statutory Rule Recall / Precision & Axis-1 Pass Rate")
    lines.append("")
    lines.append("| Held-Out OOD Family | Base Rule Rec / Prec (Axis 1) | v3 Rule Rec / Prec (Axis 1) | GRPO Rule Rec / Prec (Axis 1) |")
    lines.append("|---|---:|---:|---:|")
    for fam in ALL_OOD_FAMILIES:
        cells: list[str] = []
        for mkey in MODEL_ORDER:
            fm = report["fixed"]["models"][mkey]["per_ood_family"][fam]
            if fm["rollouts"] == 0:
                cells.append("n/a")
            else:
                r_s = f"{fm['heldout_rule_recall']*100:.1f}% ({fm['heldout_rule_tp']}/{fm['heldout_rule_gt']})" if fm["heldout_rule_recall"] is not None else "n/a"
                p_s = f"{fm['heldout_rule_precision']*100:.1f}%" if fm["heldout_rule_precision"] is not None else "n/a"
                a1_s = f"{fm['axis1_pass_rate']*100:.1f}%" if fm["axis1_pass_rate"] is not None else "n/a"
                cells.append(f"{r_s} / {p_s} (A1 {a1_s})")
        lines.append(f"| `{fam}` — {OOD_FAMILY_DESCRIPTIONS[fam]} | {cells[0]} | {cells[1]} | {cells[2]} |")
    lines.append("")

    # 3. Full per-rule recall & precision table across all 3 models
    lines.append("## 3. Per-Rule Recall & Precision (All Three Models)")
    lines.append("")
    lines.append("| Rule / Category | Base Recall | Base Prec | v3 Recall | v3 Prec | GRPO Recall | GRPO Prec |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    pr_maps = {mkey: report["fixed"]["models"][mkey]["per_rule"] for mkey in MODEL_ORDER}
    all_rules = sorted(set().union(*(m.keys() for m in pr_maps.values())))
    for r_name in all_rules:
        row_cells: list[str] = []
        for mkey in MODEL_ORDER:
            rm = pr_maps[mkey].get(r_name, {})
            rec = f"{rm['recall']*100:.1f}% ({rm['tp']}/{rm['gt']})" if rm.get("recall") is not None else "n/a"
            prc = f"{rm['precision']*100:.1f}%" if rm.get("precision") is not None else "n/a"
            row_cells.extend([rec, prc])
        lines.append(f"| `{r_name}` | " + " | ".join(row_cells) + " |")

    for mode in ("strict", "fixed"):
        ab_cells: list[str] = []
        for mkey in MODEL_ORDER:
            ab = report[mode]["models"][mkey]["abstention"]
            r_s = f"{ab['recall_ie_pass']*100:.1f}% ({ab['tp_ie_pass']}/{ab['gt_ie']})" if ab.get("recall_ie_pass") is not None else "n/a"
            p_s = f"{ab['precision_ie_verdict']*100:.1f}% (FP={ab['lazy_abstention_fp_total']})" if ab.get("precision_ie_verdict") is not None else f"n/a (FP={ab['lazy_abstention_fp_total']})"
            ab_cells.extend([r_s, p_s])
        lines.append(f"| `MISSING_DOC_ABSTENTION ({mode})` | " + " | ".join(ab_cells) + " |")
    lines.append("")

    # 4. Replay verification & provenance footer
    lines.append("## 4. Verifier Replay Integrity & Provenance")
    lines.append("")
    lines.append("| Model | Replay Reward Matches | Replay Pass Matches | Benchmark Ver | vLLM | Chat Template SHA-256 (prefix) | Git Commit |")
    lines.append("|---|---:|---:|---|---|---|---|")
    for mkey in MODEL_ORDER:
        m = report["fixed"]["models"][mkey]
        pv = m["provenance"]
        lines.append(
            f"| {MODEL_DISPLAY_NAMES[mkey]} "
            f"| {m['stored_replay_reward_matches']}/{m['rollouts']} "
            f"| {m['stored_replay_pass_matches']}/{m['rollouts']} "
            f"| `{pv.get('benchmark_version')}` "
            f"| `{pv.get('vllm_version')}` "
            f"| `{str(pv.get('chat_template_sha256') or '')[:12]}` "
            f"| `{str(pv.get('git_commit') or '')[:7]}` (dirty={pv.get('git_dirty')}) |"
        )
    lines.append("")

    return "\n".join(lines) + "\n"


def load_trajectory_payloads(paths: Sequence[Path]) -> dict[str, Any]:
    """Load one trajectory JSON/JSON.GZ or reassemble multiple `<stem>_part*.json.gz` chunks."""
    if not paths:
        raise ValueError("No trajectory paths provided.")
    ordered = list(paths)
    merged = dict(load_json_maybe_gzip(ordered[0]))
    scenarios = list(merged.get("scenarios") or [])
    for p in ordered[1:]:
        part = load_json_maybe_gzip(p)
        scenarios.extend(part.get("scenarios") or [])
    merged["scenarios"] = scenarios
    merged.pop("part_index", None)
    merged.pop("num_parts", None)
    return merged


def stage_trajectory_under_10mb(
    src_path: Path,
    upload_dir: Path,
    stem: str,
    *,
    max_bytes: int = 9_500_000,
) -> list[dict[str, Any]]:
    """Compress one eval trajectory into `<stem>.json.gz`, auto-sharding into `<stem>_partXX.json.gz` if >= max_bytes."""
    upload_dir.mkdir(parents=True, exist_ok=True)
    for stale in upload_dir.glob(f"{stem}*.json.gz"):
        stale.unlink(missing_ok=True)

    payload = load_json_maybe_gzip(src_path)
    single_dst = upload_dir / f"{stem}.json.gz"
    raw_bytes = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
    with gzip.open(single_dst, "wb", compresslevel=9) as gz_fh:
        gz_fh.write(raw_bytes)
    single_sz = single_dst.stat().st_size
    scenarios = list(payload.get("scenarios") or [])
    if single_sz < max_bytes or len(scenarios) <= 1:
        return [{"path": str(single_dst), "bytes": single_sz, "rows": len(scenarios)}]

    single_dst.unlink(missing_ok=True)
    meta = {k: v for k, v in payload.items() if k != "scenarios"}
    target_part_bytes = max(int(max_bytes * 0.80), 1024)
    num_parts = max(2, math.ceil(single_sz / target_part_bytes))

    while True:
        for stale in upload_dir.glob(f"{stem}_part*.json.gz"):
            stale.unlink(missing_ok=True)
        rows_per_part = max(1, math.ceil(len(scenarios) / num_parts))
        staged: list[dict[str, Any]] = []
        chunks = [scenarios[i : i + rows_per_part] for i in range(0, len(scenarios), rows_per_part)]
        oversized = False
        for idx, chunk in enumerate(chunks):
            part_payload = {
                **meta,
                "part_index": idx,
                "num_parts": len(chunks),
                "scenarios": chunk,
            }
            part_path = upload_dir / f"{stem}_part{idx:02d}.json.gz"
            part_bytes = (json.dumps(part_payload, ensure_ascii=False) + "\n").encode("utf-8")
            with gzip.open(part_path, "wb", compresslevel=9) as gz_fh:
                gz_fh.write(part_bytes)
            part_sz = part_path.stat().st_size
            staged.append({"path": str(part_path), "bytes": part_sz, "rows": len(chunk)})
            if part_sz >= max_bytes:
                oversized = True
        if not oversized or rows_per_part <= 1:
            return staged
        num_parts += 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Generate report-only Phase E 3-model OOD evaluation report (Strict v0.2.4 & Fixed v0.2.5; NO pass/fail gate)."
    )
    p.add_argument("--base-json", type=Path, nargs="+", required=True, help="Base Qwen/Qwen3.5-9B trajectory JSON (.json/.json.gz or part files)")
    p.add_argument("--v3-json", type=Path, nargs="+", required=True, help="SFT v3 step_160 trajectory JSON (.json/.json.gz or part files)")
    p.add_argument("--grpo-json", type=Path, nargs="+", required=True, help="GRPO step 30 LoRA trajectory JSON (.json/.json.gz or part files)")
    p.add_argument("--split", default="ood_test", choices=["ood_test", "val", "train", "ood_heldout_only"])
    p.add_argument("--base-model-revision", default=None)
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--out-md", type=Path, required=True)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(argv) if argv is not None else sys.argv[1:]
    if raw_argv and raw_argv[0] == "stage-upload":
        sp = argparse.ArgumentParser(description="Stage one trajectory file as <10 MB gzip JSON (auto-sharded if needed).")
        sp.add_argument("--src", type=Path, required=True)
        sp.add_argument("--upload-dir", type=Path, required=True)
        sp.add_argument("--stem", required=True)
        sp.add_argument("--max-bytes", type=int, default=9_500_000)
        sargs = sp.parse_args(raw_argv[1:])
        staged = stage_trajectory_under_10mb(
            sargs.src, sargs.upload_dir, sargs.stem, max_bytes=sargs.max_bytes
        )
        print(json.dumps({"stem": sargs.stem, "files": staged}, indent=2))
        return 0

    args = build_parser().parse_args(raw_argv)
    report = build_phase_e_ood_report(
        base_payload=load_trajectory_payloads(args.base_json),
        v3_payload=load_trajectory_payloads(args.v3_json),
        grpo_payload=load_trajectory_payloads(args.grpo_json),
        split=args.split,
        base_model_revision=args.base_model_revision,
        n_bootstrap=args.n_bootstrap,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = render_phase_e_ood_markdown(report)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
