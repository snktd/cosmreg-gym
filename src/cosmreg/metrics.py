"""Honest Stage 3 evaluation metrics and do-nothing baseline comparison for CosmReg-Gym.

Computes metrics that separate submission mechanics from genuine auditing skill:
- ``submission_rate`` and ``schema_failure_rate`` (submitted audits failing schema after retries)
- ``termination_causes`` (``submitted`` / ``tool_cap`` / ``turn_cap`` / ``context_overflow``)
- Decoy vs. real-violation pass rate, mean reward, and ``pass@k``
- Violations flagged per submitted audit (overall, decoy, real-violation)
- Per-seed ``0/k .. k/k`` pass histogram, zero-variance group share, and within-group reward SD
- EU allergen-disclosure recall (``matched / ground_truth``) and allergen false positives
- Per-seed do-nothing (always-COMPLIANT) baseline comparison and fraction of rollouts scoring below it
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from cosmreg.generator.config import GeneratorDifficulty, SplitName
from cosmreg.rl.verifiers_adapter import CosmRegTaskset
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import FailureTag, RegulationMode

ALLERGEN_RULE_PREFIX = "EU_ANNEX_III_ALLERGEN_DISCLOSURE:"

_SCENARIO_ID_PREFIX_TO_SPLIT: dict[str, SplitName] = {
    "G3-TR-": "train",
    "G3-VL-": "val",
    "G3-OD-": "ood_test",
    "G3-HO-": "ood_heldout_only",
}


def infer_split_and_seed(scenario_id: str) -> tuple[SplitName, int] | None:
    """Infer ``(split, seed)`` from a procedural Gate 3 ``scenario_id`` (e.g. ``G3-OD-200000``)."""
    for prefix, split in _SCENARIO_ID_PREFIX_TO_SPLIT.items():
        if scenario_id.startswith(prefix):
            tail = scenario_id[len(prefix) :]
            if tail.isdigit():
                return split, int(tail)
    return None


def classify_termination_cause(row: Mapping[str, Any]) -> str:
    """Classify one episode's terminal cause into submitted / tool_cap / turn_cap / context_overflow."""
    tm = row.get("trajectory_metrics") or {}
    if bool(tm.get("submitted", False)):
        return "submitted"

    tool_history = row.get("tool_history") or []
    turn_metadata = row.get("turn_metadata") or []
    tags = [str(t) for t in ((row.get("verification") or {}).get("failure_tags") or [])]

    if any(
        isinstance(entry, Mapping) and entry.get("tool_name") == "__context_overflow__"
        for entry in tool_history
    ) or any(
        isinstance(m, Mapping)
        and (m.get("stop_reason") == "context_length_exceeded" or m.get("finish_reason") == "context_length_exceeded")
        for m in turn_metadata
    ):
        return "context_overflow"

    if FailureTag.MAX_TOOL_CALLS_EXCEEDED.value in tags:
        return "tool_cap"
    if FailureTag.MAX_TURNS_EXCEEDED.value in tags:
        return "turn_cap"
    return "other"


def classify_turn_truncation_counts(
    scenarios: Sequence[Mapping[str, Any]],
    *,
    max_tokens: int | None = 8192,
) -> dict[str, int]:
    """Separate turn-level truncations into ``output_cap``, ``context_wall``, and ``context_overflow``.

    - ``output_cap``: turn ended with ``finish_reason="length"`` at or above ``max_tokens``
      (or when ``completion_tokens`` / ``max_tokens`` is unavailable).
    - ``context_wall``: turn ended with ``finish_reason="length"`` with
      ``completion_tokens < max_tokens`` (stopped early by the server context window).
    - ``context_overflow``: request rejected with ``context_length_exceeded`` / ``__context_overflow__``.
    """
    output_cap = 0
    context_wall = 0
    context_overflow = 0

    for row in scenarios:
        turn_metadata = row.get("turn_metadata") or []
        saw_overflow_in_turns = False
        for m in turn_metadata:
            if not isinstance(m, Mapping):
                continue
            stop = m.get("finish_reason") or m.get("stop_reason")
            if stop == "context_length_exceeded":
                context_overflow += 1
                saw_overflow_in_turns = True
                continue
            is_len = stop == "length" or bool(m.get("output_truncated", False))
            if not is_len:
                continue
            comp = m.get("completion_tokens")
            if comp is not None and max_tokens is not None and int(comp) < int(max_tokens):
                context_wall += 1
            else:
                output_cap += 1

        if not saw_overflow_in_turns:
            tool_history = row.get("tool_history") or []
            if any(
                isinstance(entry, Mapping) and entry.get("tool_name") == "__context_overflow__"
                for entry in tool_history
            ):
                context_overflow += 1

    return {
        "output_cap": output_cap,
        "context_wall": context_wall,
        "context_overflow": context_overflow,
    }


def extract_submitted_violation_count(row: Mapping[str, Any]) -> int | None:
    """Return the number of violations flagged in a submitted audit, or ``None`` if unsubmitted."""
    tm = row.get("trajectory_metrics") or {}
    if not bool(tm.get("submitted", False)):
        return None

    for entry in reversed(row.get("tool_history") or []):
        if not isinstance(entry, Mapping) or entry.get("tool_name") != "submit_audit":
            continue
        res = entry.get("result")
        if isinstance(res, Mapping) and res.get("submitted") is True and isinstance(res.get("audit"), Mapping):
            violations = res["audit"].get("violations")
            if isinstance(violations, list):
                return len(violations)

    v = row.get("verification") or {}
    tags = [str(t) for t in (v.get("failure_tags") or [])]
    if FailureTag.SCHEMA_VALIDATION_ERROR.value in tags:
        return None
    matched = v.get("matched_violations") or []
    fps = v.get("false_positive_violations") or []
    return len(matched) + len(fps)


def compute_do_nothing_for_scenarios(
    scenarios: Sequence[Mapping[str, Any]],
    *,
    difficulty: GeneratorDifficulty = "messy_compound",
    regulation_mode: RegulationMode = "raw_statute",
    max_schema_retries: int = 1,
    rule_engine: RuleEngine | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute per-scenario do-nothing (always-COMPLIANT) baseline rewards using CosmRegTaskset."""
    parsed_by_sid: dict[str, tuple[SplitName, int]] = {}
    for row in scenarios:
        sid = str(row.get("scenario_id", ""))
        if sid in parsed_by_sid:
            continue
        inferred = infer_split_and_seed(sid)
        if inferred is None:
            return {}
        parsed_by_sid[sid] = inferred

    if not parsed_by_sid:
        return {}

    engine = rule_engine or RuleEngine()
    tasksets: dict[SplitName, CosmRegTaskset] = {}
    out: dict[str, dict[str, Any]] = {}

    for sid, (split, seed) in sorted(parsed_by_sid.items()):
        ts = tasksets.get(split)
        if ts is None:
            ts = CosmRegTaskset(
                split=split,
                difficulty=difficulty,
                rule_engine=engine,
                regulation_mode=regulation_mode,
                max_schema_retries=max_schema_retries,
            )
            tasksets[split] = ts
        rollout = ts.setup_episode_state(seed, split=split, difficulty=difficulty)
        resolved = rollout.scenario.resolved_state
        submit_args: dict[str, Any] = {
            "overall_verdict": "COMPLIANT",
            "market_verdicts": {market.value: "COMPLIANT" for market in resolved.markets},
            "violations": [],
            "claim_audits": [
                {
                    "claim_id": claim.claim_id,
                    "classification": "COSMETIC_COMPLIANT",
                    "rule_id": None,
                }
                for claim in resolved.claims
            ],
            "resolved_concentrations_pct": {},
            "missing_blocking_documents": [],
        }
        _, _, done, _, info = rollout.env.step_tool_calls(
            [{"id": "do_nothing_1", "name": "submit_audit", "arguments": submit_args}]
        )
        if not done or "verification" not in info:
            raise RuntimeError(f"Do-nothing baseline failed to terminate cleanly on {sid}")
        verification = info["verification"]
        gt_allergen_cnt = sum(
            1
            for item in (verification.missed_violations or [])
            if str(item).startswith(ALLERGEN_RULE_PREFIX)
        )
        out[sid] = {
            "seed": seed,
            "scenario_id": sid,
            "is_compliant_decoy": bool(rollout.scenario.is_compliant_decoy),
            "passed": bool(verification.passed),
            "reward": round(float(verification.reward), 4),
            "ground_truth_allergen_count": int(gt_allergen_cnt),
        }

    return out


def compute_stage3_honest_metrics(
    scenarios: Sequence[Mapping[str, Any]],
    *,
    do_nothing_by_scenario_id: Mapping[str, Mapping[str, Any]] | None = None,
    auto_compute_do_nothing: bool = False,
    difficulty: GeneratorDifficulty = "messy_compound",
    regulation_mode: RegulationMode = "raw_statute",
    max_schema_retries: int = 1,
    max_tokens: int | None = 8192,
    rule_engine: RuleEngine | None = None,
) -> dict[str, Any]:
    """Compute the full suite of honest Stage 3 diagnostic metrics directly from episode rows."""
    n = len(scenarios)
    if n == 0:
        raise ValueError("Cannot compute Stage 3 metrics on an empty scenario list.")

    schema_tag = FailureTag.SCHEMA_VALIDATION_ERROR.value

    term_counts: Counter[str] = Counter()
    submitted_count = 0
    schema_failure_submitted_count = 0

    decoy_rows: list[Mapping[str, Any]] = []
    real_rows: list[Mapping[str, Any]] = []
    by_sid: dict[str, list[Mapping[str, Any]]] = defaultdict(list)

    flagged_all: list[int] = []
    flagged_decoy: list[int] = []
    flagged_real: list[int] = []

    allergen_matched = 0
    allergen_missed = 0
    allergen_fp = 0
    rule_tp: Counter[str] = Counter()
    rule_fn: Counter[str] = Counter()
    rule_fp: Counter[str] = Counter()

    for row in scenarios:
        sid = str(row["scenario_id"])
        by_sid[sid].append(row)

        v = row["verification"]
        tm = row.get("trajectory_metrics") or {}
        tags = [str(t) for t in (v.get("failure_tags") or [])]

        cause = classify_termination_cause(row)
        term_counts[cause] += 1

        is_submitted = bool(tm.get("submitted", False))
        if is_submitted:
            submitted_count += 1
            if schema_tag in tags:
                schema_failure_submitted_count += 1

        is_decoy = bool(row.get("is_compliant_decoy", False))
        if is_decoy:
            decoy_rows.append(row)
        else:
            real_rows.append(row)

        flagged = extract_submitted_violation_count(row)
        if flagged is not None:
            flagged_all.append(flagged)
            if is_decoy:
                flagged_decoy.append(flagged)
            else:
                flagged_real.append(flagged)

        for item in (v.get("matched_violations") or []):
            s_item = str(item)
            rid = s_item.split(":", 1)[0]
            rule_tp[rid] += 1
            if s_item.startswith(ALLERGEN_RULE_PREFIX):
                allergen_matched += 1
        for item in (v.get("missed_violations") or []):
            s_item = str(item)
            rid = s_item.split(":", 1)[0]
            rule_fn[rid] += 1
            if s_item.startswith(ALLERGEN_RULE_PREFIX):
                allergen_missed += 1
        for item in (v.get("false_positive_violations") or []):
            s_item = str(item)
            rid = s_item.split(":", 1)[0]
            rule_fp[rid] += 1
            if s_item.startswith(ALLERGEN_RULE_PREFIX):
                allergen_fp += 1

    # Per-seed grouping for pass@k, histogram, zero-variance groups, and within-group reward SD
    ordered_sids = sorted(by_sid.keys())
    num_seeds = len(ordered_sids)
    rollout_counts = {len(by_sid[sid]) for sid in ordered_sids}
    max_k = max(rollout_counts)

    hist_counts: Counter[int] = Counter()
    decoy_seed_count = 0
    decoy_pass_at_k_count = 0
    real_seed_count = 0
    real_pass_at_k_count = 0
    zero_var_groups = 0
    zero_var_all_fail_groups = 0
    within_group_sds_pop: list[float] = []
    within_group_sds_sample: list[float] = []

    for sid in ordered_sids:
        grp = by_sid[sid]
        k_pass = sum(1 for r in grp if bool(r["verification"]["passed"]))
        hist_counts[k_pass] += 1

        is_decoy = bool(grp[0].get("is_compliant_decoy", False))
        if is_decoy:
            decoy_seed_count += 1
            if k_pass > 0:
                decoy_pass_at_k_count += 1
        else:
            real_seed_count += 1
            if k_pass > 0:
                real_pass_at_k_count += 1

        rews = [float(r["verification"]["reward"]) for r in grp]
        mean_r = sum(rews) / len(rews)
        var_pop = sum((x - mean_r) ** 2 for x in rews) / len(rews)
        sd_pop = math.sqrt(var_pop)
        within_group_sds_pop.append(sd_pop)
        if len(rews) > 1:
            var_samp = sum((x - mean_r) ** 2 for x in rews) / (len(rews) - 1)
            within_group_sds_sample.append(math.sqrt(var_samp))
        if (max(rews) - min(rews)) < 1e-12:
            zero_var_groups += 1
            if k_pass == 0:
                zero_var_all_fail_groups += 1

    histogram = {f"{i}/{max_k}": int(hist_counts[i]) for i in range(max_k + 1)}

    def _split_summary(
        rows: list[Mapping[str, Any]], seed_count: int, pass_at_k_count: int
    ) -> dict[str, Any]:
        rc = len(rows)
        pc = sum(1 for r in rows if bool(r["verification"]["passed"]))
        mr = (sum(float(r["verification"]["reward"]) for r in rows) / rc) if rc else 0.0
        return {
            "seed_count": seed_count,
            "rollout_count": rc,
            "passed_count": pc,
            "pass_rate": round(pc / rc, 4) if rc else 0.0,
            "mean_reward": round(mr, 4),
            "pass_at_k_count": pass_at_k_count,
            "pass_at_k": round(pass_at_k_count / seed_count, 4) if seed_count else 0.0,
        }

    termination_causes: dict[str, int] = {
        "submitted": int(term_counts["submitted"]),
        "tool_cap": int(term_counts["tool_cap"]),
        "turn_cap": int(term_counts["turn_cap"]),
        "context_overflow": int(term_counts["context_overflow"]),
    }
    if term_counts["other"] > 0:
        termination_causes["other"] = int(term_counts["other"])

    dn_map = dict(do_nothing_by_scenario_id) if do_nothing_by_scenario_id is not None else {}
    if not dn_map and auto_compute_do_nothing:
        dn_map = compute_do_nothing_for_scenarios(
            scenarios,
            difficulty=difficulty,
            regulation_mode=regulation_mode,
            max_schema_retries=max_schema_retries,
            rule_engine=rule_engine,
        )

    allergen_gt_sub = allergen_matched + allergen_missed
    allergen_gt_all = 0
    for sid in ordered_sids:
        grp = by_sid[sid]
        dn_entry = dn_map.get(sid) if dn_map else None
        if dn_entry is not None and dn_entry.get("ground_truth_allergen_count") is not None:
            per_seed_gt = int(dn_entry["ground_truth_allergen_count"])
        else:
            per_seed_gt = max(
                (
                    sum(
                        1
                        for item in (r["verification"].get("matched_violations") or [])
                        if str(item).startswith(ALLERGEN_RULE_PREFIX)
                    )
                    + sum(
                        1
                        for item in (r["verification"].get("missed_violations") or [])
                        if str(item).startswith(ALLERGEN_RULE_PREFIX)
                    )
                    for r in grp
                ),
                default=0,
            )
        allergen_gt_all += per_seed_gt * len(grp)
    allergen_gt_all = max(allergen_gt_all, allergen_gt_sub)

    allergen_recall_sub = round(allergen_matched / allergen_gt_sub, 4) if allergen_gt_sub > 0 else None
    allergen_recall_all = round(allergen_matched / allergen_gt_all, 4) if allergen_gt_all > 0 else None
    allergen_prec = (
        round(allergen_matched / (allergen_matched + allergen_fp), 4)
        if (allergen_matched + allergen_fp) > 0
        else None
    )
    allergen_summary = {
        "matched": allergen_matched,
        "missed": allergen_missed,
        "ground_truth": allergen_gt_sub,
        "ground_truth_submitted": allergen_gt_sub,
        "ground_truth_all_rollouts": allergen_gt_all,
        "recall": allergen_recall_sub,
        "recall_submitted": allergen_recall_sub,
        "recall_all_rollouts": allergen_recall_all,
        "precision": allergen_prec,
        "false_positives": allergen_fp,
    }
    truncation_breakdown = classify_turn_truncation_counts(scenarios, max_tokens=max_tokens)

    dn_section: dict[str, Any] | None = None
    if dn_map and all(sid in dn_map for sid in ordered_sids):
        dn_seed_rows = [dn_map[sid] for sid in ordered_sids]
        dn_decoy_rows = [r for r in dn_seed_rows if bool(r.get("is_compliant_decoy", False))]
        dn_real_rows = [r for r in dn_seed_rows if not bool(r.get("is_compliant_decoy", False))]
        below_strict = sum(
            1
            for row in scenarios
            if float(row["verification"]["reward"]) < float(dn_map[str(row["scenario_id"])]["reward"]) - 1e-9
        )
        at_or_below = sum(
            1
            for row in scenarios
            if float(row["verification"]["reward"]) <= float(dn_map[str(row["scenario_id"])]["reward"]) + 1e-9
        )
        dn_section = {
            "seed_count": len(dn_seed_rows),
            "pass_rate": round(
                sum(1 for r in dn_seed_rows if bool(r.get("passed", False))) / len(dn_seed_rows), 4
            ),
            "mean_reward": round(
                sum(float(r["reward"]) for r in dn_seed_rows) / len(dn_seed_rows), 4
            ),
            "decoy_mean_reward": round(
                sum(float(r["reward"]) for r in dn_decoy_rows) / len(dn_decoy_rows), 4
            )
            if dn_decoy_rows
            else 0.0,
            "real_violation_mean_reward": round(
                sum(float(r["reward"]) for r in dn_real_rows) / len(dn_real_rows), 4
            )
            if dn_real_rows
            else 0.0,
            "below_do_nothing_count": below_strict,
            "below_do_nothing_rate": round(below_strict / n, 4),
            "at_or_below_do_nothing_count": at_or_below,
            "at_or_below_do_nothing_rate": round(at_or_below / n, 4),
            "per_seed_rewards": {sid: round(float(dn_map[sid]["reward"]), 4) for sid in ordered_sids},
        }

    per_rule_metrics: dict[str, dict[str, Any]] = {}
    for rid in sorted(set(rule_tp) | set(rule_fn) | set(rule_fp)):
        tp_n = int(rule_tp[rid])
        fn_n = int(rule_fn[rid])
        fp_n = int(rule_fp[rid])
        gt_sub = tp_n + fn_n
        per_rule_metrics[rid] = {
            "matched": tp_n,
            "missed": fn_n,
            "false_positives": fp_n,
            "ground_truth_submitted": gt_sub,
            "recall_submitted": round(tp_n / gt_sub, 4) if gt_sub > 0 else None,
            "precision": round(tp_n / (tp_n + fp_n), 4) if (tp_n + fp_n) > 0 else None,
        }

    return {
        "total_rollouts": n,
        "unique_seeds": num_seeds,
        "rollouts_per_example": max_k,
        "submitted_count": submitted_count,
        "submission_rate": round(submitted_count / n, 4),
        "schema_failure_count": schema_failure_submitted_count,
        "schema_failure_rate": (
            round(schema_failure_submitted_count / submitted_count, 4)
            if submitted_count > 0
            else 0.0
        ),
        "termination_causes": termination_causes,
        "truncation_breakdown": truncation_breakdown,
        "seed_type_breakdown": {
            "decoy": _split_summary(decoy_rows, decoy_seed_count, decoy_pass_at_k_count),
            "real_violation": _split_summary(real_rows, real_seed_count, real_pass_at_k_count),
        },
        "violations_flagged_per_submitted_audit": {
            "submitted_audit_count": len(flagged_all),
            "overall": round(sum(flagged_all) / len(flagged_all), 4) if flagged_all else None,
            "decoy": round(sum(flagged_decoy) / len(flagged_decoy), 4) if flagged_decoy else None,
            "real_violation": round(sum(flagged_real) / len(flagged_real), 4) if flagged_real else None,
        },
        "per_seed_pass_histogram": histogram,
        "zero_variance_group_count": zero_var_groups,
        "zero_variance_group_rate": round(zero_var_groups / num_seeds, 4),
        "zero_variance_all_fail_group_count": zero_var_all_fail_groups,
        "mean_within_group_reward_sd": round(
            sum(within_group_sds_pop) / len(within_group_sds_pop), 4
        ),
        "mean_within_group_reward_sd_sample": (
            round(sum(within_group_sds_sample) / len(within_group_sds_sample), 4)
            if within_group_sds_sample
            else 0.0
        ),
        "allergen_disclosure": allergen_summary,
        "per_rule_metrics": per_rule_metrics,
        "do_nothing_baseline": dn_section,
    }
