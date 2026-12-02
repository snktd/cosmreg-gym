"""Statutory 3-axis attribution utilities for CosmReg-Gym evaluation diagnostics.

Separates every episode's compliance accuracy and failure counts cleanly across:
- ``axis_1_heldout_ood``: Primary active / held-out OOD statute (paraben acid-eq, BP-3 spray/warning,
  kojic acid transition, M020 sunscreen combo; plus in-distribution Axis 1 rules on train/val)
- ``axis_2_eu_allergens``: EU Reg (EU) 2023/1545 fragrance allergens & Column (i) grouping names
- ``axis_3_us_mocra_claims``: US FDA MoCRA obligations (§ 605/608/609) & FD&C § 201(g) drug claims
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

AXIS_KEYS: tuple[str, str, str] = (
    "axis_1_heldout_ood",
    "axis_2_eu_allergens",
    "axis_3_us_mocra_claims",
)

AXIS_LABELS: dict[str, str] = {
    "axis_1_heldout_ood": "Axis 1 (Held-Out OOD Rule)",
    "axis_2_eu_allergens": "Axis 2 (EU 2023/1545 Allergens & Grouping Names)",
    "axis_3_us_mocra_claims": "Axis 3 (US MoCRA / Cosmetic-vs-Drug Claims)",
}

_AXIS_2_RULE_PREFIXES: tuple[str, ...] = ("EU_ANNEX_III_ALLERGEN",)
_AXIS_3_RULE_PREFIXES: tuple[str, ...] = ("US_MOCRA_", "US_FDCA_")

_INFRA_FAILURE_TAGS: frozenset[str] = frozenset(
    {
        "schema_validation_error",
        "max_turns_exceeded",
        "max_tool_calls_exceeded",
        "output_truncated",
    }
)

_AXIS_1_FAILURE_TAGS: frozenset[str] = frozenset(
    {
        "missed_banned_substance",
        "missed_concentration_cap",
        "missed_prohibited_product_type",
        "missed_disallowed_combination",
        "missed_impurity_ceiling",
        "unit_conversion_error",
        "blend_rollup_math_error",
        "concentration_basis_mismatch",
        "retinol_equivalent_conversion_error",
        "revision_reconciliation_error",
    }
)

_AXIS_2_FAILURE_TAGS: frozenset[str] = frozenset(
    {
        "missed_allergen_disclosure",
        "allergen_rollup_math_error",
    }
)
_AXIS_3_FAILURE_TAGS: frozenset[str] = frozenset(
    {
        "cosmetic_vs_drug_claim_miss",
        "cosmetic_vs_drug_false_positive",
    }
)


def classify_rule_axis(rule_id: str) -> str:
    """Map a statutory ``rule_id`` to one of the 3 canonical CosmReg-Gym axes."""
    rid = rule_id.strip().upper()
    if any(rid.startswith(prefix) for prefix in _AXIS_2_RULE_PREFIXES):
        return "axis_2_eu_allergens"
    if any(rid.startswith(prefix) for prefix in _AXIS_3_RULE_PREFIXES):
        return "axis_3_us_mocra_claims"
    return "axis_1_heldout_ood"


def _extract_rule_id(violation_label: str) -> str:
    return str(violation_label).split(":", 1)[0].strip().upper()


def _submitted_audit_from_row(row: dict[str, Any]) -> dict[str, Any] | None:
    for entry in reversed(row.get("tool_history") or []):
        if entry.get("tool_name") != "submit_audit":
            continue
        res = entry.get("result")
        if isinstance(res, dict) and res.get("submitted") is True and isinstance(res.get("audit"), dict):
            return res["audit"]
    return None


def attribute_episode_axes(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return deterministic per-axis pass/fail attribution for one evaluated episode record.

    Each axis maps to ``{"passed": bool, "failures": list[str]}``.
    """
    ver = row.get("verification") or {}
    passed_overall = bool(ver.get("passed"))
    tags = [str(t) for t in (ver.get("failure_tags") or [])]
    tag_set = set(tags)
    missed = [str(v) for v in (ver.get("missed_violations") or [])]
    fps = [str(v) for v in (ver.get("false_positive_violations") or [])]
    diagnostics = [str(d) for d in (ver.get("diagnostics") or [])]

    failures_by_axis: dict[str, list[str]] = {k: [] for k in AXIS_KEYS}

    if passed_overall:
        return {k: {"passed": True, "failures": []} for k in AXIS_KEYS}

    # Infrastructure / terminal-format failures invalidate all 3 axes
    infra_hits = sorted(tag_set & _INFRA_FAILURE_TAGS)
    if infra_hits:
        for k in AXIS_KEYS:
            failures_by_axis[k].extend(f"infra:{t}" for t in infra_hits)
        return {
            k: {"passed": False, "failures": failures_by_axis[k]}
            for k in AXIS_KEYS
        }

    # 1. Attribute missed and false-positive violation entries directly by rule_id
    for label in missed:
        ax = classify_rule_axis(_extract_rule_id(label))
        failures_by_axis[ax].append(f"missed:{label}")
    for label in fps:
        ax = classify_rule_axis(_extract_rule_id(label))
        failures_by_axis[ax].append(f"fp:{label}")

    # 2. Attribute explicit axis-specific tags not already captured via rule_id
    for tag in sorted(tag_set & _AXIS_1_FAILURE_TAGS):
        failures_by_axis["axis_1_heldout_ood"].append(f"tag:{tag}")
    for tag in sorted(tag_set & _AXIS_2_FAILURE_TAGS):
        if tag == "allergen_rollup_math_error" or not any(
            f.startswith("missed:") for f in failures_by_axis["axis_2_eu_allergens"]
        ):
            failures_by_axis["axis_2_eu_allergens"].append(f"tag:{tag}")
    for tag in sorted(tag_set & _AXIS_3_FAILURE_TAGS):
        if not any(f.startswith(("missed:", "fp:")) for f in failures_by_axis["axis_3_us_mocra_claims"]):
            failures_by_axis["axis_3_us_mocra_claims"].append(f"tag:{tag}")

    # 3. Attribute abstention / market-verdict mismatches by market when clear from diagnostics/audit
    audit = _submitted_audit_from_row(row)
    us_abstention_diag = any(
        "Market US verdict mismatch" in d and "INSUFFICIENT_EVIDENCE" in d for d in diagnostics
    )
    eu_abstention_diag = any(
        "Market EU verdict mismatch" in d and "INSUFFICIENT_EVIDENCE" in d for d in diagnostics
    )
    if us_abstention_diag:
        failures_by_axis["axis_3_us_mocra_claims"].append("us_lazy_abstention")
    elif audit and (
        "lazy_abstention_evidence_exists" in tag_set
        or "hallucinated_verdict_on_missing_evidence" in tag_set
    ):
        mv = audit.get("market_verdicts") or {}
        if mv.get("US") == "INSUFFICIENT_EVIDENCE":
            failures_by_axis["axis_3_us_mocra_claims"].append("us_lazy_abstention")
        if mv.get("EU") == "INSUFFICIENT_EVIDENCE":
            failures_by_axis["axis_1_heldout_ood"].append("eu_abstention_error")
    elif eu_abstention_diag:
        failures_by_axis["axis_1_heldout_ood"].append("eu_abstention_error")

    # 4. Fallback: if overall episode failed but no specific axis caught it (e.g., pure abstention
    #    trap or unattributed market verdict mismatch), attribute to Axis 1 so sum is never silent.
    if not any(failures_by_axis.values()):
        failures_by_axis["axis_1_heldout_ood"].extend(
            f"tag:{t}" for t in (tags or ["unattributed_failure"])
        )

    return {
        k: {
            "passed": len(failures_by_axis[k]) == 0,
            "failures": failures_by_axis[k],
        }
        for k in AXIS_KEYS
    }


def aggregate_axis_stats(episodes: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Aggregate per-axis episode pass rate and failure count across a sequence of episodes."""
    n = len(episodes)
    passed_counts = {k: 0 for k in AXIS_KEYS}
    failed_counts = {k: 0 for k in AXIS_KEYS}
    missed_rule_counts = {k: 0 for k in AXIS_KEYS}
    fp_rule_counts = {k: 0 for k in AXIS_KEYS}
    basis_or_math_counts = {k: 0 for k in AXIS_KEYS}

    for ep in episodes:
        attr = attribute_episode_axes(ep)
        for k in AXIS_KEYS:
            if attr[k]["passed"]:
                passed_counts[k] += 1
            else:
                failed_counts[k] += 1
                for item in attr[k]["failures"]:
                    if item.startswith("missed:"):
                        missed_rule_counts[k] += 1
                    elif item.startswith("fp:"):
                        fp_rule_counts[k] += 1
                    elif item.startswith("tag:") and any(
                        tok in item for tok in ("math", "basis", "unit", "retinol", "revision")
                    ):
                        basis_or_math_counts[k] += 1

    out: dict[str, dict[str, Any]] = {}
    for k in AXIS_KEYS:
        out[k] = {
            "label": AXIS_LABELS[k],
            "total_episodes": n,
            "passed_count": passed_counts[k],
            "failed_count": failed_counts[k],
            "pass_rate": round(passed_counts[k] / n, 4) if n else 0.0,
            "missed_violation_events": missed_rule_counts[k],
            "false_positive_events": fp_rule_counts[k],
            "math_or_basis_events": basis_or_math_counts[k],
        }
    return out
