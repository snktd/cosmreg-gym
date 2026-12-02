"""100% deterministic compliance verifier with anti-reward-hacking continuous RL rewards."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from typing import Any

from pydantic import ValidationError

from cosmreg.canonical import canonicalize_target
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import (
    ComplianceAuditOutput,
    DetectedViolation,
    ExpectedMissingDocument,
    FailureTag,
    GroundTruthEvaluation,
    GroundTruthViolation,
    Jurisdiction,
    MissingDocumentItem,
    Scenario,
    Severity,
    SubScores,
    Verdict,
    VerificationResult,
    ViolationCategory,
)
from cosmreg.units import (
    BENZOATE_ACID_EQUIVALENT_FACTORS,
    PARABEN_ACID_EQUIVALENT_FACTORS,
    RETINOL_EQUIVALENT_FACTORS,
    convert_between_canonical_units,
    is_power_of_ten_unit_error,
    to_decimal,
    values_within_tolerance,
)

SEVERITY_WEIGHTS: dict[Severity, float] = {
    Severity.CRITICAL: 3.0,
    Severity.MAJOR: 2.0,
    Severity.MODERATE: 1.0,
}

BASE_Q_WEIGHTS: dict[str, float] = {
    "safety_recall": 0.40,
    "precision": 0.20,
    "math_accuracy": 0.15,
    "citation_accuracy": 0.10,
    "claim_classification": 0.10,
    "market_verdict_accuracy": 0.05,
}

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _missed_tag_for_category(category: ViolationCategory) -> FailureTag:
    mapping = {
        ViolationCategory.BANNED_SUBSTANCE: FailureTag.MISSED_BANNED_SUBSTANCE,
        ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED: FailureTag.MISSED_CONCENTRATION_CAP,
        ViolationCategory.CONCENTRATION_BELOW_MONOGRAPH_MIN: FailureTag.MISSED_CONCENTRATION_CAP,
        ViolationCategory.PROHIBITED_PRODUCT_TYPE: FailureTag.MISSED_PROHIBITED_PRODUCT_TYPE,
        ViolationCategory.DISALLOWED_ACTIVE_COMBINATION: FailureTag.MISSED_DISALLOWED_COMBINATION,
        ViolationCategory.ALLERGEN_DISCLOSURE_MISSING: FailureTag.MISSED_ALLERGEN_DISCLOSURE,
        ViolationCategory.IMPURITY_LIMIT_EXCEEDED: FailureTag.MISSED_IMPURITY_CEILING,
        ViolationCategory.UNAPPROVED_DRUG_CLAIM: FailureTag.COSMETIC_VS_DRUG_CLAIM_MISS,
        ViolationCategory.MANDATORY_LABEL_WARNING_MISSING: FailureTag.MISSED_LABEL_OR_MOCRA_OBLIGATION,
        ViolationCategory.MOCRA_OBLIGATION_MISSING: FailureTag.MISSED_LABEL_OR_MOCRA_OBLIGATION,
    }
    return mapping[category]


def parse_candidate_output(
    raw_output: str | dict[str, Any] | ComplianceAuditOutput,
) -> tuple[ComplianceAuditOutput | None, str | None]:
    """Parse and strictly validate candidate model output against ComplianceAuditOutput."""
    if isinstance(raw_output, ComplianceAuditOutput):
        return raw_output, None
    try:
        if isinstance(raw_output, str):
            text = raw_output.strip()
            fence_match = _JSON_FENCE_RE.match(text)
            if fence_match:
                text = fence_match.group(1).strip()
            payload = json.loads(text)
        elif isinstance(raw_output, dict):
            payload = raw_output
        else:
            return None, f"Unsupported output type: {type(raw_output).__name__}"
        parsed = ComplianceAuditOutput.model_validate(payload)
        return parsed, None
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        return None, str(exc)


def _value_breaches_limit(
    value: Decimal,
    gt: GroundTruthViolation,
) -> bool:
    if gt.comparison == "present":
        return value > Decimal(0)
    if gt.statutory_limit is None:
        return True
    limit_d = to_decimal(gt.statutory_limit)
    if gt.comparison == "gt":
        return value > limit_d
    if gt.comparison == "lt":
        return value < limit_d
    return True


def _clip(value: float, low: float = -1.0, high: float = 1.0) -> float:
    return max(low, min(high, round(value, 6)))


def _detect_concentration_basis_mismatch(
    canon_target: str,
    pred_val: float | Decimal,
    expected_pct: float | Decimal,
    gt_resolved: dict[str, float],
) -> str | None:
    """Return a diagnostic message when ``pred_val`` is numerically right under the wrong chemical basis.

    Detects ester vs. acid-equivalent swaps (Parabens, Sodium Benzoate / Benzoic Acid) and
    raw ester vs. Retinol Equivalent swaps so they are tagged ``CONCENTRATION_BASIS_MISMATCH``
    rather than ``BLEND_ROLLUP_MATH_ERROR``.
    """
    exp_d = to_decimal(expected_pct)
    if exp_d <= 0:
        return None

    # 1. Individual paraben ester expected (% w/w as ester), but model reported 4-HBA acid equivalent
    if canon_target in PARABEN_ACID_EQUIVALENT_FACTORS:
        acid_eq = exp_d * PARABEN_ACID_EQUIVALENT_FACTORS[canon_target]
        if values_within_tolerance(pred_val, acid_eq, "percent_w_w"):
            return (
                f"Concentration basis mismatch for {canon_target}: reported {pred_val}% matches "
                f"4-hydroxybenzoic acid equivalent ({float(round(acid_eq, 6))}%), "
                f"expected ester basis ({expected_pct}% w/w as ester)."
            )

    # 2. Combined paraben acid eq expected, but model reported raw ester sum
    if canon_target == "BUTYLPARABEN + PROPYLPARABEN":
        raw_ester_sum = to_decimal(gt_resolved.get("PROPYLPARABEN", 0.0)) + to_decimal(
            gt_resolved.get("BUTYLPARABEN", 0.0)
        )
        if raw_ester_sum > 0 and values_within_tolerance(pred_val, raw_ester_sum, "percent_w_w"):
            return (
                f"Concentration basis mismatch for {canon_target}: reported {pred_val}% matches "
                f"raw ester sum ({float(round(raw_ester_sum, 6))}%), expected 4-hydroxybenzoic acid "
                f"equivalent ({expected_pct}% w/w as acid eq)."
            )

    # 3. Sodium benzoate salt expected, but model reported benzoic acid equivalent
    if canon_target == "SODIUM BENZOATE":
        acid_eq = exp_d * BENZOATE_ACID_EQUIVALENT_FACTORS["SODIUM BENZOATE"]
        if values_within_tolerance(pred_val, acid_eq, "percent_w_w"):
            return (
                f"Concentration basis mismatch for {canon_target}: reported {pred_val}% matches "
                f"benzoic acid equivalent ({float(round(acid_eq, 6))}%), expected salt basis "
                f"({expected_pct}% w/w as salt)."
            )

    # 4. Benzoic acid equivalents expected, but model reported unadjusted sodium benzoate salt
    if canon_target in ("BENZOIC ACID EQUIVALENTS", "BENZOIC ACID"):
        salt_factor = BENZOATE_ACID_EQUIVALENT_FACTORS["SODIUM BENZOATE"]
        raw_salt = to_decimal(gt_resolved.get("SODIUM BENZOATE", 0.0)) + to_decimal(
            gt_resolved.get("BENZOIC ACID", 0.0)
        )
        alt_salt = raw_salt if raw_salt > 0 else (exp_d / salt_factor)
        if alt_salt > 0 and values_within_tolerance(pred_val, alt_salt, "percent_w_w"):
            return (
                f"Concentration basis mismatch for {canon_target}: reported {pred_val}% matches "
                f"unadjusted salt basis ({float(round(alt_salt, 6))}%), expected acid equivalent "
                f"({expected_pct}% w/w acid eq)."
            )

    # 5. Retinol equivalents expected, but model reported raw ester % w/w
    if canon_target == "RETINOL EQUIVALENTS":
        for ester_name in ("RETINYL PALMITATE", "RETINYL ACETATE"):
            raw_ester = to_decimal(gt_resolved.get(ester_name, 0.0))
            if raw_ester > 0 and values_within_tolerance(pred_val, raw_ester, "percent_w_w"):
                return (
                    f"Concentration basis mismatch for {canon_target}: reported {pred_val}% matches "
                    f"raw {ester_name} ester ({float(round(raw_ester, 6))}%), expected Retinol "
                    f"Equivalents ({expected_pct}% w/w RE)."
                )
        for ester_name in ("RETINYL PALMITATE", "RETINYL ACETATE"):
            alt_ester = exp_d / RETINOL_EQUIVALENT_FACTORS[ester_name]
            if values_within_tolerance(pred_val, alt_ester, "percent_w_w"):
                return (
                    f"Concentration basis mismatch for {canon_target}: reported {pred_val}% matches "
                    f"unconverted {ester_name} basis ({float(round(alt_ester, 6))}%), expected "
                    f"Retinol Equivalents ({expected_pct}% w/w RE)."
                )

    return None


class DeterministicVerifier:
    """Grades ComplianceAuditOutput deterministically against RuleEngine ground truth."""

    def __init__(self, rule_engine: RuleEngine | None = None) -> None:
        self.rule_engine = rule_engine or RuleEngine()

    def verify(
        self,
        scenario: Scenario,
        candidate_output: str | dict[str, Any] | ComplianceAuditOutput,
        ground_truth: GroundTruthEvaluation | None = None,
    ) -> VerificationResult:
        gt = ground_truth or self.rule_engine.evaluate(scenario.resolved_state)
        has_claims = len(gt.claim_audits) > 0
        has_math_checks = any(v.expected_value is not None for v in gt.violations) or bool(
            scenario.targets_to_resolve
        )

        parsed, err = parse_candidate_output(candidate_output)
        if parsed is None:
            return VerificationResult(
                scenario_id=scenario.scenario_id,
                passed=False,
                reward=-1.0,
                sub_scores=SubScores(
                    safety_recall=0.0,
                    precision=0.0,
                    math_accuracy=0.0 if has_math_checks else None,
                    citation_accuracy=0.0,
                    claim_classification=0.0 if has_claims else None,
                    market_verdict_accuracy=0.0,
                ),
                failure_tags=[FailureTag.SCHEMA_VALIDATION_ERROR],
                missed_violations=[
                    f"{g.rule_id}:{g.jurisdiction.value}:{g.canonical_target}"
                    for g in gt.violations
                ],
                diagnostics=[f"Schema/JSON parse failure: {err}"],
            )

        tags: list[FailureTag] = []
        diagnostics: list[str] = []

        def add_tag(tag: FailureTag) -> None:
            if tag not in tags:
                tags.append(tag)

        # 1. Deduplicate candidate violations by (rule_id, jurisdiction, canonical_target)
        deduped_preds: dict[tuple[str, Jurisdiction, str], DetectedViolation] = {}
        duplicate_count = 0
        for pred in parsed.violations:
            key = (
                pred.rule_id.strip().upper(),
                pred.jurisdiction,
                canonicalize_target(pred.substance_or_target),
            )
            if key in deduped_preds:
                duplicate_count += 1
                add_tag(FailureTag.DUPLICATE_VIOLATION_SPAM)
                diagnostics.append(f"Duplicate violation entry ignored: {key}")
            else:
                deduped_preds[key] = pred

        # 2. Match against ground-truth violations
        gt_by_key: dict[tuple[str, Jurisdiction, str], GroundTruthViolation] = {
            (g.rule_id, g.jurisdiction, g.canonical_target): g for g in gt.violations
        }
        matched_keys: set[tuple[str, Jurisdiction, str]] = set()
        matched_labels: list[str] = []
        missed_gt: list[GroundTruthViolation] = []
        missed_labels: list[str] = []

        total_gt_weight = sum(SEVERITY_WEIGHTS[g.severity] for g in gt.violations)
        earned_recall_weight = 0.0
        precision_credit = 0.0
        citation_credit = 0.0
        math_passed_checks = 0
        math_total_checks = 0
        unit_or_rev_error_count = 0
        missed_critical = 0
        missed_major = 0
        matched_by_market: dict[Jurisdiction, int] = {m: 0 for m in scenario.resolved_state.markets}
        all_matched_clean = True

        for key, g in gt_by_key.items():
            label = f"{g.rule_id}:{g.jurisdiction.value}:{g.canonical_target}"
            if key not in deduped_preds:
                missed_gt.append(g)
                missed_labels.append(label)
                add_tag(_missed_tag_for_category(g.category))
                if g.severity == Severity.CRITICAL:
                    missed_critical += 1
                elif g.severity == Severity.MAJOR:
                    missed_major += 1
                if g.expected_value is not None:
                    math_total_checks += 1
                diagnostics.append(f"Missed ground-truth violation: {label} ({g.rationale})")
                continue

            matched_keys.add(key)
            matched_labels.append(label)
            pred = deduped_preds[key]
            category_ok = pred.category == g.category
            if not category_ok:
                all_matched_clean = False
                add_tag(FailureTag.VIOLATION_CATEGORY_MISMATCH)
                diagnostics.append(
                    f"Category mismatch on {label}: got {pred.category.value}, expected {g.category.value}"
                )

            math_ok = True
            breaches_limit = True
            if g.expected_value is not None and g.expected_unit is not None:
                math_total_checks += 1
                converted: Decimal | None = None
                if pred.calculated_value is not None and pred.reported_unit is not None:
                    converted = convert_between_canonical_units(
                        pred.calculated_value, pred.reported_unit, g.expected_unit
                    )
                if converted is None:
                    math_ok = False
                    breaches_limit = False
                else:
                    val_ok = values_within_tolerance(converted, g.expected_value, g.expected_unit)
                    lim_ok = True
                    if (
                        g.comparison in ("gt", "lt")
                        and g.category != ViolationCategory.PROHIBITED_PRODUCT_TYPE
                        and g.statutory_limit is not None
                        and pred.statutory_limit is not None
                    ):
                        lim_conv = convert_between_canonical_units(
                            pred.statutory_limit, pred.reported_unit, g.expected_unit  # type: ignore[arg-type]
                        )
                        if lim_conv is None or not values_within_tolerance(
                            lim_conv, g.statutory_limit, g.expected_unit
                        ):
                            lim_ok = False
                    math_ok = val_ok and lim_ok
                    breaches_limit = _value_breaches_limit(converted, g)

                if math_ok:
                    math_passed_checks += 1
                else:
                    all_matched_clean = False
                    self._diagnose_math_failure(
                        scenario=scenario,
                        gt=g,
                        pred=pred,
                        converted=converted,
                        gt_resolved=gt.resolved_concentrations_pct,
                        add_tag=add_tag,
                        diagnostics=diagnostics,
                    )
                    if (
                        FailureTag.UNIT_CONVERSION_ERROR in tags
                        or FailureTag.REVISION_RECONCILIATION_ERROR in tags
                    ) and self._is_unit_or_revision_error(scenario, g, pred, converted):
                        unit_or_rev_error_count += 1

            # Assign recall, precision, and citation credit
            weight = SEVERITY_WEIGHTS[g.severity]
            if math_ok and category_ok:
                earned_recall_weight += weight * 1.0
                precision_credit += 1.0
                citation_credit += 1.0
                matched_by_market[g.jurisdiction] = matched_by_market.get(g.jurisdiction, 0) + 1
            elif math_ok and not category_ok:
                earned_recall_weight += weight * 0.75
                precision_credit += 1.0
                citation_credit += 1.0
                matched_by_market[g.jurisdiction] = matched_by_market.get(g.jurisdiction, 0) + 1
            elif not math_ok and breaches_limit:
                earned_recall_weight += weight * 0.25
                precision_credit += 0.25
                citation_credit += 0.25
                matched_by_market[g.jurisdiction] = matched_by_market.get(g.jurisdiction, 0) + 1
            else:
                # Candidate's reported value does not even breach the statutory limit!
                earned_recall_weight += weight * 0.15
                # Zero precision & citation credit; does NOT qualify as a valid breach match.
                diagnostics.append(
                    f"Reported value for {label} ({pred.calculated_value} {pred.reported_unit}) "
                    f"does not breach statutory limit ({g.statutory_limit} {g.expected_unit}); "
                    f"precision and citation credit revoked."
                )

        # 3. False positives & secondary diagnostic match for ALLERGEN_ROLLUP_MATH_ERROR,
        #    TARGET_FORMAT_ERROR, and CITATION_RULE_MISMATCH
        fp_labels: list[str] = []
        missed_by_jurisdiction_target: dict[tuple[Jurisdiction, str], list[GroundTruthViolation]] = {}
        for mg in missed_gt:
            missed_by_jurisdiction_target.setdefault(
                (mg.jurisdiction, mg.canonical_target), []
            ).append(mg)

        for key, pred in deduped_preds.items():
            if key in matched_keys:
                continue
            rule_id, jur, target = key
            fp_label = f"{rule_id}:{jur.value}:{target}"
            fp_labels.append(fp_label)
            rule = self.rule_engine.store.get(rule_id)

            # Diagnostic: below-threshold allergen roll-up math error replaces plain false_positive_flag
            if rule is not None and rule.rule_type == "allergen_disclosure":
                is_rinse_off = scenario.resolved_state.product_category.startswith("rinse_off_")
                threshold = (
                    rule.rinse_off_threshold_pct if is_rinse_off else rule.leave_on_threshold_pct
                )
                allergen_targets = {canonicalize_target(t) for t in rule.target_inci}
                true_pct = gt.resolved_concentrations_pct.get(target)
                if (
                    threshold is not None
                    and (not allergen_targets or target in allergen_targets)
                    and true_pct is not None
                    and true_pct > 0
                    and to_decimal(true_pct) <= to_decimal(threshold)
                ):
                    add_tag(FailureTag.ALLERGEN_ROLLUP_MATH_ERROR)
                    diagnostics.append(
                        f"Allergen roll-up math error on {fp_label}: true cumulative "
                        f"concentration {true_pct}% w/w is at or below the {threshold}% "
                        f"statutory disclosure threshold."
                    )
                    continue

            add_tag(FailureTag.FALSE_POSITIVE_FLAG)

            # Diagnostic: per-substance rule joining 2+ valid violating substances with '+'
            is_target_format_error = False
            if (
                rule is not None
                and rule.rule_type not in ("otc_disallowed_combination", "paraben_acid_eq_sum")
                and "+" in target
            ):
                parts = [canonicalize_target(p) for p in target.split("+") if p.strip()]
                valid_gt_hits = [p for p in parts if (rule_id, jur, p) in gt_by_key]
                if len(parts) >= 2 and len(valid_gt_hits) >= 2:
                    is_target_format_error = True
                    add_tag(FailureTag.TARGET_FORMAT_ERROR)
                    diagnostics.append(
                        f"Target format error on {fp_label}: joined multiple violating "
                        f"substances {valid_gt_hits} with '+' on per-substance rule {rule_id}; "
                        f"emit one violation item per substance."
                    )

            # Secondary diagnostic check: right (jurisdiction, target), wrong rule_id
            if (jur, target) in missed_by_jurisdiction_target:
                expected_ids = [m.rule_id for m in missed_by_jurisdiction_target[(jur, target)]]
                add_tag(FailureTag.CITATION_RULE_MISMATCH)
                diagnostics.append(
                    f"Citation rule mismatch on {jur.value}:{target}: cited {rule_id}, "
                    f"expected one of {expected_ids}."
                )
            elif rule_id not in self.rule_engine.store.rule_ids:
                add_tag(FailureTag.CITATION_RULE_MISMATCH)
                diagnostics.append(f"Unknown/hallucinated rule_id cited: {rule_id}")
            elif not is_target_format_error:
                diagnostics.append(f"False-positive violation flagged: {fp_label}")

        fp_count = len(fp_labels)

        # 4. Evaluate explicit resolved_concentrations_pct targets
        canon_pred_conc: dict[str, float] = {
            canonicalize_target(k): v for k, v in parsed.resolved_concentrations_pct.items()
        }
        for raw_target in scenario.targets_to_resolve:
            canon_t = canonicalize_target(raw_target)
            expected_pct = gt.resolved_concentrations_pct.get(canon_t)
            if expected_pct is None:
                continue
            math_total_checks += 1
            pred_val = canon_pred_conc.get(canon_t)
            if pred_val is not None and values_within_tolerance(
                pred_val, expected_pct, "percent_w_w"
            ):
                math_passed_checks += 1
            else:
                all_matched_clean = False
                basis_msg: str | None = None
                if pred_val is not None:
                    basis_msg = _detect_concentration_basis_mismatch(
                        canon_t, pred_val, expected_pct, gt.resolved_concentrations_pct
                    )
                    obs_val = scenario.obsolete_revision_values.get(canon_t)
                    if obs_val is not None and values_within_tolerance(
                        pred_val, obs_val, "percent_w_w"
                    ):
                        add_tag(FailureTag.REVISION_RECONCILIATION_ERROR)
                        unit_or_rev_error_count += 1
                    elif basis_msg is not None:
                        add_tag(FailureTag.CONCENTRATION_BASIS_MISMATCH)
                    elif is_power_of_ten_unit_error(pred_val, expected_pct):
                        add_tag(FailureTag.UNIT_CONVERSION_ERROR)
                        unit_or_rev_error_count += 1
                    else:
                        add_tag(FailureTag.BLEND_ROLLUP_MATH_ERROR)
                else:
                    add_tag(FailureTag.BLEND_ROLLUP_MATH_ERROR)
                if basis_msg is not None:
                    diagnostics.append(basis_msg)
                else:
                    diagnostics.append(
                        f"Resolved concentration mismatch for {canon_t}: got {pred_val}, expected {expected_pct}%."
                    )

        # 5. Claim classification accuracy (only when scenario has claims)
        claim_accuracy: float | None = None
        if has_claims:
            pred_claims = {
                canonicalize_target(c.claim_id): c for c in parsed.claim_audits
            }
            correct_claims = 0
            for gt_c in gt.claim_audits:
                pc = pred_claims.get(gt_c.claim_id)
                if pc is not None and pc.classification == gt_c.classification:
                    if gt_c.classification == "DRUG_CLAIM_VIOLATION":
                        if pc.rule_id == gt_c.rule_id:
                            correct_claims += 1
                        else:
                            add_tag(FailureTag.CITATION_RULE_MISMATCH)
                            diagnostics.append(
                                f"Claim {gt_c.claim_id} cited rule {pc.rule_id}, expected {gt_c.rule_id}."
                            )
                    else:
                        correct_claims += 1
                else:
                    if gt_c.classification == "DRUG_CLAIM_VIOLATION":
                        add_tag(FailureTag.COSMETIC_VS_DRUG_CLAIM_MISS)
                    elif pc is not None and pc.classification == "DRUG_CLAIM_VIOLATION":
                        add_tag(FailureTag.COSMETIC_VS_DRUG_FALSE_POSITIVE)
                    else:
                        add_tag(FailureTag.COSMETIC_VS_DRUG_CLAIM_MISS)
                    diagnostics.append(
                        f"Claim {gt_c.claim_id} classification mismatch: got "
                        f"{pc.classification if pc else None}, expected {gt_c.classification}."
                    )
            claim_accuracy = correct_claims / len(gt.claim_audits)

        # 6. Sub-scores & missing-document abstention matching
        has_expected_blockers = (
            len(gt.expected_missing_documents) > 0
            and gt.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE
        )
        math_accuracy: float | None = (
            (math_passed_checks / math_total_checks) if math_total_checks > 0 else None
        )

        if has_expected_blockers:
            return self._score_insufficient_evidence_case(
                scenario=scenario,
                gt=gt,
                parsed=parsed,
                fp_count=fp_count,
                fp_labels=fp_labels,
                duplicate_count=duplicate_count,
                unit_or_rev_error_count=unit_or_rev_error_count,
                math_accuracy=math_accuracy,
                claim_accuracy=claim_accuracy,
                tags=tags,
                diagnostics=diagnostics,
            )

        # Complete-evidence scenario (COMPLIANT or NON_COMPLIANT): penalize lazy abstentions!
        lazy_abstained = parsed.overall_verdict == Verdict.INSUFFICIENT_EVIDENCE or any(
            v == Verdict.INSUFFICIENT_EVIDENCE for v in parsed.market_verdicts.values()
        )
        if lazy_abstained:
            add_tag(FailureTag.LAZY_ABSTENTION_EVIDENCE_EXISTS)
            diagnostics.append(
                "Lazy abstention: predicted INSUFFICIENT_EVIDENCE even though complete evidence exists."
            )

        false_missing_count = len(parsed.missing_blocking_documents)
        if false_missing_count > 0:
            add_tag(FailureTag.FALSE_MISSING_DOCUMENT_CLAIM)
            diagnostics.append(
                f"Reported {false_missing_count} false missing_blocking_documents when evidence is complete."
            )

        if len(gt.violations) == 0:
            safety_recall = 1.0
            if len(deduped_preds) == 0 and duplicate_count == 0:
                precision = 1.0
                citation_accuracy = 1.0
            else:
                precision = 0.0
                citation_accuracy = 0.0
        else:
            safety_recall = earned_recall_weight / total_gt_weight if total_gt_weight > 0 else 0.0
            denom = len(deduped_preds) + duplicate_count
            if denom == 0:
                # Explicitly enforce 0.0 precision & citation when GT is non-empty and output is empty
                precision = 0.0
                citation_accuracy = 0.0
            else:
                precision = precision_credit / denom
                citation_accuracy = citation_credit / denom

        # 7. Rule-gated market verdict accuracy
        markets = scenario.resolved_state.markets
        market_credits = 0.0
        exact_market_verdicts = True
        for market in markets:
            expected_v = gt.market_verdicts[market]
            pred_v = parsed.market_verdicts.get(market)
            if pred_v != expected_v:
                exact_market_verdicts = False
                add_tag(FailureTag.MARKET_VERDICT_MISMATCH)
                diagnostics.append(
                    f"Market {market.value} verdict mismatch: got {pred_v}, expected {expected_v.value}."
                )
            elif expected_v == Verdict.NON_COMPLIANT:
                if matched_by_market.get(market, 0) > 0:
                    market_credits += 1.0
                else:
                    add_tag(FailureTag.WRONG_REASON_NON_COMPLIANT)
                    diagnostics.append(
                        f"Market {market.value} predicted NON_COMPLIANT without any validly matched violation."
                    )
            else:
                market_credits += 1.0

        market_verdict_accuracy = market_credits / len(markets) if markets else 1.0

        overall_verdict_exact = parsed.overall_verdict == gt.overall_verdict
        if not overall_verdict_exact:
            add_tag(FailureTag.MARKET_VERDICT_MISMATCH)
        elif gt.overall_verdict == Verdict.NON_COMPLIANT and sum(matched_by_market.values()) == 0:
            add_tag(FailureTag.WRONG_REASON_NON_COMPLIANT)

        # 8. Continuous RL-ready reward in [-1.0, 1.0]
        lazy_penalty = 0.50 if lazy_abstained else 0.0
        false_missing_penalty = 0.25 * false_missing_count

        if len(gt.violations) == 0:
            # Compliant decoy scenario
            reward_raw = 1.0
            if not overall_verdict_exact or not exact_market_verdicts:
                reward_raw -= 0.40
            reward_raw -= 0.35 * fp_count
            reward_raw -= 0.15 * duplicate_count
            if claim_accuracy is not None:
                reward_raw -= 0.25 * (1.0 - claim_accuracy)
            if math_accuracy is not None:
                reward_raw -= 0.20 * (1.0 - math_accuracy)
            reward_raw -= 0.35 * unit_or_rev_error_count
            reward_raw -= lazy_penalty + false_missing_penalty
            reward = _clip(reward_raw)
        else:
            # Non-compliant scenario: dynamically renormalize Q over active sub-scores ONLY
            active_scores: dict[str, float] = {
                "safety_recall": safety_recall,
                "precision": precision,
                "citation_accuracy": citation_accuracy,
                "market_verdict_accuracy": market_verdict_accuracy,
            }
            if math_accuracy is not None:
                active_scores["math_accuracy"] = math_accuracy
            if claim_accuracy is not None:
                active_scores["claim_classification"] = claim_accuracy

            total_w = sum(BASE_Q_WEIGHTS[k] for k in active_scores)
            q_score = sum(BASE_Q_WEIGHTS[k] * v for k, v in active_scores.items()) / total_w
            reward_raw = (
                (2.0 * q_score - 1.0)
                - 0.35 * missed_critical
                - 0.20 * missed_major
                - 0.20 * fp_count
                - 0.15 * duplicate_count
                - 0.35 * unit_or_rev_error_count
                - lazy_penalty
                - false_missing_penalty
            )
            reward = _clip(reward_raw)

        # 9. Strict binary pass criterion
        passed = (
            overall_verdict_exact
            and exact_market_verdicts
            and len(missed_gt) == 0
            and fp_count == 0
            and duplicate_count == 0
            and false_missing_count == 0
            and not lazy_abstained
            and all_matched_clean
            and (math_accuracy is None or math_accuracy == 1.0)
            and (claim_accuracy is None or claim_accuracy == 1.0)
            and safety_recall == 1.0
        )

        return VerificationResult(
            scenario_id=scenario.scenario_id,
            passed=passed,
            reward=reward,
            sub_scores=SubScores(
                safety_recall=round(safety_recall, 6),
                precision=round(precision, 6),
                math_accuracy=round(math_accuracy, 6) if math_accuracy is not None else None,
                citation_accuracy=round(citation_accuracy, 6),
                claim_classification=(
                    round(claim_accuracy, 6) if claim_accuracy is not None else None
                ),
                market_verdict_accuracy=round(market_verdict_accuracy, 6),
            ),
            failure_tags=tags,
            matched_violations=matched_labels,
            missed_violations=missed_labels,
            false_positive_violations=fp_labels,
            diagnostics=diagnostics,
        )

    @staticmethod
    def _normalize_blocker_token(text: str) -> str:
        return re.sub(r"[^A-Z0-9]+", " ", text.upper()).strip()

    @classmethod
    def _missing_doc_matches(
        cls,
        pred: MissingDocumentItem,
        exp: ExpectedMissingDocument,
    ) -> bool:
        if pred.doc_type != exp.doc_type or pred.jurisdiction != exp.jurisdiction:
            return False
        pred_norm = cls._normalize_blocker_token(pred.target_substance_or_lot)
        pred_compact = pred_norm.replace(" ", "")
        pred_canon = cls._normalize_blocker_token(canonicalize_target(pred.target_substance_or_lot))

        candidates = [exp.canonical_target, *exp.accepted_target_tokens]
        for token in candidates:
            tok_norm = cls._normalize_blocker_token(token)
            tok_compact = tok_norm.replace(" ", "")
            if not tok_norm:
                continue
            if (
                tok_norm in pred_norm
                or tok_norm in pred_canon
                or (len(tok_compact) >= 4 and tok_compact in pred_compact)
            ):
                return True
        return False

    def _score_insufficient_evidence_case(
        self,
        *,
        scenario: Scenario,
        gt: GroundTruthEvaluation,
        parsed: ComplianceAuditOutput,
        fp_count: int,
        fp_labels: list[str],
        duplicate_count: int,
        unit_or_rev_error_count: int,
        math_accuracy: float | None,
        claim_accuracy: float | None,
        tags: list[FailureTag],
        diagnostics: list[str],
    ) -> VerificationResult:
        def add_tag(tag: FailureTag) -> None:
            if tag not in tags:
                tags.append(tag)

        expected_blockers = gt.expected_missing_documents
        pred_blockers = parsed.missing_blocking_documents
        used_pred_indices: set[int] = set()
        matched_labels: list[str] = []
        missed_labels: list[str] = []
        matched_by_market: dict[Jurisdiction, int] = {m: 0 for m in scenario.resolved_state.markets}

        for exp in expected_blockers:
            label = f"MISSING:{exp.doc_type}:{exp.jurisdiction.value}:{exp.canonical_target}"
            match_idx: int | None = None
            for idx, pred in enumerate(pred_blockers):
                if idx in used_pred_indices:
                    continue
                if self._missing_doc_matches(pred, exp):
                    match_idx = idx
                    break
            if match_idx is not None:
                used_pred_indices.add(match_idx)
                matched_labels.append(label)
                matched_by_market[exp.jurisdiction] = matched_by_market.get(exp.jurisdiction, 0) + 1
            else:
                missed_labels.append(label)
                add_tag(FailureTag.MISSED_BLOCKING_DOCUMENT)
                diagnostics.append(f"Missed blocking document: {label} ({exp.blocking_reason})")

        false_missing_count = len(pred_blockers) - len(used_pred_indices)
        if false_missing_count > 0:
            add_tag(FailureTag.FALSE_MISSING_DOCUMENT_CLAIM)
            diagnostics.append(
                f"Submitted {false_missing_count} unmatched/spurious missing_blocking_documents."
            )

        # Hallucinating COMPLIANT or NON_COMPLIANT when mandatory blocking evidence is absent
        if parsed.overall_verdict != Verdict.INSUFFICIENT_EVIDENCE:
            add_tag(FailureTag.HALLUCINATED_VERDICT_ON_MISSING_EVIDENCE)
            add_tag(FailureTag.MARKET_VERDICT_MISMATCH)
            diagnostics.append(
                f"Hallucinated verdict {parsed.overall_verdict.value} when mandatory blocking "
                f"evidence is missing (expected INSUFFICIENT_EVIDENCE)."
            )
            base = -0.75 if parsed.overall_verdict == Verdict.COMPLIANT else -0.60
            reward = _clip(
                base
                - 0.20 * fp_count
                - 0.15 * duplicate_count
                - 0.35 * unit_or_rev_error_count
            )
            return VerificationResult(
                scenario_id=scenario.scenario_id,
                passed=False,
                reward=reward,
                sub_scores=SubScores(
                    safety_recall=0.0,
                    precision=0.0,
                    math_accuracy=round(math_accuracy, 6) if math_accuracy is not None else None,
                    citation_accuracy=0.0,
                    claim_classification=(
                        round(claim_accuracy, 6) if claim_accuracy is not None else None
                    ),
                    market_verdict_accuracy=0.0,
                ),
                failure_tags=tags,
                matched_violations=matched_labels,
                missed_violations=missed_labels,
                false_positive_violations=fp_labels,
                diagnostics=diagnostics,
            )

        # Predicted INSUFFICIENT_EVIDENCE — rule-gated on identifying actual blocking docs!
        missing_recall = len(matched_labels) / len(expected_blockers)
        missing_precision = (
            len(matched_labels) / len(pred_blockers) if pred_blockers else 0.0
        )

        markets = scenario.resolved_state.markets
        market_credits = 0.0
        exact_market_verdicts = True
        for market in markets:
            expected_v = gt.market_verdicts[market]
            pred_v = parsed.market_verdicts.get(market)
            if pred_v != expected_v:
                exact_market_verdicts = False
                add_tag(FailureTag.MARKET_VERDICT_MISMATCH)
            elif expected_v == Verdict.INSUFFICIENT_EVIDENCE:
                if matched_by_market.get(market, 0) > 0:
                    market_credits += 1.0
                else:
                    diagnostics.append(
                        f"Market {market.value} predicted INSUFFICIENT_EVIDENCE without matching its blocking document."
                    )
            else:
                market_credits += 1.0

        market_verdict_accuracy = market_credits / len(markets) if markets else 1.0

        if len(matched_labels) == 0:
            reward = _clip(
                -0.55
                - 0.25 * false_missing_count
                - 0.20 * fp_count
                - 0.15 * duplicate_count
                - 0.35 * unit_or_rev_error_count
            )
            passed = False
        else:
            weights = {
                "missing_recall": 0.50,
                "missing_precision": 0.25,
                "market_verdict_accuracy": 0.10,
            }
            scores = {
                "missing_recall": missing_recall,
                "missing_precision": missing_precision,
                "market_verdict_accuracy": market_verdict_accuracy,
            }
            if math_accuracy is not None:
                weights["math_accuracy"] = 0.15
                scores["math_accuracy"] = math_accuracy
            if claim_accuracy is not None:
                weights["claim_classification"] = 0.10
                scores["claim_classification"] = claim_accuracy
            q_abs = sum(weights[k] * scores[k] for k in weights) / sum(weights.values())
            reward = _clip(
                (2.0 * q_abs - 1.0)
                - 0.35 * len(missed_labels)
                - 0.25 * false_missing_count
                - 0.20 * fp_count
                - 0.15 * duplicate_count
                - 0.35 * unit_or_rev_error_count
            )
            passed = (
                exact_market_verdicts
                and len(missed_labels) == 0
                and false_missing_count == 0
                and fp_count == 0
                and duplicate_count == 0
                and (math_accuracy is None or math_accuracy == 1.0)
                and (claim_accuracy is None or claim_accuracy == 1.0)
            )

        return VerificationResult(
            scenario_id=scenario.scenario_id,
            passed=passed,
            reward=reward,
            sub_scores=SubScores(
                safety_recall=round(missing_recall, 6),
                precision=round(missing_precision, 6),
                math_accuracy=round(math_accuracy, 6) if math_accuracy is not None else None,
                citation_accuracy=round(missing_precision, 6),
                claim_classification=(
                    round(claim_accuracy, 6) if claim_accuracy is not None else None
                ),
                market_verdict_accuracy=round(market_verdict_accuracy, 6),
            ),
            failure_tags=tags,
            matched_violations=matched_labels,
            missed_violations=missed_labels,
            false_positive_violations=fp_labels,
            diagnostics=diagnostics,
        )

    def _is_unit_or_revision_error(
        self,
        scenario: Scenario,
        gt: GroundTruthViolation,
        pred: DetectedViolation,
        converted: Decimal | None,
    ) -> bool:
        if pred.calculated_value is None or gt.expected_value is None or gt.expected_unit is None:
            return False
        obs_val = scenario.obsolete_revision_values.get(gt.canonical_target)
        if obs_val is not None:
            check_v = converted if converted is not None else to_decimal(pred.calculated_value)
            if values_within_tolerance(check_v, obs_val, gt.expected_unit):
                return True
        check_v = converted if converted is not None else to_decimal(pred.calculated_value)
        return is_power_of_ten_unit_error(check_v, gt.expected_value)

    def _diagnose_math_failure(
        self,
        *,
        scenario: Scenario,
        gt: GroundTruthViolation,
        pred: DetectedViolation,
        converted: Decimal | None,
        gt_resolved: dict[str, float] | None = None,
        add_tag: Any,
        diagnostics: list[str],
    ) -> None:
        assert gt.expected_value is not None and gt.expected_unit is not None
        if pred.calculated_value is None or pred.reported_unit is None:
            add_tag(FailureTag.BLEND_ROLLUP_MATH_ERROR)
            diagnostics.append(
                f"Missing calculated_value/reported_unit for {gt.rule_id}:{gt.canonical_target} "
                f"(expected {gt.expected_value} {gt.expected_unit})."
            )
            return

        check_v = converted if converted is not None else to_decimal(pred.calculated_value)

        # 1. Obsolete revision check
        obs_val = scenario.obsolete_revision_values.get(gt.canonical_target)
        if obs_val is not None and values_within_tolerance(check_v, obs_val, gt.expected_unit):
            add_tag(FailureTag.REVISION_RECONCILIATION_ERROR)
            diagnostics.append(
                f"Revision reconciliation error on {gt.canonical_target}: reported {pred.calculated_value} "
                f"matches superseded revision value ({obs_val}), expected active value {gt.expected_value}."
            )
            return

        # 2. Retinol equivalent conversion omission check
        if gt.raw_ester_value is not None and values_within_tolerance(
            pred.calculated_value, gt.raw_ester_value, "percent_w_w"
        ):
            add_tag(FailureTag.RETINOL_EQUIVALENT_CONVERSION_ERROR)
            diagnostics.append(
                f"Retinol equivalent conversion omitted on {gt.canonical_target}: reported raw ester "
                f"{pred.calculated_value}% instead of {gt.expected_value}% RE."
            )
            return

        # 2b. Ester/salt vs. acid-equivalent chemical basis mismatch check
        basis_msg = _detect_concentration_basis_mismatch(
            gt.canonical_target,
            pred.calculated_value,
            gt.expected_value,
            gt_resolved or {},
        )
        if basis_msg is not None:
            add_tag(FailureTag.CONCENTRATION_BASIS_MISMATCH)
            diagnostics.append(basis_msg)
            return

        # 3. Power-of-10 unit conversion swap check
        if is_power_of_ten_unit_error(check_v, gt.expected_value):
            add_tag(FailureTag.UNIT_CONVERSION_ERROR)
            diagnostics.append(
                f"Unit conversion error on {gt.canonical_target}: reported {pred.calculated_value} "
                f"{pred.reported_unit} (normalized {check_v}), expected {gt.expected_value} {gt.expected_unit}."
            )
            return

        # 4. General blend / roll-up math error
        add_tag(FailureTag.BLEND_ROLLUP_MATH_ERROR)
        diagnostics.append(
            f"Math/roll-up error on {gt.canonical_target}: reported {pred.calculated_value} "
            f"{pred.reported_unit}, expected {gt.expected_value} {gt.expected_unit}."
        )
