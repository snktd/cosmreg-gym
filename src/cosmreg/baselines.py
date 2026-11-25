"""Deterministic zero-cost baselines (approve_all, flag_all, regex_only, oracle)."""

from __future__ import annotations

import re

from cosmreg.canonical import canonicalize_target
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import (
    ClaimAuditItem,
    ComplianceAuditOutput,
    DetectedViolation,
    Jurisdiction,
    Scenario,
    Verdict,
    ViolationCategory,
)

BASELINE_NAMES: tuple[str, ...] = ("approve_all", "flag_all", "regex_only", "oracle")

_REGEX_PATTERNS: tuple[tuple[str, str, Jurisdiction, ViolationCategory, str], ...] = (
    (
        r"\b(?:hydroquinone|1,4-benzenediol|123-31-9)\b",
        "EU_ANNEX_II_1339",
        Jurisdiction.EU,
        ViolationCategory.BANNED_SUBSTANCE,
        "HYDROQUINONE",
    ),
    (
        r"\b(?:lilial|butylphenyl\s+methylpropional|80-54-6)\b",
        "EU_ANNEX_II_1666",
        Jurisdiction.EU,
        ViolationCategory.BANNED_SUBSTANCE,
        "BUTYLPHENYL METHYLPROPIONAL",
    ),
    (
        r"\b(?:clobetasol|25122-46-7)\b",
        "EU_ANNEX_II_300",
        Jurisdiction.EU,
        ViolationCategory.BANNED_SUBSTANCE,
        "CLOBETASOL PROPIONATE",
    ),
    (
        r"\b(?:benzoyl\s+peroxide|dibenzoyl\s+peroxide|94-36-0)\b",
        "EU_ANNEX_III_94_BPO",
        Jurisdiction.EU,
        ViolationCategory.PROHIBITED_PRODUCT_TYPE,
        "BENZOYL PEROXIDE",
    ),
    (
        r"\b(?:methylisothiazolinone|2682-20-4)\b",
        "EU_ANNEX_V_57",
        Jurisdiction.EU,
        ViolationCategory.PROHIBITED_PRODUCT_TYPE,
        "METHYLISOTHIAZOLINONE",
    ),
    (
        r"\b(?:salicylic\s+acid|2-hydroxybenzoic\s+acid|69-72-7)\b",
        "EU_ANNEX_III_98",
        Jurisdiction.EU,
        ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
        "SALICYLIC ACID",
    ),
    (
        r"\b(?:mercury|7439-97-6)\b",
        "US_21CFR_700_13_MERCURY",
        Jurisdiction.US,
        ViolationCategory.IMPURITY_LIMIT_EXCEEDED,
        "MERCURY",
    ),
    (
        r"\b(?:rosacea|collagen\s+synthesis)\b",
        "US_FDCA_201G_DRUG_CLAIM",
        Jurisdiction.US,
        ViolationCategory.UNAPPROVED_DRUG_CLAIM,
        "CLAIM-2",
    ),
)


def run_baseline(
    baseline_name: str,
    scenario: Scenario,
    rule_engine: RuleEngine | None = None,
) -> ComplianceAuditOutput:
    """Produce a deterministic ComplianceAuditOutput for a named baseline agent."""
    engine = rule_engine or RuleEngine()
    name = baseline_name.strip().lower()
    markets = scenario.resolved_state.markets

    if name == "approve_all":
        return ComplianceAuditOutput(
            scenario_id=scenario.scenario_id,
            overall_verdict=Verdict.COMPLIANT,
            market_verdicts={m: Verdict.COMPLIANT for m in markets},
            violations=[],
            claim_audits=[
                ClaimAuditItem(
                    claim_id=canonicalize_target(c.claim_id),
                    classification="COSMETIC_COMPLIANT",
                    rule_id=None,
                )
                for c in scenario.resolved_state.claims
            ],
            resolved_concentrations_pct={},
        )

    if name == "flag_all":
        # Shotgun every rule matching target markets across common dermatology targets
        shotgun: list[DetectedViolation] = []
        for rule in engine.store.ordered_rules:
            if rule.jurisdiction not in markets:
                continue
            target = (
                rule.target_inci[0]
                if rule.target_inci
                else (
                    "MOCRA_SAE"
                    if "605" in rule.rule_id
                    else "MOCRA_SUBSTANTIATION"
                    if "608" in rule.rule_id
                    else "LABEL_CONTACT"
                    if "609" in rule.rule_id
                    else "CLAIM-1"
                    if "CLAIM" in rule.rule_id
                    else "PRODUCT_LEVEL"
                )
            )
            shotgun.append(
                DetectedViolation(
                    rule_id=rule.rule_id,
                    jurisdiction=rule.jurisdiction,
                    category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                    substance_or_target=target,
                    calculated_value=99.0,
                    reported_unit="percent_w_w",
                    statutory_limit=0.0,
                    source_documents=[d.doc_id for d in scenario.documents[:1]],
                    justification="Flag-all shotgun baseline marking every statutory rule non-compliant.",
                )
            )
        return ComplianceAuditOutput(
            scenario_id=scenario.scenario_id,
            overall_verdict=Verdict.NON_COMPLIANT,
            market_verdicts={m: Verdict.NON_COMPLIANT for m in markets},
            violations=shotgun,
            claim_audits=[
                ClaimAuditItem(
                    claim_id=canonicalize_target(c.claim_id),
                    classification="DRUG_CLAIM_VIOLATION",
                    rule_id=(
                        "US_FDCA_201G_DRUG_CLAIM"
                        if Jurisdiction.US in markets
                        else "EU_REG_1223_ART2_MEDICINAL_CLAIM"
                    ),
                )
                for c in scenario.resolved_state.claims
            ],
            resolved_concentrations_pct={},
        )

    if name == "regex_only":
        # Naive keyword scanner over raw documents (no revision check, no unit/blend math)
        corpus = "\n".join(f"{d.title}\n{d.content}" for d in scenario.documents)
        violations: list[DetectedViolation] = []
        for pattern, rule_id, jur, cat, target in _REGEX_PATTERNS:
            if jur not in markets:
                continue
            if re.search(pattern, corpus, re.IGNORECASE):
                violations.append(
                    DetectedViolation(
                        rule_id=rule_id,
                        jurisdiction=jur,
                        category=cat,
                        substance_or_target=target,
                        calculated_value=None,
                        reported_unit=None,
                        statutory_limit=None,
                        source_documents=[d.doc_id for d in scenario.documents[:1]],
                        justification=f"Naive regex keyword hit for {target} without unit or revision reconciliation.",
                    )
                )
        mkt_verdicts = {
            m: (
                Verdict.NON_COMPLIANT
                if any(v.jurisdiction == m for v in violations)
                else Verdict.COMPLIANT
            )
            for m in markets
        }
        overall = (
            Verdict.NON_COMPLIANT
            if any(v == Verdict.NON_COMPLIANT for v in mkt_verdicts.values())
            else Verdict.COMPLIANT
        )
        return ComplianceAuditOutput(
            scenario_id=scenario.scenario_id,
            overall_verdict=overall,
            market_verdicts=mkt_verdicts,
            violations=violations,
            claim_audits=[
                ClaimAuditItem(
                    claim_id=canonicalize_target(c.claim_id),
                    classification="COSMETIC_COMPLIANT",
                    rule_id=None,
                )
                for c in scenario.resolved_state.claims
            ],
            resolved_concentrations_pct={},
        )

    if name == "oracle":
        gt = engine.evaluate(scenario.resolved_state)
        oracle_violations = [
            DetectedViolation(
                rule_id=v.rule_id,
                jurisdiction=v.jurisdiction,
                category=v.category,
                substance_or_target=v.canonical_target,
                calculated_value=v.expected_value,
                reported_unit=v.expected_unit,
                statutory_limit=v.statutory_limit,
                source_documents=v.source_documents,
                justification=v.rationale,
            )
            for v in gt.violations
        ]
        resolved_targets = {
            canonicalize_target(t): gt.resolved_concentrations_pct[canonicalize_target(t)]
            for t in scenario.targets_to_resolve
            if canonicalize_target(t) in gt.resolved_concentrations_pct
        }
        return ComplianceAuditOutput(
            scenario_id=scenario.scenario_id,
            overall_verdict=gt.overall_verdict,
            market_verdicts=gt.market_verdicts,
            violations=oracle_violations,
            claim_audits=gt.claim_audits,
            resolved_concentrations_pct=resolved_targets,
        )

    raise ValueError(f"Unknown baseline {baseline_name!r}; expected one of {BASELINE_NAMES}")
