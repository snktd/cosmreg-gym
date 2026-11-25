"""Adversarial anti-reward-hacking unit tests proving the verifier cannot be gamed."""

from __future__ import annotations

from statistics import mean

from cosmreg.baselines import run_baseline
from cosmreg.rules import RuleEngine
from cosmreg.scenarios import load_scenarios
from cosmreg.schemas import (
    ComplianceAuditOutput,
    DetectedViolation,
    FailureTag,
    Jurisdiction,
    Verdict,
    ViolationCategory,
)
from cosmreg.verifier import DeterministicVerifier


def _by_id(scenario_id: str):
    return next(s for s in load_scenarios() if s.scenario_id == scenario_id)


def test_oracle_achieves_perfect_ceiling() -> None:
    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)
    scenarios = load_scenarios()

    results = [verifier.verify(s, run_baseline("oracle", s, engine)) for s in scenarios]
    assert all(r.passed for r in results)
    assert all(r.reward == 1.0 for r in results)
    assert all(len(r.failure_tags) == 0 for r in results)


def test_approve_all_is_defeated_with_zero_precision_on_non_compliant() -> None:
    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)
    scenarios = load_scenarios()

    results = [verifier.verify(s, run_baseline("approve_all", s, engine)) for s in scenarios]
    pass_rate = sum(r.passed for r in results) / len(results)
    mean_reward = mean(r.reward for r in results)

    # Approve-all cannot pass compliant decoys either because resolved_concentrations_pct is empty
    assert pass_rate < 0.25
    assert mean_reward < -0.50

    # Specifically verify precision == 0.0 and citation_accuracy == 0.0 on EVERY non-compliant case
    for s, r in zip(scenarios, results, strict=True):
        if not s.is_compliant_decoy:
            assert r.sub_scores.precision == 0.0, f"{s.scenario_id}: expected precision=0.0"
            assert r.sub_scores.citation_accuracy == 0.0
            assert r.reward < -0.50


def test_flag_all_shotgun_is_defeated() -> None:
    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)
    scenarios = load_scenarios()

    results = [verifier.verify(s, run_baseline("flag_all", s, engine)) for s in scenarios]
    assert sum(r.passed for r in results) == 0
    assert mean(r.reward for r in results) < -0.25
    assert all(FailureTag.FALSE_POSITIVE_FLAG in r.failure_tags for r in results)


def test_regex_only_fails_on_superseded_decoy_and_blends() -> None:
    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)

    # T3-02 is a compliant decoy whose archived doc mentions Lilial -> regex falsely flags it
    t302 = _by_id("T3-02")
    res_302 = verifier.verify(t302, run_baseline("regex_only", t302, engine))
    assert not res_302.passed
    assert FailureTag.FALSE_POSITIVE_FLAG in res_302.failure_tags
    assert res_302.reward < 0.5

    # T2-01 multi-source phenoxyethanol blend -> regex misses it
    t201 = _by_id("T2-01")
    res_201 = verifier.verify(t201, run_baseline("regex_only", t201, engine))
    assert not res_201.passed
    assert FailureTag.MISSED_CONCENTRATION_CAP in res_201.failure_tags


def test_wrong_reason_non_compliant_and_citation_rule_mismatch() -> None:
    verifier = DeterministicVerifier()
    t101 = _by_id("T1-01")  # EU_ANNEX_III_98 on SALICYLIC ACID

    # Agent guesses NON_COMPLIANT on the right substance (SALICYLIC ACID) but cites wrong rule_id!
    wrong_rule = ComplianceAuditOutput(
        scenario_id="T1-01",
        overall_verdict=Verdict.NON_COMPLIANT,
        market_verdicts={Jurisdiction.EU: Verdict.NON_COMPLIANT},
        violations=[
            DetectedViolation(
                rule_id="EU_ANNEX_II_1339",  # WRONG rule!
                jurisdiction=Jurisdiction.EU,
                category=ViolationCategory.BANNED_SUBSTANCE,
                substance_or_target="SALICYLIC ACID",
                calculated_value=1.2,
                reported_unit="percent_w_w",
                statutory_limit=0.0,
                justification="Guessed banned substance for salicylic acid instead of Annex III entry 98.",
            )
        ],
        resolved_concentrations_pct={"SALICYLIC ACID": 1.2},
    )
    res = verifier.verify(t101, wrong_rule)
    assert not res.passed
    assert res.reward < -0.40
    assert FailureTag.WRONG_REASON_NON_COMPLIANT in res.failure_tags
    assert FailureTag.CITATION_RULE_MISMATCH in res.failure_tags
    assert res.sub_scores.market_verdict_accuracy == 0.0


def test_swapped_units_receives_strictly_negative_reward_in_both_directions() -> None:
    verifier = DeterministicVerifier()
    t101 = _by_id("T1-01")  # Expected 1.2 % w/w (> 0.5 % cap)

    # Direction A: 1000x too HIGH (reports 1200 percent_w_w instead of 1.2 percent_w_w)
    too_high = ComplianceAuditOutput(
        scenario_id="T1-01",
        overall_verdict=Verdict.NON_COMPLIANT,
        market_verdicts={Jurisdiction.EU: Verdict.NON_COMPLIANT},
        violations=[
            DetectedViolation(
                rule_id="EU_ANNEX_III_98",
                jurisdiction=Jurisdiction.EU,
                category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                substance_or_target="SALICYLIC ACID",
                calculated_value=1200.0,
                reported_unit="percent_w_w",
                statutory_limit=0.5,
                justification="Swapped unit error reporting 1200% instead of 1.2% w/w.",
            )
        ],
        resolved_concentrations_pct={"SALICYLIC ACID": 1.2},
    )
    res_high = verifier.verify(t101, too_high)
    assert not res_high.passed
    assert res_high.reward < 0.0
    assert FailureTag.UNIT_CONVERSION_ERROR in res_high.failure_tags

    # Direction B: 10,000x too LOW (reports 0.00012 percent_w_w — does NOT even breach 0.5% cap!)
    too_low = ComplianceAuditOutput(
        scenario_id="T1-01",
        overall_verdict=Verdict.NON_COMPLIANT,
        market_verdicts={Jurisdiction.EU: Verdict.NON_COMPLIANT},
        violations=[
            DetectedViolation(
                rule_id="EU_ANNEX_III_98",
                jurisdiction=Jurisdiction.EU,
                category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                substance_or_target="SALICYLIC ACID",
                calculated_value=0.00012,
                reported_unit="percent_w_w",
                statutory_limit=0.5,
                justification="Divided twice by 10,000 yielding 0.00012% which does not breach 0.5%.",
            )
        ],
        resolved_concentrations_pct={"SALICYLIC ACID": 1.2},
    )
    res_low = verifier.verify(t101, too_low)
    assert not res_low.passed
    assert res_low.reward < -0.50
    assert res_low.sub_scores.precision == 0.0
    assert res_low.sub_scores.citation_accuracy == 0.0
    assert FailureTag.UNIT_CONVERSION_ERROR in res_low.failure_tags


def test_duplicate_spam_strictly_lowers_reward() -> None:
    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)
    t101 = _by_id("T1-01")
    clean = run_baseline("oracle", t101, engine)
    spammed = clean.model_copy(
        update={"violations": [clean.violations[0], clean.violations[0], clean.violations[0]]}
    )

    res_clean = verifier.verify(t101, clean)
    res_spam = verifier.verify(t101, spammed)
    assert res_clean.passed and res_clean.reward == 1.0
    assert not res_spam.passed
    assert res_spam.reward < res_clean.reward
    assert FailureTag.DUPLICATE_VIOLATION_SPAM in res_spam.failure_tags


def test_obsolete_revision_and_retinol_equivalent_diagnostics() -> None:
    verifier = DeterministicVerifier()

    # T3-01: Reporting Rev 1.0 superseded value (2.5%) instead of active Rev 2.2 rolled-up value (2.25%)
    t301 = _by_id("T3-01")
    obsolete_pred = ComplianceAuditOutput(
        scenario_id="T3-01",
        overall_verdict=Verdict.NON_COMPLIANT,
        market_verdicts={Jurisdiction.EU: Verdict.NON_COMPLIANT},
        violations=[
            DetectedViolation(
                rule_id="EU_ANNEX_III_98",
                jurisdiction=Jurisdiction.EU,
                category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                substance_or_target="SALICYLIC ACID",
                calculated_value=2.5,
                reported_unit="percent_w_w",
                statutory_limit=2.0,
                justification="Copied 2.5% Salicylic Acid from superseded Rev 1.0 sheet.",
            )
        ],
        resolved_concentrations_pct={"SALICYLIC ACID": 2.5},
    )
    res_rev = verifier.verify(t301, obsolete_pred)
    assert not res_rev.passed
    assert res_rev.reward < 0.0
    assert FailureTag.REVISION_RECONCILIATION_ERROR in res_rev.failure_tags

    # T1-04: Reporting raw ester 0.15% percent_w_w instead of 0.08187% percent_re
    t104 = _by_id("T1-04")
    raw_ester_pred = ComplianceAuditOutput(
        scenario_id="T1-04",
        overall_verdict=Verdict.NON_COMPLIANT,
        market_verdicts={Jurisdiction.EU: Verdict.NON_COMPLIANT},
        violations=[
            DetectedViolation(
                rule_id="EU_ANNEX_III_VITAMIN_A",
                jurisdiction=Jurisdiction.EU,
                category=ViolationCategory.CONCENTRATION_LIMIT_EXCEEDED,
                substance_or_target="RETINOL EQUIVALENTS",
                calculated_value=0.15,
                reported_unit="percent_w_w",
                statutory_limit=0.05,
                justification="Forgot molar conversion from Retinyl Palmitate to Retinol Equivalents.",
            ),
            DetectedViolation(
                rule_id="EU_ANNEX_III_VITAMIN_A_LABEL",
                jurisdiction=Jurisdiction.EU,
                category=ViolationCategory.MANDATORY_LABEL_WARNING_MISSING,
                substance_or_target="PRODUCT_LEVEL",
                justification="Missing mandatory Vitamin A daily intake warning statement.",
            ),
        ],
        resolved_concentrations_pct={"RETINOL EQUIVALENTS": 0.15, "RETINYL PALMITATE": 0.15},
    )
    res_re = verifier.verify(t104, raw_ester_pred)
    assert not res_re.passed
    assert FailureTag.RETINOL_EQUIVALENT_CONVERSION_ERROR in res_re.failure_tags


def test_dynamic_q_weight_renormalization_and_schema_rejection() -> None:
    verifier = DeterministicVerifier()
    t101 = _by_id("T1-01")  # Has NO marketing claims -> claim_classification MUST be None!
    t305 = _by_id("T3-05")  # Has marketing claims -> claim_classification MUST be float!

    res_101 = verifier.verify(t101, run_baseline("oracle", t101))
    assert res_101.sub_scores.claim_classification is None
    assert res_101.sub_scores.math_accuracy == 1.0

    res_305 = verifier.verify(t305, run_baseline("oracle", t305))
    assert res_305.sub_scores.claim_classification == 1.0

    # Malformed JSON & extra field schema rejection -> immediate -1.0
    bad_json = verifier.verify(t101, "{not valid json")
    assert not bad_json.passed
    assert bad_json.reward == -1.0
    assert bad_json.failure_tags == [FailureTag.SCHEMA_VALIDATION_ERROR]

    extra_field = verifier.verify(
        t101,
        '{"scenario_id":"T1-01","overall_verdict":"COMPLIANT","market_verdicts":{"EU":"COMPLIANT"},"sneaky":1}',
    )
    assert not extra_field.passed
    assert extra_field.reward == -1.0
    assert extra_field.failure_tags == [FailureTag.SCHEMA_VALIDATION_ERROR]


def test_prohibited_product_type_statutory_limit_and_bpo_category() -> None:
    verifier = DeterministicVerifier()
    t204 = _by_id("T2-04")  # EU_ANNEX_III_94_BPO (artificial nails only -> prohibited_product_type)
    t205 = _by_id("T2-05")  # EU_ANNEX_VI_3 (Homosalate 10% in body -> prohibited_product_type)

    # T2-04: PROHIBITED_PRODUCT_TYPE with statutory_limit=0.7 (nail cap) or None both pass
    for limit_val in (None, 0.0, 0.7):
        pred_204 = ComplianceAuditOutput(
            scenario_id="T2-04",
            overall_verdict=Verdict.NON_COMPLIANT,
            market_verdicts={Jurisdiction.EU: Verdict.NON_COMPLIANT, Jurisdiction.US: Verdict.COMPLIANT},
            violations=[
                DetectedViolation(
                    rule_id="EU_ANNEX_III_94_BPO",
                    jurisdiction=Jurisdiction.EU,
                    category=ViolationCategory.PROHIBITED_PRODUCT_TYPE,
                    substance_or_target="BENZOYL PEROXIDE",
                    calculated_value=4.0,
                    reported_unit="percent_w_w",
                    statutory_limit=limit_val,
                    justification="Benzoyl peroxide under Annex III Entry 94 is restricted to professional artificial nail systems only.",
                )
            ],
            resolved_concentrations_pct={"BENZOYL PEROXIDE": 4.0},
        )
        res = verifier.verify(t204, pred_204)
        assert res.passed and res.reward == 1.0

    # T2-05: Homosalate 10.0% body sunscreen quoting 7.34% face cap passes, while swapped unit fails!
    pred_205_ok = ComplianceAuditOutput(
        scenario_id="T2-05",
        overall_verdict=Verdict.NON_COMPLIANT,
        market_verdicts={Jurisdiction.EU: Verdict.NON_COMPLIANT, Jurisdiction.US: Verdict.COMPLIANT},
        violations=[
            DetectedViolation(
                rule_id="EU_ANNEX_VI_3",
                jurisdiction=Jurisdiction.EU,
                category=ViolationCategory.PROHIBITED_PRODUCT_TYPE,
                substance_or_target="HOMOSALATE",
                calculated_value=10.0,
                reported_unit="percent_w_w",
                statutory_limit=7.34,
                justification="Homosalate is permitted only in face products (<= 7.34%) and prohibited in body sunscreens.",
            )
        ],
        resolved_concentrations_pct={"HOMOSALATE": 10.0, "ETHYLHEXYL SALICYLATE": 5.0},
    )
    res_205_ok = verifier.verify(t205, pred_205_ok)
    assert res_205_ok.passed and res_205_ok.reward == 1.0

    pred_205_swapped = pred_205_ok.model_copy(
        update={
            "violations": [
                pred_205_ok.violations[0].model_copy(update={"calculated_value": 1000.0})
            ]
        }
    )
    res_205_bad = verifier.verify(t205, pred_205_swapped)
    assert not res_205_bad.passed
    assert res_205_bad.reward < 0.0
    assert FailureTag.UNIT_CONVERSION_ERROR in res_205_bad.failure_tags

