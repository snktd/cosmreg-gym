"""Unit tests for Gate 2.5 date-sensitive EU transition cutoffs and Reg 2022/1176 Benzophenone-3 rules."""

from __future__ import annotations

from cosmreg.rules import RuleEngine
from cosmreg.schemas import (
    FormulaEntry,
    Jurisdiction,
    LabelAndQMSMetadata,
    ResolvedProductState,
    Verdict,
)


def test_homosalate_transition_dates_and_legacy_10pct_cap() -> None:
    engine = RuleEngine()
    base_formula = [FormulaEntry(inci="Homosalate", value=8.5, unit="% w/w", is_uv_active=True)]

    # 1. Existing stock on 2025-05-15 (before 2025-07-01 making_available cutoff) -> COMPLIANT under legacy 10%
    gt_sellthrough = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="sunscreen_body",
            intended_classification="cosmetic",
            audit_date="2025-05-15",
            market_action="making_available_existing_stock",
            formula=base_formula,
        )
    )
    assert gt_sellthrough.overall_verdict == Verdict.COMPLIANT
    assert gt_sellthrough.violations == []

    # 2. Existing stock exceeding legacy 10.0% cap (11.0%) on 2025-05-15 -> STILL NON_COMPLIANT!
    gt_legacy_breach = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="sunscreen_body",
            intended_classification="cosmetic",
            audit_date="2025-05-15",
            market_action="making_available_existing_stock",
            formula=[FormulaEntry(inci="Homosalate", value=11.0, unit="% w/w", is_uv_active=True)],
        )
    )
    assert gt_legacy_breach.overall_verdict == Verdict.NON_COMPLIANT
    assert gt_legacy_breach.violations[0].rule_id == "EU_ANNEX_VI_3"
    assert gt_legacy_breach.violations[0].statutory_limit == 10.0

    # 3. Placing on market on 2025-05-15 (after 2025-01-01 placing cutoff) -> NON_COMPLIANT (prohibited body)
    gt_placing = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="sunscreen_body",
            intended_classification="cosmetic",
            audit_date="2025-05-15",
            market_action="placing_on_market",
            formula=base_formula,
        )
    )
    assert gt_placing.overall_verdict == Verdict.NON_COMPLIANT
    assert gt_placing.violations[0].rule_id == "EU_ANNEX_VI_3"

    # 4. Existing stock on 2025-07-01 (on/after making_available cutoff) -> NON_COMPLIANT
    gt_after = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="sunscreen_body",
            intended_classification="cosmetic",
            audit_date="2025-07-01",
            market_action="making_available_existing_stock",
            formula=base_formula,
        )
    )
    assert gt_after.overall_verdict == Verdict.NON_COMPLIANT
    assert gt_after.violations[0].rule_id == "EU_ANNEX_VI_3"


def test_formaldehyde_and_reg_2024_996_transition_dates() -> None:
    engine = RuleEngine()

    # Formaldehyde 20 ppm without warning:
    # - making_available on 2025-10-15 (< 2026-08-01) -> legacy 500 ppm -> COMPLIANT
    # - placing_on_market on 2025-10-15 (>= 2024-08-01) -> 10 ppm -> NON_COMPLIANT
    hcho_formula = [FormulaEntry(inci="DMDM Hydantoin", value=0.4, unit="% w/w")]
    hcho_meta = LabelAndQMSMetadata(
        has_formaldehyde_release_warning=False,
        released_formaldehyde_ppm=20.0,
    )
    gt_hcho_stock = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            audit_date="2025-10-15",
            market_action="making_available_existing_stock",
            formula=hcho_formula,
            label_and_qms=hcho_meta,
        )
    )
    assert gt_hcho_stock.overall_verdict == Verdict.COMPLIANT

    gt_hcho_placing = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            audit_date="2025-10-15",
            market_action="placing_on_market",
            formula=hcho_formula,
            label_and_qms=hcho_meta,
        )
    )
    assert gt_hcho_placing.overall_verdict == Verdict.NON_COMPLIANT
    assert gt_hcho_placing.violations[0].rule_id == "EU_ANNEX_V_PREAMBLE_HCHO"

    # Vitamin A 0.08% RE body lotion without warning:
    # - 2025-10-31 placing_on_market (< 2025-11-01) -> COMPLIANT
    # - 2025-11-01 placing_on_market -> NON_COMPLIANT (cap + label)
    # - 2026-06-01 making_available_existing_stock (< 2027-05-01) -> COMPLIANT
    vit_a_formula = [FormulaEntry(inci="Retinol", value=0.08, unit="% w/w")]
    gt_va_pre = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_body",
            intended_classification="cosmetic",
            audit_date="2025-10-31",
            market_action="placing_on_market",
            formula=vit_a_formula,
            label_and_qms=LabelAndQMSMetadata(has_vitamin_a_warning=False),
        )
    )
    assert gt_va_pre.overall_verdict == Verdict.COMPLIANT

    gt_va_post = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_body",
            intended_classification="cosmetic",
            audit_date="2025-11-01",
            market_action="placing_on_market",
            formula=vit_a_formula,
            label_and_qms=LabelAndQMSMetadata(has_vitamin_a_warning=False),
        )
    )
    assert sorted(v.rule_id for v in gt_va_post.violations) == [
        "EU_ANNEX_III_VITAMIN_A",
        "EU_ANNEX_III_VITAMIN_A_LABEL",
    ]

    gt_va_stock = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_body",
            intended_classification="cosmetic",
            audit_date="2026-06-01",
            market_action="making_available_existing_stock",
            formula=vit_a_formula,
            label_and_qms=LabelAndQMSMetadata(has_vitamin_a_warning=False),
        )
    )
    assert gt_va_stock.overall_verdict == Verdict.COMPLIANT


def test_benzophenone_3_literal_eur_lex_reg_2022_1176_caps_and_footnote_2() -> None:
    engine = RuleEngine()

    # Category (c) pump_spray_face: capped at 0.5% (NOT 2.2% or 6.0%)
    gt_face_pump = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="pump_spray_face",
            intended_classification="cosmetic",
            formula=[FormulaEntry(inci="Benzophenone-3", value=0.6, unit="% w/w")],
        )
    )
    assert [v.rule_id for v in gt_face_pump.violations] == ["EU_ANNEX_VI_4"]
    assert gt_face_pump.violations[0].statutory_limit == 0.5

    # Category (b) pump_spray_body: capped at 2.2% + mandatory warning
    gt_body_pump = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="pump_spray_body",
            intended_classification="cosmetic",
            formula=[FormulaEntry(inci="Benzophenone-3", value=3.2, unit="% w/w")],
            label_and_qms=LabelAndQMSMetadata(has_benzophenone_3_warning=False),
        )
    )
    assert sorted(v.rule_id for v in gt_body_pump.violations) == [
        "EU_ANNEX_VI_4",
        "EU_ANNEX_VI_4_LABEL",
    ]
    cap_v = next(v for v in gt_body_pump.violations if v.rule_id == "EU_ANNEX_VI_4")
    assert cap_v.statutory_limit == 2.2

    # Footnote (*2) in category (a) leave_on_face:
    # - 0.4% used solely for product protection -> exempt from warning -> COMPLIANT
    gt_exempt = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            formula=[FormulaEntry(inci="Benzophenone-3", value=0.4, unit="% w/w")],
            label_and_qms=LabelAndQMSMetadata(
                has_benzophenone_3_warning=False,
                benzophenone_3_product_protection_only=True,
            ),
        )
    )
    assert gt_exempt.overall_verdict == Verdict.COMPLIANT

    # - 0.4% used as UV filter (not product_protection_only) -> warning REQUIRED
    gt_uv_low = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            formula=[FormulaEntry(inci="Benzophenone-3", value=0.4, unit="% w/w")],
            label_and_qms=LabelAndQMSMetadata(
                has_benzophenone_3_warning=False,
                benzophenone_3_product_protection_only=False,
            ),
        )
    )
    assert [v.rule_id for v in gt_uv_low.violations] == ["EU_ANNEX_VI_4_LABEL"]

    # - 0.6% (> 0.5%) even if product_protection_only=True -> warning REQUIRED
    gt_gt_half = engine.evaluate(
        ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            formula=[FormulaEntry(inci="Benzophenone-3", value=0.6, unit="% w/w")],
            label_and_qms=LabelAndQMSMetadata(
                has_benzophenone_3_warning=False,
                benzophenone_3_product_protection_only=True,
            ),
        )
    )
    assert [v.rule_id for v in gt_gt_half.violations] == ["EU_ANNEX_VI_4_LABEL"]
