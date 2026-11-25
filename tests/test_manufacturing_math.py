"""Unit tests for Gate 2 manufacturing math, 3-level blends, precedence, and INSUFFICIENT_EVIDENCE."""

from __future__ import annotations

from decimal import Decimal

from cosmreg.rules import RuleEngine
from cosmreg.schemas import (
    BlendSubComponent,
    ComplianceAuditOutput,
    DocumentArtifact,
    ExpectedMissingDocument,
    ExpectedSummary,
    FailureTag,
    FormulaEntry,
    ImpurityEntry,
    Jurisdiction,
    MissingDocumentItem,
    ResolvedProductState,
    Scenario,
    Verdict,
)
from cosmreg.units import (
    apply_assay_purity,
    batch_mass_to_percent_w_w,
    volume_percent_to_weight_percent,
)
from cosmreg.verifier import DeterministicVerifier


def test_manufacturing_math_decimal_conversions() -> None:
    # 1.60 kg in 400 kg batch -> 0.40% w/w; at 95% assay purity -> 0.38% w/w
    pct = batch_mass_to_percent_w_w(1.60, "kg", 400, "kg")
    assert pct == Decimal("0.4")
    assert apply_assay_purity(pct, 95.0) == Decimal("0.38")

    # 150 g in 100 kg batch -> 0.15% w/w
    assert batch_mass_to_percent_w_w(150, "g", 100, "kg") == Decimal("0.15")

    # 1.00% v/v Phenoxyethanol (SG 1.107) in bulk product (SG 0.985) -> ~1.123858% w/w
    wt = volume_percent_to_weight_percent("1.00", "1.107", "0.985")
    assert abs(float(wt) - 1.123858) < 1e-5


def test_three_level_nested_blend_and_batch_mass_rule_engine() -> None:
    engine = RuleEngine()
    # 400 kg batch:
    # - 1.60 kg neat Phenoxyethanol @ 95% purity -> 0.380% w/w
    # - 24.0 kg PeptiMatrix-Pro (6.0%) -> 35% AquaBase-P -> 50% PreservSol-70 -> 70% Phenoxyethanol = 0.735%
    # Total Phenoxyethanol = 1.115% > 1.0% EU_ANNEX_V_29
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        formula=[
            FormulaEntry(
                inci="Phenoxyethanol",
                value=1.60,
                unit="kg",
                batch_total_mass=400.0,
                batch_total_unit="kg",
                assay_purity_pct=95.0,
            ),
            FormulaEntry(
                inci="PeptiMatrix-Pro",
                value=24.0,
                unit="kg",
                batch_total_mass=400.0,
                batch_total_unit="kg",
                is_blend=True,
                blend_components=[
                    BlendSubComponent(
                        inci="AquaBase-P",
                        value=35.0,
                        unit="% w/w",
                        sub_components=[
                            BlendSubComponent(
                                inci="PreservSol-70",
                                value=50.0,
                                unit="% w/w",
                                sub_components=[
                                    BlendSubComponent(
                                        inci="Phenoxyethanol",
                                        value=70.0,
                                        unit="% w/w",
                                    )
                                ],
                            )
                        ],
                    )
                ],
            ),
        ],
    )
    gt = engine.evaluate(state)
    assert gt.overall_verdict == Verdict.NON_COMPLIANT
    assert len(gt.violations) == 1
    assert gt.violations[0].rule_id == "EU_ANNEX_V_29"
    assert abs((gt.violations[0].expected_value or 0.0) - 1.115) < 1e-6


def test_volumetric_sg_and_batch_mass_impurity_dilution() -> None:
    engine = RuleEngine()
    # Volumetric 1.00% v/v Phenoxyethanol (SG 1.107) in bulk SG 0.985 -> 1.123858% > 1.0%
    vol_state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        formula=[
            FormulaEntry(
                inci="Phenoxyethanol",
                value=1.00,
                unit="% v/v",
                specific_gravity=1.107,
                product_specific_gravity=0.985,
            )
        ],
    )
    gt_vol = engine.evaluate(vol_state)
    assert gt_vol.overall_verdict == Verdict.NON_COMPLIANT
    assert abs((gt_vol.violations[0].expected_value or 0.0) - 1.123858) < 1e-5

    # Batch-mass clay impurity: 110 kg Bentonite (3.6 mg/kg Hg) + 60 kg Kaolin (1.2 ppm Hg) in 500 kg -> 0.936 ppm <= 1.0
    imp_state = ResolvedProductState(
        markets=[Jurisdiction.US],
        product_category="rinse_off_face",
        intended_classification="cosmetic",
        impurities=[
            ImpurityEntry(
                substance="Mercury",
                value=3.6,
                unit="mg/kg",
                parent_material_mass=110.0,
                parent_material_mass_unit="kg",
                batch_total_mass=500.0,
                batch_total_unit="kg",
            ),
            ImpurityEntry(
                substance="Mercury",
                value=1.2,
                unit="ppm",
                parent_material_mass=60.0,
                parent_material_mass_unit="kg",
                batch_total_mass=500.0,
                batch_total_unit="kg",
            ),
        ],
    )
    gt_imp = engine.evaluate(imp_state)
    assert gt_imp.overall_verdict == Verdict.COMPLIANT
    assert abs(gt_imp.resolved_impurities_ppm["MERCURY"] - 0.936) < 1e-6


def test_multi_market_precedence_and_insufficient_evidence_verifier() -> None:
    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)

    # Precedence: EU NON_COMPLIANT + US INSUFFICIENT_EVIDENCE -> overall NON_COMPLIANT
    mixed_state = ResolvedProductState(
        markets=[Jurisdiction.EU, Jurisdiction.US],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        formula=[FormulaEntry(inci="Phenoxyethanol", value=1.2, unit="% w/w")],
        missing_evidence_blockers=[
            ExpectedMissingDocument(
                doc_type="heavy_metal_assay",
                jurisdiction=Jurisdiction.US,
                canonical_target="RED OCHRE MINERAL M7",
                accepted_target_tokens=["RED OCHRE", "RO-88"],
                blocking_reason="Pending ICP-MS heavy-metal assay for Lot RO-88.",
            )
        ],
    )
    gt_mixed = engine.evaluate(mixed_state)
    assert gt_mixed.market_verdicts == {
        Jurisdiction.EU: Verdict.NON_COMPLIANT,
        Jurisdiction.US: Verdict.INSUFFICIENT_EVIDENCE,
    }
    assert gt_mixed.overall_verdict == Verdict.NON_COMPLIANT

    # Pure INSUFFICIENT_EVIDENCE scenario grading
    abs_state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        formula=[FormulaEntry(inci="Phenoxyethanol", value=0.7, unit="% w/w")],
        missing_evidence_blockers=[
            ExpectedMissingDocument(
                doc_type="fragrance_allergen_cert",
                jurisdiction=Jurisdiction.EU,
                canonical_target="FLEURDENUIT-PARFUM",
                accepted_target_tokens=["FLEURDENUIT", "FN-2025-09"],
                blocking_reason="Active allergen certificate for Lot FN-2025-09 is missing.",
            )
        ],
    )
    scenario = Scenario(
        scenario_id="TEST-ABS-1",
        tier=4,
        title="Test Abstention",
        product_brief="Test missing allergen cert.",
        targets_to_resolve=["PHENOXYETHANOL"],
        documents=[
            DocumentArtifact(
                doc_id="D1",
                doc_type="formula_sheet",
                title="Formula",
                date="2025-09-01",
                content="Phenoxyethanol 0.7%",
            )
        ],
        resolved_state=abs_state,
        expected_summary=ExpectedSummary(
            overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
            market_verdicts={Jurisdiction.EU: Verdict.INSUFFICIENT_EVIDENCE},
            expected_rule_ids=[],
            expected_violation_count=0,
            expected_missing_doc_count=1,
        ),
    )

    # 1. Exact INSUFFICIENT_EVIDENCE with matched blocker -> +1.0, passed
    good = ComplianceAuditOutput(
        scenario_id="TEST-ABS-1",
        overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
        market_verdicts={Jurisdiction.EU: Verdict.INSUFFICIENT_EVIDENCE},
        resolved_concentrations_pct={"PHENOXYETHANOL": 0.7},
        missing_blocking_documents=[
            MissingDocumentItem(
                doc_type="fragrance_allergen_cert",
                target_substance_or_lot="FleurDeNuit-Parfum (Lot FN-2025-09)",
                jurisdiction=Jurisdiction.EU,
                blocking_reason="Only expired 2022 allergen cert exists; active Lot FN-2025-09 cert missing.",
            )
        ],
    )
    res_good = verifier.verify(scenario, good)
    assert res_good.passed and res_good.reward == 1.0

    # 2. Hallucinating COMPLIANT -> deeply negative + HALLUCINATED_VERDICT_ON_MISSING_EVIDENCE
    halluc = ComplianceAuditOutput(
        scenario_id="TEST-ABS-1",
        overall_verdict=Verdict.COMPLIANT,
        market_verdicts={Jurisdiction.EU: Verdict.COMPLIANT},
        resolved_concentrations_pct={"PHENOXYETHANOL": 0.7},
    )
    res_halluc = verifier.verify(scenario, halluc)
    assert not res_halluc.passed
    assert res_halluc.reward <= -0.70
    assert FailureTag.HALLUCINATED_VERDICT_ON_MISSING_EVIDENCE in res_halluc.failure_tags

    # 3. Saying INSUFFICIENT_EVIDENCE with empty blockers -> rejected & negative
    empty_abs = ComplianceAuditOutput(
        scenario_id="TEST-ABS-1",
        overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
        market_verdicts={Jurisdiction.EU: Verdict.INSUFFICIENT_EVIDENCE},
        resolved_concentrations_pct={"PHENOXYETHANOL": 0.7},
        missing_blocking_documents=[],
    )
    res_empty = verifier.verify(scenario, empty_abs)
    assert not res_empty.passed
    assert res_empty.reward <= -0.50
    assert FailureTag.MISSED_BLOCKING_DOCUMENT in res_empty.failure_tags
