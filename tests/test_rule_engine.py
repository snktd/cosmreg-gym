"""Comprehensive unit tests for the statutory RuleStore and deterministic RuleEngine."""

from __future__ import annotations

from cosmreg.rules import (
    RuleEngine,
    generate_rules_audit_markdown,
    load_rule_store,
    render_closed_book_rule_index,
)
from cosmreg.schemas import (
    AuditStatus,
    BlendSubComponent,
    FormulaEntry,
    ImpurityEntry,
    Jurisdiction,
    LabelAndQMSMetadata,
    MarketingClaim,
    ResolvedProductState,
    Verdict,
    ViolationCategory,
)


def test_rule_store_loads_and_flags_required_human_audits() -> None:
    store = load_rule_store()
    assert len(store.ordered_rules) >= 30

    # Rules explicitly requiring human audit
    for required_audit_id in (
        "EU_ANNEX_III_98",
        "EU_ANNEX_II_1339",
        "US_FDA_LEAD_GUIDANCE",
    ):
        rule = store.get(required_audit_id)
        assert rule is not None, f"Missing rule {required_audit_id}"
        assert rule.audit_status == AuditStatus.NEEDS_HUMAN_AUDIT

    # Primary-source verified rules
    for verified_id in (
        "EU_ANNEX_II_1386",
        "EU_ANNEX_III_94_BPO",
        "EU_ANNEX_V_PREAMBLE_HCHO",
        "US_FDA_M020_COMBO",
    ):
        rule = store.get(verified_id)
        assert rule is not None, f"Missing rule {verified_id}"
        assert rule.audit_status == AuditStatus.VERIFIED_PRIMARY_TEXT

    # Closed-book index MUST contain EVERY rule and MUST NOT leak numeric threshold summaries
    index_text = render_closed_book_rule_index(store)
    for rule in store.ordered_rules:
        assert rule.rule_id in index_text
    assert "7.34%" not in index_text
    assert "0.0015%" not in index_text

    # Audit markdown includes every rule
    audit_md = generate_rules_audit_markdown(store)
    for rule in store.ordered_rules:
        assert f"`{rule.rule_id}`" in audit_md
    assert "2022/1181" in audit_md
    assert "Entry 377" in audit_md
    assert "Entry 378" in audit_md
    assert "Entry 30a" in audit_md


def test_eu_salicylic_acid_product_type_and_age_rules() -> None:
    engine = RuleEngine()

    # Body lotion 1.2% SA -> exceeds 0.5% body cap
    body = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_body",
        intended_classification="cosmetic",
        formula=[FormulaEntry(inci="Salicylic Acid", value=12000, unit="mg/kg")],
    )
    res_body = engine.evaluate(body)
    assert res_body.overall_verdict == Verdict.NON_COMPLIANT
    assert len(res_body.violations) == 1
    assert res_body.violations[0].rule_id == "EU_ANNEX_III_98"
    assert res_body.violations[0].expected_value == 1.2
    assert res_body.violations[0].statutory_limit == 0.5

    # Rinse-off hair shampoo 2.4% SA -> COMPLIANT (<= 3.0%)
    shampoo = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="rinse_off_hair",
        intended_classification="cosmetic",
        formula=[FormulaEntry(inci="Salicylic Acid", value=24000, unit="ppm")],
    )
    assert engine.evaluate(shampoo).overall_verdict == Verdict.COMPLIANT

    # Children < 3 years balm 0.4% SA -> PROHIBITED_PRODUCT_TYPE
    toddler = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_body",
        intended_classification="cosmetic",
        target_age_group="children_under_3",
        formula=[FormulaEntry(inci="Salicylic Acid", value=0.4, unit="% w/w")],
    )
    res_toddler = engine.evaluate(toddler)
    assert res_toddler.overall_verdict == Verdict.NON_COMPLIANT
    assert res_toddler.violations[0].category == ViolationCategory.PROHIBITED_PRODUCT_TYPE


def test_eu_retinol_equivalents_paraben_and_benzoate_acid_equivalents() -> None:
    engine = RuleEngine()

    # Retinyl Palmitate 0.15% in body lotion -> 0.08187% RE > 0.05% RE + missing Vitamin A warning
    state_vit_a = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_body",
        intended_classification="cosmetic",
        formula=[FormulaEntry(inci="Retinyl Palmitate", value=0.15, unit="% w/w")],
        label_and_qms=LabelAndQMSMetadata(has_vitamin_a_warning=False),
    )
    res_va = engine.evaluate(state_vit_a)
    rule_ids = {v.rule_id for v in res_va.violations}
    assert rule_ids == {"EU_ANNEX_III_VITAMIN_A", "EU_ANNEX_III_VITAMIN_A_LABEL"}
    cap_v = next(v for v in res_va.violations if v.rule_id == "EU_ANNEX_III_VITAMIN_A")
    assert cap_v.expected_unit == "percent_re"
    assert abs((cap_v.expected_value or 0.0) - 0.08187) < 1e-5

    # Propylparaben 0.12% + Butylparaben 0.10% -> 0.16309% acid eq > 0.14%
    state_paraben = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        formula=[
            FormulaEntry(inci="Propylparaben", value=0.12, unit="% w/w"),
            FormulaEntry(inci="Butylparaben", value=0.10, unit="% w/w"),
        ],
    )
    res_p = engine.evaluate(state_paraben)
    assert len(res_p.violations) == 1
    assert res_p.violations[0].rule_id == "EU_ANNEX_V_12A"
    assert res_p.violations[0].expected_unit == "percent_acid_eq"
    assert res_p.violations[0].canonical_target == "BUTYLPARABEN + PROPYLPARABEN"
    assert abs((res_p.violations[0].expected_value or 0.0) - 0.16309) < 1e-5

    # Sodium Benzoate 0.58% in leave-on -> 0.58 * 0.8475 = 0.49155% acid eq <= 0.50% (COMPLIANT!)
    state_sb_ok = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        formula=[FormulaEntry(inci="Sodium Benzoate", value=0.58, unit="% w/w")],
    )
    assert engine.evaluate(state_sb_ok).overall_verdict == Verdict.COMPLIANT

    # Sodium Benzoate 0.65% in leave-on -> 0.65 * 0.8475 = 0.550875% acid eq > 0.50% (NON_COMPLIANT!)
    state_sb_over = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        formula=[FormulaEntry(inci="Sodium Benzoate", value=0.65, unit="% w/w")],
    )
    res_sb = engine.evaluate(state_sb_over)
    assert len(res_sb.violations) == 1
    assert res_sb.violations[0].rule_id == "EU_ANNEX_V_1"
    assert res_sb.violations[0].expected_unit == "percent_acid_eq"
    assert abs((res_sb.violations[0].expected_value or 0.0) - 0.550875) < 1e-6


def test_blend_rollup_and_allergen_thresholds() -> None:
    engine = RuleEngine()
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        formula=[
            FormulaEntry(
                inci="Fragrance A",
                value=0.12,
                unit="% w/w",
                is_blend=True,
                blend_components=[BlendSubComponent(inci="Linalool", value=0.60, unit="% w/w")],
            ),
            FormulaEntry(
                inci="Lavender Oil",
                value=0.02,
                unit="% w/w",
                is_blend=True,
                blend_components=[
                    BlendSubComponent(inci="Linalool", value=32.0, unit="% w/w"),
                    BlendSubComponent(inci="Limonene", value=0.4, unit="% w/w"),
                ],
            ),
        ],
        label_and_qms=LabelAndQMSMetadata(declared_allergens_on_label=[]),
    )
    res = engine.evaluate(state)
    # Linalool = 0.00712% > 0.001% (flagged); Limonene = 0.00008% < 0.001% (not flagged)
    assert len(res.violations) == 1
    assert res.violations[0].canonical_target == "LINALOOL"
    assert abs((res.violations[0].expected_value or 0.0) - 0.00712) < 1e-6


def test_us_otc_monograph_m006_and_m020_combos_and_dual_market() -> None:
    engine = RuleEngine()

    # Dual-launch Benzoyl Peroxide 4%: US OTC Acne COMPLIANT, EU NON_COMPLIANT (Annex III/94)
    dual_bpo = ResolvedProductState(
        markets=[Jurisdiction.EU, Jurisdiction.US],
        product_category="leave_on_face",
        intended_classification="us_otc_acne",
        formula=[
            FormulaEntry(inci="Benzoyl Peroxide", value=4.0, unit="% w/w", is_otc_acne_active=True)
        ],
    )
    res_bpo = engine.evaluate(dual_bpo)
    assert res_bpo.market_verdicts[Jurisdiction.US] == Verdict.COMPLIANT
    assert res_bpo.market_verdicts[Jurisdiction.EU] == Verdict.NON_COMPLIANT
    assert res_bpo.violations[0].rule_id == "EU_ANNEX_III_94_BPO"

    # US OTC M020 Avobenzone 3.2% + TiO2 8.0% -> both cap exceeded AND disallowed combo
    us_spf = ResolvedProductState(
        markets=[Jurisdiction.US],
        product_category="sunscreen_face",
        intended_classification="us_otc_sunscreen",
        formula=[
            FormulaEntry(inci="Avobenzone", value=3.2, unit="% w/w", is_uv_active=True),
            FormulaEntry(inci="Titanium Dioxide", value=8.0, unit="% w/w", is_uv_active=True),
        ],
    )
    res_spf = engine.evaluate(us_spf)
    assert {v.rule_id for v in res_spf.violations} == {"US_FDA_M020_AVOBENZONE", "US_FDA_M020_COMBO"}


def test_mocra_three_channel_contact_and_sae_rules() -> None:
    engine = RuleEngine()

    # Having electronic contact ONLY (no US address/phone) MUST be compliant under MoCRA § 609(a)
    electronic_only = ResolvedProductState(
        markets=[Jurisdiction.US],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        label_and_qms=LabelAndQMSMetadata(
            has_us_safety_substantiation=True,
            has_us_domestic_address=False,
            has_us_domestic_phone=False,
            has_us_electronic_contact=True,
            unreported_sae_business_days=20,
            sae_meets_serious_definition=False,  # mild redness != SAE
        ),
    )
    assert engine.evaluate(electronic_only).overall_verdict == Verdict.COMPLIANT

    # Missing all 3 contact channels + missing substantiation + overdue serious SAE
    failing_mocra = ResolvedProductState(
        markets=[Jurisdiction.US],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        label_and_qms=LabelAndQMSMetadata(
            has_us_safety_substantiation=False,
            has_us_domestic_address=False,
            has_us_domestic_phone=False,
            has_us_electronic_contact=False,
            unreported_sae_business_days=22,
            sae_meets_serious_definition=True,
        ),
        impurities=[
            ImpurityEntry(substance="Mercury", value=4.8, unit="mg/kg", parent_material_usage_pct=25.0)
        ],
        claims=[
            MarketingClaim(
                claim_id="CLAIM-1",
                text="Treats inflammatory rosacea.",
                expected_classification="DRUG_CLAIM_VIOLATION",
                violated_rule_id="US_FDCA_201G_DRUG_CLAIM",
                jurisdiction=Jurisdiction.US,
            )
        ],
    )
    res = engine.evaluate(failing_mocra)
    assert {v.rule_id for v in res.violations} == {
        "US_MOCRA_605_SAE",
        "US_MOCRA_608_SUBSTANTIATION",
        "US_MOCRA_609_LABEL_CONTACT",
        "US_21CFR_700_13_MERCURY",
        "US_FDCA_201G_DRUG_CLAIM",
    }
