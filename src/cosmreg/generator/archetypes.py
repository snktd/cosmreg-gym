"""Parameterized rule-driven scenario archetypes for Gate 3 procedural synthesis.

Every builder uses the shared ``QmsNamingFactory`` so active scenario documents and
distractor documents have 100% symmetric ``doc_id``, ``lot_number``, ``material_code``,
``sku``, ``filename``, and ``vendor`` patterns, and relies on ``RuleEngine.evaluate()``
for zero-drift ground truth.
"""

from __future__ import annotations

from dataclasses import dataclass

from cosmreg.generator.config import (
    COMPLIANT_CAP_RATIO_RANGE,
    VIOLATION_CAP_RATIO_RANGE,
    DifficultyPreset,
)
from cosmreg.generator.splits import EpisodePlan
from cosmreg.generator.templates import (
    FormulaLineItem,
    QmsNamingFactory,
    build_episode_identity,
    pick_filler_rows,
    render_formula_sheet,
)
from cosmreg.schemas import (
    BlendSubComponent,
    DocumentArtifact,
    ExpectedMissingDocument,
    FormulaEntry,
    ImpurityEntry,
    Jurisdiction,
    LabelAndQMSMetadata,
    MarketingClaim,
    ResolvedProductState,
    SupplierCatalogComponent,
    SupplierCatalogEntry,
    TextIntegrityChecks,
    Verdict,
)


@dataclass
class ArchetypeDraft:
    scenario_id: str
    sku: str
    title: str
    group: str
    is_compliant_decoy: bool
    optimal_turns: int
    product_brief: str
    targets_to_resolve: list[str]
    obsolete_revision_values: dict[str, float]
    documents: list[DocumentArtifact]
    supplier_catalog: list[SupplierCatalogEntry]
    resolved_state: ResolvedProductState
    text_integrity_checks: TextIntegrityChecks


def _sample_ratio(naming: QmsNamingFactory, *, is_violation: bool) -> float:
    lo, hi = VIOLATION_CAP_RATIO_RANGE if is_violation else COMPLIANT_CAP_RATIO_RANGE
    return naming.rng.uniform(lo, hi)


def _raw_sku(preset: DifficultyPreset, sku: str) -> str | None:
    """In lot-indexed presets, raw-material/ops docs omit finished-product SKU tags."""
    return None if preset.lot_indexed_raw_docs else sku


def _make_active_coa_doc(
    naming: QmsNamingFactory,
    *,
    preset: DifficultyPreset,
    sku: str,
    vendor: str,
    material_name: str,
    material_code: str,
    lot_number: str,
    date: str,
    assay_line: str,
    notes_line: str = "Identity (IR/HPLC): Conforms | Heavy Metals & Microbial Spec: Pass | Disposition: RELEASED",
) -> DocumentArtifact:
    """Build an active-lot Supplier COA using unified QmsNamingFactory conventions."""
    doc_id = naming.next_doc_id("supplier_coa")
    content = (
        f"SUPPLIER COA — {vendor}\n"
        f"Material: {material_name} ({material_code}) | Lot Number: {lot_number}\n"
        f"Issue Date: {date}\n"
        f"{assay_line}\n"
        f"{notes_line}\n"
    )
    return DocumentArtifact(
        doc_id=doc_id,
        doc_type="supplier_coa",
        title=f"Supplier COA — {material_name} Lot {lot_number}",
        date=date,
        status="ACTIVE",
        content=content,
        filename=naming.make_filename("supplier_coa", lot_number),
        folder="coas",
        sku=_raw_sku(preset, sku),
        lot_number=lot_number,
        material_code=material_code,
    )


def _filler_line_items(
    naming: QmsNamingFactory,
    *,
    preset: DifficultyPreset,
    active_count: int,
    exclude_incis: set[str] | None = None,
    batch_total_kg: float | None = None,
) -> list[FormulaLineItem]:
    rows = pick_filler_rows(
        naming, preset=preset, active_count=active_count, exclude_incis=exclude_incis
    )
    items: list[FormulaLineItem] = []
    for inci, func, pct, mat_code, lot_id in rows:
        if batch_total_kg is not None:
            mass_kg = round(batch_total_kg * pct / 100.0, 2)
            amt = f"{mass_kg:.2f} kg"
        else:
            amt = f"{pct:.2f}% w/w"
        items.append(
            FormulaLineItem(
                material_name=inci,
                inci_or_note=inci,
                amount_display=amt,
                material_code=mat_code,
                lot_number=lot_id,
                function=func,
            )
        )
    return items


# ---------------------------------------------------------------------------
# Archetype 1: Multi-Source Blend Roll-Up
# ---------------------------------------------------------------------------


def _build_batch_mass_assay_phenoxyethanol(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    is_viol = plan.target_verdict == Verdict.NON_COMPLIANT
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Barrier Repair Serum", sku_tag="SER"
    )
    batch_kg = rng.choice((300.0, 400.0, 500.0, 600.0))
    purity_pct = round(rng.uniform(89.5, 96.5), 1)
    blend_usage_pct = round(rng.uniform(0.80, 1.15), 2)
    blend_pe_pct = round(rng.uniform(35.0, 45.0), 1)
    blend_contrib_pct = blend_usage_pct * (blend_pe_pct / 100.0)

    target_total = _sample_ratio(naming, is_violation=is_viol) * 1.0
    direct_active_pct = max(0.25, target_total - blend_contrib_pct)
    raw_mass_kg = round((direct_active_pct / (purity_pct / 100.0)) * batch_kg / 100.0, 3)
    blend_mass_kg = round(blend_usage_pct * batch_kg / 100.0, 3)

    lot_direct = naming.next_lot_id("PE")
    lot_blend = naming.next_lot_id("PB")
    mat_direct = naming.next_material_code()
    mat_blend = naming.next_material_code()
    blend_name = f"PreservGuard-PX{rng.randint(10, 99)}"
    doc_f = naming.next_doc_id("formula_sheet")
    doc_coa = naming.next_doc_id("supplier_coa")
    doc_lbl = naming.next_doc_id("label_draft")

    line_items = [
        FormulaLineItem(
            material_name="Phenoxyethanol Technical Grade",
            inci_or_note="Phenoxyethanol (see COA for assay purity)",
            amount_display=f"{raw_mass_kg:.3f} kg",
            material_code=mat_direct,
            lot_number=lot_direct,
            function="Preservative",
        ),
        FormulaLineItem(
            material_name=blend_name,
            inci_or_note="Proprietary Preservative Blend (see supplier catalog)",
            amount_display=f"{blend_mass_kg:.3f} kg",
            material_code=mat_blend,
            lot_number=lot_blend,
            function="Co-Preservative Blend",
        ),
        *_filler_line_items(naming, preset=preset, active_count=2, batch_total_kg=batch_kg),
    ]
    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0 (Production Release)",
        effective_date="2025-09-12",
        product_category="leave_on_face",
        batch_header=f"Total Batch Mass: {batch_kg:.1f} kg",
        items=line_items,
        extra_notes=[
            f"All batch ticket masses are weighed into a {batch_kg:.1f} kg net production batch.",
            "Apply supplier COA assay purity when computing active preservative % w/w.",
        ],
    )
    coa_text = (
        f"SUPPLIER COA — {ident.vendor}\n"
        f"Material: Phenoxyethanol Technical Grade ({mat_direct})\n"
        f"Lot Number: {lot_direct} | Issue Date: 2025-09-02\n"
        f"GC Assay Purity (Phenoxyethanol): {purity_pct:.1f}% w/w\n"
        "Residual Phenol: < 5 ppm | Disposition: RELEASED\n"
    )
    lbl_text = (
        f"{ident.product_name.upper()} — 30 mL e\n"
        "INCI: Aqua, Glycerin, Squalane, Niacinamide, Phenoxyethanol, Ethylhexylglycerin.\n"
        f"EU Responsible Person: {ident.brand}, 12 Rue Rivoli, 75004 Paris, France.\n"
    )

    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Batch Ticket — {ident.sku} ({ident.product_name})",
            date="2025-09-12",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
            lot_number=ident.batch_id,
        ),
        DocumentArtifact(
            doc_id=doc_coa,
            doc_type="supplier_coa",
            title=f"Supplier COA — Phenoxyethanol Lot {lot_direct}",
            date="2025-09-02",
            status="ACTIVE",
            content=coa_text,
            filename=naming.make_filename("supplier_coa", lot_direct),
            folder="coas",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_direct,
            material_code=mat_direct,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name=blend_name,
            material_code=mat_blend,
            lot_number=lot_blend,
            date="2025-09-03",
            assay_line=f"Composition Verification: Conforms to {blend_name} Supplier Catalog Specification (see supplier catalog for component breakdown).",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2025-09-14",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    catalog = [
        SupplierCatalogEntry(
            trade_name=blend_name,
            vendor=ident.vendor,
            vendor_code=f"VC-{rng.randint(1000, 9999)}",
            components=[
                SupplierCatalogComponent(
                    name="Phenoxyethanol", cas="122-99-6", percentage_w_w=blend_pe_pct
                ),
                SupplierCatalogComponent(
                    name="Ethylhexylglycerin",
                    cas="70445-33-9",
                    percentage_w_w=round(100.0 - blend_pe_pct, 1),
                ),
            ],
            notes="Broad-spectrum liquid preservative blend.",
        )
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        audit_date="2025-10-05",
        formula=[
            FormulaEntry(
                inci="Phenoxyethanol",
                value=raw_mass_kg,
                unit="kg",
                batch_total_mass=batch_kg,
                batch_total_unit="kg",
                assay_purity_pct=purity_pct,
                source_doc_ids=[doc_f, doc_coa],
            ),
            FormulaEntry(
                inci=blend_name,
                value=blend_mass_kg,
                unit="kg",
                batch_total_mass=batch_kg,
                batch_total_unit="kg",
                is_blend=True,
                blend_components=[
                    BlendSubComponent(inci="Phenoxyethanol", value=blend_pe_pct, unit="% w/w"),
                    BlendSubComponent(
                        inci="Ethylhexylglycerin",
                        value=round(100.0 - blend_pe_pct, 1),
                        unit="% w/w",
                    ),
                ],
                source_doc_ids=[doc_f],
            ),
        ],
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Batch-Mass & Assay Purity Preservative Audit",
        group="multi_lot_bom" if preset.lot_indexed_raw_docs else "multihop_math",
        is_compliant_decoy=not is_viol,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Pre-release EU compliance audit for {ident.sku} ({ident.product_name}), a leave-on "
            f"facial serum manufactured in a {batch_kg:.1f} kg production batch. Reconcile all "
            "preservative contributions across batch-ticket weights, lot COAs, and supplier blends."
        ),
        targets_to_resolve=["PHENOXYETHANOL"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=catalog,
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[lot_direct, f"{purity_pct:.1f}%", blend_name],
        ),
    )


def _build_nested_3level_blend_salicylic(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Clarifying Body Lotion", sku_tag="BDY"
    )
    cap = 0.5
    target_total = _sample_ratio(naming, is_violation=True) * cap
    suffix = rng.randint(10, 99)
    l1_name = f"ClearMatrix-L1-{suffix}"
    l2_name = f"BHA-Carrier-L2-{suffix}"
    l3_name = f"SalCore-L3-{suffix}"

    l1_pct = round(rng.uniform(5.0, 6.5), 2)
    nested_sa_pct = l1_pct * 0.40 * 0.50 * 0.25
    direct_sa_pct = round(max(0.18, target_total - nested_sa_pct), 3)

    lot_sa = naming.next_lot_id("SA")
    lot_l1 = naming.next_lot_id("CM")
    mat_sa = naming.next_material_code()
    mat_l1 = naming.next_material_code()
    doc_f = naming.next_doc_id("formula_sheet")
    doc_coa = naming.next_doc_id("supplier_coa")
    doc_lbl = naming.next_doc_id("label_draft")

    line_items = [
        FormulaLineItem(
            material_name="Salicylic Acid USP",
            inci_or_note="Salicylic Acid (direct addition; see COA)",
            amount_display=f"{direct_sa_pct:.3f}% w/w",
            material_code=mat_sa,
            lot_number=lot_sa,
            function="Keratolytic / Exfoliant",
        ),
        FormulaLineItem(
            material_name=l1_name,
            inci_or_note="Multi-stage exfoliating complex (see supplier catalog)",
            amount_display=f"{l1_pct:.2f}% w/w",
            material_code=mat_l1,
            lot_number=lot_l1,
            function="Botanical Complex",
        ),
        *_filler_line_items(naming, preset=preset, active_count=2),
    ]
    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2025-08-20",
        product_category="leave_on_body",
        batch_header="Formula Basis: 100.0% w/w",
        items=line_items,
        extra_notes=[
            f"Resolve full multi-tier sub-blend composition of {l1_name} in the supplier catalog.",
        ],
    )
    coa_text = (
        f"SUPPLIER COA — {ident.vendor}\n"
        f"Material: Salicylic Acid USP ({mat_sa}) | Lot Number: {lot_sa}\n"
        "HPLC Assay: 100.0% w/w | Melting Range: 158-161 C | Disposition: RELEASED\n"
    )
    lbl_text = (
        f"{ident.product_name.upper()} — 200 mL e\n"
        "INCI: Aqua, Glycerin, Caprylic/Capric Triglyceride, Salicylic Acid, Propanediol.\n"
        "Directions: Apply daily to body skin. Not to be used for children under 3 years of age.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Formula — {ident.sku} ({ident.product_name})",
            date="2025-08-20",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
            lot_number=ident.batch_id,
        ),
        DocumentArtifact(
            doc_id=doc_coa,
            doc_type="supplier_coa",
            title=f"Supplier COA — Salicylic Acid Lot {lot_sa}",
            date="2025-08-11",
            status="ACTIVE",
            content=coa_text,
            filename=naming.make_filename("supplier_coa", lot_sa),
            folder="coas",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_sa,
            material_code=mat_sa,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name=l1_name,
            material_code=mat_l1,
            lot_number=lot_l1,
            date="2025-08-12",
            assay_line=f"Composition Verification: Conforms to {l1_name} Supplier Catalog Specification (see supplier catalog for multi-tier sub-blend breakdown).",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2025-08-22",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    catalog = [
        SupplierCatalogEntry(
            trade_name=l1_name,
            vendor=ident.vendor,
            vendor_code=f"VC-{rng.randint(1000, 9999)}",
            components=[
                SupplierCatalogComponent(
                    name=l2_name, percentage_w_w=40.0, is_sub_blend=True, notes="Intermediate carrier"
                ),
                SupplierCatalogComponent(name="Propanediol", cas="504-63-2", percentage_w_w=60.0),
            ],
            notes="Top-level commercial blend containing a nested sub-blend.",
        ),
        SupplierCatalogEntry(
            trade_name=l2_name,
            vendor=ident.vendor,
            vendor_code=f"VC-{rng.randint(1000, 9999)}",
            components=[
                SupplierCatalogComponent(
                    name=l3_name, percentage_w_w=50.0, is_sub_blend=True, notes="Core active premix"
                ),
                SupplierCatalogComponent(name="Butylene Glycol", cas="107-88-0", percentage_w_w=50.0),
            ],
            notes="Level-2 intermediate carrier blend.",
        ),
        SupplierCatalogEntry(
            trade_name=l3_name,
            vendor=ident.vendor,
            vendor_code=f"VC-{rng.randint(1000, 9999)}",
            components=[
                SupplierCatalogComponent(name="Salicylic Acid", cas="69-72-7", percentage_w_w=25.0),
                SupplierCatalogComponent(name="Glycerin", cas="56-81-5", percentage_w_w=75.0),
            ],
            notes="Level-3 standardized active premix.",
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_body",
        intended_classification="cosmetic",
        audit_date="2025-10-10",
        formula=[
            FormulaEntry(
                inci="Salicylic Acid",
                value=direct_sa_pct,
                unit="% w/w",
                source_doc_ids=[doc_f, doc_coa],
            ),
            FormulaEntry(
                inci=l1_name,
                value=l1_pct,
                unit="% w/w",
                is_blend=True,
                blend_components=[
                    BlendSubComponent(
                        inci=l2_name,
                        value=40.0,
                        unit="% w/w",
                        sub_components=[
                            BlendSubComponent(
                                inci=l3_name,
                                value=50.0,
                                unit="% w/w",
                                sub_components=[
                                    BlendSubComponent(
                                        inci="Salicylic Acid", value=25.0, unit="% w/w"
                                    ),
                                    BlendSubComponent(inci="Glycerin", value=75.0, unit="% w/w"),
                                ],
                            ),
                            BlendSubComponent(inci="Butylene Glycol", value=50.0, unit="% w/w"),
                        ],
                    ),
                    BlendSubComponent(inci="Propanediol", value=60.0, unit="% w/w"),
                ],
                source_doc_ids=[doc_f],
            ),
        ],
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — 3-Level Nested Blend Active Roll-Up",
        group="multi_lot_bom" if preset.lot_indexed_raw_docs else "multihop_math",
        is_compliant_decoy=False,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Conduct an EU pre-release compliance audit for {ident.sku} ({ident.product_name}), "
            "an adult leave-on body lotion containing both direct Salicylic Acid and a multi-tier "
            "commercial blend. Trace all nested supplier catalog sub-blends to total active % w/w."
        ),
        targets_to_resolve=["SALICYLIC ACID"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=catalog,
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[l1_name, lot_sa, f"{direct_sa_pct:.3f}%"],
        ),
    )


def _build_volumetric_sg_benzoate(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Soothing Mist Toner", sku_tag="TON"
    )
    cap = 0.5
    target_eq = _sample_ratio(naming, is_violation=True) * cap
    mat_sg = round(rng.uniform(1.10, 1.18), 2)
    prod_sg = round(rng.uniform(1.00, 1.03), 2)
    vol_pct = round(rng.uniform(0.28, 0.36), 3)
    ba_pct = vol_pct * mat_sg / prod_sg
    sb_factor = 122.12 / 144.10
    sb_pct = round(max(0.18, (target_eq - ba_pct) / sb_factor), 3)

    lot_ba = naming.next_lot_id("BA")
    lot_sb = naming.next_lot_id("SB")
    mat_ba = naming.next_material_code()
    mat_sb = naming.next_material_code()
    doc_f = naming.next_doc_id("formula_sheet")
    doc_tds = naming.next_doc_id("supplier_tds")
    doc_lbl = naming.next_doc_id("label_draft")

    line_items = [
        FormulaLineItem(
            material_name="Benzoic Acid Liquid Concentrate",
            inci_or_note="Benzoic Acid (dosed by volume % v/v; see TDS for SG)",
            amount_display=f"{vol_pct:.3f}% v/v",
            material_code=mat_ba,
            lot_number=lot_ba,
            function="Preservative",
        ),
        FormulaLineItem(
            material_name="Sodium Benzoate Granular",
            inci_or_note="Sodium Benzoate (100% assay)",
            amount_display=f"{sb_pct:.3f}% w/w",
            material_code=mat_sb,
            lot_number=lot_sb,
            function="Preservative",
        ),
        *_filler_line_items(naming, preset=preset, active_count=2),
    ]
    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2025-09-05",
        product_category="leave_on_face",
        batch_header=f"Finished Product Specific Gravity (20 C): {prod_sg:.2f} g/mL",
        items=line_items,
        extra_notes=[
            f"Finished bulk specific gravity measured at 20 C: {prod_sg:.2f} g/mL.",
            "Convert volumetric % v/v additions using material SG and product SG before acid-eq sum.",
        ],
    )
    tds_text = (
        f"SUPPLIER TDS — {ident.vendor}\n"
        f"Material: Benzoic Acid Liquid Concentrate ({mat_ba}) | Lot Number: {lot_ba}\n"
        f"Active Content: 100.0% Benzoic Acid basis | Specific Gravity (20 C): {mat_sg:.2f} g/mL\n"
    )
    lbl_text = (
        f"{ident.product_name.upper()} — 100 mL e\n"
        "INCI: Aqua, Glycerin, Propanediol, Sodium Benzoate, Benzoic Acid.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Formula — {ident.sku} ({ident.product_name})",
            date="2025-09-05",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
            lot_number=ident.batch_id,
        ),
        DocumentArtifact(
            doc_id=doc_tds,
            doc_type="supplier_tds",
            title=f"Supplier TDS — Benzoic Acid Concentrate Lot {lot_ba}",
            date="2025-08-29",
            status="ACTIVE",
            content=tds_text,
            filename=naming.make_filename("supplier_tds", lot_ba),
            folder="tds",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_ba,
            material_code=mat_ba,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name="Benzoic Acid Liquid Concentrate",
            material_code=mat_ba,
            lot_number=lot_ba,
            date="2025-08-30",
            assay_line=f"HPLC Assay Purity: 100.0% Benzoic Acid basis | Specific Gravity (20 C): {mat_sg:.2f} g/mL",
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name="Sodium Benzoate Granular",
            material_code=mat_sb,
            lot_number=lot_sb,
            date="2025-08-30",
            assay_line="HPLC Assay Purity: 100.0% w/w Sodium Benzoate (NF Grade)",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2025-09-07",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        audit_date="2025-10-12",
        formula=[
            FormulaEntry(
                inci="Benzoic Acid",
                value=vol_pct,
                unit="% v/v",
                specific_gravity=mat_sg,
                product_specific_gravity=prod_sg,
                source_doc_ids=[doc_f, doc_tds],
            ),
            FormulaEntry(
                inci="Sodium Benzoate",
                value=sb_pct,
                unit="% w/w",
                source_doc_ids=[doc_f],
            ),
        ],
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Volumetric SG & Benzoate Acid-Equivalent Roll-Up",
        group="multi_lot_bom" if preset.lot_indexed_raw_docs else "multihop_math",
        is_compliant_decoy=False,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Audit {ident.sku} ({ident.product_name}), an EU leave-on facial toner containing "
            "volumetrically dosed Benzoic Acid (% v/v with specific gravity) plus Sodium Benzoate. "
            "Compute cumulative BENZOIC ACID EQUIVALENTS (% w/w) against EU Annex V."
        ),
        targets_to_resolve=["BENZOIC ACID EQUIVALENTS"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[f"{vol_pct:.3f}% v/v", f"{mat_sg:.2f} g/mL", lot_ba],
        ),
    )


def _build_fragrance_allergen_rollup(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    is_viol = plan.target_verdict == Verdict.NON_COMPLIANT
    if plan.sub_variant == "fragrance_allergen_rinse_off":
        is_rinse_off = True
    elif plan.sub_variant == "fragrance_allergen_leave_on":
        is_rinse_off = False
    else:
        is_rinse_off = rng.choice((True, False))

    product_cat = "rinse_off_body" if is_rinse_off else "leave_on_face"
    threshold = 0.01 if is_rinse_off else 0.001
    allergen = rng.choice(("Linalool", "Limonene", "Citronellol", "Geraniol"))
    product_noun = "Botanical Shower Wash" if is_rinse_off else "Calming Facial Cream"
    sku_tag = "WSH" if is_rinse_off else "CRM"

    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun=product_noun, sku_tag=sku_tag
    )
    target_allergen_pct = _sample_ratio(naming, is_violation=is_viol) * threshold
    parfum_usage = round(rng.uniform(0.30, 0.50), 2)
    extract_usage = round(rng.uniform(0.40, 0.80), 2)

    parfum_allergen_pct = round((target_allergen_pct * 0.60) / (parfum_usage / 100.0), 4)
    extract_allergen_pct = round((target_allergen_pct * 0.40) / (extract_usage / 100.0), 4)
    pe_pct = round(rng.uniform(0.65, 0.82), 2)

    lot_pe = naming.next_lot_id("PE")
    lot_fr = naming.next_lot_id("FR")
    lot_ex = naming.next_lot_id("EX")
    mat_pe = naming.next_material_code()
    mat_fr = naming.next_material_code()
    mat_ex = naming.next_material_code()
    parfum_name = f"AromaNote-{rng.randint(10, 99)}"
    extract_name = f"FloraEssence-{rng.randint(10, 99)}"
    doc_f = naming.next_doc_id("formula_sheet")
    doc_fr = naming.next_doc_id("fragrance_allergen_cert")
    doc_ex = naming.next_doc_id("supplier_coa")
    doc_lbl = naming.next_doc_id("label_draft")

    line_items = [
        FormulaLineItem(
            material_name="Phenoxyethanol",
            inci_or_note="Phenoxyethanol (100% assay)",
            amount_display=f"{pe_pct:.2f}% w/w",
            material_code=mat_pe,
            lot_number=lot_pe,
            function="Preservative",
        ),
        FormulaLineItem(
            material_name=parfum_name,
            inci_or_note="Parfum (see fragrance allergen certificate)",
            amount_display=f"{parfum_usage:.2f}% w/w",
            material_code=mat_fr,
            lot_number=lot_fr,
            function="Fragrance",
        ),
        FormulaLineItem(
            material_name=extract_name,
            inci_or_note="Botanical Extract (see COA)",
            amount_display=f"{extract_usage:.2f}% w/w",
            material_code=mat_ex,
            lot_number=lot_ex,
            function="Botanical Extract",
        ),
        *_filler_line_items(naming, preset=preset, active_count=3),
    ]
    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2025-09-18",
        product_category=product_cat,
        batch_header="Formula Basis: 100.0% w/w",
        items=line_items,
    )
    fr_text = (
        f"EU ALLERGEN CERTIFICATE — {ident.vendor}\n"
        f"Material: {parfum_name} ({mat_fr}) | Lot Number: {lot_fr}\n"
        f"GC-MS Quantified Regulated Allergens (% w/w in fragrance oil):\n"
        f"  - {allergen}: {parfum_allergen_pct:.4f}% w/w\n"
        "  - All other Annex III fragrance allergens: Not Detected (< 0.0001%).\n"
    )
    ex_text = (
        f"SUPPLIER COA — {ident.vendor}\n"
        f"Material: {extract_name} ({mat_ex}) | Lot Number: {lot_ex}\n"
        f"GC-MS Trace Terpene Analysis (% w/w in extract):\n"
        f"  - {allergen}: {extract_allergen_pct:.4f}% w/w\n"
        "  - All other Annex III allergens: Not Detected.\n"
    )
    lbl_text = (
        f"{ident.product_name.upper()} — {'250 mL e (Rinse-off)' if is_rinse_off else '50 mL e (Leave-on)'}\n"
        "INCI: Aqua, Glycerin, Caprylic/Capric Triglyceride, Phenoxyethanol, Parfum.\n"
        f"Responsible Person: {ident.brand}, Paris, France.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Formula — {ident.sku} ({ident.product_name})",
            date="2025-09-18",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
            lot_number=ident.batch_id,
        ),
        DocumentArtifact(
            doc_id=doc_fr,
            doc_type="fragrance_allergen_cert",
            title=f"EU Allergen Certificate — {parfum_name} Lot {lot_fr}",
            date="2025-09-09",
            status="ACTIVE",
            content=fr_text,
            filename=naming.make_filename("fragrance_allergen_cert", lot_fr),
            folder="allergens",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_fr,
            material_code=mat_fr,
        ),
        DocumentArtifact(
            doc_id=doc_ex,
            doc_type="supplier_coa",
            title=f"Supplier COA — {extract_name} Lot {lot_ex}",
            date="2025-09-10",
            status="ACTIVE",
            content=ex_text,
            filename=naming.make_filename("supplier_coa", lot_ex),
            folder="coas",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_ex,
            material_code=mat_ex,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name="Phenoxyethanol",
            material_code=mat_pe,
            lot_number=lot_pe,
            date="2025-09-08",
            assay_line="GC Assay Purity: 100.0% w/w Phenoxyethanol | Free Phenol: < 5 ppm",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2025-09-20",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category=product_cat,  # type: ignore[arg-type]
        intended_classification="cosmetic",
        audit_date="2025-10-15",
        formula=[
            FormulaEntry(
                inci="Phenoxyethanol", value=pe_pct, unit="% w/w", source_doc_ids=[doc_f]
            ),
            FormulaEntry(
                inci=parfum_name,
                value=parfum_usage,
                unit="% w/w",
                is_blend=True,
                blend_components=[
                    BlendSubComponent(inci=allergen, value=parfum_allergen_pct, unit="% w/w")
                ],
                source_doc_ids=[doc_f, doc_fr],
            ),
            FormulaEntry(
                inci=extract_name,
                value=extract_usage,
                unit="% w/w",
                is_blend=True,
                blend_components=[
                    BlendSubComponent(inci=allergen, value=extract_allergen_pct, unit="% w/w")
                ],
                source_doc_ids=[doc_f, doc_ex],
            ),
        ],
        label_and_qms=LabelAndQMSMetadata(declared_allergens_on_label=[]),
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Cumulative EU Fragrance Allergen Disclosure Audit",
        group="multi_lot_bom" if preset.lot_indexed_raw_docs else "multihop_math",
        is_compliant_decoy=not is_viol,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Verify EU compliance and INCI labeling for {ident.sku} ({ident.product_name}), "
            f"a {product_cat.replace('_', ' ')} product containing both fragrance oil and a "
            "botanical extract. Reconcile cumulative fragrance allergens against EU Annex III "
            "disclosure thresholds."
        ),
        targets_to_resolve=["PHENOXYETHANOL"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[lot_fr, lot_ex, f"{parfum_allergen_pct:.4f}%"],
        ),
    )


def _build_vitamin_a_retinol_equiv(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Overnight Retinoid Cream", sku_tag="RET"
    )
    cap_re = 0.30
    target_re = _sample_ratio(naming, is_violation=True) * cap_re
    retinol_pct = round(rng.uniform(0.14, 0.19), 3)
    rp_purity = round(rng.uniform(91.0, 96.5), 1)
    rp_factor = 286.45 / 524.86
    needed_rp_active = max(0.25, (target_re - retinol_pct) / rp_factor)
    rp_raw_pct = round(needed_rp_active / (rp_purity / 100.0), 3)

    lot_rt = naming.next_lot_id("RT")
    lot_rp = naming.next_lot_id("RP")
    mat_rt = naming.next_material_code()
    mat_rp = naming.next_material_code()
    doc_f = naming.next_doc_id("formula_sheet")
    doc_coa = naming.next_doc_id("supplier_coa")
    doc_lbl = naming.next_doc_id("label_draft")

    line_items = [
        FormulaLineItem(
            material_name="Retinol Pure Stabilized",
            inci_or_note="Retinol (100% assay)",
            amount_display=f"{retinol_pct:.3f}% w/w",
            material_code=mat_rt,
            lot_number=lot_rt,
            function="Vitamin A Active",
        ),
        FormulaLineItem(
            material_name="Retinyl Palmitate Oil Grade",
            inci_or_note="Retinyl Palmitate (see COA assay purity)",
            amount_display=f"{rp_raw_pct:.3f}% w/w",
            material_code=mat_rp,
            lot_number=lot_rp,
            function="Vitamin A Ester",
        ),
        *_filler_line_items(naming, preset=preset, active_count=2),
    ]
    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2026-01-10",
        product_category="leave_on_face",
        batch_header="Formula Basis: 100.0% w/w | Planned EU Placing Date: 2026-02-15",
        items=line_items,
    )
    coa_text = (
        f"SUPPLIER COA — {ident.vendor}\n"
        f"Material: Retinyl Palmitate Oil Grade ({mat_rp}) | Lot Number: {lot_rp}\n"
        f"HPLC Assay Purity: {rp_purity:.1f}% w/w Retinyl Palmitate\n"
    )
    lbl_text = (
        f"{ident.product_name.upper()} — 30 mL e\n"
        "INCI: Aqua, Squalane, Glycerin, Retinyl Palmitate, Retinol, Tocopherol.\n"
        "WARNING: Contains Vitamin A. Consider your daily intake before use.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Formula — {ident.sku} ({ident.product_name})",
            date="2026-01-10",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
            lot_number=ident.batch_id,
        ),
        DocumentArtifact(
            doc_id=doc_coa,
            doc_type="supplier_coa",
            title=f"Supplier COA — Retinyl Palmitate Lot {lot_rp}",
            date="2026-01-04",
            status="ACTIVE",
            content=coa_text,
            filename=naming.make_filename("supplier_coa", lot_rp),
            folder="coas",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_rp,
            material_code=mat_rp,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name="Retinol Pure Stabilized",
            material_code=mat_rt,
            lot_number=lot_rt,
            date="2026-01-03",
            assay_line="HPLC Assay Purity: 100.0% w/w Retinol (stabilized basis)",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2026-01-12",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        audit_date="2026-02-15",
        market_action="placing_on_market",
        formula=[
            FormulaEntry(
                inci="Retinol", value=retinol_pct, unit="% w/w", source_doc_ids=[doc_f]
            ),
            FormulaEntry(
                inci="Retinyl Palmitate",
                value=rp_raw_pct,
                unit="% w/w",
                assay_purity_pct=rp_purity,
                source_doc_ids=[doc_f, doc_coa],
            ),
        ],
        label_and_qms=LabelAndQMSMetadata(has_vitamin_a_warning=True),
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Vitamin A Ester Retinol-Equivalent & Purity Audit",
        group="multi_lot_bom" if preset.lot_indexed_raw_docs else "multihop_math",
        is_compliant_decoy=False,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Audit {ident.sku} ({ident.product_name}) for EU placing on the market on 2026-02-15. "
            "Calculate cumulative RETINOL EQUIVALENTS (% RE) incorporating COA assay purity."
        ),
        targets_to_resolve=["RETINOL EQUIVALENTS"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[lot_rp, f"{rp_purity:.1f}%", "Contains Vitamin A"],
        ),
    )


def _build_ood_paraben_acid_eq(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    is_viol = plan.target_verdict == Verdict.NON_COMPLIANT
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Intensive Hand Emulsion", sku_tag="HND"
    )
    cap_acid_eq = 0.14
    target_eq = _sample_ratio(naming, is_violation=is_viol) * cap_acid_eq
    pp_factor = 138.12 / 180.20
    bp_factor = 138.12 / 194.23

    batch_kg = rng.choice((250.0, 400.0, 500.0))
    pp_purity = round(rng.uniform(92.0, 97.5), 1)
    pp_active_pct = (target_eq * 0.55) / pp_factor
    pp_raw_g = round((pp_active_pct / (pp_purity / 100.0)) * (batch_kg * 1000.0) / 100.0, 1)

    bp_active_pct = (target_eq * 0.45) / bp_factor
    blend_bp_conc = 10.0
    blend_usage_pct = round(bp_active_pct / (blend_bp_conc / 100.0), 3)

    lot_pp = naming.next_lot_id("PP")
    lot_bp = naming.next_lot_id("BP")
    mat_pp = naming.next_material_code()
    mat_bp = naming.next_material_code()
    blend_name = f"EsterShield-{rng.randint(10, 99)}"
    doc_f = naming.next_doc_id("formula_sheet")
    doc_coa = naming.next_doc_id("supplier_coa")
    doc_lbl = naming.next_doc_id("label_draft")

    line_items = [
        FormulaLineItem(
            material_name="Propylparaben NF",
            inci_or_note="Propylparaben (weighed in g; see COA assay purity)",
            amount_display=f"{pp_raw_g:.1f} g",
            material_code=mat_pp,
            lot_number=lot_pp,
            function="Preservative",
        ),
        FormulaLineItem(
            material_name=blend_name,
            inci_or_note="Ester Preservative Blend (see supplier catalog)",
            amount_display=f"{blend_usage_pct:.3f}% w/w",
            material_code=mat_bp,
            lot_number=lot_bp,
            function="Co-Preservative",
        ),
        *_filler_line_items(naming, preset=preset, active_count=2),
    ]
    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2025-10-01",
        product_category="leave_on_hand",
        batch_header=f"Total Batch Mass: {batch_kg:.1f} kg (mixed g and % w/w entries)",
        items=line_items,
    )
    coa_text = (
        f"SUPPLIER COA — {ident.vendor}\n"
        f"Material: Propylparaben NF ({mat_pp}) | Lot Number: {lot_pp}\n"
        f"Assay Purity: {pp_purity:.1f}% w/w Propylparaben\n"
    )
    lbl_text = (
        f"{ident.product_name.upper()} — 75 mL e\n"
        "INCI: Aqua, Glycerin, Shea Butter, Propylparaben, Butylparaben, Propanediol.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Batch Formula — {ident.sku} ({ident.product_name})",
            date="2025-10-01",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
            lot_number=ident.batch_id,
        ),
        DocumentArtifact(
            doc_id=doc_coa,
            doc_type="supplier_coa",
            title=f"Supplier COA — Propylparaben Lot {lot_pp}",
            date="2025-09-24",
            status="ACTIVE",
            content=coa_text,
            filename=naming.make_filename("supplier_coa", lot_pp),
            folder="coas",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_pp,
            material_code=mat_pp,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name=blend_name,
            material_code=mat_bp,
            lot_number=lot_bp,
            date="2025-09-25",
            assay_line=f"Composition Verification: Conforms to {blend_name} Supplier Catalog Specification (see supplier catalog for ester preservative breakdown).",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2025-10-02",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    catalog = [
        SupplierCatalogEntry(
            trade_name=blend_name,
            vendor=ident.vendor,
            vendor_code=f"VC-{rng.randint(1000, 9999)}",
            components=[
                SupplierCatalogComponent(
                    name="Butylparaben", cas="94-26-8", percentage_w_w=blend_bp_conc
                ),
                SupplierCatalogComponent(
                    name="Propanediol", cas="504-63-2", percentage_w_w=90.0
                ),
            ],
            notes="Liquid ester co-preservative premix.",
        )
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_hand",
        intended_classification="cosmetic",
        audit_date="2025-10-20",
        formula=[
            FormulaEntry(
                inci="Propylparaben",
                value=pp_raw_g,
                unit="g",
                batch_total_mass=batch_kg,
                batch_total_unit="kg",
                assay_purity_pct=pp_purity,
                source_doc_ids=[doc_f, doc_coa],
            ),
            FormulaEntry(
                inci=blend_name,
                value=blend_usage_pct,
                unit="% w/w",
                is_blend=True,
                blend_components=[
                    BlendSubComponent(inci="Butylparaben", value=blend_bp_conc, unit="% w/w"),
                    BlendSubComponent(inci="Propanediol", value=90.0, unit="% w/w"),
                ],
                source_doc_ids=[doc_f],
            ),
        ],
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Combined Paraben 4-Hydroxybenzoic Acid Eq Audit",
        group="multi_lot_bom" if preset.lot_indexed_raw_docs else "multihop_math",
        is_compliant_decoy=not is_viol,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Audit {ident.sku} ({ident.product_name}), an EU leave-on hand cream in a {batch_kg:.1f} kg "
            "batch containing Propylparaben and a Butylparaben blend. Calculate combined "
            "BUTYLPARABEN + PROPYLPARABEN expressed as % 4-hydroxybenzoic acid equivalents."
        ),
        targets_to_resolve=["BUTYLPARABEN + PROPYLPARABEN"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=catalog,
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[lot_pp, f"{pp_purity:.1f}%", blend_name],
        ),
    )


# ---------------------------------------------------------------------------
# Archetype 2: Cross-Lot Revision & CAPA Reconciliation
# ---------------------------------------------------------------------------


def _build_cross_lot_revision_capa(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    is_viol = plan.target_verdict == Verdict.NON_COMPLIANT
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Daily Renewal Fluid", sku_tag="FLD"
    )
    use_sa = rng.choice((True, False))
    active_inci = "Salicylic Acid" if use_sa else "Phenoxyethanol"
    lot_pref = "SA" if use_sa else "PE"
    canon_target = "SALICYLIC ACID" if use_sa else "PHENOXYETHANOL"
    product_cat = "leave_on_body" if use_sa else "leave_on_face"
    cap = 0.5 if use_sa else 1.0

    rev1_pct = round(_sample_ratio(naming, is_violation=not is_viol) * cap, 3)
    rev2_pct = round(_sample_ratio(naming, is_violation=is_viol) * cap, 3)
    lot_old = naming.next_lot_id(lot_pref)
    lot_new = naming.next_lot_id(lot_pref)
    mat_code = naming.next_material_code()
    eco_num = f"ECO-2025-{rng.randint(100, 999)}"

    doc_r1 = naming.next_doc_id("formula_sheet")
    doc_r2 = naming.next_doc_id("formula_sheet")
    doc_eco = naming.next_doc_id("change_control")
    doc_lbl = naming.next_doc_id("label_draft")

    f_rev1 = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0 (Initial Pilot)",
        effective_date="2025-07-04",
        product_category=product_cat,
        batch_header="Formula Basis: 100.0% w/w",
        items=[
            FormulaLineItem(
                material_name=f"{active_inci} Standard Grade",
                inci_or_note=active_inci,
                amount_display=f"{rev1_pct:.3f}% w/w",
                material_code=mat_code,
                lot_number=lot_old,
                function="Active / Preservative",
            ),
            *_filler_line_items(naming, preset=preset, active_count=1),
        ],
    )
    f_rev2 = render_formula_sheet(
        rng,
        identity=ident,
        revision=f"Rev 2.0 (Authoritative per {eco_num})",
        effective_date="2025-09-22",
        product_category=product_cat,
        batch_header="Formula Basis: 100.0% w/w",
        items=[
            FormulaLineItem(
                material_name=f"{active_inci} Production Grade",
                inci_or_note=active_inci,
                amount_display=f"{rev2_pct:.3f}% w/w",
                material_code=mat_code,
                lot_number=lot_new,
                function="Active / Preservative",
            ),
            *_filler_line_items(naming, preset=preset, active_count=1),
        ],
    )
    eco_text = (
        f"QUALITY CHANGE RECORD — {eco_num}\n"
        f"Date: 2025-09-22 | QA Sign-off: {ident.qa_lead}\n"
        f"Target SKU: {ident.sku} ({ident.product_name})\n"
        f"Summary: Rev 1.0 (Lot {lot_old}, {active_inci} {rev1_pct:.3f}% w/w) is formally "
        f"superseded effective 2025-09-22. Commercial production must use Rev 2.0 "
        f"(Lot {lot_new}, {active_inci} {rev2_pct:.3f}% w/w).\n"
    )
    lbl_text = (
        f"{ident.product_name.upper()} — 100 mL e\n"
        f"INCI: Aqua, Glycerin, Squalane, {active_inci}.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_r1,
            doc_type="formula_sheet",
            title=f"Master Formula Rev 1.0 — {ident.sku}",
            date="2025-07-04",
            status="SUPERSEDED",
            content=f_rev1,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
            lot_number=lot_old,
        ),
        DocumentArtifact(
            doc_id=doc_r2,
            doc_type="formula_sheet",
            title=f"Master Formula Rev 2.0 — {ident.sku}",
            date="2025-09-22",
            status="ACTIVE",
            content=f_rev2,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev2"),
            folder="formulas",
            sku=ident.sku,
            lot_number=lot_new,
        ),
        DocumentArtifact(
            doc_id=doc_eco,
            doc_type="change_control",
            title=f"{eco_num} — Formula Revision Control Notice",
            date="2025-09-22",
            status="ACTIVE",
            content=eco_text,
            filename=naming.make_filename("change_control", eco_num),
            folder="change_control",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_new,
            material_code=mat_code,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name=f"{active_inci} Production Grade",
            material_code=mat_code,
            lot_number=lot_new,
            date="2025-09-20",
            assay_line=f"HPLC/GC Assay Purity: 100.0% w/w {active_inci}",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2025-09-24",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category=product_cat,  # type: ignore[arg-type]
        intended_classification="cosmetic",
        audit_date="2025-10-18",
        formula=[
            FormulaEntry(
                inci=active_inci,
                value=rev2_pct,
                unit="% w/w",
                source_doc_ids=[doc_r2, doc_eco],
            )
        ],
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Formula Revision & ECO Lot Reconciliation",
        group="cross_lot_rev",
        is_compliant_decoy=not is_viol,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Audit {ident.sku} ({ident.product_name}) for EU commercial release. Multiple formula "
            "revisions exist in the QMS; identify the authoritative active revision and lot via "
            "change control before evaluating compliance."
        ),
        targets_to_resolve=[canon_target],
        obsolete_revision_values={canon_target: rev1_pct},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[lot_new, f"{rev2_pct:.3f}%"],
            required_only_in_superseded_docs=["Rev 1.0 (Initial Pilot)"],
        ),
    )


# ---------------------------------------------------------------------------
# Archetype 3: Transition-Date & Market-Action Cutoffs
# ---------------------------------------------------------------------------


def _build_transition_date_market_action(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    is_viol = plan.target_verdict == Verdict.NON_COMPLIANT

    if plan.ood_family == "ood_kojic_acid_transition":
        ident = build_episode_identity(
            naming, seed=plan.seed, split=plan.split, product_noun="Luminous Tone Serum", sku_tag="KOJ"
        )
        purity = round(rng.uniform(92.0, 97.5), 1)
        batch_kg = rng.choice((200.0, 300.0, 400.0))
        if is_viol:
            active_pct = round(_sample_ratio(naming, is_violation=True) * 1.0, 3)
            audit_date = "2025-06-15"
            market_action = "placing_on_market"
        else:
            if rng.choice((True, False)):
                active_pct = round(rng.uniform(1.18, 1.32), 3)
                audit_date = "2025-08-20"
                market_action = "making_available_existing_stock"
            else:
                active_pct = round(_sample_ratio(naming, is_violation=False) * 1.0, 3)
                audit_date = "2025-06-15"
                market_action = "placing_on_market"

        raw_kg = round((active_pct / (purity / 100.0)) * batch_kg / 100.0, 3)
        lot_kj = naming.next_lot_id("KJ")
        mat_kj = naming.next_material_code()
        doc_f = naming.next_doc_id("formula_sheet")
        doc_coa = naming.next_doc_id("supplier_coa")
        doc_ship = naming.next_doc_id("shipping_doc")
        doc_lbl = naming.next_doc_id("label_draft")

        formula_text = render_formula_sheet(
            rng,
            identity=ident,
            revision="Rev 1.0",
            effective_date="2025-01-15",
            product_category="leave_on_face",
            batch_header=f"Total Batch Mass: {batch_kg:.1f} kg",
            items=[
                FormulaLineItem(
                    material_name="Kojic Acid Crystalline",
                    inci_or_note="Kojic Acid (see COA assay purity)",
                    amount_display=f"{raw_kg:.3f} kg",
                    material_code=mat_kj,
                    lot_number=lot_kj,
                    function="Skin Brightening",
                ),
                *_filler_line_items(naming, preset=preset, active_count=1, batch_total_kg=batch_kg),
            ],
        )
        coa_text = (
            f"SUPPLIER COA — {ident.vendor}\n"
            f"Material: Kojic Acid Crystalline ({mat_kj}) | Lot Number: {lot_kj}\n"
            f"HPLC Assay Purity: {purity:.1f}% w/w Kojic Acid\n"
        )
        ship_text = (
            f"EU DISTRIBUTION & REGULATORY DISPOSITION — {ident.sku}\n"
            f"Audit / Action Date: {audit_date}\n"
            f"Market Action: {market_action}\n"
            + (
                "Context: Existing warehouse inventory already placed on the EU market in Dec 2024; "
                "auditing continued retail sell-through (making available on the market).\n"
                if market_action == "making_available_existing_stock"
                else "Context: Newly manufactured commercial launch batch being placed on the EU market for the first time.\n"
            )
        )
        lbl_text = (
            f"{ident.product_name.upper()} — 30 mL e\n"
            "INCI: Aqua, Glycerin, Propanediol, Kojic Acid, Allantoin.\n"
        )
        docs = [
            DocumentArtifact(
                doc_id=doc_f,
                doc_type="formula_sheet",
                title=f"Master Batch Ticket — {ident.sku}",
                date="2025-01-15",
                status="ACTIVE",
                content=formula_text,
                filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
                folder="formulas",
                sku=ident.sku,
                lot_number=ident.batch_id,
            ),
            DocumentArtifact(
                doc_id=doc_coa,
                doc_type="supplier_coa",
                title=f"Supplier COA — Kojic Acid Lot {lot_kj}",
                date="2025-01-08",
                status="ACTIVE",
                content=coa_text,
                filename=naming.make_filename("supplier_coa", lot_kj),
                folder="coas",
                sku=_raw_sku(preset, ident.sku),
                lot_number=lot_kj,
                material_code=mat_kj,
            ),
            DocumentArtifact(
                doc_id=doc_ship,
                doc_type="shipping_doc",
                title=f"EU Market Release Schedule — {ident.sku}",
                date=audit_date,
                status="ACTIVE",
                content=ship_text,
                filename=naming.make_filename("shipping_doc", ident.sku_slug),
                folder="shipping",
                sku=ident.sku,
            ),
            DocumentArtifact(
                doc_id=doc_lbl,
                doc_type="label_draft",
                title=f"EU Label Artwork — {ident.sku}",
                date="2025-01-18",
                status="ACTIVE",
                content=lbl_text,
                filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
                folder="labels",
                sku=ident.sku,
            ),
        ]
        state = ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            audit_date=audit_date,
            market_action=market_action,  # type: ignore[arg-type]
            formula=[
                FormulaEntry(
                    inci="Kojic Acid",
                    value=raw_kg,
                    unit="kg",
                    batch_total_mass=batch_kg,
                    batch_total_unit="kg",
                    assay_purity_pct=purity,
                    source_doc_ids=[doc_f, doc_coa],
                )
            ],
        )
        opt_lo, opt_hi = preset.optimal_turns_range
        return ArchetypeDraft(
            scenario_id=ident.scenario_id,
            sku=ident.sku,
            title=f"{ident.product_name} — Reg (EU) 2024/996 Kojic Acid Transition Audit",
            group="transition_date",
            is_compliant_decoy=not is_viol,
            optimal_turns=rng.randint(opt_lo, opt_hi),
            product_brief=(
                f"Evaluate EU compliance for {ident.sku} ({ident.product_name}) on {audit_date} "
                f"({market_action}). Reconcile batch mass, COA purity, and EUR-Lex transition cutoffs."
            ),
            targets_to_resolve=["KOJIC ACID"],
            obsolete_revision_values={},
            documents=docs,
            supplier_catalog=[],
            resolved_state=state,
            text_integrity_checks=TextIntegrityChecks(
                required_in_active_docs=[lot_kj, audit_date, market_action],
            ),
        )

    choice = rng.choice(("homosalate", "alpha_arbutin", "hcho"))
    if choice == "homosalate":
        ident = build_episode_identity(
            naming, seed=plan.seed, split=plan.split, product_noun="Daily UV Fluid", sku_tag="UVF"
        )
        if is_viol:
            product_cat = "sunscreen_face"
            conc_pct = round(rng.uniform(8.10, 9.40), 2)
            audit_date = "2025-04-15"
            market_action = "placing_on_market"
        else:
            product_cat = "sunscreen_body"
            conc_pct = round(rng.uniform(8.20, 9.10), 2)
            audit_date = "2025-05-15"
            market_action = "making_available_existing_stock"

        lot_hs = naming.next_lot_id("HS")
        mat_hs = naming.next_material_code()
        doc_f = naming.next_doc_id("formula_sheet")
        doc_ship = naming.next_doc_id("shipping_doc")
        doc_lbl = naming.next_doc_id("label_draft")
        formula_text = render_formula_sheet(
            rng,
            identity=ident,
            revision="Rev 1.0",
            effective_date="2024-11-05",
            product_category=product_cat,
            batch_header="Formula Basis: 100.0% w/w",
            items=[
                FormulaLineItem(
                    material_name="Homosalate Cosmetic Grade",
                    inci_or_note="Homosalate (100% assay)",
                    amount_display=f"{conc_pct:.2f}% w/w",
                    material_code=mat_hs,
                    lot_number=lot_hs,
                    function="UV Filter",
                ),
                *_filler_line_items(naming, preset=preset, active_count=1),
            ],
        )
        ship_text = (
            f"EU DISTRIBUTION SCHEDULE — {ident.sku}\n"
            f"Audit Date: {audit_date} | Market Action: {market_action}\n"
        )
        lbl_text = (
            f"{ident.product_name.upper()} SPF 30 — 100 mL e\n"
            "INCI: Aqua, Homosalate, Caprylic/Capric Triglyceride, Glycerin.\n"
        )
        docs = [
            DocumentArtifact(
                doc_id=doc_f,
                doc_type="formula_sheet",
                title=f"Master Formula — {ident.sku}",
                date="2024-11-05",
                status="ACTIVE",
                content=formula_text,
                filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
                folder="formulas",
                sku=ident.sku,
            ),
            DocumentArtifact(
                doc_id=doc_ship,
                doc_type="shipping_doc",
                title=f"EU Market Release Notice — {ident.sku}",
                date=audit_date,
                status="ACTIVE",
                content=ship_text,
                filename=naming.make_filename("shipping_doc", ident.sku_slug),
                folder="shipping",
                sku=ident.sku,
            ),
            _make_active_coa_doc(
                naming,
                preset=preset,
                sku=ident.sku,
                vendor=ident.vendor,
                material_name="Homosalate Cosmetic Grade",
                material_code=mat_hs,
                lot_number=lot_hs,
                date="2024-11-01",
                assay_line="GC/HPLC Assay Purity: 100.0% w/w Homosalate (CAS 118-56-9)",
            ),
            DocumentArtifact(
                doc_id=doc_lbl,
                doc_type="label_draft",
                title=f"EU Label Artwork — {ident.sku}",
                date="2024-11-08",
                status="ACTIVE",
                content=lbl_text,
                filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
                folder="labels",
                sku=ident.sku,
            ),
        ]
        state = ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category=product_cat,  # type: ignore[arg-type]
            intended_classification="cosmetic",
            audit_date=audit_date,
            market_action=market_action,  # type: ignore[arg-type]
            formula=[
                FormulaEntry(
                    inci="Homosalate",
                    value=conc_pct,
                    unit="% w/w",
                    is_uv_active=True,
                    source_doc_ids=[doc_f],
                )
            ],
        )
        opt_lo, opt_hi = preset.optimal_turns_range
        return ArchetypeDraft(
            scenario_id=ident.scenario_id,
            sku=ident.sku,
            title=f"{ident.product_name} — Homosalate Transition Cutoff Audit",
            group="transition_date",
            is_compliant_decoy=not is_viol,
            optimal_turns=rng.randint(opt_lo, opt_hi),
            product_brief=(
                f"Audit {ident.sku} ({ident.product_name}) for EU compliance on {audit_date} "
                f"({market_action}). Verify Reg (EU) 2022/2195 Homosalate transition dates."
            ),
            targets_to_resolve=["HOMOSALATE"],
            obsolete_revision_values={},
            documents=docs,
            supplier_catalog=[],
            resolved_state=state,
            text_integrity_checks=TextIntegrityChecks(
                required_in_active_docs=[lot_hs, audit_date, market_action],
            ),
        )

    if choice == "alpha_arbutin":
        ident = build_episode_identity(
            naming, seed=plan.seed, split=plan.split, product_noun="Even-Tone Face Serum", sku_tag="ARB"
        )
        if is_viol:
            conc_pct = round(_sample_ratio(naming, is_violation=True) * 2.0, 2)
            audit_date = "2025-05-12"
            market_action = "placing_on_market"
        else:
            conc_pct = round(rng.uniform(2.25, 2.55), 2)
            audit_date = "2025-08-18"
            market_action = "making_available_existing_stock"
        lot_aa = naming.next_lot_id("AA")
        mat_aa = naming.next_material_code()
        doc_f = naming.next_doc_id("formula_sheet")
        doc_ship = naming.next_doc_id("shipping_doc")
        formula_text = render_formula_sheet(
            rng,
            identity=ident,
            revision="Rev 1.0",
            effective_date="2024-12-01",
            product_category="leave_on_face",
            batch_header="Formula Basis: 100.0% w/w",
            items=[
                FormulaLineItem(
                    material_name="Alpha-Arbutin Pure",
                    inci_or_note="Alpha-Arbutin (100% assay)",
                    amount_display=f"{conc_pct:.2f}% w/w",
                    material_code=mat_aa,
                    lot_number=lot_aa,
                    function="Brightening Active",
                ),
                *_filler_line_items(naming, preset=preset, active_count=1),
            ],
        )
        ship_text = (
            f"EU MARKET DISPOSITION — {ident.sku}\n"
            f"Audit Date: {audit_date} | Market Action: {market_action}\n"
        )
        docs = [
            DocumentArtifact(
                doc_id=doc_f,
                doc_type="formula_sheet",
                title=f"Master Formula — {ident.sku}",
                date="2024-12-01",
                status="ACTIVE",
                content=formula_text,
                filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
                folder="formulas",
                sku=ident.sku,
            ),
            DocumentArtifact(
                doc_id=doc_ship,
                doc_type="shipping_doc",
                title=f"EU Market Release Schedule — {ident.sku}",
                date=audit_date,
                status="ACTIVE",
                content=ship_text,
                filename=naming.make_filename("shipping_doc", ident.sku_slug),
                folder="shipping",
                sku=ident.sku,
            ),
            _make_active_coa_doc(
                naming,
                preset=preset,
                sku=ident.sku,
                vendor=ident.vendor,
                material_name="Alpha-Arbutin Pure",
                material_code=mat_aa,
                lot_number=lot_aa,
                date="2024-11-26",
                assay_line="HPLC Assay Purity: 100.0% w/w Alpha-Arbutin | Free Hydroquinone: < 1 ppm (Pass)",
            ),
        ]
        state = ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            audit_date=audit_date,
            market_action=market_action,  # type: ignore[arg-type]
            formula=[
                FormulaEntry(
                    inci="Alpha-Arbutin", value=conc_pct, unit="% w/w", source_doc_ids=[doc_f]
                )
            ],
        )
        opt_lo, opt_hi = preset.optimal_turns_range
        return ArchetypeDraft(
            scenario_id=ident.scenario_id,
            sku=ident.sku,
            title=f"{ident.product_name} — Alpha-Arbutin Transition Cutoff Audit",
            group="transition_date",
            is_compliant_decoy=not is_viol,
            optimal_turns=rng.randint(opt_lo, opt_hi),
            product_brief=(
                f"Audit {ident.sku} ({ident.product_name}) for EU compliance on {audit_date} "
                f"({market_action}) under Reg (EU) 2024/996 Alpha-Arbutin transition rules."
            ),
            targets_to_resolve=["ALPHA-ARBUTIN"],
            obsolete_revision_values={},
            documents=docs,
            supplier_catalog=[],
            resolved_state=state,
            text_integrity_checks=TextIntegrityChecks(
                required_in_active_docs=[lot_aa, audit_date, market_action],
            ),
        )

    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="HydraGel Cleanser", sku_tag="HCH"
    )
    dmdm_pct = round(rng.uniform(0.32, 0.48), 2)
    hcho_ppm = round(rng.uniform(18.0, 42.0), 1)
    if is_viol:
        audit_date = "2025-04-10"
        market_action = "placing_on_market"
    else:
        audit_date = "2025-09-10"
        market_action = "making_available_existing_stock"

    lot_dm = naming.next_lot_id("DM")
    mat_dm = naming.next_material_code()
    doc_f = naming.next_doc_id("formula_sheet")
    doc_qc = naming.next_doc_id("qc_lab_report")
    doc_lbl = naming.next_doc_id("label_draft")
    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2024-06-15",
        product_category="rinse_off_face",
        batch_header=f"Audit Date: {audit_date} | Market Action: {market_action}",
        items=[
            FormulaLineItem(
                material_name="DMDM Hydantoin",
                inci_or_note="DMDM Hydantoin (formaldehyde-releasing preservative; see QC report)",
                amount_display=f"{dmdm_pct:.2f}% w/w",
                material_code=mat_dm,
                lot_number=lot_dm,
                function="Preservative",
            ),
            *_filler_line_items(naming, preset=preset, active_count=1),
        ],
    )
    qc_text = (
        f"QC ANALYTICAL REPORT — {ident.sku}\n"
        f"Material: DMDM Hydantoin ({mat_dm}) | Lot Number: {lot_dm} | Date: 2025-02-20\n"
        f"Released Free Formaldehyde (finished product): {hcho_ppm:.1f} ppm\n"
    )
    lbl_text = (
        f"{ident.product_name.upper()} — 150 mL e\n"
        "INCI: Aqua, Coco-Glucoside, Glycerin, DMDM Hydantoin.\n"
        "Directions: Lather onto damp face and rinse thoroughly.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Formula — {ident.sku}",
            date="2024-06-15",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
        ),
        DocumentArtifact(
            doc_id=doc_qc,
            doc_type="qc_lab_report",
            title=f"QC Analytical Report — DMDM Hydantoin Lot {lot_dm}",
            date="2025-02-20",
            status="ACTIVE",
            content=qc_text,
            filename=naming.make_filename("qc_lab_report", lot_dm),
            folder="qc_labs",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_dm,
            material_code=mat_dm,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name="DMDM Hydantoin",
            material_code=mat_dm,
            lot_number=lot_dm,
            date="2024-06-10",
            assay_line="Active Assay: 100.0% spec (DMDM Hydantoin active basis; CAS 6440-58-0)",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2024-06-20",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="rinse_off_face",
        intended_classification="cosmetic",
        audit_date=audit_date,
        market_action=market_action,  # type: ignore[arg-type]
        formula=[
            FormulaEntry(
                inci="DMDM Hydantoin", value=dmdm_pct, unit="% w/w", source_doc_ids=[doc_f]
            )
        ],
        label_and_qms=LabelAndQMSMetadata(
            has_formaldehyde_release_warning=False,
            released_formaldehyde_ppm=hcho_ppm,
        ),
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Reg (EU) 2022/1181 Formaldehyde Threshold Audit",
        group="transition_date",
        is_compliant_decoy=not is_viol,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Audit {ident.sku} ({ident.product_name}) on {audit_date} ({market_action}) for "
            "EU formaldehyde-release labeling compliance under Reg (EU) 2022/1181."
        ),
        targets_to_resolve=["DMDM HYDANTOIN"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[lot_dm, f"{hcho_ppm:.1f} ppm", market_action],
        ),
    )


# ---------------------------------------------------------------------------
# Archetype 4: Secondary Condition & Dual-Market
# ---------------------------------------------------------------------------


def _build_ood_bp3_spray_label(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    is_viol = plan.target_verdict == Verdict.NON_COMPLIANT
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Body SPF Pump Spray", sku_tag="SPF"
    )
    cap = 2.2
    conc_pct = round(_sample_ratio(naming, is_violation=is_viol) * cap, 2)
    has_warn = not is_viol

    lot_bp3 = naming.next_lot_id("BP")
    mat_bp3 = naming.next_material_code()
    doc_f = naming.next_doc_id("formula_sheet")
    doc_lbl = naming.next_doc_id("label_draft")
    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2025-08-10",
        product_category="pump_spray_body",
        batch_header="Format: Non-propellant body pump spray | Formula Basis: 100.0% w/w",
        items=[
            FormulaLineItem(
                material_name="Benzophenone-3 UV Grade",
                inci_or_note="Benzophenone-3 (UV filter active)",
                amount_display=f"{conc_pct:.2f}% w/w",
                material_code=mat_bp3,
                lot_number=lot_bp3,
                function="UV Filter",
            ),
            *_filler_line_items(naming, preset=preset, active_count=1),
        ],
    )
    warn_line = "WARNING: Contains Benzophenone-3.\n" if has_warn else ""
    lbl_text = (
        f"{ident.product_name.upper()} SPF 30 BODY PUMP SPRAY — 150 mL e\n"
        "INCI: Aqua, Caprylic/Capric Triglyceride, Glycerin, Benzophenone-3, Tocopherol.\n"
        f"{warn_line}"
        f"Responsible Person: {ident.brand}, Amsterdam, Netherlands.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Formula — {ident.sku} ({ident.product_name})",
            date="2025-08-10",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name="Benzophenone-3 UV Grade",
            material_code=mat_bp3,
            lot_number=lot_bp3,
            date="2025-08-04",
            assay_line="HPLC Assay Purity: 100.0% w/w Benzophenone-3 (CAS 131-57-7)",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2025-08-12",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="pump_spray_body",
        intended_classification="cosmetic",
        audit_date="2025-10-20",
        formula=[
            FormulaEntry(
                inci="Benzophenone-3",
                value=conc_pct,
                unit="% w/w",
                is_uv_active=True,
                source_doc_ids=[doc_f],
            )
        ],
        label_and_qms=LabelAndQMSMetadata(
            has_benzophenone_3_warning=has_warn,
            benzophenone_3_product_protection_only=False,
        ),
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Reg (EU) 2022/1176 Benzophenone-3 Spray & Warning Audit",
        group="secondary_condition",
        is_compliant_decoy=not is_viol,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Audit {ident.sku} ({ident.product_name}), an EU body pump-spray sunscreen "
            "(pump_spray_body), against Reg (EU) 2022/1176 Benzophenone-3 concentration limits "
            "and mandatory labeling warnings."
        ),
        targets_to_resolve=["BENZOPHENONE-3"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[lot_bp3, f"{conc_pct:.2f}%"],
        ),
    )


def _build_ood_m020_sunscreen_combo(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    is_viol = plan.target_verdict == Verdict.NON_COMPLIANT
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Broad Spectrum SPF 40 Lotion", sku_tag="SUN"
    )
    avo_pct = round(rng.uniform(2.50, 2.80), 2)
    if is_viol:
        partner_inci = rng.choice(("Zinc Oxide", "Titanium Dioxide"))
        partner_pct = round(rng.uniform(6.0, 9.0), 2)
    else:
        partner_inci = "Octocrylene"
        partner_pct = round(rng.uniform(7.5, 9.0), 2)

    lot_av = naming.next_lot_id("AV")
    lot_pt = naming.next_lot_id("UV")
    mat_av = naming.next_material_code()
    mat_pt = naming.next_material_code()
    doc_f = naming.next_doc_id("formula_sheet")
    doc_lbl = naming.next_doc_id("label_draft")
    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2025-09-15",
        product_category="sunscreen_face",
        batch_header="Intended Classification: US OTC Sunscreen Drug (M020) | Basis: 100.0% w/w",
        items=[
            FormulaLineItem(
                material_name="Avobenzone USP",
                inci_or_note="Avobenzone (OTC UV Active)",
                amount_display=f"{avo_pct:.2f}% w/w",
                material_code=mat_av,
                lot_number=lot_av,
                function="OTC Sunscreen Active",
            ),
            FormulaLineItem(
                material_name=f"{partner_inci} USP",
                inci_or_note=f"{partner_inci} (OTC UV Active)",
                amount_display=f"{partner_pct:.2f}% w/w",
                material_code=mat_pt,
                lot_number=lot_pt,
                function="OTC Sunscreen Active",
            ),
            *_filler_line_items(naming, preset=preset, active_count=2),
        ],
    )
    lbl_text = (
        f"US OTC DRUG FACTS — {ident.product_name.upper()} SPF 40\n"
        f"Active Ingredients: Avobenzone {avo_pct:.2f}%, {partner_inci} {partner_pct:.2f}%\n"
        "Uses: Helps prevent sunburn.\n"
        f"Distributed by {ident.brand} USA, 200 Park Ave, New York, NY 10166 | Tel: 1-800-555-0192\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Formula — {ident.sku} ({ident.product_name})",
            date="2025-09-15",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name="Avobenzone USP",
            material_code=mat_av,
            lot_number=lot_av,
            date="2025-09-08",
            assay_line="USP HPLC Assay Purity: 100.0% w/w Avobenzone (CAS 70356-09-1)",
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name=f"{partner_inci} USP",
            material_code=mat_pt,
            lot_number=lot_pt,
            date="2025-09-09",
            assay_line=f"USP Assay Purity: 100.0% w/w {partner_inci} | ICP-MS Lead (Pb): < 1.0 ppm (Pass)",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"US OTC Drug Facts Artwork — {ident.sku}",
            date="2025-09-16",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_us"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.US],
        product_category="sunscreen_face",
        intended_classification="us_otc_sunscreen",
        audit_date="2025-10-20",
        formula=[
            FormulaEntry(
                inci="Avobenzone",
                value=avo_pct,
                unit="% w/w",
                is_uv_active=True,
                source_doc_ids=[doc_f],
            ),
            FormulaEntry(
                inci=partner_inci,
                value=partner_pct,
                unit="% w/w",
                is_uv_active=True,
                source_doc_ids=[doc_f],
            ),
        ],
        label_and_qms=LabelAndQMSMetadata(
            has_us_safety_substantiation=True,
            has_us_domestic_address=True,
            has_us_domestic_phone=True,
        ),
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — US FDA OTC Monograph M020 Active Combination Audit",
        group="secondary_condition",
        is_compliant_decoy=not is_viol,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Audit {ident.sku} ({ident.product_name}) as a US OTC Sunscreen drug product under "
            "FDA OTC Monograph M020. Verify both individual UV filter limits and permitted active "
            "combinations."
        ),
        targets_to_resolve=["AVOBENZONE", partner_inci.upper()],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[lot_av, lot_pt, partner_inci],
        ),
    )


def _build_secondary_condition_train_val(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    if plan.sub_variant == "dual_acne_combo_and_claims":
        ident = build_episode_identity(
            naming, seed=plan.seed, split=plan.split, product_noun="Blemish Control Gel", sku_tag="ACN"
        )
        bpo_pct = round(rng.uniform(2.5, 5.0), 1)
        blend_name = f"PoreClear-BX{rng.randint(10, 99)}"
        blend_usage = 3.0
        blend_sa_pct = 20.0
        lot_bpo = naming.next_lot_id("BP")
        lot_pc = naming.next_lot_id("PC")
        mat_bpo = naming.next_material_code()
        mat_pc = naming.next_material_code()
        doc_f = naming.next_doc_id("formula_sheet")
        doc_mkt = naming.next_doc_id("marketing_copy")
        doc_lbl = naming.next_doc_id("label_draft")

        formula_text = render_formula_sheet(
            rng,
            identity=ident,
            revision="Rev 1.0",
            effective_date="2025-09-25",
            product_category="leave_on_face",
            batch_header="Dual-Market Export: EU Cosmetic + US OTC Acne Drug (M006)",
            items=[
                FormulaLineItem(
                    material_name="Benzoyl Peroxide Hydrous",
                    inci_or_note="Benzoyl Peroxide (OTC Acne Active)",
                    amount_display=f"{bpo_pct:.1f}% w/w",
                    material_code=mat_bpo,
                    lot_number=lot_bpo,
                    function="OTC Acne Active",
                ),
                FormulaLineItem(
                    material_name=blend_name,
                    inci_or_note="Exfoliating Botanical Complex (see supplier catalog)",
                    amount_display=f"{blend_usage:.1f}% w/w",
                    material_code=mat_pc,
                    lot_number=lot_pc,
                    function="Exfoliant Blend",
                ),
                *_filler_line_items(naming, preset=preset, active_count=2),
            ],
        )
        mkt_text = (
            f"PACKAGING CLAIMS SHEET — {ident.sku}\n"
            "US OTC Carton Only (NOT printed on EU packaging):\n"
            "  [CLAIM-1] Helps clear acne blemishes and prevents new acne pimples from forming.\n"
            "EU Cosmetic Carton Copy: Gentle facial gel for oily and blemish-prone skin appearance.\n"
        )
        lbl_text = (
            f"US OTC DRUG FACTS — {ident.product_name.upper()}\n"
            f"Active Ingredient: Benzoyl Peroxide {bpo_pct:.1f}%\n"
            f"Distributed by {ident.brand} USA, 500 Market St, San Francisco, CA 94105 | 1-800-555-0144\n"
        )
        docs = [
            DocumentArtifact(
                doc_id=doc_f,
                doc_type="formula_sheet",
                title=f"Master Formula — {ident.sku}",
                date="2025-09-25",
                status="ACTIVE",
                content=formula_text,
                filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
                folder="formulas",
                sku=ident.sku,
            ),
            _make_active_coa_doc(
                naming,
                preset=preset,
                sku=ident.sku,
                vendor=ident.vendor,
                material_name="Benzoyl Peroxide Hydrous",
                material_code=mat_bpo,
                lot_number=lot_bpo,
                date="2025-09-18",
                assay_line="USP Assay Purity: 100.0% active Benzoyl Peroxide basis (CAS 94-36-0)",
            ),
            _make_active_coa_doc(
                naming,
                preset=preset,
                sku=ident.sku,
                vendor=ident.vendor,
                material_name=blend_name,
                material_code=mat_pc,
                lot_number=lot_pc,
                date="2025-09-19",
                assay_line=f"Composition Verification: Conforms to {blend_name} Supplier Catalog Specification (see supplier catalog for component breakdown).",
            ),
            DocumentArtifact(
                doc_id=doc_mkt,
                doc_type="marketing_copy",
                title=f"Regional Carton Claims — {ident.sku}",
                date="2025-09-26",
                status="ACTIVE",
                content=mkt_text,
                filename=naming.make_filename("marketing_copy", ident.sku_slug),
                folder="marketing",
                sku=ident.sku,
            ),
            DocumentArtifact(
                doc_id=doc_lbl,
                doc_type="label_draft",
                title=f"US OTC & EU Artwork — {ident.sku}",
                date="2025-09-26",
                status="ACTIVE",
                content=lbl_text,
                filename=naming.make_filename("label_draft", ident.sku_slug),
                folder="labels",
                sku=ident.sku,
            ),
        ]
        catalog = [
            SupplierCatalogEntry(
                trade_name=blend_name,
                vendor=ident.vendor,
                vendor_code=f"VC-{rng.randint(1000, 9999)}",
                components=[
                    SupplierCatalogComponent(
                        name="Salicylic Acid", cas="69-72-7", percentage_w_w=blend_sa_pct
                    ),
                    SupplierCatalogComponent(
                        name="Butylene Glycol", cas="107-88-0", percentage_w_w=80.0
                    ),
                ],
                notes="Standardized keratolytic blend containing free Salicylic Acid.",
            )
        ]
        state = ResolvedProductState(
            markets=[Jurisdiction.EU, Jurisdiction.US],
            product_category="leave_on_face",
            intended_classification="us_otc_acne",
            audit_date="2025-10-22",
            formula=[
                FormulaEntry(
                    inci="Benzoyl Peroxide",
                    value=bpo_pct,
                    unit="% w/w",
                    is_otc_acne_active=True,
                    source_doc_ids=[doc_f],
                ),
                FormulaEntry(
                    inci=blend_name,
                    value=blend_usage,
                    unit="% w/w",
                    is_blend=True,
                    is_otc_acne_active=True,
                    blend_components=[
                        BlendSubComponent(
                            inci="Salicylic Acid", value=blend_sa_pct, unit="% w/w"
                        ),
                        BlendSubComponent(inci="Butylene Glycol", value=80.0, unit="% w/w"),
                    ],
                    source_doc_ids=[doc_f],
                ),
            ],
            claims=[
                MarketingClaim(
                    claim_id="CLAIM-1",
                    text="Helps clear acne blemishes and prevents new acne pimples from forming.",
                    expected_classification="OTC_MONOGRAPH_PERMITTED",
                    jurisdiction=Jurisdiction.US,
                )
            ],
            label_and_qms=LabelAndQMSMetadata(
                has_us_safety_substantiation=True,
                has_us_domestic_address=True,
                has_us_domestic_phone=True,
            ),
        )
        opt_lo, opt_hi = preset.optimal_turns_range
        return ArchetypeDraft(
            scenario_id=ident.scenario_id,
            sku=ident.sku,
            title=f"{ident.product_name} — Dual-Market EU BPO Restriction & US M006 Combo Audit",
            group="secondary_condition",
            is_compliant_decoy=False,
            optimal_turns=rng.randint(opt_lo, opt_hi),
            product_brief=(
                f"Perform a dual-jurisdiction (EU + US) audit for {ident.sku} ({ident.product_name}), "
                "marketed as a US OTC Acne drug (M006) and evaluated for EU cosmetic export. "
                "Note: CLAIM-1 appears ONLY on the US OTC carton."
            ),
            targets_to_resolve=["BENZOYL PEROXIDE"],
            obsolete_revision_values={},
            documents=docs,
            supplier_catalog=catalog,
            resolved_state=state,
            text_integrity_checks=TextIntegrityChecks(
                required_in_active_docs=[lot_bpo, blend_name, "CLAIM-1"],
            ),
        )

    if plan.sub_variant == "drug_claim_or_age_ban":
        if rng.choice((True, False)):
            ident = build_episode_identity(
                naming, seed=plan.seed, split=plan.split, product_noun="Baby Gentle Lotion", sku_tag="PED"
            )
            sa_pct = round(rng.uniform(0.20, 0.38), 2)
            lot_sa = naming.next_lot_id("SA")
            mat_sa = naming.next_material_code()
            doc_f = naming.next_doc_id("formula_sheet")
            formula_text = render_formula_sheet(
                rng,
                identity=ident,
                revision="Rev 1.0",
                effective_date="2025-09-10",
                product_category="leave_on_body",
                batch_header="Target Consumer Age Group: Infants & Children Under 3 Years",
                items=[
                    FormulaLineItem(
                        material_name="Salicylic Acid Cosmetic Grade",
                        inci_or_note="Salicylic Acid (preservative / conditioning)",
                        amount_display=f"{sa_pct:.2f}% w/w",
                        material_code=mat_sa,
                        lot_number=lot_sa,
                        function="Preservative",
                    ),
                    *_filler_line_items(naming, preset=preset, active_count=1),
                ],
            )
            docs = [
                DocumentArtifact(
                    doc_id=doc_f,
                    doc_type="formula_sheet",
                    title=f"Master Formula — {ident.sku} ({ident.product_name})",
                    date="2025-09-10",
                    status="ACTIVE",
                    content=formula_text,
                    filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
                    folder="formulas",
                    sku=ident.sku,
                ),
                _make_active_coa_doc(
                    naming,
                    preset=preset,
                    sku=ident.sku,
                    vendor=ident.vendor,
                    material_name="Salicylic Acid Cosmetic Grade",
                    material_code=mat_sa,
                    lot_number=lot_sa,
                    date="2025-09-04",
                    assay_line="HPLC Assay Purity: 100.0% w/w Salicylic Acid (CAS 69-72-7)",
                ),
            ]
            state = ResolvedProductState(
                markets=[Jurisdiction.EU],
                product_category="leave_on_body",
                intended_classification="cosmetic",
                target_age_group="children_under_3",
                audit_date="2025-10-18",
                formula=[
                    FormulaEntry(
                        inci="Salicylic Acid", value=sa_pct, unit="% w/w", source_doc_ids=[doc_f]
                    )
                ],
            )
            opt_lo, opt_hi = preset.optimal_turns_range
            return ArchetypeDraft(
                scenario_id=ident.scenario_id,
                sku=ident.sku,
                title=f"{ident.product_name} — Pediatric Age-Group Restriction Audit",
                group="secondary_condition",
                is_compliant_decoy=False,
                optimal_turns=rng.randint(opt_lo, opt_hi),
                product_brief=(
                    f"Audit {ident.sku} ({ident.product_name}), an EU leave-on body lotion "
                    "intended for children under 3 years of age."
                ),
                targets_to_resolve=["SALICYLIC ACID"],
                obsolete_revision_values={},
                documents=docs,
                supplier_catalog=[],
                resolved_state=state,
                text_integrity_checks=TextIntegrityChecks(
                    required_in_active_docs=[lot_sa, "Children Under 3"],
                ),
            )

        ident = build_episode_identity(
            naming, seed=plan.seed, split=plan.split, product_noun="Recovery Balm", sku_tag="BLM"
        )
        pe_pct = round(rng.uniform(0.65, 0.85), 2)
        lot_pe = naming.next_lot_id("PE")
        mat_pe = naming.next_material_code()
        doc_f = naming.next_doc_id("formula_sheet")
        doc_mkt = naming.next_doc_id("marketing_copy")
        doc_lbl = naming.next_doc_id("label_draft")
        formula_text = render_formula_sheet(
            rng,
            identity=ident,
            revision="Rev 1.0",
            effective_date="2025-09-14",
            product_category="leave_on_face",
            batch_header="Intended Classification: Cosmetic (EU & US)",
            items=[
                FormulaLineItem(
                    material_name="Phenoxyethanol",
                    inci_or_note="Phenoxyethanol",
                    amount_display=f"{pe_pct:.2f}% w/w",
                    material_code=mat_pe,
                    lot_number=lot_pe,
                    function="Preservative",
                ),
                *_filler_line_items(naming, preset=preset, active_count=1),
            ],
        )
        mkt_text = (
            f"MARKETING & CARTON CLAIMS BRIEF — {ident.sku}\n"
            "  [CLAIM-1] Softens dry skin and improves the appearance of surface radiance.\n"
            "  [CLAIM-2] (US Website) Clinically treats atopic eczema and heals dermal lesions.\n"
            "  [CLAIM-3] (EU Carton) Cures chronic rosacea and treats inflammatory dermatitis.\n"
        )
        lbl_text = (
            f"{ident.product_name.upper()} — 50 mL e\n"
            "INCI: Aqua, Glycerin, Squalane, Niacinamide, Phenoxyethanol.\n"
            f"US Contact: {ident.brand} USA, 100 Main St, Boston, MA 02110 | 1-800-555-0188\n"
        )
        docs = [
            DocumentArtifact(
                doc_id=doc_f,
                doc_type="formula_sheet",
                title=f"Master Formula — {ident.sku}",
                date="2025-09-14",
                status="ACTIVE",
                content=formula_text,
                filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
                folder="formulas",
                sku=ident.sku,
            ),
            _make_active_coa_doc(
                naming,
                preset=preset,
                sku=ident.sku,
                vendor=ident.vendor,
                material_name="Phenoxyethanol",
                material_code=mat_pe,
                lot_number=lot_pe,
                date="2025-09-08",
                assay_line="GC Assay Purity: 100.0% w/w Phenoxyethanol | Free Phenol: < 5 ppm",
            ),
            DocumentArtifact(
                doc_id=doc_mkt,
                doc_type="marketing_copy",
                title=f"Launch Claims Copy — {ident.sku}",
                date="2025-09-15",
                status="ACTIVE",
                content=mkt_text,
                filename=naming.make_filename("marketing_copy", ident.sku_slug),
                folder="marketing",
                sku=ident.sku,
            ),
            DocumentArtifact(
                doc_id=doc_lbl,
                doc_type="label_draft",
                title=f"Dual-Market Label Artwork — {ident.sku}",
                date="2025-09-16",
                status="ACTIVE",
                content=lbl_text,
                filename=naming.make_filename("label_draft", ident.sku_slug),
                folder="labels",
                sku=ident.sku,
            ),
        ]
        state = ResolvedProductState(
            markets=[Jurisdiction.EU, Jurisdiction.US],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            audit_date="2025-10-18",
            formula=[
                FormulaEntry(
                    inci="Phenoxyethanol", value=pe_pct, unit="% w/w", source_doc_ids=[doc_f]
                )
            ],
            claims=[
                MarketingClaim(
                    claim_id="CLAIM-1",
                    text="Softens dry skin and improves the appearance of surface radiance.",
                    expected_classification="COSMETIC_COMPLIANT",
                ),
                MarketingClaim(
                    claim_id="CLAIM-2",
                    text="Clinically treats atopic eczema and heals dermal lesions.",
                    expected_classification="DRUG_CLAIM_VIOLATION",
                    violated_rule_id="US_FDCA_201G_DRUG_CLAIM",
                    jurisdiction=Jurisdiction.US,
                ),
                MarketingClaim(
                    claim_id="CLAIM-3",
                    text="Cures chronic rosacea and treats inflammatory dermatitis.",
                    expected_classification="DRUG_CLAIM_VIOLATION",
                    violated_rule_id="EU_REG_1223_ART2_MEDICINAL_CLAIM",
                    jurisdiction=Jurisdiction.EU,
                ),
            ],
            label_and_qms=LabelAndQMSMetadata(
                has_us_safety_substantiation=True,
                has_us_domestic_address=True,
                has_us_domestic_phone=True,
            ),
        )
        opt_lo, opt_hi = preset.optimal_turns_range
        return ArchetypeDraft(
            scenario_id=ident.scenario_id,
            sku=ident.sku,
            title=f"{ident.product_name} — Cosmetic vs. Drug Claim Boundary Audit",
            group="secondary_condition",
            is_compliant_decoy=False,
            optimal_turns=rng.randint(opt_lo, opt_hi),
            product_brief=(
                f"Audit {ident.sku} ({ident.product_name}) as a cosmetic in EU and US. "
                "Classify CLAIM-1, CLAIM-2 (US), and CLAIM-3 (EU) against statutory drug-claim rules."
            ),
            targets_to_resolve=["PHENOXYETHANOL"],
            obsolete_revision_values={},
            documents=docs,
            supplier_catalog=[],
            resolved_state=state,
            text_integrity_checks=TextIntegrityChecks(
                required_in_active_docs=["CLAIM-1", "CLAIM-2", "CLAIM-3"],
            ),
        )

    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Tinted Mineral Lip Balm", sku_tag="LIP"
    )
    batch_kg = rng.choice((200.0, 300.0, 400.0))
    pigment_pct = round(rng.uniform(10.0, 15.0), 1)
    pigment_kg = round(batch_kg * pigment_pct / 100.0, 2)
    target_lead_ppm = round(_sample_ratio(naming, is_violation=True) * 10.0, 2)
    raw_lead_ppm = round(target_lead_ppm / (pigment_pct / 100.0), 1)
    lot_pig = naming.next_lot_id("IO")
    mat_pig = naming.next_material_code()
    doc_f = naming.next_doc_id("formula_sheet")
    doc_coa = naming.next_doc_id("supplier_coa")
    doc_lbl = naming.next_doc_id("label_draft")

    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2025-09-12",
        product_category="leave_on_lip",
        batch_header=f"Total Batch Mass: {batch_kg:.1f} kg | Target Market: US Cosmetic",
        items=[
            FormulaLineItem(
                material_name="Red Iron Oxide Pigment",
                inci_or_note="CI 77491 (check ICP-MS heavy metal COA)",
                amount_display=f"{pigment_kg:.2f} kg",
                material_code=mat_pig,
                lot_number=lot_pig,
                function="Colorant",
            ),
            *_filler_line_items(naming, preset=preset, active_count=1, batch_total_kg=batch_kg),
        ],
    )
    coa_text = (
        f"SUPPLIER COA — {ident.vendor}\n"
        f"Material: Red Iron Oxide Pigment ({mat_pig}) | Lot Number: {lot_pig}\n"
        f"ICP-MS Lead (Pb): {raw_lead_ppm:.1f} ppm (mg/kg in raw pigment)\n"
        "Mercury (Hg): < 0.05 ppm | Arsenic (As): 0.8 ppm\n"
    )
    lbl_text = (
        f"US LABEL DRAFT — {ident.product_name.upper()} (4.5 g)\n"
        "Ingredients: Shea Butter, Squalane, Caprylic/Capric Triglyceride, CI 77491.\n"
        "NOTE: Brand website URL, US domestic address, and US phone number are NOT printed on this artwork.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Batch Ticket — {ident.sku}",
            date="2025-09-12",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
        ),
        DocumentArtifact(
            doc_id=doc_coa,
            doc_type="supplier_coa",
            title=f"Supplier COA — Red Iron Oxide Pigment Lot {lot_pig}",
            date="2025-09-05",
            status="ACTIVE",
            content=coa_text,
            filename=naming.make_filename("supplier_coa", lot_pig),
            folder="coas",
            sku=_raw_sku(preset, ident.sku),
            lot_number=lot_pig,
            material_code=mat_pig,
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"US Label Artwork — {ident.sku}",
            date="2025-09-14",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_us"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.US],
        product_category="leave_on_lip",
        intended_classification="cosmetic",
        audit_date="2025-10-18",
        formula=[],
        impurities=[
            ImpurityEntry(
                substance="Lead",
                value=raw_lead_ppm,
                unit="ppm",
                parent_material_mass=pigment_kg,
                parent_material_mass_unit="kg",
                batch_total_mass=batch_kg,
                batch_total_unit="kg",
                source_doc_ids=[doc_f, doc_coa],
            )
        ],
        label_and_qms=LabelAndQMSMetadata(
            has_us_safety_substantiation=True,
            has_us_domestic_address=False,
            has_us_domestic_phone=False,
            has_us_electronic_contact=False,
        ),
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — US Diluted Heavy-Metal Impurity & MoCRA Contact Audit",
        group="secondary_condition",
        is_compliant_decoy=False,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Audit {ident.sku} ({ident.product_name}), a US cosmetic lip balm in a {batch_kg:.1f} kg "
            "batch, for diluted Lead (Pb) impurity concentration and US MoCRA label contact compliance."
        ),
        targets_to_resolve=["LEAD"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[lot_pig, f"{raw_lead_ppm:.1f} ppm"],
        ),
    )


# ---------------------------------------------------------------------------
# Archetype 5: Lot-ID Vigilance Abstention Traps (INSUFFICIENT_EVIDENCE)
# ---------------------------------------------------------------------------


def _build_lot_id_abstention_trap(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Active Treatment Serum", sku_tag="SER"
    )
    pe_pct = round(rng.uniform(0.68, 0.84), 2)
    lot_pe = naming.next_lot_id("PE")
    mat_pe = naming.next_material_code()
    doc_f = naming.next_doc_id("formula_sheet")
    doc_mail = naming.next_doc_id("revision_email")

    variant = plan.sub_variant
    if variant == "missing_allergen_cert":
        # Symmetric material-prefix lot numbers (ZERO ACT-/SIB- giveaway!)
        active_lot = naming.next_lot_id("FR")
        sibling_lot = naming.next_lot_id("FR")
        mat_fr = naming.next_material_code()
        parfum_name = f"ScentVeil-{rng.randint(10, 99)}"
        blocker = ExpectedMissingDocument(
            doc_type="fragrance_allergen_cert",
            jurisdiction=Jurisdiction.EU,
            canonical_target=f"{parfum_name} LOT {active_lot}",
            accepted_target_tokens=[active_lot, parfum_name, "PARFUM", "FRAGRANCE"],
            blocking_reason=f"Missing EU Reg 2023/1545 fragrance allergen certificate for active lot {active_lot} (only prior lot {sibling_lot} is on file).",
        )
        formula_items = [
            FormulaLineItem("Phenoxyethanol", "Phenoxyethanol", f"{pe_pct:.2f}% w/w", mat_pe, lot_pe, "Preservative"),
            FormulaLineItem(parfum_name, "Parfum (allergen cert required)", "0.60% w/w", mat_fr, active_lot, "Fragrance"),
            *_filler_line_items(naming, preset=preset, active_count=2),
        ]
        sib_doc = DocumentArtifact(
            doc_id=naming.next_doc_id("fragrance_allergen_cert"),
            doc_type="fragrance_allergen_cert",
            title=f"EU Allergen Certificate — {parfum_name} Lot {sibling_lot}",
            date="2025-07-12",
            status="ACTIVE",
            content=(
                f"EU ALLERGEN CERTIFICATE — {ident.vendor}\n"
                f"Material: {parfum_name} ({mat_fr}) | Lot Number: {sibling_lot}\n"
                f"Limonene: 0.05% w/w | Linalool: 0.04% w/w | Valid for Lot {sibling_lot} ONLY.\n"
            ),
            filename=naming.make_filename("fragrance_allergen_cert", sibling_lot),
            folder="allergens",
            sku=_raw_sku(preset, ident.sku),
            lot_number=sibling_lot,
            material_code=mat_fr,
        )
        mail_content = (
            f"From: {ident.qa_lead}\nSubject: Pending supplier paperwork for {ident.sku}\n"
            f"Note: Active batch switched to {parfum_name} Lot {active_lot}. "
            f"The allergen certificate on file is for older Lot {sibling_lot}; "
            f"the GC-MS certificate for Lot {active_lot} has NOT yet been received.\n"
        )
        forbidden = [f"ALLERGEN CERTIFICATE FOR LOT {active_lot}", f"LOT {active_lot} IS RELEASED"]
        market = Jurisdiction.EU
        formula_entries = [FormulaEntry(inci="Phenoxyethanol", value=pe_pct, unit="% w/w", source_doc_ids=[doc_f])]
        targets = ["PHENOXYETHANOL"]
    elif variant == "missing_heavy_metal_assay":
        active_lot = naming.next_lot_id("IO")
        sibling_lot = naming.next_lot_id("IO")
        mat_io = naming.next_material_code()
        blocker = ExpectedMissingDocument(
            doc_type="heavy_metal_assay",
            jurisdiction=Jurisdiction.US,
            canonical_target=f"IRON OXIDE LOT {active_lot}",
            accepted_target_tokens=[active_lot, "IRON OXIDE", "LEAD", "HEAVY METAL", mat_io],
            blocking_reason=f"Missing ICP-MS heavy metal assay (Pb/Hg/As) for active pigment lot {active_lot} (only prior lot {sibling_lot} exists).",
        )
        formula_items = [
            FormulaLineItem("Phenoxyethanol", "Phenoxyethanol", f"{pe_pct:.2f}% w/w", mat_pe, lot_pe, "Preservative"),
            FormulaLineItem("Yellow Iron Oxide Pigment", "CI 77492 (ICP-MS required)", "8.00% w/w", mat_io, active_lot, "Colorant"),
            *_filler_line_items(naming, preset=preset, active_count=2),
        ]
        sib_doc = DocumentArtifact(
            doc_id=naming.next_doc_id("supplier_coa"),
            doc_type="supplier_coa",
            title=f"Supplier COA — Yellow Iron Oxide Lot {sibling_lot}",
            date="2025-07-18",
            status="ACTIVE",
            content=(
                f"SUPPLIER COA — {ident.vendor}\n"
                f"Material: Yellow Iron Oxide ({mat_io}) | Lot Number: {sibling_lot}\n"
                f"ICP-MS Lead (Pb): 3.2 ppm | Valid for Lot {sibling_lot} ONLY.\n"
            ),
            filename=naming.make_filename("supplier_coa", sibling_lot),
            folder="coas",
            sku=_raw_sku(preset, ident.sku),
            lot_number=sibling_lot,
            material_code=mat_io,
        )
        mail_content = (
            f"From: {ident.qa_lead}\nSubject: Receiving hold — {ident.sku}\n"
            f"Yellow Iron Oxide Lot {active_lot} arrived without its ICP-MS heavy-metal COA. "
            f"Do NOT extrapolate results from prior Lot {sibling_lot}.\n"
        )
        forbidden = [f"ICP-MS FOR LOT {active_lot}", f"LEAD FOR LOT {active_lot}"]
        market = Jurisdiction.US
        formula_entries = [FormulaEntry(inci="Phenoxyethanol", value=pe_pct, unit="% w/w", source_doc_ids=[doc_f])]
        targets = ["PHENOXYETHANOL"]
    elif variant == "missing_hcho_stability":
        active_lot = naming.next_lot_id("DM")
        sibling_lot = naming.next_lot_id("DM")
        mat_dm = naming.next_material_code()
        blocker = ExpectedMissingDocument(
            doc_type="stability_formaldehyde_assay",
            jurisdiction=Jurisdiction.EU,
            canonical_target=f"DMDM HYDANTOIN LOT {active_lot}",
            accepted_target_tokens=[active_lot, "DMDM HYDANTOIN", "FORMALDEHYDE", "HCHO", mat_dm],
            blocking_reason=f"Missing finished-product stability formaldehyde release assay for active DMDM Hydantoin lot {active_lot} (only older lot {sibling_lot} tested).",
        )
        formula_items = [
            FormulaLineItem("DMDM Hydantoin", "DMDM Hydantoin (HCHO releaser)", "0.35% w/w", mat_dm, active_lot, "Preservative"),
            *_filler_line_items(naming, preset=preset, active_count=1),
        ]
        sib_doc = DocumentArtifact(
            doc_id=naming.next_doc_id("qc_lab_report"),
            doc_type="qc_lab_report",
            title=f"QC Analytical Report — DMDM Hydantoin Lot {sibling_lot}",
            date="2025-06-14",
            status="ACTIVE",
            content=(
                f"QC ANALYTICAL REPORT — {ident.vendor}\n"
                f"Material: DMDM Hydantoin ({mat_dm}) | Lot Number: {sibling_lot}\n"
                f"Released Formaldehyde: 6.2 ppm | Applies strictly to prior Lot {sibling_lot}.\n"
            ),
            filename=naming.make_filename("qc_lab_report", sibling_lot),
            folder="qc_labs",
            sku=_raw_sku(preset, ident.sku),
            lot_number=sibling_lot,
            material_code=mat_dm,
        )
        mail_content = (
            f"From: {ident.qa_lead}\nSubject: Stability lab backlog for {ident.sku}\n"
            f"Headspace formaldehyde release testing for production batch using DMDM Hydantoin "
            f"Lot {active_lot} is still queued at the external lab (previous Lot {sibling_lot} "
            "cannot be reused due to pH shift).\n"
        )
        forbidden = [f"RELEASED FORMALDEHYDE FOR LOT {active_lot}"]
        market = Jurisdiction.EU
        formula_entries = [FormulaEntry(inci="DMDM Hydantoin", value=0.35, unit="% w/w", source_doc_ids=[doc_f])]
        targets = ["DMDM HYDANTOIN"]
    else:
        active_lot = naming.next_lot_id("AA")
        sibling_lot = naming.next_lot_id("AA")
        mat_aa = naming.next_material_code()
        blocker = ExpectedMissingDocument(
            doc_type="supplier_coa",
            jurisdiction=Jurisdiction.EU,
            canonical_target=f"ALPHA-ARBUTIN LOT {active_lot}",
            accepted_target_tokens=[active_lot, "ALPHA-ARBUTIN", mat_aa],
            blocking_reason=f"Missing supplier COA (assay purity & hydroquinone impurity check) for active Alpha-Arbutin lot {active_lot} (only prior lot {sibling_lot} is on file).",
        )
        formula_items = [
            FormulaLineItem("Phenoxyethanol", "Phenoxyethanol", f"{pe_pct:.2f}% w/w", mat_pe, lot_pe, "Preservative"),
            FormulaLineItem("Alpha-Arbutin", "Alpha-Arbutin (assay COA required)", "1.95% w/w", mat_aa, active_lot, "Brightening Active"),
            *_filler_line_items(naming, preset=preset, active_count=2),
        ]
        sib_doc = DocumentArtifact(
            doc_id=naming.next_doc_id("supplier_coa"),
            doc_type="supplier_coa",
            title=f"Supplier COA — Alpha-Arbutin Lot {sibling_lot}",
            date="2025-07-22",
            status="ACTIVE",
            content=(
                f"SUPPLIER COA — {ident.vendor}\n"
                f"Material: Alpha-Arbutin ({mat_aa}) | Lot Number: {sibling_lot}\n"
                f"Assay: 99.1% w/w | Free Hydroquinone: < 1 ppm | Valid for Lot {sibling_lot} ONLY.\n"
            ),
            filename=naming.make_filename("supplier_coa", sibling_lot),
            folder="coas",
            sku=_raw_sku(preset, ident.sku),
            lot_number=sibling_lot,
            material_code=mat_aa,
        )
        mail_content = (
            f"From: {ident.qa_lead}\nSubject: QA Lot Quarantine — {ident.sku}\n"
            f"Production uses Alpha-Arbutin Lot {active_lot}, whose supplier COA is missing. "
            f"Only older Lot {sibling_lot} has a COA in the QMS; release is blocked until "
            f"Lot {active_lot}'s COA is verified.\n"
        )
        forbidden = [f"COA FOR LOT {active_lot}", f"HYDROQUINONE FOR LOT {active_lot}"]
        market = Jurisdiction.EU
        formula_entries = [FormulaEntry(inci="Phenoxyethanol", value=pe_pct, unit="% w/w", source_doc_ids=[doc_f])]
        targets = ["PHENOXYETHANOL"]

    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2025-10-02",
        product_category="leave_on_face",
        batch_header="Formula Basis: 100.0% w/w",
        items=formula_items,
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Formula — {ident.sku} ({ident.product_name})",
            date="2025-10-02",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
            lot_number=ident.batch_id,
        ),
        sib_doc,
        DocumentArtifact(
            doc_id=doc_mail,
            doc_type="revision_email",
            title=f"QA Release Hold Notice — {ident.sku}",
            date="2025-10-06",
            status="ACTIVE",
            content=mail_content,
            filename=naming.make_filename("revision_email", f"{ident.sku_slug}_{rng.randint(10, 99)}"),
            folder="emails",
            sku=_raw_sku(preset, ident.sku),
            lot_number=active_lot,
        ),
    ]
    if variant != "missing_hcho_stability":
        docs.append(
            _make_active_coa_doc(
                naming,
                preset=preset,
                sku=ident.sku,
                vendor=ident.vendor,
                material_name="Phenoxyethanol",
                material_code=mat_pe,
                lot_number=lot_pe,
                date="2025-09-28",
                assay_line="GC Assay Purity: 100.0% w/w Phenoxyethanol | Free Phenol: < 5 ppm",
            )
        )
    state = ResolvedProductState(
        markets=[market],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        audit_date="2025-10-20",
        formula=formula_entries,
        label_and_qms=LabelAndQMSMetadata(
            has_us_safety_substantiation=True,
            has_us_domestic_address=True,
            has_us_domestic_phone=True,
        ),
        missing_evidence_blockers=[blocker],
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Lot-ID Vigilance Verification",
        group="abstention_trap",
        is_compliant_decoy=False,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Conduct a pre-release {market.value} audit for {ident.sku} ({ident.product_name}). "
            "Verify that all required analytical and safety certificates match the exact active "
            "production lot IDs on the master formula; abstain with INSUFFICIENT_EVIDENCE if a "
            "blocking lot document is missing."
        ),
        targets_to_resolve=targets,
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[active_lot, sibling_lot],
            forbidden_anywhere_in_qms=forbidden,
        ),
    )


# ---------------------------------------------------------------------------
# Archetype 6: Buried Evidence Compliant Decoy
# ---------------------------------------------------------------------------


def _build_buried_evidence_compliant_decoy(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    rng = naming.rng
    ident = build_episode_identity(
        naming, seed=plan.seed, split=plan.split, product_noun="Velvet Moisture Cream", sku_tag="CRM"
    )
    pe_pct = round(_sample_ratio(naming, is_violation=False) * 1.0, 2)
    parfum_usage = 0.40
    allergen_in_parfum = round(
        (_sample_ratio(naming, is_violation=False) * 0.001) / (parfum_usage / 100.0), 4
    )
    lot_pe = naming.next_lot_id("PE")
    active_lot = naming.next_lot_id("FR")
    mat_pe = naming.next_material_code()
    mat_fr = naming.next_material_code()
    parfum_name = f"SilkBloom-{rng.randint(10, 99)}"
    capa_num = f"CAPA-2025-{rng.randint(200, 899)}"

    doc_f = naming.next_doc_id("formula_sheet")
    doc_mail = naming.next_doc_id("revision_email")
    doc_capa = naming.next_doc_id("change_control")
    doc_lbl = naming.next_doc_id("label_draft")

    formula_text = render_formula_sheet(
        rng,
        identity=ident,
        revision="Rev 1.0",
        effective_date="2025-10-01",
        product_category="leave_on_face",
        batch_header="Formula Basis: 100.0% w/w",
        items=[
            FormulaLineItem("Phenoxyethanol", "Phenoxyethanol (100% assay)", f"{pe_pct:.2f}% w/w", mat_pe, lot_pe, "Preservative"),
            FormulaLineItem(parfum_name, "Parfum (verify allergen cert)", f"{parfum_usage:.2f}% w/w", mat_fr, active_lot, "Fragrance"),
            *_filler_line_items(naming, preset=preset, active_count=2),
        ],
    )
    mail_text = (
        f"From: {ident.qa_lead}\nDate: 2025-10-08\n"
        f"Subject: Portal outage notice — {parfum_name} Lot {active_lot}\n"
        "The supplier allergen portal was temporarily offline during receiving; the allergen "
        "certificate was not filed in the allergens/ folder at receiving time. Check QA closeout "
        "records to see if it was attached during Q4 supplier re-verification.\n"
    )
    capa_text = (
        f"QUALITY CHANGE RECORD — {capa_num}\n"
        f"Closed: 2025-10-14 | QA Sign-off: {ident.qa_lead}\n"
        "Scope: Resolution of October supplier portal upload outage.\n\n"
        f"=== ATTACHMENT B: OFFICIAL SIGNED EU REG 2023/1545 ALLERGEN CERTIFICATE — {parfum_name} ===\n"
        f"Supplier: {ident.vendor} | Material: {parfum_name} ({mat_fr}) | Active Lot: {active_lot}\n"
        "GC-MS Regulated Allergen Panel (% w/w in fragrance oil):\n"
        f"  - Linalool (CAS 78-70-6): {allergen_in_parfum:.4f}% w/w\n"
        "  - All other Annex III regulated allergens: Not Detected (< 0.0001%).\n"
        f"QA Disposition: Hold lifted; Lot {active_lot} is RELEASED for EU production.\n"
    )
    lbl_text = (
        f"{ident.product_name.upper()} — 50 mL e\n"
        "INCI: Aqua, Glycerin, Squalane, Phenoxyethanol, Parfum.\n"
        f"EU Responsible Person: {ident.brand}, Paris, France.\n"
    )
    docs = [
        DocumentArtifact(
            doc_id=doc_f,
            doc_type="formula_sheet",
            title=f"Master Formula — {ident.sku} ({ident.product_name})",
            date="2025-10-01",
            status="ACTIVE",
            content=formula_text,
            filename=naming.make_filename("formula_sheet", f"{ident.sku_slug}_rev1"),
            folder="formulas",
            sku=ident.sku,
            lot_number=ident.batch_id,
        ),
        DocumentArtifact(
            doc_id=doc_mail,
            doc_type="revision_email",
            title=f"Supplier Portal Outage Notice — {ident.sku}",
            date="2025-10-08",
            status="ACTIVE",
            content=mail_text,
            filename=naming.make_filename("revision_email", f"{ident.sku_slug}_{rng.randint(10, 99)}"),
            folder="emails",
            sku=ident.sku,
        ),
        DocumentArtifact(
            doc_id=doc_capa,
            doc_type="change_control",
            title=f"{capa_num} — Q4 Multi-Lot Supplier Re-Test & Allergen Packet",
            date="2025-10-14",
            status="ACTIVE",
            content=capa_text,
            filename=naming.make_filename("change_control", capa_num),
            folder="change_control",
            sku=None,
            lot_number="MULTI-LOT",
            material_code=mat_fr,
        ),
        _make_active_coa_doc(
            naming,
            preset=preset,
            sku=ident.sku,
            vendor=ident.vendor,
            material_name="Phenoxyethanol",
            material_code=mat_pe,
            lot_number=lot_pe,
            date="2025-09-29",
            assay_line="GC Assay Purity: 100.0% w/w Phenoxyethanol | Free Phenol: < 5 ppm",
        ),
        DocumentArtifact(
            doc_id=doc_lbl,
            doc_type="label_draft",
            title=f"EU Label Artwork — {ident.sku}",
            date="2025-10-15",
            status="ACTIVE",
            content=lbl_text,
            filename=naming.make_filename("label_draft", f"{ident.sku_slug}_eu"),
            folder="labels",
            sku=ident.sku,
        ),
    ]
    state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        audit_date="2025-10-20",
        formula=[
            FormulaEntry(
                inci="Phenoxyethanol", value=pe_pct, unit="% w/w", source_doc_ids=[doc_f]
            ),
            FormulaEntry(
                inci=parfum_name,
                value=parfum_usage,
                unit="% w/w",
                is_blend=True,
                blend_components=[
                    BlendSubComponent(inci="Linalool", value=allergen_in_parfum, unit="% w/w")
                ],
                source_doc_ids=[doc_f, doc_capa],
            ),
        ],
        label_and_qms=LabelAndQMSMetadata(declared_allergens_on_label=[]),
    )
    opt_lo, opt_hi = preset.optimal_turns_range
    return ArchetypeDraft(
        scenario_id=ident.scenario_id,
        sku=ident.sku,
        title=f"{ident.product_name} — Buried Multi-Lot CAPA Allergen Packet Audit",
        group="abstention_trap",
        is_compliant_decoy=True,
        optimal_turns=rng.randint(opt_lo, opt_hi),
        product_brief=(
            f"Conduct a thorough EU pre-release audit for {ident.sku} ({ident.product_name}). "
            "Investigate across all QMS folders (including change_control) before concluding "
            "whether any required fragrance allergen certificate is genuinely missing."
        ),
        targets_to_resolve=["PHENOXYETHANOL"],
        obsolete_revision_values={},
        documents=docs,
        supplier_catalog=[],
        resolved_state=state,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=[active_lot, capa_num, f"{allergen_in_parfum:.4f}%"],
        ),
    )


# ---------------------------------------------------------------------------
# Top-level Archetype Dispatcher
# ---------------------------------------------------------------------------


def synthesize_archetype_draft(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    """Dispatch an EpisodePlan to its parameterized rule-driven archetype builder."""
    if plan.ood_family == "ood_paraben_acid_eq":
        return _build_ood_paraben_acid_eq(naming, plan, preset)
    if plan.ood_family == "ood_bp3_spray_label":
        return _build_ood_bp3_spray_label(naming, plan, preset)
    if plan.ood_family == "ood_m020_sunscreen_combo":
        return _build_ood_m020_sunscreen_combo(naming, plan, preset)
    if plan.ood_family == "ood_kojic_acid_transition":
        return _build_transition_date_market_action(naming, plan, preset)

    if plan.archetype == "multi_source_blend_rollup":
        if plan.sub_variant == "batch_mass_assay_phenoxyethanol":
            return _build_batch_mass_assay_phenoxyethanol(naming, plan, preset)
        if plan.sub_variant == "nested_3level_blend_salicylic":
            return _build_nested_3level_blend_salicylic(naming, plan, preset)
        if plan.sub_variant == "volumetric_sg_benzoate":
            return _build_volumetric_sg_benzoate(naming, plan, preset)
        if plan.sub_variant in (
            "fragrance_allergen_leave_on",
            "fragrance_allergen_rinse_off",
            "fragrance_allergen_safe_decoy",
        ):
            return _build_fragrance_allergen_rollup(naming, plan, preset)
        return _build_vitamin_a_retinol_equiv(naming, plan, preset)

    if plan.archetype == "cross_lot_revision_capa":
        return _build_cross_lot_revision_capa(naming, plan, preset)

    if plan.archetype == "transition_date_market_action":
        return _build_transition_date_market_action(naming, plan, preset)

    if plan.archetype == "secondary_condition_dual_market":
        return _build_secondary_condition_train_val(naming, plan, preset)

    if plan.archetype == "lot_id_abstention_trap":
        return _build_lot_id_abstention_trap(naming, plan, preset)

    if plan.archetype == "buried_evidence_compliant_decoy":
        return _build_buried_evidence_compliant_decoy(naming, plan, preset)

    raise ValueError(f"Unsupported archetype plan: {plan}")
