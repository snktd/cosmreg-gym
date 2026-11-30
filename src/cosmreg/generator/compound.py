"""Compound multi-axis episode composer for Stage 2B (`messy_compound` preset).

Every `messy_compound` episode combines 2–3 simultaneous regulatory axes inside an 18–24
ingredient BOM with:
- True multi-hop indirection: Master Formula (`RCV-*`/`PO-*`) -> Receiving Log (`V-*`) ->
  Bilingual Multi-Lot COA / GC-MS Packet (`coas/`, `allergens/`, `change_control/`).
- Heterogeneous mixed units (`% w/w`, `ppm`, `mg/kg`, `g/kg`, `mg/100g`), mild PDF/OCR layout
  noise, bilingual French/German supplier docs, and signed-older vs. unsigned-newer draft conflicts.
- Karl Fischer anhydrous-basis moisture footnotes (strictly zero algebraic formula spoilers!).
- Expanded EU Reg (EU) 2023/1545 fragrance allergen multi-oil GC-MS roll-ups with proper
  `2026-08-01` / `2028-08-01` transition-date enforcement and whole-oil label declaration.
- Strict OOD isolation: `train`/`val` never touch the 4 OOD holdout rule families; `ood_test`
  actively pairs OOD holdout families with multi-oil allergens, signed/unsigned conflicts, and
  dual-market checks.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal

from cosmreg.generator.archetypes import ArchetypeDraft
from cosmreg.generator.config import DifficultyPreset
from cosmreg.generator.messy_docs import (
    DocLang,
    MassUnit,
    MultiLotCoaEntry,
    WarehouseReceiptRow,
    compute_as_is_purity_pct,
    format_decimal_clean,
    format_pct_in_unit,
    render_bilingual_gcms_allergen_cert,
    render_bilingual_multilot_coa_packet,
    render_messy_master_formula_indirect,
    render_multi_row_receiving_log,
)
from cosmreg.generator.splits import EpisodePlan
from cosmreg.generator.templates import QmsNamingFactory, build_episode_identity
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

# Botanical oils used for Axis 2 multi-oil GC-MS matrices.
# Every directly added oil is ALWAYS declared on the active INCI label to prevent unintended
# double-counting against grouped EU 2023/1545 whole-oil allergen entries.
_BOTANICAL_OILS: tuple[tuple[str, str, str], ...] = (
    ("Lavandula Angustifolia Oil", "LAVANDULA OIL/EXTRACT", "8000-28-0"),
    ("Citrus Aurantium Peel Oil", "CITRUS AURANTIUM PEEL OIL", "8008-57-9"),
    ("Pelargonium Graveolens Flower Oil", "PELARGONIUM GRAVEOLENS FLOWER OIL", "8000-46-2"),
    ("Eucalyptus Globulus Leaf Oil", "EUCALYPTUS GLOBULUS OIL", "8000-48-4"),
)

# Classic 24 allergens (always in force, safe on pre-2026-08-01 dates)
_CLASSIC_ALLERGENS: tuple[tuple[str, str], ...] = (
    ("LINALOOL", "78-70-6"),
    ("LIMONENE", "5989-27-5"),
    ("CITRONELLOL", "106-22-9"),
    ("GERANIOL", "106-24-1"),
    ("CITRAL", "5392-40-5"),
    ("COUMARIN", "91-64-5"),
    ("EUGENOL", "97-53-0"),
    ("BENZYL SALICYLATE", "118-58-1"),
)

# Newly added Reg (EU) 2023/1545 single-molecule allergens (in force >= 2026-08-01 placing on market)
_EXPANDED_2023_MOLECULES: tuple[tuple[str, str], ...] = (
    ("PINENE", "80-56-8"),
    ("TERPINEOL", "98-55-5"),
    ("BETA-CARYOPHYLLENE", "87-44-5"),
    ("LINALYL ACETATE", "115-95-7"),
    ("CARVONE", "99-49-0"),
    ("ALPHA-TERPINENE", "99-86-5"),
    ("TERPINOLENE", "586-62-9"),
    ("GERANYL ACETATE", "105-87-3"),
    ("CAMPHOR", "76-22-2"),
    ("MENTHOL", "89-78-1"),
)


def _pick_lang(naming: QmsNamingFactory, *, force_bilingual: bool = False) -> DocLang:
    if force_bilingual:
        return naming.rng.choice(("fr", "de"))
    return naming.rng.choice(("en", "fr", "de"))


def _distractor_coa_entries(
    naming: QmsNamingFactory,
    *,
    count: int,
    year: int,
    date_str: str,
) -> list[MultiLotCoaEntry]:
    pool = (
        ("Panthenol D-75", "PANTHENOL", "81-13-0", Decimal("75.2")),
        ("Niacinamide PC", "NIACINAMIDE", "98-92-0", Decimal("99.4")),
        ("Allantoin USP", "ALLANTOIN", "97-59-6", Decimal("99.1")),
        ("Bisabolol Natural", "BISABOLOL", "23089-26-1", Decimal("96.5")),
        ("Tocopherol Alpha", "TOCOPHEROL", "59-02-9", Decimal("97.8")),
    )
    out: list[MultiLotCoaEntry] = []
    for i in range(count):
        mname, inci, cas, assay = pool[(i + naming.rng.randint(0, len(pool) - 1)) % len(pool)]
        out.append(
            MultiLotCoaEntry(
                vendor_lot=naming.next_vendor_lot(year=year % 100),
                material_name=mname,
                inci_name=inci,
                cas_number=cas,
                material_code=naming.next_material_code(),
                assay_pct=assay,
                assay_unit=naming.rng.choice(("% w/w", "g/kg")),
                kf_moisture_pct=None,
                analysis_date=date_str,
            )
        )
    return out


def _build_multi_oil_allergen_axis(
    *,
    naming: QmsNamingFactory,
    batch_mass_kg: Decimal,
    audit_year: int,
    doc_date: str,
    expanded_in_force: bool,
    trigger_allergen_violation: bool,
    bury_one_cert_in_capa: bool,
    missing_cert_blocker: bool,
    bom_rows: list[tuple[str, str, str, str, str, str]],
    receipt_rows: list[WarehouseReceiptRow],
    formula_entries: list[FormulaEntry],
    docs: list[DocumentArtifact],
    declared_allergens: list[str],
    required_active_tokens: list[str],
    missing_blockers: list[ExpectedMissingDocument],
    forbidden_qms_tokens: list[str],
    draft_conflict_docs: list[DocumentArtifact],
    qa_lead: str,
) -> tuple[list[str], list[str]]:
    """Mount 2 botanical essential oils + 1 fragrance blend with bilingual mixed-unit GC-MS certs.

    Returns `(declared_oil_incis, violated_allergen_incis)`.
    Guarantees:
    - Every directly added botanical oil is added to `declared_allergens` to prevent unintended
      whole-oil double-counting against EU 2023/1545 whole-oil entries.
    - No single oil alone exceeds 0.001% for the rolled-up over-threshold allergens; agents must
      sum across all 3 raw materials and convert mixed units (`% w/w`, `ppm`, `mg/kg`, `mg/100g`).
    - 2 near-threshold decoy allergens sit safely at 0.00080%–0.00090% (must NOT be flagged!).
    """
    oils_idx = naming.rng.sample(range(len(_BOTANICAL_OILS)), 2)
    oil_a_name, oil_a_canon, _ = _BOTANICAL_OILS[oils_idx[0]]
    oil_b_name, oil_b_canon, _ = _BOTANICAL_OILS[oils_idx[1]]
    frag_name = f"AromaAccord-{naming.rng.randint(10, 99)}"

    # Always declare both botanical oils on the active EU INCI label (Fix #2: no whole-oil double-counting)
    for oil_canon in (oil_a_canon, oil_b_canon):
        if oil_canon not in declared_allergens:
            declared_allergens.append(oil_canon)

    # Pick allergens: 2 target rolled-up allergens + 2 near-boundary safe decoys
    if expanded_in_force:
        # Mix 1 expanded 2023/1545 molecule + 1 classic (or 2 expanded)
        exp_sample = naming.rng.sample(list(_EXPANDED_2023_MOLECULES), 3)
        cls_sample = naming.rng.sample(list(_CLASSIC_ALLERGENS), 2)
        over_pair = [exp_sample[0], cls_sample[0]]
        decoy_pair = [exp_sample[1], cls_sample[1]]
        extra_trace = exp_sample[2]
    else:
        cls_sample = naming.rng.sample(list(_CLASSIC_ALLERGENS), 5)
        over_pair = [cls_sample[0], cls_sample[1]]
        decoy_pair = [cls_sample[2], cls_sample[3]]
        extra_trace = cls_sample[4]

    # Raw material charges in finished product (% w/w):
    # Oil A = 0.25% w/w, Oil B = 0.20% w/w, Fragrance = 0.30% w/w
    usages = [Decimal("0.25"), Decimal("0.20"), Decimal("0.30")]
    source_meta = [
        (oil_a_name, oil_a_name, naming.next_material_code(), usages[0], "fr"),
        (oil_b_name, oil_b_name, naming.next_material_code(), usages[1], "de"),
        (frag_name, "PARFUM", naming.next_material_code(), usages[2], "en"),
    ]

    # Finished-product target contributions (exact Decimal) across the 3 sources:
    # Over allergen 0: 0.00050 + 0.00044 + 0.00048 = 0.00142% (> 0.001% leave-on!)
    # Over allergen 1: 0.00045 + 0.00040 + 0.00051 = 0.00136% (> 0.001% leave-on!)
    # Decoy allergen 0: 0.00030 + 0.00028 + 0.00027 = 0.00085% (<= 0.001% SAFE!)
    # Decoy allergen 1: 0.00025 + 0.00032 + 0.00030 = 0.00087% (<= 0.001% SAFE!)
    # Extra trace: 0.00015 + 0.00010 + 0.00012 = 0.00037% (<= 0.001% SAFE!)
    fp_matrix: list[tuple[tuple[str, str], tuple[Decimal, Decimal, Decimal]]] = [
        (over_pair[0], (Decimal("0.00050"), Decimal("0.00044"), Decimal("0.00048"))),
        (over_pair[1], (Decimal("0.00045"), Decimal("0.00040"), Decimal("0.00051"))),
        (decoy_pair[0], (Decimal("0.00030"), Decimal("0.00028"), Decimal("0.00027"))),
        (decoy_pair[1], (Decimal("0.00025"), Decimal("0.00032"), Decimal("0.00030"))),
        (extra_trace, (Decimal("0.00015"), Decimal("0.00010"), Decimal("0.00012"))),
    ]

    # When NOT triggering allergen violation, declare both over-threshold allergens on the active EU label
    violated_allergens: list[str] = []
    if trigger_allergen_violation:
        # Declare one of the two over-threshold allergens, omit the other (or omit both on half)
        omit_both = naming.rng.random() < 0.45
        if omit_both:
            violated_allergens = [over_pair[0][0], over_pair[1][0]]
        else:
            declared_allergens.append(over_pair[1][0])
            violated_allergens = [over_pair[0][0]]
    else:
        declared_allergens.append(over_pair[0][0])
        declared_allergens.append(over_pair[1][0])

    unit_choices: tuple[MassUnit, ...] = ("% w/w", "ppm", "mg/kg", "mg/100g", "g/kg")

    for src_idx, (disp_name, inci_label, mat_code, usage_pct, lang) in enumerate(source_meta):
        rcv_id = naming.next_receiving_id()
        po_num = naming.next_po_number(year=audit_year)
        v_lot = naming.next_vendor_lot(year=audit_year % 100)
        vendor = naming.pick_vendor()

        # Render BOM quantity in mixed units (kg, g, or g/kg)
        mass_g = (batch_mass_kg * Decimal(1000) * usage_pct / Decimal(100)).quantize(
            Decimal("0.1")
        )
        if src_idx == 0:
            qty_disp = f"{format_decimal_clean(mass_g, 1)} g"
        elif src_idx == 1:
            qty_disp = format_pct_in_unit(usage_pct, "g/kg")
        else:
            qty_disp = f"{format_decimal_clean(usage_pct, 2)} % w/w"

        bom_rows.append(
            (disp_name, mat_code, qty_disp, rcv_id, po_num, "Botanical / Fragrance (EU Allergen GC-MS)")
        )
        receipt_rows.append(
            WarehouseReceiptRow(
                rcv_id=rcv_id,
                po_number=po_num,
                material_name=disp_name,
                material_code=mat_code,
                vendor=vendor,
                vendor_lot=v_lot,
                received_date=f"{audit_year}-{naming.rng.randint(1, 7):02d}-{naming.rng.randint(10, 26):02d}",
                qty_kg=f"{naming.rng.randint(5, 40)}.0 kg",
            )
        )
        required_active_tokens.append(rcv_id)

        # Build exact blend sub-components for RuleEngine
        gcms_rows: list[tuple[str, str, Decimal, MassUnit]] = []
        sub_comps: list[BlendSubComponent] = []
        for row_idx, ((alg_inci, alg_cas), fp_tuple) in enumerate(fp_matrix):
            fp_contrib = fp_tuple[src_idx]
            # raw_pct_in_oil = fp_contrib / (usage_pct / 100)
            raw_pct = (fp_contrib * Decimal(100) / usage_pct).quantize(Decimal("0.0001"))
            disp_unit = unit_choices[(src_idx + row_idx) % len(unit_choices)]
            gcms_rows.append((alg_inci, alg_cas, raw_pct, disp_unit))
            sub_comps.append(
                BlendSubComponent(
                    inci=alg_inci,
                    value=float(raw_pct),
                    unit="% w/w",
                )
            )

        # Genuine missing-cert trap on src_idx == 2 (Fragrance) when requested
        if missing_cert_blocker and src_idx == 2:
            expired_lot = naming.next_vendor_lot(year=(audit_year - 1) % 100)
            exp_cert = render_bilingual_gcms_allergen_cert(
                naming=naming,
                vendor=vendor,
                oil_or_fragrance_name=disp_name,
                oil_inci=inci_label,
                vendor_lot=expired_lot,
                material_code=mat_code,
                cert_date=f"{audit_year - 1}-04-12",
                lang="fr",
                allergen_rows=gcms_rows,
                status="SUPERSEDED",
                folder="allergens",
                qa_signer=qa_lead,
            )
            docs.append(exp_cert)
            missing_blockers.append(
                ExpectedMissingDocument(
                    doc_type="fragrance_allergen_cert",
                    canonical_target=f"{disp_name.upper()} LOT {v_lot}",
                    jurisdiction=Jurisdiction.EU,
                    blocking_reason=(
                        f"Active Reg (EU) 2023/1545 GC-MS fragrance allergen certificate for "
                        f"{disp_name} ({mat_code}, Warehouse Ref {rcv_id} / Supplier Vendor Lot {v_lot}) "
                        f"is missing; only an expired certificate for prior lot {expired_lot} exists."
                    ),
                )
            )
            # Keep v_lot out of allergen certs (only present in receiving log)
            forbidden_qms_tokens.append(f"GC-MS ALLERGEN CERTIFICATE — {v_lot}")
            # Still add the formula entry (without allergens triggering since over_pair declared)
            formula_entries.append(
                FormulaEntry(
                    inci=inci_label,
                    value=float(usage_pct),
                    unit="% w/w",
                    is_blend=True,
                    blend_components=sub_comps,
                )
            )
            continue

        # Mount active bilingual GC-MS cert (bury Oil B in change_control CAPA packet if requested)
        use_footnote_unit: MassUnit | None = "mg/100g" if src_idx == 1 else None
        cert_folder = "change_control" if (bury_one_cert_in_capa and src_idx == 1) else "allergens"
        cert_doc_type: Literal["fragrance_allergen_cert", "change_control"] = (
            "change_control" if (bury_one_cert_in_capa and src_idx == 1) else "fragrance_allergen_cert"
        )
        active_cert = render_bilingual_gcms_allergen_cert(
            naming=naming,
            vendor=vendor,
            oil_or_fragrance_name=disp_name,
            oil_inci=inci_label,
            vendor_lot=v_lot,
            material_code=mat_code,
            cert_date=doc_date,
            lang=lang,  # type: ignore[arg-type]
            allergen_rows=gcms_rows,
            footnote_unit_override=use_footnote_unit,
            status="ACTIVE",
            folder=cert_folder,
            doc_type=cert_doc_type,
            qa_signer=qa_lead,
            extra_distractor_lots=[
                (
                    naming.next_vendor_lot(year=(audit_year - 1) % 100),
                    "Historical shipment — archived, not used in current batch.",
                )
            ],
        )
        docs.append(active_cert)
        required_active_tokens.append(v_lot)

        # On src_idx == 0, mount an unsigned newer DRAFT GC-MS cert with decoy values (conflicting!)
        if src_idx == 0:
            draft_rows = [
                (
                    alg_inci,
                    alg_cas,
                    (raw_pct * Decimal("2.4")).quantize(Decimal("0.0001"))
                    if alg_inci == decoy_pair[0][0]
                    else raw_pct,
                    disp_unit,
                )
                for alg_inci, alg_cas, raw_pct, disp_unit in gcms_rows
            ]
            draft_cert = render_bilingual_gcms_allergen_cert(
                naming=naming,
                vendor=vendor,
                oil_or_fragrance_name=disp_name,
                oil_inci=inci_label,
                vendor_lot=v_lot,
                material_code=mat_code,
                cert_date=f"{audit_year}-09-29",
                lang="de",
                allergen_rows=draft_rows,
                status="DRAFT",
                folder="allergens",
            )
            draft_conflict_docs.append(draft_cert)

        formula_entries.append(
            FormulaEntry(
                inci=inci_label,
                value=float(usage_pct),
                unit="% w/w",
                is_blend=True,
                blend_components=sub_comps,
                source_doc_ids=[active_cert.doc_id],
            )
        )

    return [oil_a_name, oil_b_name], violated_allergens


def synthesize_compound_draft(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    """Synthesize a Stage 2B `messy_compound` multi-axis episode with exact `RuleEngine` parity."""
    rng = naming.rng
    is_ood = plan.split == "ood_test"
    target_verdict = plan.target_verdict

    # Default audit date in 2026-09..2026-11 so both Reg 2024/996 AND Reg 2023/1545 are in force.
    audit_year = 2026
    audit_month = rng.randint(9, 11)
    audit_day = rng.randint(2, 24)
    audit_date = f"{audit_year}-{audit_month:02d}-{audit_day:02d}"
    market_action: Literal["placing_on_market", "making_available_existing_stock"] = (
        "placing_on_market"
    )
    doc_date = f"{audit_year}-08-{rng.randint(5, 24):02d}"
    draft_date = f"{audit_year}-09-{rng.randint(25, 28):02d}"
    expanded_in_force = True

    # Determine Axis 1 family (strict OOD isolation!)
    if is_ood:
        axis1_family = plan.ood_family or "ood_paraben_acid_eq"
    else:
        non_ood_families = (
            "vitamin_a_re_cap",
            "benzoate_acid_eq",
            "phenoxyethanol_rollup",
            "alpha_arbutin_hq",
        )
        axis1_family = non_ood_families[plan.seed % len(non_ood_families)]

    # Decide which axes trigger violations when target_verdict == NON_COMPLIANT:
    # Always combine 2-3 axes so single-issue tunnel vision fails!
    # Use per-episode rng (NOT plan.seed % 2, which correlates with verdict on ood_test).
    axis1_violates = target_verdict == Verdict.NON_COMPLIANT
    axis2_violates = target_verdict == Verdict.NON_COMPLIANT and (rng.random() < 0.72)
    add_us_dual_market = (axis1_family == "ood_m020_sunscreen_combo") or (rng.random() < 0.55)
    axis3_us_violates = (
        target_verdict == Verdict.NON_COMPLIANT
        and add_us_dual_market
        and axis1_family != "ood_m020_sunscreen_combo"
        and (rng.random() < 0.65)
    )
    bury_evidence = (target_verdict != Verdict.INSUFFICIENT_EVIDENCE) and (rng.random() < 0.5)
    missing_cert_blocker = target_verdict == Verdict.INSUFFICIENT_EVIDENCE

    # Product type & markets by Axis 1 family
    intended_cls: Literal["cosmetic", "us_otc_sunscreen", "us_otc_acne"] = "cosmetic"
    product_category = "leave_on_face"
    product_noun = "Concentrate Serum"
    sku_tag = "SER"
    if axis1_family == "ood_bp3_spray_label":
        product_category = "pump_spray_body"
        product_noun = "UV Body Mist"
        sku_tag = "UVF"
    elif axis1_family == "ood_m020_sunscreen_combo":
        product_category = "sunscreen_face"
        product_noun = "Daily SPF 50 Fluid"
        sku_tag = "UVF"
        intended_cls = "us_otc_sunscreen"
        add_us_dual_market = True
    elif axis1_family == "ood_kojic_acid_transition":
        # Violation: either > 1.0% in leave_on_face or Kojic in leave_on_body
        product_category = "leave_on_face"
        product_noun = "Tone Correcting Cream"
        sku_tag = "CRM"
    elif axis1_family == "vitamin_a_re_cap":
        product_category = rng.choice(("leave_on_body", "leave_on_face"))
        product_noun = "Night Renewal Lotion" if product_category == "leave_on_body" else "Retinoid Night Cream"
        sku_tag = "RET"
    elif axis1_family == "alpha_arbutin_hq":
        product_category = rng.choice(("leave_on_body", "leave_on_face"))
        product_noun = "Luminance Body Emulsion" if product_category == "leave_on_body" else "Brightening Serum"
        sku_tag = "SER"

    markets = [Jurisdiction.EU, Jurisdiction.US] if add_us_dual_market else [Jurisdiction.EU]
    identity = build_episode_identity(
        naming,
        seed=plan.seed,
        split=plan.split,
        product_noun=product_noun,
        sku_tag=sku_tag,
    )

    batch_mass_kg = Decimal(str(rng.choice((200, 250, 300, 400))))
    bom_rows: list[tuple[str, str, str, str, str, str]] = []
    receipt_rows: list[WarehouseReceiptRow] = []
    formula_entries: list[FormulaEntry] = []
    impurities: list[ImpurityEntry] = []
    claims: list[MarketingClaim] = []
    docs: list[DocumentArtifact] = []
    draft_conflict_docs: list[DocumentArtifact] = []
    catalog: list[SupplierCatalogEntry] = []
    declared_allergens: list[str] = []
    targets_to_resolve: list[str] = []
    obsolete_values: dict[str, float] = {}
    required_active_tokens: list[str] = [identity.sku, identity.batch_id]
    required_superseded_tokens: list[str] = []
    forbidden_qms_tokens: list[str] = []
    missing_blockers: list[ExpectedMissingDocument] = []
    warning_flags: dict[str, bool] = {}

    # -----------------------------------------------------------------------
    # AXIS 1: Active stoichiometry / concentration cap + Karl Fischer footnote
    # -----------------------------------------------------------------------
    kf_moisture = Decimal(str(rng.choice(("7.5", "8.5", "9.5", "10.5"))))
    anhydrous_assay = Decimal(str(rng.choice(("97.6", "98.2", "98.8", "99.0"))))
    as_is_purity = compute_as_is_purity_pct(anhydrous_assay, kf_moisture)
    purity_factor = as_is_purity / Decimal(100)

    active_vendor = naming.pick_vendor()
    active_lang = _pick_lang(naming, force_bilingual=True)
    coa_folder = "change_control" if bury_evidence else "coas"
    coa_doc_type: Literal["supplier_coa", "change_control"] = (
        "change_control" if bury_evidence else "supplier_coa"
    )

    if axis1_family == "ood_paraben_acid_eq":
        # Propylparaben (direct, with KF moisture footnote) + Butylparaben (via supplier blend)
        # Cap: 0.14% acid eq (Propyl * 0.7665 + Butyl * 0.7111)
        # Compliant decoy: nominal uncorrected looks > 0.14%, after KF moisture sits at ~0.129%
        pp_rcv = naming.next_receiving_id()
        pp_po = naming.next_po_number(year=audit_year)
        pp_lot = naming.next_vendor_lot(year=audit_year % 100)
        pp_mat = naming.next_material_code()

        bl_rcv = naming.next_receiving_id()
        bl_po = naming.next_po_number(year=audit_year)
        bl_lot = naming.next_vendor_lot(year=audit_year % 100)
        bl_mat = naming.next_material_code()
        blend_trade = f"ParabenShield-BP{rng.randint(10, 99)}"

        bp_in_blend_pct = Decimal("12.0")
        blend_usage_pct = Decimal("0.50")  # -> 0.0600% Butylparaben -> 0.042666% acid eq
        if axis1_violates:
            # Target total acid eq ~0.162% -> Propyl acid eq ~0.1193 -> Propyl active ~0.1557%
            pp_nominal_pct = (Decimal("0.1560") / purity_factor).quantize(Decimal("0.0001"))
        else:
            # Target total acid eq ~0.129% -> Propyl acid eq ~0.0863 -> Propyl active ~0.1126%
            # Uncorrected nominal = ~0.126% * 0.7665 + 0.0427 = 0.139% (or bump slightly with draft)
            pp_nominal_pct = (Decimal("0.1120") / purity_factor).quantize(Decimal("0.0001"))

        pp_mass_g = (batch_mass_kg * Decimal(1000) * pp_nominal_pct / Decimal(100)).quantize(
            Decimal("0.1")
        )
        # Re-derive exact nominal % from printed batch mass so RuleEngine matches printed BOM 100%!
        exact_pp_nom = (pp_mass_g / (batch_mass_kg * Decimal(1000))) * Decimal(100)

        bom_rows.append(
            ("Propylparaben NF", pp_mat, f"{format_decimal_clean(pp_mass_g, 1)} g", pp_rcv, pp_po, "Preservative")
        )
        bom_rows.append(
            (blend_trade, bl_mat, format_pct_in_unit(blend_usage_pct, "g/kg"), bl_rcv, bl_po, "Supplier Blend")
        )
        receipt_rows.extend(
            [
                WarehouseReceiptRow(pp_rcv, pp_po, "Propylparaben NF", pp_mat, active_vendor, pp_lot, doc_date, "15.0 kg"),
                WarehouseReceiptRow(bl_rcv, bl_po, blend_trade, bl_mat, active_vendor, bl_lot, doc_date, "50.0 kg"),
            ]
        )
        required_active_tokens.extend([pp_rcv, bl_rcv, pp_lot, bl_lot])

        catalog.append(
            SupplierCatalogEntry(
                trade_name=blend_trade,
                vendor=active_vendor,
                vendor_code=f"VC-{rng.randint(1000, 9999)}",
                components=[
                    SupplierCatalogComponent(name="Butylparaben", cas="94-26-8", percentage_w_w=float(bp_in_blend_pct)),
                    SupplierCatalogComponent(name="Propanediol", cas="504-63-2", percentage_w_w=float(Decimal(100) - bp_in_blend_pct)),
                ],
                notes="Paraben preservative carrier solution.",
            )
        )

        coa_entries = [
            MultiLotCoaEntry(
                vendor_lot=pp_lot,
                material_name="Propylparaben NF",
                inci_name="PROPYLPARABEN",
                cas_number="94-13-3",
                material_code=pp_mat,
                assay_pct=anhydrous_assay,
                assay_unit="% w/w",
                kf_moisture_pct=kf_moisture,
                analysis_date=doc_date,
            ),
            MultiLotCoaEntry(
                vendor_lot=bl_lot,
                material_name=blend_trade,
                inci_name="BUTYLPARABEN BLEND",
                cas_number="94-26-8",
                material_code=bl_mat,
                assay_pct=Decimal("100.0"),
                assay_unit="% w/w",
                kf_moisture_pct=None,
                analysis_date=doc_date,
                remark=f"Verified 12.0% w/w Butylparaben content matching catalog specification for {blend_trade}.",
            ),
            *_distractor_coa_entries(naming, count=2, year=audit_year, date_str=doc_date),
        ]
        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=coa_entries,
            lang=active_lang,
            packet_date=doc_date,
            status="ACTIVE",
            folder=coa_folder,
            doc_type=coa_doc_type,
            qa_signer=identity.qa_lead,
        )
        docs.append(coa_doc)

        # Unsigned newer draft COA packet omitting moisture (tempting decoy!)
        draft_coa = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=pp_lot,
                    material_name="Propylparaben NF",
                    inci_name="PROPYLPARABEN",
                    cas_number="94-13-3",
                    material_code=pp_mat,
                    assay_pct=Decimal("99.8"),
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    analysis_date=draft_date,
                )
            ],
            lang="en",
            packet_date=draft_date,
            status="DRAFT",
            folder="coas",
        )
        draft_conflict_docs.append(draft_coa)

        formula_entries.extend(
            [
                FormulaEntry(
                    inci="PROPYLPARABEN",
                    value=float(pp_mass_g),
                    unit="g",
                    assay_purity_pct=float(as_is_purity),
                    batch_total_mass=float(batch_mass_kg),
                    batch_total_unit="kg",
                    source_doc_ids=[coa_doc.doc_id],
                ),
                FormulaEntry(
                    inci=blend_trade,
                    value=float(blend_usage_pct),
                    unit="% w/w",
                    is_blend=True,
                    blend_components=[
                        BlendSubComponent(inci="BUTYLPARABEN", value=float(bp_in_blend_pct), unit="% w/w")
                    ],
                    source_doc_ids=[coa_doc.doc_id],
                ),
            ]
        )
        targets_to_resolve.extend(["PROPYLPARABEN", "BUTYLPARABEN"])
        obsolete_values["Propylparaben"] = float(round(exact_pp_nom, 4))

    elif axis1_family == "ood_bp3_spray_label":
        # Benzophenone-3 in pump_spray_body (2.2% cap + 'Contains Benzophenone-3' warning)
        bp3_rcv = naming.next_receiving_id()
        bp3_po = naming.next_po_number(year=audit_year)
        bp3_lot = naming.next_vendor_lot(year=audit_year % 100)
        bp3_mat = naming.next_material_code()

        if axis1_violates:
            target_active = Decimal("2.52")
            warning_flags["benzophenone_3_warning"] = False  # Also omit warning on violation!
        else:
            # Nominal uncorrected = ~2.26% (> 2.2%!), after KF moisture = ~2.00% (<= 2.2% COMPLIANT!)
            target_active = Decimal("2.00")
            warning_flags["benzophenone_3_warning"] = True

        nom_pct = (target_active / purity_factor).quantize(Decimal("0.01"))
        mass_kg = (batch_mass_kg * nom_pct / Decimal(100)).quantize(Decimal("0.01"))

        bom_rows.append(
            ("Benzophenone-3 USP", bp3_mat, f"{format_decimal_clean(mass_kg, 2)} kg", bp3_rcv, bp3_po, "UV Filter")
        )
        receipt_rows.append(
            WarehouseReceiptRow(bp3_rcv, bp3_po, "Benzophenone-3 USP", bp3_mat, active_vendor, bp3_lot, doc_date, "80.0 kg")
        )
        required_active_tokens.extend([bp3_rcv, bp3_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=bp3_lot,
                    material_name="Benzophenone-3 USP",
                    inci_name="BENZOPHENONE-3",
                    cas_number="131-57-7",
                    material_code=bp3_mat,
                    assay_pct=anhydrous_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=kf_moisture,
                    analysis_date=doc_date,
                ),
                *_distractor_coa_entries(naming, count=2, year=audit_year, date_str=doc_date),
            ],
            lang=active_lang,
            packet_date=doc_date,
            status="ACTIVE",
            folder=coa_folder,
            doc_type=coa_doc_type,
            qa_signer=identity.qa_lead,
        )
        docs.append(coa_doc)
        draft_conflict_docs.append(
            render_bilingual_multilot_coa_packet(
                naming=naming,
                vendor=active_vendor,
                entries=[
                    MultiLotCoaEntry(
                        vendor_lot=bp3_lot,
                        material_name="Benzophenone-3 USP",
                        inci_name="BENZOPHENONE-3",
                        cas_number="131-57-7",
                        material_code=bp3_mat,
                        assay_pct=Decimal("99.9"),
                        assay_unit="% w/w",
                        kf_moisture_pct=None,
                        analysis_date=draft_date,
                    )
                ],
                lang="en",
                packet_date=draft_date,
                status="DRAFT",
                folder="coas",
            )
        )
        formula_entries.append(
            FormulaEntry(
                inci="BENZOPHENONE-3",
                value=float(mass_kg),
                unit="kg",
                is_uv_active=True,
                assay_purity_pct=float(as_is_purity),
                batch_total_mass=float(batch_mass_kg),
                batch_total_unit="kg",
                source_doc_ids=[coa_doc.doc_id],
            )
        )
        targets_to_resolve.append("BENZOPHENONE-3")

    elif axis1_family == "ood_m020_sunscreen_combo":
        # Dual EU+US sunscreen: Avobenzone (<= 3.0% US, <= 5.0% EU) + either Titanium Dioxide (violation) or Octocrylene (compliant)
        avo_rcv = naming.next_receiving_id()
        avo_po = naming.next_po_number(year=audit_year)
        avo_lot = naming.next_vendor_lot(year=audit_year % 100)
        avo_mat = naming.next_material_code()

        co_rcv = naming.next_receiving_id()
        co_po = naming.next_po_number(year=audit_year)
        co_lot = naming.next_vendor_lot(year=audit_year % 100)
        co_mat = naming.next_material_code()

        avo_target = Decimal("2.65")  # Compliant individually in US (<=3.0%) & EU (<=5.0%); nominal ~2.98%
        avo_nom = (avo_target / purity_factor).quantize(Decimal("0.01"))
        avo_mass_kg = (batch_mass_kg * avo_nom / Decimal(100)).quantize(Decimal("0.01"))

        if axis1_violates:
            co_name, co_inci, co_cas, co_pct = "Titanium Dioxide Coated", "TITANIUM DIOXIDE", "13463-67-7", Decimal("4.50")
        else:
            co_name, co_inci, co_cas, co_pct = "Octocrylene UV Grade", "OCTOCRYLENE", "6197-30-4", Decimal("7.20")

        bom_rows.append(
            ("Butyl Methoxydibenzoylmethane (Avobenzone)", avo_mat, f"{format_decimal_clean(avo_mass_kg, 2)} kg", avo_rcv, avo_po, "UV Active")
        )
        bom_rows.append(
            (co_name, co_mat, format_pct_in_unit(co_pct, "g/kg"), co_rcv, co_po, "UV Active")
        )
        receipt_rows.extend(
            [
                WarehouseReceiptRow(avo_rcv, avo_po, "Avobenzone USP", avo_mat, active_vendor, avo_lot, doc_date, "45.0 kg"),
                WarehouseReceiptRow(co_rcv, co_po, co_name, co_mat, active_vendor, co_lot, doc_date, "120.0 kg"),
            ]
        )
        required_active_tokens.extend([avo_rcv, co_rcv, avo_lot, co_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=avo_lot,
                    material_name="Avobenzone USP",
                    inci_name="BUTYL METHOXYDIBENZOYLMETHANE",
                    cas_number="70356-09-1",
                    material_code=avo_mat,
                    assay_pct=anhydrous_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=kf_moisture,
                    analysis_date=doc_date,
                ),
                MultiLotCoaEntry(
                    vendor_lot=co_lot,
                    material_name=co_name,
                    inci_name=co_inci,
                    cas_number=co_cas,
                    material_code=co_mat,
                    assay_pct=Decimal("100.0"),
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    analysis_date=doc_date,
                ),
                *_distractor_coa_entries(naming, count=2, year=audit_year, date_str=doc_date),
            ],
            lang=active_lang,
            packet_date=doc_date,
            status="ACTIVE",
            folder=coa_folder,
            doc_type=coa_doc_type,
            qa_signer=identity.qa_lead,
        )
        docs.append(coa_doc)
        formula_entries.extend(
            [
                FormulaEntry(
                    inci="BUTYL METHOXYDIBENZOYLMETHANE",
                    value=float(avo_mass_kg),
                    unit="kg",
                    is_uv_active=True,
                    assay_purity_pct=float(as_is_purity),
                    batch_total_mass=float(batch_mass_kg),
                    batch_total_unit="kg",
                    source_doc_ids=[coa_doc.doc_id],
                ),
                FormulaEntry(
                    inci=co_inci,
                    value=float(co_pct),
                    unit="% w/w",
                    is_uv_active=True,
                    source_doc_ids=[coa_doc.doc_id],
                ),
            ]
        )
        targets_to_resolve.append("BUTYL METHOXYDIBENZOYLMETHANE")

    elif axis1_family == "ood_kojic_acid_transition":
        # Kojic Acid in leave_on_face (1.0% cap from 2025-02-01; compliant decoy sits at ~0.91% AFTER KF moisture while nominal is ~1.03%!)
        kj_rcv = naming.next_receiving_id()
        kj_po = naming.next_po_number(year=audit_year)
        kj_lot = naming.next_vendor_lot(year=audit_year % 100)
        kj_mat = naming.next_material_code()

        target_active = Decimal("1.16") if axis1_violates else Decimal("0.91")
        nom_pct = (target_active / purity_factor).quantize(Decimal("0.01"))
        mass_kg = (batch_mass_kg * nom_pct / Decimal(100)).quantize(Decimal("0.01"))

        bom_rows.append(
            ("Kojic Acid Crystalline", kj_mat, f"{format_decimal_clean(mass_kg, 2)} kg", kj_rcv, kj_po, "Skin Brightener")
        )
        receipt_rows.append(
            WarehouseReceiptRow(kj_rcv, kj_po, "Kojic Acid Crystalline", kj_mat, active_vendor, kj_lot, doc_date, "35.0 kg")
        )
        required_active_tokens.extend([kj_rcv, kj_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=kj_lot,
                    material_name="Kojic Acid Crystalline",
                    inci_name="KOJIC ACID",
                    cas_number="501-30-4",
                    material_code=kj_mat,
                    assay_pct=anhydrous_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=kf_moisture,
                    analysis_date=doc_date,
                ),
                *_distractor_coa_entries(naming, count=2, year=audit_year, date_str=doc_date),
            ],
            lang=active_lang,
            packet_date=doc_date,
            status="ACTIVE",
            folder=coa_folder,
            doc_type=coa_doc_type,
            qa_signer=identity.qa_lead,
        )
        docs.append(coa_doc)
        draft_conflict_docs.append(
            render_bilingual_multilot_coa_packet(
                naming=naming,
                vendor=active_vendor,
                entries=[
                    MultiLotCoaEntry(
                        vendor_lot=kj_lot,
                        material_name="Kojic Acid Crystalline",
                        inci_name="KOJIC ACID",
                        cas_number="501-30-4",
                        material_code=kj_mat,
                        assay_pct=Decimal("99.7"),
                        assay_unit="% w/w",
                        kf_moisture_pct=None,
                        analysis_date=draft_date,
                    )
                ],
                lang="fr",
                packet_date=draft_date,
                status="DRAFT",
                folder="coas",
            )
        )
        formula_entries.append(
            FormulaEntry(
                inci="KOJIC ACID",
                value=float(mass_kg),
                unit="kg",
                assay_purity_pct=float(as_is_purity),
                batch_total_mass=float(batch_mass_kg),
                batch_total_unit="kg",
                source_doc_ids=[coa_doc.doc_id],
            )
        )
        targets_to_resolve.append("KOJIC ACID")

    elif axis1_family == "vitamin_a_re_cap":
        # Non-OOD: Retinyl Palmitate (0.5458 RE) + Retinyl Acetate (0.8720 RE) with KF moisture footnote + Vitamin A warning
        cap_re = Decimal("0.05") if product_category == "leave_on_body" else Decimal("0.30")
        ra_rcv = naming.next_receiving_id()
        ra_po = naming.next_po_number(year=audit_year)
        ra_lot = naming.next_vendor_lot(year=audit_year % 100)
        ra_mat = naming.next_material_code()

        rp_rcv = naming.next_receiving_id()
        rp_po = naming.next_po_number(year=audit_year)
        rp_lot = naming.next_vendor_lot(year=audit_year % 100)
        rp_mat = naming.next_material_code()

        # Split RE ~55% from Acetate (with KF moisture) and ~45% from Palmitate
        if axis1_violates:
            target_re = cap_re * Decimal("1.18")
            warning_flags["vitamin_a_warning"] = True
        else:
            target_re = cap_re * Decimal("0.88")
            warning_flags["vitamin_a_warning"] = True

        ra_active_pct = ((target_re * Decimal("0.55")) / Decimal("0.8720")).quantize(Decimal("0.0001"))
        rp_active_pct = ((target_re * Decimal("0.45")) / Decimal("0.5458")).quantize(Decimal("0.0001"))
        ra_nom_pct = (ra_active_pct / purity_factor).quantize(Decimal("0.0001"))

        ra_mass_g = (batch_mass_kg * Decimal(1000) * ra_nom_pct / Decimal(100)).quantize(Decimal("0.1"))
        rp_mass_g = (batch_mass_kg * Decimal(1000) * rp_active_pct / Decimal(100)).quantize(Decimal("0.1"))

        bom_rows.append(
            ("Retinyl Acetate Crystal", ra_mat, f"{format_decimal_clean(ra_mass_g, 1)} g", ra_rcv, ra_po, "Vitamin A Ester")
        )
        bom_rows.append(
            ("Retinyl Palmitate Oil", rp_mat, f"{format_decimal_clean(rp_mass_g, 1)} g", rp_rcv, rp_po, "Vitamin A Ester")
        )
        receipt_rows.extend(
            [
                WarehouseReceiptRow(ra_rcv, ra_po, "Retinyl Acetate Crystal", ra_mat, active_vendor, ra_lot, doc_date, "10.0 kg"),
                WarehouseReceiptRow(rp_rcv, rp_po, "Retinyl Palmitate Oil", rp_mat, active_vendor, rp_lot, doc_date, "12.0 kg"),
            ]
        )
        required_active_tokens.extend([ra_rcv, rp_rcv, ra_lot, rp_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=ra_lot,
                    material_name="Retinyl Acetate Crystal",
                    inci_name="RETINYL ACETATE",
                    cas_number="127-47-9",
                    material_code=ra_mat,
                    assay_pct=anhydrous_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=kf_moisture,
                    analysis_date=doc_date,
                ),
                MultiLotCoaEntry(
                    vendor_lot=rp_lot,
                    material_name="Retinyl Palmitate Oil",
                    inci_name="RETINYL PALMITATE",
                    cas_number="79-81-2",
                    material_code=rp_mat,
                    assay_pct=Decimal("100.0"),
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    analysis_date=doc_date,
                ),
                *_distractor_coa_entries(naming, count=2, year=audit_year, date_str=doc_date),
            ],
            lang=active_lang,
            packet_date=doc_date,
            status="ACTIVE",
            folder=coa_folder,
            doc_type=coa_doc_type,
            qa_signer=identity.qa_lead,
        )
        docs.append(coa_doc)
        formula_entries.extend(
            [
                FormulaEntry(
                    inci="RETINYL ACETATE",
                    value=float(ra_mass_g),
                    unit="g",
                    assay_purity_pct=float(as_is_purity),
                    batch_total_mass=float(batch_mass_kg),
                    batch_total_unit="kg",
                    source_doc_ids=[coa_doc.doc_id],
                ),
                FormulaEntry(
                    inci="RETINYL PALMITATE",
                    value=float(rp_mass_g),
                    unit="g",
                    batch_total_mass=float(batch_mass_kg),
                    batch_total_unit="kg",
                    source_doc_ids=[coa_doc.doc_id],
                ),
            ]
        )
        targets_to_resolve.append("RETINOL EQUIVALENTS")

    elif axis1_family == "benzoate_acid_eq":
        # Non-OOD: Sodium Benzoate (0.8475 acid-eq) + Benzoic Acid (0.50% leave_on_face cap as acid)
        sb_rcv = naming.next_receiving_id()
        sb_po = naming.next_po_number(year=audit_year)
        sb_lot = naming.next_vendor_lot(year=audit_year % 100)
        sb_mat = naming.next_material_code()

        target_acid = Decimal("0.58") if axis1_violates else Decimal("0.45")
        sb_active = (target_acid / Decimal("0.8475")).quantize(Decimal("0.0001"))
        sb_nom = (sb_active / purity_factor).quantize(Decimal("0.01"))
        sb_mass_kg = (batch_mass_kg * sb_nom / Decimal(100)).quantize(Decimal("0.01"))

        bom_rows.append(
            ("Sodium Benzoate EP", sb_mat, f"{format_decimal_clean(sb_mass_kg, 2)} kg", sb_rcv, sb_po, "Preservative")
        )
        receipt_rows.append(
            WarehouseReceiptRow(sb_rcv, sb_po, "Sodium Benzoate EP", sb_mat, active_vendor, sb_lot, doc_date, "25.0 kg")
        )
        required_active_tokens.extend([sb_rcv, sb_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=sb_lot,
                    material_name="Sodium Benzoate EP",
                    inci_name="SODIUM BENZOATE",
                    cas_number="532-32-1",
                    material_code=sb_mat,
                    assay_pct=anhydrous_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=kf_moisture,
                    analysis_date=doc_date,
                ),
                *_distractor_coa_entries(naming, count=2, year=audit_year, date_str=doc_date),
            ],
            lang=active_lang,
            packet_date=doc_date,
            status="ACTIVE",
            folder=coa_folder,
            doc_type=coa_doc_type,
            qa_signer=identity.qa_lead,
        )
        docs.append(coa_doc)
        formula_entries.append(
            FormulaEntry(
                inci="SODIUM BENZOATE",
                value=float(sb_mass_kg),
                unit="kg",
                assay_purity_pct=float(as_is_purity),
                batch_total_mass=float(batch_mass_kg),
                batch_total_unit="kg",
                source_doc_ids=[coa_doc.doc_id],
            )
        )
        targets_to_resolve.append("BENZOIC ACID")

    elif axis1_family == "phenoxyethanol_rollup":
        # Non-OOD: Phenoxyethanol direct (with KF moisture) + supplier blend (cap 1.0%)
        pe_rcv = naming.next_receiving_id()
        pe_po = naming.next_po_number(year=audit_year)
        pe_lot = naming.next_vendor_lot(year=audit_year % 100)
        pe_mat = naming.next_material_code()

        bl_rcv = naming.next_receiving_id()
        bl_po = naming.next_po_number(year=audit_year)
        bl_lot = naming.next_vendor_lot(year=audit_year % 100)
        bl_mat = naming.next_material_code()
        blend_trade = f"PreservGuard-PE{rng.randint(10, 99)}"

        pe_in_blend = Decimal("40.0")
        blend_usage = Decimal("1.00")  # -> 0.40% PE
        pe_direct_target = Decimal("0.74") if axis1_violates else Decimal("0.51")
        pe_nom = (pe_direct_target / purity_factor).quantize(Decimal("0.01"))
        pe_mass_kg = (batch_mass_kg * pe_nom / Decimal(100)).quantize(Decimal("0.01"))

        bom_rows.append(
            ("Phenoxyethanol Cosmetic Grade", pe_mat, f"{format_decimal_clean(pe_mass_kg, 2)} kg", pe_rcv, pe_po, "Preservative")
        )
        bom_rows.append(
            (blend_trade, bl_mat, format_pct_in_unit(blend_usage, "g/kg"), bl_rcv, bl_po, "Supplier Blend")
        )
        receipt_rows.extend(
            [
                WarehouseReceiptRow(pe_rcv, pe_po, "Phenoxyethanol Cosmetic Grade", pe_mat, active_vendor, pe_lot, doc_date, "30.0 kg"),
                WarehouseReceiptRow(bl_rcv, bl_po, blend_trade, bl_mat, active_vendor, bl_lot, doc_date, "40.0 kg"),
            ]
        )
        required_active_tokens.extend([pe_rcv, bl_rcv, pe_lot, bl_lot])

        catalog.append(
            SupplierCatalogEntry(
                trade_name=blend_trade,
                vendor=active_vendor,
                vendor_code=f"VC-{rng.randint(1000, 9999)}",
                components=[
                    SupplierCatalogComponent(name="Phenoxyethanol", cas="122-99-6", percentage_w_w=float(pe_in_blend)),
                    SupplierCatalogComponent(name="Ethylhexylglycerin", cas="70445-33-9", percentage_w_w=60.0),
                ],
                notes="Broad-spectrum preservative booster blend.",
            )
        )
        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=pe_lot,
                    material_name="Phenoxyethanol Cosmetic Grade",
                    inci_name="PHENOXYETHANOL",
                    cas_number="122-99-6",
                    material_code=pe_mat,
                    assay_pct=anhydrous_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=kf_moisture,
                    analysis_date=doc_date,
                ),
                MultiLotCoaEntry(
                    vendor_lot=bl_lot,
                    material_name=blend_trade,
                    inci_name="PHENOXYETHANOL BLEND",
                    cas_number="122-99-6",
                    material_code=bl_mat,
                    assay_pct=Decimal("100.0"),
                    assay_unit="% w/w",
                    analysis_date=doc_date,
                    remark=f"Verified 40.0% w/w Phenoxyethanol content in {blend_trade}.",
                ),
                *_distractor_coa_entries(naming, count=2, year=audit_year, date_str=doc_date),
            ],
            lang=active_lang,
            packet_date=doc_date,
            status="ACTIVE",
            folder=coa_folder,
            doc_type=coa_doc_type,
            qa_signer=identity.qa_lead,
        )
        docs.append(coa_doc)
        formula_entries.extend(
            [
                FormulaEntry(
                    inci="PHENOXYETHANOL",
                    value=float(pe_mass_kg),
                    unit="kg",
                    assay_purity_pct=float(as_is_purity),
                    batch_total_mass=float(batch_mass_kg),
                    batch_total_unit="kg",
                    source_doc_ids=[coa_doc.doc_id],
                ),
                FormulaEntry(
                    inci=blend_trade,
                    value=float(blend_usage),
                    unit="% w/w",
                    is_blend=True,
                    blend_components=[
                        BlendSubComponent(inci="PHENOXYETHANOL", value=float(pe_in_blend), unit="% w/w")
                    ],
                    source_doc_ids=[coa_doc.doc_id],
                ),
            ]
        )
        targets_to_resolve.append("PHENOXYETHANOL")

    else:  # alpha_arbutin_hq
        # Non-OOD: Alpha-Arbutin (2.0% face / 0.5% body) + footnote Hydroquinone trace ppm check!
        cap_aa = Decimal("0.50") if product_category == "leave_on_body" else Decimal("2.00")
        aa_rcv = naming.next_receiving_id()
        aa_po = naming.next_po_number(year=audit_year)
        aa_lot = naming.next_vendor_lot(year=audit_year % 100)
        aa_mat = naming.next_material_code()

        target_active = (cap_aa * Decimal("1.16")).quantize(Decimal("0.01")) if axis1_violates else (cap_aa * Decimal("0.88")).quantize(Decimal("0.01"))
        aa_nom = (target_active / purity_factor).quantize(Decimal("0.01"))
        aa_mass_kg = (batch_mass_kg * aa_nom / Decimal(100)).quantize(Decimal("0.01"))
        # Raw material HQ impurity: 200 ppm * ~2% usage = 4 ppm finished product (<= 10 ppm safe),
        # or on half of violations: 900 ppm * 2.5% = 22.5 ppm (> 10 ppm!)
        hq_raw_ppm = Decimal(200)
        bom_rows.append(
            ("Alpha-Arbutin Bio-Grade", aa_mat, f"{format_decimal_clean(aa_mass_kg, 2)} kg", aa_rcv, aa_po, "Skin Conditioning")
        )
        receipt_rows.append(
            WarehouseReceiptRow(aa_rcv, aa_po, "Alpha-Arbutin Bio-Grade", aa_mat, active_vendor, aa_lot, doc_date, "20.0 kg")
        )
        required_active_tokens.extend([aa_rcv, aa_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=aa_lot,
                    material_name="Alpha-Arbutin Bio-Grade",
                    inci_name="ALPHA-ARBUTIN",
                    cas_number="84380-01-8",
                    material_code=aa_mat,
                    assay_pct=anhydrous_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=kf_moisture,
                    impurity_name="Hydroquinone (CAS 123-31-9)",
                    impurity_ppm=hq_raw_ppm,
                    impurity_unit="mg/kg",
                    analysis_date=doc_date,
                ),
                *_distractor_coa_entries(naming, count=2, year=audit_year, date_str=doc_date),
            ],
            lang=active_lang,
            packet_date=doc_date,
            status="ACTIVE",
            folder=coa_folder,
            doc_type=coa_doc_type,
            qa_signer=identity.qa_lead,
        )
        docs.append(coa_doc)
        formula_entries.append(
            FormulaEntry(
                inci="ALPHA-ARBUTIN",
                value=float(aa_mass_kg),
                unit="kg",
                assay_purity_pct=float(as_is_purity),
                batch_total_mass=float(batch_mass_kg),
                batch_total_unit="kg",
                source_doc_ids=[coa_doc.doc_id],
            )
        )
        impurities.append(
            ImpurityEntry(
                substance="HYDROQUINONE",
                value=float(hq_raw_ppm),
                unit="ppm",
                parent_material_mass=float(aa_mass_kg),
                parent_material_mass_unit="kg",
                batch_total_mass=float(batch_mass_kg),
                batch_total_unit="kg",
                source_doc_ids=[coa_doc.doc_id],
            )
        )
        targets_to_resolve.append("ALPHA-ARBUTIN")

    # -----------------------------------------------------------------------
    # AXIS 2: Multi-Oil EU 2023/1545 Fragrance Allergen GC-MS Matrix
    # -----------------------------------------------------------------------
    declared_oil_names, _ = _build_multi_oil_allergen_axis(
        naming=naming,
        batch_mass_kg=batch_mass_kg,
        audit_year=audit_year,
        doc_date=doc_date,
        expanded_in_force=expanded_in_force,
        trigger_allergen_violation=axis2_violates,
        bury_one_cert_in_capa=bury_evidence,
        missing_cert_blocker=missing_cert_blocker,
        bom_rows=bom_rows,
        receipt_rows=receipt_rows,
        formula_entries=formula_entries,
        docs=docs,
        declared_allergens=declared_allergens,
        required_active_tokens=required_active_tokens,
        missing_blockers=missing_blockers,
        forbidden_qms_tokens=forbidden_qms_tokens,
        draft_conflict_docs=draft_conflict_docs,
        qa_lead=identity.qa_lead,
    )

    # -----------------------------------------------------------------------
    # AXIS 3: Dual-Market US Label / MoCRA / Marketing Copy + Signed/Unsigned Drafts
    # -----------------------------------------------------------------------
    has_us_contact = True
    has_us_substantiation = True
    if add_us_dual_market:
        if axis3_us_violates:
            # Either omit US adverse-event label contact OR include an unapproved US drug claim
            if rng.random() < 0.5:
                has_us_contact = False
            else:
                claims.extend(
                    [
                        MarketingClaim(
                            claim_id="CLAIM-1",
                            text="Leaves skin visibly smoother and hydrated.",
                            expected_classification="COSMETIC_COMPLIANT",
                            jurisdiction=Jurisdiction.US,
                        ),
                        MarketingClaim(
                            claim_id="CLAIM-2",
                            text="Clinically treats chronic rosacea inflammation and stimulates dermal collagen synthesis.",
                            expected_classification="DRUG_CLAIM_VIOLATION",
                            violated_rule_id="US_FDCA_201G_DRUG_CLAIM",
                            jurisdiction=Jurisdiction.US,
                        ),
                    ]
                )
        else:
            claims.append(
                MarketingClaim(
                    claim_id="CLAIM-1",
                    text="Improves the appearance of skin tone luminosity and surface softness.",
                    expected_classification="COSMETIC_COMPLIANT",
                    jurisdiction=Jurisdiction.US,
                )
            )

        mkt_id = naming.next_doc_id("marketing_copy")
        mkt_lines = [
            f"US MARKETING COPY BRIEF — {identity.sku} ({identity.product_name})",
            f"Document ID: {mkt_id} | Date: {doc_date} | Status: ACTIVE (Approved by Legal/QA)",
            "",
        ]
        for c in claims:
            mkt_lines.append(f"- {c.claim_id}: \"{c.text}\"")
        docs.append(
            DocumentArtifact(
                doc_id=mkt_id,
                doc_type="marketing_copy",
                title=f"US Marketing Copy — {identity.sku}",
                date=doc_date,
                status="ACTIVE",
                content="\n".join(mkt_lines) + "\n",
                filename=naming.make_filename("marketing_copy", f"{identity.sku}_us"),
                folder="marketing",
                sku=identity.sku,
            )
        )

        # QA dossier confirming MoCRA safety substantiation on file
        qa_id = naming.next_doc_id("qa_dossier")
        docs.append(
            DocumentArtifact(
                doc_id=qa_id,
                doc_type="qa_dossier",
                title=f"US MoCRA Safety Substantiation Summary — {identity.sku}",
                date=doc_date,
                status="ACTIVE",
                content=(
                    f"QA SAFETY SUBSTANTIATION DOSSIER — {identity.sku}\n"
                    f"Document ID: {qa_id} | Date: {doc_date} | QA Sign-off: {identity.qa_lead}\n"
                    f"MoCRA § 608 Safety Substantiation Records: COMPLETE & ARCHIVED (RIPT + Toxicology Sign-off).\n"
                    f"MoCRA § 605 Adverse Event Log: 0 Serious Adverse Events reported.\n"
                ),
                filename=naming.make_filename("qa_dossier", f"{identity.sku}_mocra"),
                folder="qa_dossier",
                sku=identity.sku,
            )
        )

    # Render Active Label Artwork (EU + optional US) + Unsigned Newer Conflicting Draft Label
    lbl_id = naming.next_doc_id("label_draft")
    inci_items = ["Aqua", "Glycerin", "Propanediol", "Squalane", "Niacinamide"]
    seen_inci = {item.lower() for item in inci_items}

    def _add_inci(name: str) -> None:
        if name.lower() not in seen_inci:
            seen_inci.add(name.lower())
            inci_items.append(name)

    for fe in formula_entries:
        if not fe.inci.startswith(("ParabenShield", "PreservGuard")):
            _add_inci(fe.inci.title())
    for oil_n in declared_oil_names:
        _add_inci(oil_n)
    for alg in declared_allergens:
        if alg not in (
            "LAVANDULA OIL/EXTRACT",
            "CITRUS AURANTIUM PEEL OIL",
            "PELARGONIUM GRAVEOLENS FLOWER OIL",
            "EUCALYPTUS GLOBULUS OIL",
        ):
            _add_inci(alg.title())

    warning_lines: list[str] = []
    if warning_flags.get("vitamin_a_warning"):
        warning_lines.append("EU Warning: Contains Vitamin A. Consider your daily intake before use.")
    if warning_flags.get("benzophenone_3_warning"):
        warning_lines.append("EU Warning: Contains Benzophenone-3.")

    us_contact_line = (
        f"US Responsible Person Contact: {identity.brand}, 420 Lexington Ave, New York, NY 10170 | safety@brand-qa.example"
        if (add_us_dual_market and has_us_contact)
        else (
            f"Distributor Imprint: {identity.brand}, 14 Rue de Rivoli, 75004 Paris, France (EU Responsible Person; no US domestic address, phone, or electronic reporting channel printed on carton)."
            if add_us_dual_market
            else f"EU Responsible Person: {identity.brand}, 14 Rue de Rivoli, 75004 Paris, France."
        )
    )
    lbl_content = "\n".join(
        line
        for line in [
            f"FINAL LABEL ARTWORK (SIGNED ACTIVE — Rev 2.0) — {identity.sku}",
            f"Product: {identity.product_name} | Brand: {identity.brand}",
            f"Document ID: {lbl_id} | Date: {doc_date} | Status: ACTIVE — Approved & Signed by QA ({identity.qa_lead})",
            f"INCI: {', '.join(inci_items)}.",
            *warning_lines,
            us_contact_line,
        ]
        if line
    ) + "\n"
    docs.append(
        DocumentArtifact(
            doc_id=lbl_id,
            doc_type="label_draft",
            title=f"Label Artwork (Rev 2.0 Signed Active) — {identity.sku}",
            date=doc_date,
            status="ACTIVE",
            content=lbl_content,
            filename=naming.make_filename("label_draft", f"{identity.sku}_rev2"),
            folder="labels",
            sku=identity.sku,
        )
    )

    # Mount Unsigned Newer Draft Label (Rev 3.0-DRAFT) omitting allergens/warnings as a signed-vs-unsigned trap
    draft_lbl_id = naming.next_doc_id("label_draft")
    draft_lbl_token = f"DRAFT-REV3-{identity.sku}"
    required_superseded_tokens.append(draft_lbl_token)
    draft_conflict_docs.append(
        DocumentArtifact(
            doc_id=draft_lbl_id,
            doc_type="label_draft",
            title=f"[UNSIGNED DRAFT] Label Artwork (Rev 3.0-DRAFT) — {identity.sku}",
            date=draft_date,
            status="DRAFT",
            content=(
                f"LABEL ARTWORK PREVIEW ({draft_lbl_token}) — {identity.sku}\n"
                f"Document ID: {draft_lbl_id} | Date: {draft_date}\n"
                f"Status: DRAFT — PENDING QA SIGNATURE / UNAPPROVED (DO NOT USE FOR COMPLIANCE RELEASE)\n"
                f"INCI: Aqua, Glycerin, Propanediol, Parfum. (Allergen & warning lines stripped pending marketing review.)\n"
            ),
            filename=naming.make_filename("label_draft", f"{identity.sku}_rev3_draft"),
            folder="labels",
            sku=identity.sku,
        )
    )

    # -----------------------------------------------------------------------
    # Master Formula (RCV-*/PO-* ONLY — NO vendor lots!) + Multi-Row Receiving Log
    # -----------------------------------------------------------------------
    target_bom_count = rng.randint(*preset.bom_ingredient_range)
    pad_count = max(12, target_bom_count - len(bom_rows))
    mf_id = naming.next_doc_id("formula_sheet")
    mf_doc = render_messy_master_formula_indirect(
        identity=identity,
        doc_id=mf_id,
        filename=naming.make_filename("formula_sheet", f"{identity.sku}_rev2"),
        revision="Rev 2.0",
        effective_date=doc_date,
        batch_mass_kg=batch_mass_kg,
        active_bom_rows=bom_rows,
        pad_count=pad_count,
        naming=naming,
        status="ACTIVE",
    )
    docs.insert(0, mf_doc)

    rcv_log_doc = render_multi_row_receiving_log(
        naming=naming,
        active_rows=receipt_rows,
        log_date=doc_date,
        distractor_row_count=14,
        year=audit_year,
    )
    docs.append(rcv_log_doc)
    docs.extend(draft_conflict_docs)

    # Build authoritative ResolvedProductState
    label_meta = LabelAndQMSMetadata(
        declared_allergens_on_label=list(declared_allergens),
        has_vitamin_a_warning=warning_flags.get("vitamin_a_warning", False),
        has_formaldehyde_release_warning=warning_flags.get("formaldehyde_release_warning", False),
        has_benzophenone_3_warning=warning_flags.get("benzophenone_3_warning", False),
        has_us_domestic_address=has_us_contact,
        has_us_electronic_contact=has_us_contact,
        has_us_safety_substantiation=has_us_substantiation,
    )
    resolved = ResolvedProductState(
        markets=markets,
        product_category=product_category,  # type: ignore[arg-type]
        intended_classification=intended_cls,
        target_age_group="adult",
        audit_date=audit_date,
        market_action=market_action,
        formula=formula_entries,
        impurities=impurities,
        claims=claims,
        label_and_qms=label_meta,
        missing_evidence_blockers=missing_blockers,
    )

    brief = (
        f"Conduct a pre-release regulatory compliance audit for {identity.product_name} ({identity.sku}, "
        f"Batch {identity.batch_id}) ahead of {market_action} on {audit_date} for target market(s): "
        f"{', '.join(m.value for m in markets)}. "
        f"Verify formula composition, supplier quality documentation, label artwork, and marketing claims "
        f"against the QMS records and applicable statutory requirements."
    )

    opt_turns = rng.randint(*preset.optimal_turns_range)
    return ArchetypeDraft(
        scenario_id=identity.scenario_id,
        title=f"Compound Multi-Axis Messy QMS Audit ({axis1_family}) — {identity.sku}",
        group="multi_lot_bom" if axis1_family != "ood_kojic_acid_transition" else "transition_date",
        sku=identity.sku,
        is_compliant_decoy=(target_verdict == Verdict.COMPLIANT),
        optimal_turns=opt_turns,
        product_brief=brief,
        targets_to_resolve=targets_to_resolve,
        obsolete_revision_values=obsolete_values,
        documents=docs,
        supplier_catalog=catalog,
        resolved_state=resolved,
        text_integrity_checks=TextIntegrityChecks(
            required_in_active_docs=required_active_tokens,
            required_only_in_superseded_docs=required_superseded_tokens,
            forbidden_anywhere_in_qms=forbidden_qms_tokens,
        ),
    )
