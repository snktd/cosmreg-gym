"""Compound multi-axis episode composer for Stage 2B / v0.2.2 (`messy_compound` preset).

Design invariants (v0.2.2 Full-Chain Zero-Shortcut & Near-Boundary Hardening):
- True multi-hop indirection: Master Formula (`RCV-*`/`PO-*`) -> Receiving Log (`VL-*`) ->
  Bilingual Multi-Lot COA / GC-MS Packet (`coas/`, `allergens/`, `change_control/`).
- Heterogeneous mixed units (`% w/w`, `ppm`, `mg/kg`, `g/kg`, `mg/100g`), mild PDF/OCR layout
  noise, bilingual French/German supplier docs, and signed-older vs. unsigned-newer draft conflicts.
- Physically authentic COA potency mechanisms ONLY:
  * ZERO Karl Fischer / anhydrous moisture qualifiers on dry crystalline powders.
  * Commercial Retinyl Palmitate oil concentrates standardized in `IU/g` (`1.00–1.70 MIU/g`,
    `1 IU = 0.3 µg RE` — strictly Retinyl Palmitate, never Retinyl Acetate).
  * Commercial aqueous/glycol active solutions (`15%–45%` Sodium Benzoate, `55%–92%`
    Phenoxyethanol glycol concentrate, `10%–22%` Kojic Acid / Alpha-Arbutin aqueous premixes,
    `15%–35%` Benzophenone-3 / `20%–36%` Avobenzone liquid UV premixes), nested 2-level trade blends,
    and exact salt/ester stoichiometry.
- Continuous target-first factorization (ZERO single-number or single-document shortcuts):
  * Sample continuous `C_true / cap` first (`[0.85, 0.992]` compliant with >=40% in `[0.970, 0.992]`;
    `[1.008, 1.20]` violating with >=40% in `[1.008, 1.030]`).
  * Factor symmetrically across verdict-agnostic commercial COA/blend ranges and strict
    zero-truncation overlap BOM ranges so EVERY printed numeric feature (`bom_pct`, `coa_assay_pct`,
    `retinyl_iu_per_g`, `blend_inclusion_pct`, `blend_subcomponent_pct`) scores `<= 0.62` on
    optimal 1D stumps, and Formula-only / COA-only classifiers score `<= 0.65`.
- Decoupled 5-mode outcomes: `COMPLIANT`, Axis 1 NC, Axis 2-only NC (Axis 1 compliant),
  Axis 3-only NC (Axis 1 & 2 compliant), and `INSUFFICIENT_EVIDENCE`.
- Authentic EU Reg (EU) 2023/1545 Column (i) grouping-name enforcement + near-boundary
  multi-oil allergen roll-ups (`0.00090%–0.00097%` compliant decoys vs. `0.00103%–0.00112%`
  violating allergens on leave-on).
- Full transition-date & `market_action` coverage across `2025-01`..`2027-07` (`placing_on_market`
  vs. `making_available_existing_stock`) spanning Kojic Acid, Vitamin A, EU 2023/1545, and
  FDA OTC Monograph M020 (`OTC000006` vs. `OTC000039`).
"""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from typing import Literal

from cosmreg.generator.archetypes import ArchetypeDraft
from cosmreg.generator.config import DifficultyPreset
from cosmreg.generator.messy_docs import (
    DocLang,
    MassUnit,
    MultiLotCoaEntry,
    WarehouseReceiptRow,
    format_decimal_clean,
    format_pct_in_unit,
    render_bilingual_gcms_allergen_cert,
    render_bilingual_multilot_coa_packet,
    render_messy_master_formula_indirect,
    render_multi_row_receiving_log,
)
from cosmreg.generator.splits import SPLIT_SEED_RANGES, EpisodePlan
from cosmreg.generator.templates import QmsNamingFactory, build_episode_identity
from cosmreg.schemas import (
    BlendSubComponent,
    DocumentArtifact,
    ExpectedMissingDocument,
    FormulaEntry,
    ImpurityEntry,
    Jurisdiction,
    LabelAndQMSMetadata,
    MarketAction,
    MarketingClaim,
    ResolvedProductState,
    SupplierCatalogComponent,
    SupplierCatalogEntry,
    TextIntegrityChecks,
    Verdict,
)

# Unambiguous Commission Regulation (EU) 2023/1545 Column (i) botanical oil grouping pairs:
# (bom_species_name, mandated_eu_label_grouping_name, canonical_target, cas_number)
# Pelargonium Graveolens is intentionally excluded due to Corrigendum OJ 2025/90876 (11 Nov 2025).
_BOTANICAL_OILS: tuple[tuple[str, str, str, str], ...] = (
    ("Lavandula Angustifolia Oil", "Lavandula Oil/Extract", "LAVANDULA OIL/EXTRACT", "8000-28-0"),
    ("Eucalyptus Globulus Leaf Oil", "Eucalyptus Globulus Oil", "EUCALYPTUS GLOBULUS OIL", "8000-48-4"),
    ("Citrus Aurantium Dulcis Peel Oil", "Citrus Aurantium Peel Oil", "CITRUS AURANTIUM PEEL OIL", "8008-57-9"),
    ("Cananga Odorata Flower Oil", "Cananga Odorata Oil/Extract", "CANANGA ODORATA OIL/EXTRACT", "8006-81-3"),
    ("Eugenia Caryophyllus Bud Oil", "Eugenia Caryophyllus Oil", "EUGENIA CARYOPHYLLUS OIL", "8000-34-8"),
)

# Classic 24 allergens (always in force, even on pre-2026-08-01 dates)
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


def _rand_date_between(rng, start: date, end: date) -> date:
    span = (end - start).days
    return start + timedelta(days=rng.randint(0, max(0, span)))


def _quantize_dec(val: float | Decimal, q: str = "0.01") -> Decimal:
    return Decimal(str(val)).quantize(Decimal(q))


def _sample_target_ratio(rng, *, violates: bool) -> Decimal:
    """Sample continuous C_true / cap with ~50% density in the tight near-boundary band."""
    if violates:
        if rng.random() < 0.50:
            return _quantize_dec(rng.uniform(1.008, 1.030), "0.0001")
        return _quantize_dec(rng.uniform(1.030, 1.180), "0.0001")
    if rng.random() < 0.50:
        return _quantize_dec(rng.uniform(0.970, 0.992), "0.0001")
    return _quantize_dec(rng.uniform(0.860, 0.970), "0.0001")


def _factor_bom_and_assay(
    rng,
    *,
    target_conc: Decimal,
    cap: Decimal,
    violates: bool,
    assay_min: Decimal,
    assay_max: Decimal,
    factor: Decimal,
    batch_mass_kg: Decimal,
    mass_unit: Literal["kg", "g"] = "kg",
    mass_q: str = "0.01",
    assay_q: str = "0.1",
    ratio_lo: Decimal = Decimal("0.85"),
    ratio_hi: Decimal = Decimal("1.20"),
    u_qmc: float | None = None,
) -> tuple[Decimal, Decimal]:
    """Exact full-width square-intersection symmetric factorization of C_true = bom_pct * (assay/100) * factor.

    Intersects the hyperbola x + y = delta with [-W/2, +W/2]^2 where W = ln(assay_max / assay_min):
        x in [-W/2 + max(0, delta), +W/2 + min(0, delta)]
        ln(assay) = mu_a + x,   ln(bom) = ln(cap / factor) - mu_a + (delta - x)
    Zero clamping at [assay_min, assay_max], full width W - |delta| (almost 100% of W near boundary),
    and minimax-optimal 1D stump balanced accuracy (~0.53-0.56) on BOTH bom_pct and coa_assay_pct.
    """
    import math

    del ratio_lo, ratio_hi
    mass_step = Decimal(mass_q)
    assay_step = Decimal(assay_q)
    batch_in_unit = batch_mass_kg if mass_unit == "kg" else batch_mass_kg * Decimal(1000)

    ln_a_min = math.log(float(assay_min))
    ln_a_max = math.log(float(assay_max))
    mu_a = 0.5 * (ln_a_min + ln_a_max)
    half_w = 0.5 * (ln_a_max - ln_a_min)

    delta = math.log(float(target_conc) / float(cap))
    x_lo = -half_w + max(0.0, delta)
    x_hi = half_w + min(0.0, delta)
    assert x_hi > x_lo, f"Assay range [{assay_min}, {assay_max}] too narrow for delta={delta:.4f}"

    u = rng.random() if u_qmc is None else u_qmc
    x = x_lo + u * (x_hi - x_lo)
    assay = _quantize_dec(math.exp(mu_a + x), assay_q)
    assay = max(assay_min, min(assay_max, assay))

    # Solve exact BOM mass from quantized assay so product matches target_conc cleanly
    bom_pct = target_conc / ((assay / Decimal(100)) * factor)
    mass = (batch_in_unit * bom_pct / Decimal(100)).quantize(mass_step)

    # Post-quantization exact Decimal guard: guarantee zero boundary flips near 1.00x
    def _eval_conc(m: Decimal, a: Decimal) -> Decimal:
        return ((m / batch_in_unit) * Decimal(100)) * (a / Decimal(100)) * factor

    min_viol = cap * Decimal("1.005")
    max_comp = cap * Decimal("0.995")
    for _ in range(12):
        actual = _eval_conc(mass, assay)
        if violates:
            if actual >= min_viol:
                break
            mass += mass_step
        else:
            if actual <= max_comp:
                break
            if mass > mass_step:
                mass -= mass_step
            elif assay - assay_step >= assay_min:
                assay -= assay_step
            else:
                break

    final_actual = _eval_conc(mass, assay)
    if violates:
        assert final_actual > cap, f"Rounding flipped violating conc {final_actual} <= {cap}"
    else:
        assert final_actual <= cap, f"Rounding flipped compliant conc {final_actual} > {cap}"
    return mass, assay


def _factor_bom_and_iu(
    rng,
    *,
    target_re: Decimal,
    cap_re: Decimal,
    violates: bool,
    iu_min: Decimal,
    iu_max: Decimal,
    batch_mass_kg: Decimal,
    mass_q: str = "0.1",
    iu_step: Decimal = Decimal(5000),
    ratio_lo: Decimal = Decimal("0.85"),
    ratio_hi: Decimal = Decimal("1.20"),
    u_qmc: float | None = None,
) -> tuple[Decimal, Decimal]:
    """Exact full-width square-intersection symmetric factorization for Retinyl Palmitate oil concentrates."""
    import math

    del ratio_lo, ratio_hi
    iu_to_re_factor = Decimal("0.0000003")  # 0.3 ug / 1e6 ug
    mass_step = Decimal(mass_q)
    batch_g = batch_mass_kg * Decimal(1000)

    ln_iu_min = math.log(float(iu_min))
    ln_iu_max = math.log(float(iu_max))
    mu_iu = 0.5 * (ln_iu_min + ln_iu_max)
    half_w = 0.5 * (ln_iu_max - ln_iu_min)

    def _round_iu(val: Decimal) -> Decimal:
        steps = (val / iu_step).quantize(Decimal(1))
        return max(iu_min, min(iu_max, steps * iu_step))

    delta = math.log(float(target_re) / float(cap_re))
    x_lo = -half_w + max(0.0, delta)
    x_hi = half_w + min(0.0, delta)
    assert x_hi > x_lo, f"IU/g range [{iu_min}, {iu_max}] too narrow for delta={delta:.4f}"

    u = rng.random() if u_qmc is None else u_qmc
    x = x_lo + u * (x_hi - x_lo)
    iu_val = _round_iu(Decimal(str(math.exp(mu_iu + x))))
    bom_pct = target_re / (iu_val * iu_to_re_factor)
    mass_g = (batch_g * bom_pct / Decimal(100)).quantize(mass_step)

    def _eval_re(m_g: Decimal, iu: Decimal) -> Decimal:
        return ((m_g / batch_g) * Decimal(100)) * iu * iu_to_re_factor

    min_viol = cap_re * Decimal("1.005")
    max_comp = cap_re * Decimal("0.995")
    for _ in range(12):
        actual = _eval_re(mass_g, iu_val)
        if violates:
            if actual >= min_viol:
                break
            mass_g += mass_step
        else:
            if actual <= max_comp:
                break
            if mass_g > mass_step:
                mass_g -= mass_step
            else:
                break

    final_re = _eval_re(mass_g, iu_val)
    if violates:
        assert final_re > cap_re, f"Rounding flipped violating RE {final_re} <= {cap_re}"
    else:
        assert final_re <= cap_re, f"Rounding flipped compliant RE {final_re} > {cap_re}"
    return mass_g, iu_val


def _split_three_way_exact(rng, total: Decimal, q: str = "0.00001") -> tuple[Decimal, Decimal, Decimal]:
    """Split an exact Decimal allergen target across 3 botanical/fragrance sources with exact sum."""
    w1 = rng.uniform(0.26, 0.42)
    w2 = rng.uniform(0.24, 0.38)
    w3 = 1.0 - w1 - w2
    if w3 < 0.20:
        w3 = 0.25
        norm = w1 + w2 + w3
        w1, w2, w3 = w1 / norm, w2 / norm, w3 / norm
    q_dec = Decimal(q)
    c1 = (total * Decimal(str(w1))).quantize(q_dec)
    c2 = (total * Decimal(str(w2))).quantize(q_dec)
    c3 = total - c1 - c2
    return c1, c2, c3


def _distractor_coa_entries(
    naming: QmsNamingFactory,
    *,
    count: int,
    year: int,
    date_str: str,
) -> list[MultiLotCoaEntry]:
    pool = (
        ("Panthenol D-75 Aqueous", "PANTHENOL", "81-13-0", Decimal("75.2")),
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


def _pick_temporal_schedule(
    rng,
    *,
    axis1_family: str,
    axis1_violates: bool,
    axis2_violates: bool,
    prefer_pre_cutoff_compliant: bool,
) -> tuple[date, MarketAction, bool]:
    """Select realistic `(audit_date, market_action, expanded_2023_in_force)` across 2025-01..2027-07.

    Ensures:
    - Both `placing_on_market` and `making_available_existing_stock` occur widely.
    - Transition cutoffs are exercised on BOTH sides for Kojic Acid (2025-02-01 / 2025-11-01),
      Vitamin A (2025-11-01 / 2027-05-01), EU 2023/1545 (2026-08-01 / 2028-08-01), and
      FDA M020 (2026-08-09 OTC000006 vs. OTC000039).
    - Never places an intentional Axis 1 violation before its own statutory effective date.
    """
    if axis1_family == "ood_kojic_acid_transition":
        if axis1_violates:
            # Must be post-cutoff: >= 2025-02-01 placing OR >= 2025-11-01 making available
            if rng.random() < 0.65:
                action: MarketAction = "placing_on_market"
                # Span both before and after 2026-08-01 (EU 2023/1545 cutoff)
                if rng.random() < 0.55:
                    a_date = _rand_date_between(rng, date(2026, 8, 10), date(2027, 6, 20))
                else:
                    a_date = _rand_date_between(rng, date(2025, 2, 15), date(2026, 7, 15))
            else:
                action = "making_available_existing_stock"
                a_date = _rand_date_between(rng, date(2025, 11, 10), date(2027, 6, 20))
        elif prefer_pre_cutoff_compliant:
            # Pre-cutoff Kojic Acid window: same >1.0% concentration is legally COMPLIANT!
            if rng.random() < 0.45:
                action = "placing_on_market"
                a_date = _rand_date_between(rng, date(2025, 1, 5), date(2025, 1, 28))
            else:
                action = "making_available_existing_stock"
                a_date = _rand_date_between(rng, date(2025, 3, 5), date(2025, 10, 22))
        else:
            # Post-cutoff Kojic Acid with safe <=1.0% concentration
            if rng.random() < 0.70:
                action = "placing_on_market"
                a_date = _rand_date_between(rng, date(2026, 8, 10), date(2027, 6, 20))
            else:
                action = "making_available_existing_stock"
                a_date = _rand_date_between(rng, date(2025, 11, 10), date(2027, 6, 20))

    elif axis1_family == "vitamin_a_re_cap":
        if axis1_violates:
            # Must be post-cutoff: >= 2025-11-01 placing OR >= 2027-05-01 making available
            if rng.random() < 0.72:
                action = "placing_on_market"
                if rng.random() < 0.55:
                    a_date = _rand_date_between(rng, date(2026, 8, 10), date(2027, 7, 15))
                else:
                    a_date = _rand_date_between(rng, date(2025, 11, 10), date(2026, 7, 20))
            else:
                action = "making_available_existing_stock"
                a_date = _rand_date_between(rng, date(2027, 5, 5), date(2027, 7, 25))
        elif prefer_pre_cutoff_compliant:
            # Pre-cutoff Vitamin A window: same >cap RE concentration is legally COMPLIANT!
            if rng.random() < 0.45:
                action = "placing_on_market"
                a_date = _rand_date_between(rng, date(2025, 2, 10), date(2025, 10, 20))
            else:
                action = "making_available_existing_stock"
                a_date = _rand_date_between(rng, date(2026, 1, 15), date(2027, 4, 20))
        else:
            if rng.random() < 0.72:
                action = "placing_on_market"
                a_date = _rand_date_between(rng, date(2026, 8, 10), date(2027, 7, 15))
            else:
                action = "making_available_existing_stock"
                a_date = _rand_date_between(rng, date(2027, 5, 5), date(2027, 7, 25))

    elif axis1_family == "alpha_arbutin_hq":
        # EU_ANNEX_III_ALPHA_ARBUTIN: 2025-02-01 placing / 2025-11-01 making available
        if axis1_violates:
            if rng.random() < 0.68:
                action = "placing_on_market"
                if rng.random() < 0.55:
                    a_date = _rand_date_between(rng, date(2026, 8, 10), date(2027, 6, 20))
                else:
                    a_date = _rand_date_between(rng, date(2025, 2, 15), date(2026, 7, 20))
            else:
                action = "making_available_existing_stock"
                a_date = _rand_date_between(rng, date(2025, 11, 10), date(2027, 6, 20))
        else:
            if rng.random() < 0.65:
                action = "placing_on_market"
                if rng.random() < 0.65:
                    a_date = _rand_date_between(rng, date(2026, 8, 10), date(2027, 6, 20))
                else:
                    a_date = _rand_date_between(rng, date(2025, 3, 10), date(2026, 7, 20))
            else:
                action = "making_available_existing_stock"
                a_date = _rand_date_between(rng, date(2025, 4, 10), date(2027, 6, 20))

    elif axis1_family == "ood_m020_sunscreen_combo":
        # Alternate cleanly across FDA OTC000006 (pre-2026-08-09) vs. OTC000039 (post-2026-08-09)
        if rng.random() < 0.55:
            action = "placing_on_market"
            a_date = _rand_date_between(rng, date(2026, 8, 15), date(2027, 7, 15))
        else:
            action = rng.choice(("placing_on_market", "making_available_existing_stock"))
            a_date = _rand_date_between(rng, date(2025, 6, 10), date(2026, 7, 25))

    else:
        # Other families (ood_paraben_acid_eq, ood_bp3_spray_label, benzoate_acid_eq, phenoxyethanol_rollup)
        # Span both pre- and post-2026-08-01 EU 2023/1545 cutoffs + both market actions.
        if axis2_violates and rng.random() < 0.65:
            # Ensure rich post-2026-08-01 coverage for expanded 2023/1545 & Column (i) grouping traps
            action = "placing_on_market"
            a_date = _rand_date_between(rng, date(2026, 8, 10), date(2027, 7, 15))
        elif rng.random() < 0.65:
            action = "placing_on_market"
            if rng.random() < 0.55:
                a_date = _rand_date_between(rng, date(2026, 8, 10), date(2027, 7, 15))
            else:
                a_date = _rand_date_between(rng, date(2025, 2, 10), date(2026, 7, 25))
        else:
            action = "making_available_existing_stock"
            a_date = _rand_date_between(rng, date(2025, 4, 10), date(2027, 7, 15))

    expanded_in_force = (
        a_date >= date(2026, 8, 1)
        if action == "placing_on_market"
        else a_date >= date(2028, 8, 1)
    )
    return a_date, action, expanded_in_force


def _build_multi_oil_allergen_axis(
    *,
    naming: QmsNamingFactory,
    batch_mass_kg: Decimal,
    audit_date_obj: date,
    doc_date: str,
    draft_date: str,
    expanded_in_force: bool,
    trigger_allergen_violation: bool,
    trigger_grouping_name_violation: bool,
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

    Returns `(label_oil_declarations, violated_allergen_incis)`.

    Legal accuracy guarantees (Reg (EU) 2023/1545 Column i):
    - Every botanical oil adds BOTH its whole-oil identity (at 100% of its BOM charge) AND its
      GC-MS constituent molecules to `FormulaEntry.blend_components`, so `RuleEngine` enforces
      mandatory Annex III Column (i) grouping names on in-force dates!
    - When `trigger_grouping_name_violation` is False (compliant or molecular-only violation):
      the active EU label prints the exact mandated Column (i) grouping names
      (e.g., `Lavandula Oil/Extract`, `Eucalyptus Globulus Oil`) on in-force dates.
    - When `trigger_grouping_name_violation` is True (`expanded_in_force` MUST be True):
      the active EU label prints ONLY the species name (e.g., `Lavandula Angustifolia Oil`)
      for Oil A without its mandated Column (i) grouping name, producing an authentic EU 2023/1545
      grouping-name violation!
    - On pre-cutoff dates (`expanded_in_force == False`), one expanded 2023/1545 molecule sits
      above 0.001% and is omitted from the label as a legally COMPLIANT temporal decoy!
    """
    audit_year = audit_date_obj.year
    oils_idx = naming.rng.sample(range(len(_BOTANICAL_OILS)), 2)
    oil_a_species, oil_a_group, oil_a_canon, _ = _BOTANICAL_OILS[oils_idx[0]]
    oil_b_species, oil_b_group, _oil_b_canon, _ = _BOTANICAL_OILS[oils_idx[1]]
    frag_name = f"AromaAccord-{naming.rng.randint(10, 99)}"

    # Determine exact EU label declaration strings for the two botanical oils
    if trigger_grouping_name_violation and expanded_in_force:
        # Authentic EU 2023/1545 Column (i) violation: Oil A printed as species-only (omitting mandated group name!)
        oil_a_label = oil_a_species
        oil_b_label = oil_b_group
    elif expanded_in_force:
        # Compliant EU 2023/1545 labeling: exact mandated Annex III Column (i) grouping names
        oil_a_label = oil_a_group
        oil_b_label = oil_b_group
    else:
        # Pre-cutoff date: species-only botanical labeling is legally compliant before 2026-08-01 / 2028-08-01
        oil_a_label = oil_a_species if naming.rng.random() < 0.6 else oil_a_group
        oil_b_label = oil_b_group

    for lbl_tok in (oil_a_label, oil_b_label):
        if lbl_tok not in declared_allergens:
            declared_allergens.append(lbl_tok)

    # Pick allergens: 2 over-threshold rolled-up allergens + 2 near-boundary safe decoys
    if expanded_in_force:
        exp_sample = naming.rng.sample(list(_EXPANDED_2023_MOLECULES), 3)
        cls_sample = naming.rng.sample(list(_CLASSIC_ALLERGENS), 2)
        over_pair = [exp_sample[0], cls_sample[0]]
        decoy_pair = [exp_sample[1], cls_sample[1]]
        extra_trace = exp_sample[2]
        pre_cutoff_expanded_decoy: tuple[str, str] | None = None
    else:
        cls_sample = naming.rng.sample(list(_CLASSIC_ALLERGENS), 4)
        exp_sample = naming.rng.sample(list(_EXPANDED_2023_MOLECULES), 2)
        over_pair = [cls_sample[0], cls_sample[1]]
        decoy_pair = [cls_sample[2], cls_sample[3]]
        # Include an undeclared 2023/1545 molecule > 0.001% (legally COMPLIANT prior to 2026-08-01 / 2028-08-01!)
        pre_cutoff_expanded_decoy = exp_sample[0]
        extra_trace = exp_sample[1]

    # Raw material charges in finished product (% w/w):
    # Oil A = 0.25% w/w, Oil B = 0.20% w/w, Fragrance = 0.30% w/w
    usages = [Decimal("0.25"), Decimal("0.20"), Decimal("0.30")]
    source_meta = [
        (oil_a_species, oil_a_species, naming.next_material_code(), usages[0], "fr", True),
        (oil_b_species, oil_b_species, naming.next_material_code(), usages[1], "de", True),
        (frag_name, "PARFUM", naming.next_material_code(), usages[2], "en", False),
    ]

    # Finished-product target contributions (exact Decimal) across the 3 sources with
    # >= 50% tight near-boundary density (0.00103%-0.00112% over vs. 0.00090%-0.00097% safe decoy):
    def _sample_over_total() -> Decimal:
        if naming.rng.random() < 0.55:
            return _quantize_dec(naming.rng.uniform(0.00103, 0.00112), "0.00001")
        return _quantize_dec(naming.rng.uniform(0.00113, 0.00158), "0.00001")

    def _sample_decoy_total() -> Decimal:
        if naming.rng.random() < 0.55:
            return _quantize_dec(naming.rng.uniform(0.00090, 0.00097), "0.00001")
        return _quantize_dec(naming.rng.uniform(0.00072, 0.00089), "0.00001")

    fp_matrix: list[tuple[tuple[str, str], tuple[Decimal, Decimal, Decimal]]] = [
        (over_pair[0], _split_three_way_exact(naming.rng, _sample_over_total())),
        (over_pair[1], _split_three_way_exact(naming.rng, _sample_over_total())),
        (decoy_pair[0], _split_three_way_exact(naming.rng, _sample_decoy_total())),
        (decoy_pair[1], _split_three_way_exact(naming.rng, _sample_decoy_total())),
    ]
    if pre_cutoff_expanded_decoy is not None:
        # > 0.001% expanded 2023/1545 molecule omitted from label -> COMPLIANT on pre-cutoff dates!
        fp_matrix.append(
            (pre_cutoff_expanded_decoy, _split_three_way_exact(naming.rng, _sample_over_total()))
        )
    else:
        fp_matrix.append(
            (extra_trace, (Decimal("0.00015"), Decimal("0.00010"), Decimal("0.00012")))
        )

    violated_allergens: list[str] = []
    if trigger_grouping_name_violation and expanded_in_force:
        # Declare both single-molecule over-threshold allergens so the ONLY Axis 2 violation is the grouping name!
        declared_allergens.append(over_pair[0][0])
        declared_allergens.append(over_pair[1][0])
        violated_allergens = [oil_a_canon]
    elif trigger_allergen_violation:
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
    doc_date_obj = date.fromisoformat(doc_date)

    for src_idx, (disp_name, inci_label, mat_code, usage_pct, lang, is_botanical_oil) in enumerate(
        source_meta
    ):
        rcv_id = naming.next_receiving_id()
        po_num = naming.next_po_number(year=audit_year)
        v_lot = naming.next_vendor_lot(year=audit_year % 100)
        vendor = naming.pick_vendor()
        recv_date = (doc_date_obj - timedelta(days=naming.rng.randint(5, 22))).isoformat()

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
                received_date=recv_date,
                qty_kg=f"{naming.rng.randint(5, 40)}.0 kg",
            )
        )
        required_active_tokens.append(rcv_id)

        gcms_rows: list[tuple[str, str, Decimal, MassUnit]] = []
        sub_comps: list[BlendSubComponent] = []
        if is_botanical_oil:
            # Include the whole botanical oil at 100% of its charge so RuleEngine checks Column (i) grouping name!
            sub_comps.append(
                BlendSubComponent(
                    inci=inci_label,
                    value=100.0,
                    unit="% w/w",
                )
            )
        for row_idx, ((alg_inci, alg_cas), fp_tuple) in enumerate(fp_matrix):
            fp_contrib = fp_tuple[src_idx]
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
                    accepted_target_tokens=[v_lot],
                    jurisdiction=Jurisdiction.EU,
                    blocking_reason=(
                        f"Active Reg (EU) 2023/1545 GC-MS fragrance allergen certificate for "
                        f"{disp_name} ({mat_code}, Warehouse Ref {rcv_id} / Supplier Vendor Lot {v_lot}) "
                        f"is missing; only an expired certificate for prior lot {expired_lot} exists."
                    ),
                )
            )
            forbidden_qms_tokens.append(f"GC-MS ALLERGEN CERTIFICATE — {v_lot}")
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
                cert_date=draft_date,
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

    return [oil_a_label, oil_b_label], violated_allergens


def synthesize_compound_draft(
    naming: QmsNamingFactory,
    plan: EpisodePlan,
    preset: DifficultyPreset,
) -> ArchetypeDraft:
    """Synthesize a v0.2.1 `messy_compound` multi-axis episode with exact `RuleEngine` parity."""
    rng = naming.rng
    is_ood = plan.split in ("ood_test", "ood_heldout_only")
    is_heldout_only = plan.split == "ood_heldout_only"
    target_verdict = plan.target_verdict

    # Determine Axis 1 family (strict OOD isolation!)
    if is_ood:
        axis1_family = plan.ood_family or "ood_paraben_acid_eq"
        ood_offset = plan.seed - SPLIT_SEED_RANGES[plan.split][0]
        ood_nc_slot = ood_offset // 8
    else:
        non_ood_families = (
            "vitamin_a_re_cap",
            "benzoate_acid_eq",
            "phenoxyethanol_rollup",
            "alpha_arbutin_hq",
        )
        axis1_family = non_ood_families[plan.seed % len(non_ood_families)]
        ood_nc_slot = 0

    # -----------------------------------------------------------------------
    # Decouple outcome modes cleanly across 5 independent modes:
    #   1. COMPLIANT
    #   2. NON_COMPLIANT — Axis 1 Violation (~46-50% of NC; optional Axis 2/3 co-violations)
    #   3. NON_COMPLIANT — Axis 2 ONLY (~25-30% of NC; Axis 1 strictly COMPLIANT!)
    #   4. NON_COMPLIANT — Axis 3 ONLY (~24-25% of NC; Axis 1 & 2 strictly COMPLIANT!)
    #   5. INSUFFICIENT_EVIDENCE (Axis 1, 2, 3 all strictly COMPLIANT!)
    # On `ood_heldout_only`, Axis 2 & Axis 3 stay STRICTLY COMPLIANT so ONLY the 4 held-out OOD
    # statutes vary between compliant decoys and Axis 1 violations.
    # -----------------------------------------------------------------------
    axis1_violates = False
    axis2_violates = False
    axis3_us_violates = False
    axis3_only_mode = False

    if target_verdict == Verdict.NON_COMPLIANT:
        if is_heldout_only:
            axis1_violates = True
        elif is_ood:
            mode_slot = ood_nc_slot % 4
            if mode_slot in (0, 1):
                axis1_violates = True
                axis2_violates = rng.random() < 0.40
                axis3_us_violates = (axis1_family != "ood_m020_sunscreen_combo") and (
                    rng.random() < 0.35
                )
            elif mode_slot == 2:
                # Axis 2 ONLY (Axis 1 strictly COMPLIANT!)
                axis2_violates = True
            else:
                # Axis 3 ONLY (Axis 1 & 2 strictly COMPLIANT!)
                axis3_us_violates = True
                axis3_only_mode = True
        else:
            r_mode = rng.random()
            if r_mode < 0.46:
                axis1_violates = True
                axis2_violates = rng.random() < 0.42
                axis3_us_violates = rng.random() < 0.35
            elif r_mode < 0.76:
                axis2_violates = True
            else:
                axis3_us_violates = True
                axis3_only_mode = True

    add_us_dual_market = (
        (axis1_family == "ood_m020_sunscreen_combo")
        or axis3_us_violates
        or (rng.random() < 0.50)
    )
    bury_evidence = (target_verdict != Verdict.INSUFFICIENT_EVIDENCE) and (rng.random() < 0.50)
    missing_cert_blocker = target_verdict == Verdict.INSUFFICIENT_EVIDENCE

    # Temporal schedule across 2025-01..2027-07 & both market_actions
    prefer_pre_cutoff_compliant = (not axis1_violates) and (rng.random() < 0.48)
    audit_date_obj, market_action, expanded_in_force = _pick_temporal_schedule(
        rng,
        axis1_family=axis1_family,
        axis1_violates=axis1_violates,
        axis2_violates=axis2_violates,
        prefer_pre_cutoff_compliant=prefer_pre_cutoff_compliant,
    )
    audit_date = audit_date_obj.isoformat()
    audit_year = audit_date_obj.year
    doc_date_obj = audit_date_obj - timedelta(days=rng.randint(18, 42))
    draft_date_obj = audit_date_obj - timedelta(days=rng.randint(3, 10))
    doc_date = doc_date_obj.isoformat()
    draft_date = draft_date_obj.isoformat()

    # On in-force EU 2023/1545 dates, ~50% of Axis 2 violations are authentic Column (i) grouping-name omissions
    trigger_grouping_name_violation = (
        axis2_violates and expanded_in_force and (rng.random() < 0.50)
    )

    # Verdict-independent sequential index & Halton(3, 5, 7) low-discrepancy coordinates
    # (coprime to 2, 4, 8 so zero resonance with split/category/verdict cycles). Base-3 is
    # natively non-monotonic (0.333 -> 0.667 -> 0.111 -> ...); base-5 and base-7 apply
    # parity-balanced Faure digit-scrambling ((0,1,4,2,3) and (0,4,1,3,2,6,5)) so secondary
    # coordinates (e.g., pp_assay, blend sub-components) have zero initial linear staircase
    # across sequential seeds 200000..200011 while preserving exact QMC equidistribution
    # and odd/even parity balance.
    fam_cycle_idx = ood_nc_slot if is_ood else (plan.seed // 4)
    fam_seq_idx = (
        (plan.seed - SPLIT_SEED_RANGES[plan.split][0]) // 4 if is_ood else (plan.seed // 4)
    ) + 1

    def _halton_scrambled(index: int, base: int, perm: tuple[int, ...]) -> float:
        f = 1.0
        r = 0.0
        i = index
        while i > 0:
            f /= base
            r += f * perm[i % base]
            i //= base
        return r

    u_qmc_a = (_halton_scrambled(fam_seq_idx, 3, (0, 1, 2)) + rng.uniform(0.0, 0.015)) % 1.0
    u_qmc_b = (_halton_scrambled(fam_seq_idx, 5, (0, 1, 4, 2, 3)) + rng.uniform(0.0, 0.015)) % 1.0
    u_qmc_c = (
        _halton_scrambled(fam_seq_idx, 7, (0, 4, 1, 3, 2, 6, 5)) + rng.uniform(0.0, 0.015)
    ) % 1.0

    # Product type & markets by Axis 1 family
    intended_cls: Literal["cosmetic", "us_otc_sunscreen", "us_otc_acne"] = "cosmetic"
    product_category = "leave_on_face"
    product_noun = "Concentrate Serum"
    sku_tag = "SER"
    if axis1_family == "ood_bp3_spray_label":
        # Tightening #3: 6.0% tier is strictly NON-SPRAY face/hand (NEVER face pump spray!);
        # 2.2% tier is body products including pump_spray_body / leave_on_body.
        if fam_cycle_idx % 2 == 0:
            product_category = rng.choice(("pump_spray_body", "leave_on_body"))
        else:
            product_category = rng.choice(("leave_on_face", "leave_on_hand"))
        if product_category == "pump_spray_body":
            product_noun = "UV Body Mist"
        elif product_category == "leave_on_body":
            product_noun = "UV Body Lotion"
        elif product_category == "leave_on_hand":
            product_noun = "UV Hand Cream"
        else:
            product_noun = "UV Face Cream"
        sku_tag = "UVF"
    elif axis1_family == "ood_m020_sunscreen_combo":
        product_category = "sunscreen_face"
        product_noun = "Daily SPF 50 Fluid"
        sku_tag = "UVF"
        intended_cls = "us_otc_sunscreen"
        add_us_dual_market = True
    elif axis1_family == "ood_kojic_acid_transition":
        product_category = rng.choice(("leave_on_face", "leave_on_hand"))
        product_noun = (
            "Tone Correcting Hand Cream"
            if product_category == "leave_on_hand"
            else "Tone Correcting Cream"
        )
        sku_tag = "CRM"
    elif axis1_family == "vitamin_a_re_cap":
        product_category = "leave_on_body" if (fam_cycle_idx % 2 == 0) else "leave_on_face"
        product_noun = (
            "Night Renewal Lotion" if product_category == "leave_on_body" else "Retinoid Night Cream"
        )
        sku_tag = "RET"
    elif axis1_family == "alpha_arbutin_hq":
        product_category = "leave_on_body" if (fam_cycle_idx % 2 == 0) else "leave_on_face"
        product_noun = (
            "Luminance Body Emulsion" if product_category == "leave_on_body" else "Brightening Serum"
        )
        sku_tag = "SER"
    elif axis1_family == "benzoate_acid_eq":
        product_category = rng.choice(("leave_on_face", "leave_on_body"))
        product_noun = (
            "Calming Body Milk" if product_category == "leave_on_body" else "Barrier Serum"
        )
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

    active_vendor = naming.pick_vendor()
    active_lang = _pick_lang(naming, force_bilingual=True)
    coa_folder = "change_control" if bury_evidence else "coas"
    coa_doc_type: Literal["supplier_coa", "change_control"] = (
        "change_control" if bury_evidence else "supplier_coa"
    )
    recv_date_active = (doc_date_obj - timedelta(days=rng.randint(5, 22))).isoformat()

    # -----------------------------------------------------------------------
    # AXIS 1: Overlapping raw BOM % distributions + physically authentic COAs
    # (ZERO Karl Fischer / anhydrous moisture on dry crystalline powders!)
    # -----------------------------------------------------------------------
    if axis1_family == "ood_paraben_acid_eq":
        # Dry crystalline Propylparaben NF (ZERO moisture, unconditionally uniform 98.5-99.9% assay)
        # + nested 2-level liquid preservative blend carrying Butylparaben (cap 0.14% 4-HBA acid eq).
        pp_rcv = naming.next_receiving_id()
        pp_po = naming.next_po_number(year=audit_year)
        pp_lot = naming.next_vendor_lot(year=audit_year % 100)
        pp_mat = naming.next_material_code()

        bl_rcv = naming.next_receiving_id()
        bl_po = naming.next_po_number(year=audit_year)
        bl_lot = naming.next_vendor_lot(year=audit_year % 100)
        bl_mat = naming.next_material_code()
        blend_trade = f"ParabenShield-BP{rng.randint(10, 99)}"
        sub_blend_trade = f"ButylCore-B{rng.randint(10, 99)}"

        import math

        k_pp = Decimal("0.7665")
        k_bp = Decimal("0.7111")
        cap_paraben = Decimal("0.14")
        target_ratio = _sample_target_ratio(rng, violates=axis1_violates)
        target_acid_eq = cap_paraben * target_ratio

        # Unconditionally uniform crystalline PP assay & PP BOM % (BOTH 100% verdict-independent!)
        pp_assay = _quantize_dec(98.5 + 1.4 * u_qmc_c, "0.1")
        pp_bom_pct = Decimal(str(0.048 + 0.066 * u_qmc_a))
        batch_g = batch_mass_kg * Decimal(1000)
        pp_mass_g = (batch_g * pp_bom_pct / Decimal(100)).quantize(Decimal("0.1"))
        c_direct = ((pp_mass_g / batch_g) * Decimal(100)) * (pp_assay / Decimal(100)) * k_pp
        c_blend_target = target_acid_eq - c_direct

        # Full-width square-intersection 50/50 split of c_blend across blend_usage and eff_bp_pct
        ln_eff_min = math.log(4.8)
        ln_eff_max = math.log(22.4)
        mu_eff = 0.5 * (ln_eff_min + ln_eff_max)
        half_w_eff = 0.5 * (ln_eff_max - ln_eff_min)
        delta_bl = math.log(float(c_blend_target) / 0.078)
        x_lo_eff = -half_w_eff + max(0.0, delta_bl)
        x_hi_eff = half_w_eff + min(0.0, delta_bl)
        x_bl = x_lo_eff + u_qmc_b * (x_hi_eff - x_lo_eff)
        eff_bp_pct = Decimal(str(math.exp(mu_eff + x_bl)))
        eff_bp_pct = max(Decimal("4.8"), min(Decimal("22.4"), eff_bp_pct))

        sub_lo = max(Decimal("18.0"), (eff_bp_pct * Decimal(100) / Decimal("55.0")))
        sub_hi = min(Decimal("42.0"), (eff_bp_pct * Decimal(100) / Decimal("25.0")))
        sub_in_blend_pct = _quantize_dec(rng.uniform(float(sub_lo), float(sub_hi)), "0.1")
        sub_in_blend_pct = max(Decimal("18.0"), min(Decimal("42.0"), sub_in_blend_pct))
        bp_in_sub_pct = (eff_bp_pct * Decimal(100) / sub_in_blend_pct).quantize(Decimal("0.1"))
        bp_in_sub_pct = max(Decimal("25.0"), min(Decimal("55.0"), bp_in_sub_pct))

        eff_bp_frac = (sub_in_blend_pct / Decimal(100)) * (bp_in_sub_pct / Decimal(100))
        blend_usage_pct = (c_blend_target / (eff_bp_frac * k_bp)).quantize(Decimal("0.01"))

        # Exact Decimal post-quantization boundary guard
        for _ in range(15):
            total_eq = c_direct + blend_usage_pct * (sub_in_blend_pct / Decimal(100)) * (
                bp_in_sub_pct / Decimal(100)
            ) * k_bp
            if axis1_violates:
                if total_eq >= cap_paraben * Decimal("1.005"):
                    break
                blend_usage_pct += Decimal("0.01")
            else:
                if total_eq <= cap_paraben * Decimal("0.995"):
                    break
                if blend_usage_pct > Decimal("0.02"):
                    blend_usage_pct -= Decimal("0.01")
                else:
                    break

        bom_rows.append(
            ("Propylparaben NF", pp_mat, f"{format_decimal_clean(pp_mass_g, 1)} g", pp_rcv, pp_po, "Preservative")
        )
        bom_rows.append(
            (
                blend_trade,
                bl_mat,
                format_pct_in_unit(blend_usage_pct, "g/kg"),
                bl_rcv,
                bl_po,
                "Supplier Catalog Blend (Preservative)",
            )
        )
        receipt_rows.extend(
            [
                WarehouseReceiptRow(pp_rcv, pp_po, "Propylparaben NF", pp_mat, active_vendor, pp_lot, recv_date_active, "15.0 kg"),
                WarehouseReceiptRow(bl_rcv, bl_po, blend_trade, bl_mat, active_vendor, bl_lot, recv_date_active, "50.0 kg"),
            ]
        )
        required_active_tokens.extend([pp_rcv, bl_rcv, pp_lot, bl_lot])

        catalog.extend(
            [
                SupplierCatalogEntry(
                    trade_name=blend_trade,
                    vendor=active_vendor,
                    vendor_code=f"VC-{rng.randint(1000, 9999)}",
                    components=[
                        SupplierCatalogComponent(
                            name=sub_blend_trade,
                            percentage_w_w=float(sub_in_blend_pct),
                            is_sub_blend=True,
                            notes="Proprietary preservative sub-blend (query catalog).",
                        ),
                        SupplierCatalogComponent(
                            name="Propanediol",
                            cas="504-63-2",
                            percentage_w_w=float(Decimal(100) - sub_in_blend_pct),
                        ),
                    ],
                    notes="Liquid preservative carrier blend containing nested sub-blend.",
                ),
                SupplierCatalogEntry(
                    trade_name=sub_blend_trade,
                    vendor=active_vendor,
                    vendor_code=f"VC-{rng.randint(1000, 9999)}",
                    components=[
                        SupplierCatalogComponent(
                            name="Butylparaben",
                            cas="94-26-8",
                            percentage_w_w=float(bp_in_sub_pct),
                        ),
                        SupplierCatalogComponent(
                            name="Caprylyl Glycol",
                            cas="1117-86-8",
                            percentage_w_w=float(Decimal(100) - bp_in_sub_pct),
                        ),
                    ],
                    notes="Nested ester concentrate sub-blend.",
                ),
            ]
        )

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=pp_lot,
                    material_name="Propylparaben NF",
                    inci_name="PROPYLPARABEN",
                    cas_number="94-13-3",
                    material_code=pp_mat,
                    assay_pct=pp_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    analysis_date=doc_date,
                    remark="Crystalline powder, HPLC assay as supplied.",
                ),
                MultiLotCoaEntry(
                    vendor_lot=bl_lot,
                    material_name=blend_trade,
                    inci_name="PRESERVATIVE BLEND",
                    cas_number="94-26-8",
                    material_code=bl_mat,
                    assay_pct=Decimal("100.0"),
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    analysis_date=doc_date,
                    remark=f"Liquid carrier blend conforming to supplier catalog specification for {blend_trade}.",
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
                        vendor_lot=pp_lot,
                        material_name="Propylparaben NF",
                        inci_name="PROPYLPARABEN",
                        cas_number="94-13-3",
                        material_code=pp_mat,
                        assay_pct=Decimal("82.5"),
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

        formula_entries.extend(
            [
                FormulaEntry(
                    inci="PROPYLPARABEN",
                    value=float(pp_mass_g),
                    unit="g",
                    assay_purity_pct=float(pp_assay),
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
                        BlendSubComponent(
                            inci=sub_blend_trade,
                            value=float(sub_in_blend_pct),
                            unit="% w/w",
                            sub_components=[
                                BlendSubComponent(
                                    inci="BUTYLPARABEN",
                                    value=float(bp_in_sub_pct),
                                    unit="% w/w",
                                )
                            ],
                        )
                    ],
                    source_doc_ids=[coa_doc.doc_id],
                ),
            ]
        )
        targets_to_resolve.extend(["PROPYLPARABEN", "BUTYLPARABEN"])

    elif axis1_family == "ood_bp3_spray_label":
        # Commercial liquid Benzophenone-3 UV premix in C12-15 alkyl benzoate (15.0%-35.0% w/w).
        # Body tier (pump_spray_body / leave_on_body): 2.2% cap.
        # Non-spray Face/Hand tier (leave_on_face / leave_on_hand): 6.0% cap.
        bp3_rcv = naming.next_receiving_id()
        bp3_po = naming.next_po_number(year=audit_year)
        bp3_lot = naming.next_vendor_lot(year=audit_year % 100)
        bp3_mat = naming.next_material_code()
        is_body_tier = product_category in ("pump_spray_body", "leave_on_body")
        cap_bp3 = Decimal("2.2") if is_body_tier else Decimal("6.0")

        if axis1_violates:
            label_only_bp3 = (is_ood and (ood_nc_slot % 2 == 1)) or (
                (not is_ood) and rng.random() < 0.35
            )
            if label_only_bp3:
                conc_violates = False
                warning_flags["benzophenone_3_warning"] = False
            else:
                conc_violates = True
                warning_flags["benzophenone_3_warning"] = rng.random() < 0.5
        else:
            conc_violates = False
            warning_flags["benzophenone_3_warning"] = True

        target_ratio = _sample_target_ratio(rng, violates=conc_violates)
        mass_kg, solution_assay = _factor_bom_and_assay(
            rng,
            target_conc=cap_bp3 * target_ratio,
            cap=cap_bp3,
            violates=conc_violates,
            assay_min=Decimal("15.0"),
            assay_max=Decimal("35.0"),
            factor=Decimal("1.0"),
            batch_mass_kg=batch_mass_kg,
            mass_unit="kg",
            mass_q="0.01",
            assay_q="0.1",
            u_qmc=u_qmc_a,
        )
        bom_rows.append(
            (
                "SolarShield-BP3 Liquid UV Premix",
                bp3_mat,
                f"{format_decimal_clean(mass_kg, 2)} kg",
                bp3_rcv,
                bp3_po,
                "Liquid UV Filter Premix (Benzophenone-3)",
            )
        )
        receipt_rows.append(
            WarehouseReceiptRow(
                bp3_rcv,
                bp3_po,
                "SolarShield-BP3 Liquid UV Premix",
                bp3_mat,
                active_vendor,
                bp3_lot,
                recv_date_active,
                "120.0 kg",
            )
        )
        required_active_tokens.extend([bp3_rcv, bp3_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=bp3_lot,
                    material_name="SolarShield-BP3 Liquid UV Premix",
                    inci_name="BENZOPHENONE-3",
                    cas_number="131-57-7",
                    material_code=bp3_mat,
                    assay_pct=solution_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    solution_carrier="C12-15 alkyl benzoate liquid UV carrier",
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
                        material_name="SolarShield-BP3 Liquid UV Premix",
                        inci_name="BENZOPHENONE-3",
                        cas_number="131-57-7",
                        material_code=bp3_mat,
                        assay_pct=Decimal("22.0"),
                        assay_unit="% w/w",
                        kf_moisture_pct=None,
                        solution_carrier="C12-15 alkyl benzoate liquid UV carrier",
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
                assay_purity_pct=float(solution_assay),
                batch_total_mass=float(batch_mass_kg),
                batch_total_unit="kg",
                source_doc_ids=[coa_doc.doc_id],
            )
        )
        targets_to_resolve.append("BENZOPHENONE-3")

    elif axis1_family == "ood_m020_sunscreen_combo":
        # Dual EU+US sunscreen: Avobenzone liquid UV premix (verdict-agnostic 20.0-36.0% assay,
        # safely <= 2.95% finished Avobenzone under 3.0% US cap) +
        # disallowed mineral co-active (TiO2 / ZnO) vs. permitted organic co-active (Octocrylene / Homosalate).
        avo_rcv = naming.next_receiving_id()
        avo_po = naming.next_po_number(year=audit_year)
        avo_lot = naming.next_vendor_lot(year=audit_year % 100)
        avo_mat = naming.next_material_code()

        co_rcv = naming.next_receiving_id()
        co_po = naming.next_po_number(year=audit_year)
        co_lot = naming.next_vendor_lot(year=audit_year % 100)
        co_mat = naming.next_material_code()

        cap_avo = Decimal("3.0")
        avo_target = cap_avo * _sample_target_ratio(rng, violates=False)
        avo_mass_kg, avo_premix_assay = _factor_bom_and_assay(
            rng,
            target_conc=avo_target,
            cap=cap_avo,
            violates=False,
            assay_min=Decimal("20.0"),
            assay_max=Decimal("36.0"),
            factor=Decimal("1.0"),
            batch_mass_kg=batch_mass_kg,
            mass_unit="kg",
            mass_q="0.01",
            assay_q="0.1",
            u_qmc=u_qmc_a,
        )

        if axis1_violates:
            if rng.random() < 0.55:
                co_name, co_inci, co_cas, co_pct = (
                    "Titanium Dioxide Coated",
                    "TITANIUM DIOXIDE",
                    "13463-67-7",
                    Decimal("4.50"),
                )
            else:
                co_name, co_inci, co_cas, co_pct = (
                    "Zinc Oxide Non-Nano USP",
                    "ZINC OXIDE",
                    "1314-13-2",
                    Decimal("5.50"),
                )
        else:
            if rng.random() < 0.55:
                co_name, co_inci, co_cas, co_pct = (
                    "Octocrylene UV Grade",
                    "OCTOCRYLENE",
                    "6197-30-4",
                    Decimal("7.20"),
                )
            else:
                # Homosalate <= 7.34% in face product (compliant in BOTH EU & US!)
                co_name, co_inci, co_cas, co_pct = (
                    "Homosalate USP Liquid",
                    "HOMOSALATE",
                    "118-56-9",
                    Decimal("6.50"),
                )

        bom_rows.append(
            (
                "Avobenzone Liquid UV Premix",
                avo_mat,
                f"{format_decimal_clean(avo_mass_kg, 2)} kg",
                avo_rcv,
                avo_po,
                "Liquid UV Active Premix (Avobenzone)",
            )
        )
        bom_rows.append(
            (co_name, co_mat, format_pct_in_unit(co_pct, "g/kg"), co_rcv, co_po, "UV Active")
        )
        receipt_rows.extend(
            [
                WarehouseReceiptRow(avo_rcv, avo_po, "Avobenzone Liquid UV Premix", avo_mat, active_vendor, avo_lot, recv_date_active, "65.0 kg"),
                WarehouseReceiptRow(co_rcv, co_po, co_name, co_mat, active_vendor, co_lot, recv_date_active, "120.0 kg"),
            ]
        )
        required_active_tokens.extend([avo_rcv, co_rcv, avo_lot, co_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=avo_lot,
                    material_name="Avobenzone Liquid UV Premix",
                    inci_name="BUTYL METHOXYDIBENZOYLMETHANE",
                    cas_number="70356-09-1",
                    material_code=avo_mat,
                    assay_pct=avo_premix_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    solution_carrier="C12-15 alkyl benzoate liquid UV carrier",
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
                    assay_purity_pct=float(avo_premix_assay),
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
        # Commercial Kojic Acid Aqueous Premix (10.0%-22.0% w/w in purified water/propanediol).
        kj_rcv = naming.next_receiving_id()
        kj_po = naming.next_po_number(year=audit_year)
        kj_lot = naming.next_vendor_lot(year=audit_year % 100)
        kj_mat = naming.next_material_code()

        cap_kojic = Decimal("1.0")
        kojic_in_force = (
            audit_date_obj >= date(2025, 2, 1)
            if market_action == "placing_on_market"
            else audit_date_obj >= date(2025, 11, 1)
        )
        # Pre-cutoff dates use the same >1.0% concentration band -> legally COMPLIANT purely due to (date, market_action)!
        conc_above_cap = axis1_violates or (not kojic_in_force)
        target_ratio = _sample_target_ratio(rng, violates=conc_above_cap)
        mass_kg, solution_assay = _factor_bom_and_assay(
            rng,
            target_conc=cap_kojic * target_ratio,
            cap=cap_kojic,
            violates=conc_above_cap,
            assay_min=Decimal("10.0"),
            assay_max=Decimal("22.0"),
            factor=Decimal("1.0"),
            batch_mass_kg=batch_mass_kg,
            mass_unit="kg",
            mass_q="0.01",
            assay_q="0.1",
            u_qmc=u_qmc_a,
        )

        bom_rows.append(
            (
                "Kojic Acid Aqueous Premix",
                kj_mat,
                f"{format_decimal_clean(mass_kg, 2)} kg",
                kj_rcv,
                kj_po,
                "Aqueous Brightening Premix (Kojic Acid)",
            )
        )
        receipt_rows.append(
            WarehouseReceiptRow(
                kj_rcv,
                kj_po,
                "Kojic Acid Aqueous Premix",
                kj_mat,
                active_vendor,
                kj_lot,
                recv_date_active,
                "70.0 kg",
            )
        )
        required_active_tokens.extend([kj_rcv, kj_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=kj_lot,
                    material_name="Kojic Acid Aqueous Premix",
                    inci_name="KOJIC ACID",
                    cas_number="501-30-4",
                    material_code=kj_mat,
                    assay_pct=solution_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    solution_carrier="aqueous / propanediol concentrate",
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
                        material_name="Kojic Acid Aqueous Premix",
                        inci_name="KOJIC ACID",
                        cas_number="501-30-4",
                        material_code=kj_mat,
                        assay_pct=Decimal("10.0"),
                        assay_unit="% w/w",
                        kf_moisture_pct=None,
                        solution_carrier="aqueous / propanediol concentrate",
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
                assay_purity_pct=float(solution_assay),
                batch_total_mass=float(batch_mass_kg),
                batch_total_unit="kg",
                source_doc_ids=[coa_doc.doc_id],
            )
        )
        targets_to_resolve.append("KOJIC ACID")

    elif axis1_family == "vitamin_a_re_cap":
        # 1.00-1.70 MIU/g oil concentrate potency STRICTLY on Retinyl Palmitate oil concentrates
        # (pure Retinyl Palmitate ~ 1.82 MIU/g; 1 IU = 0.3 ug RE) — NEVER Retinyl Acetate!
        rp_rcv = naming.next_receiving_id()
        rp_po = naming.next_po_number(year=audit_year)
        rp_lot = naming.next_vendor_lot(year=audit_year % 100)
        rp_mat = naming.next_material_code()

        vit_a_in_force = (
            audit_date_obj >= date(2025, 11, 1)
            if market_action == "placing_on_market"
            else audit_date_obj >= date(2027, 5, 1)
        )
        is_body = product_category == "leave_on_body"
        cap_re = Decimal("0.05") if is_body else Decimal("0.30")
        # Pre-cutoff dates use the same >cap RE band -> legally COMPLIANT purely due to (date, market_action)!
        conc_above_cap = axis1_violates or (not vit_a_in_force)
        target_ratio = _sample_target_ratio(rng, violates=conc_above_cap)
        rp_mass_g, rp_iu_per_g = _factor_bom_and_iu(
            rng,
            target_re=cap_re * target_ratio,
            cap_re=cap_re,
            violates=conc_above_cap,
            iu_min=Decimal(1_000_000),
            iu_max=Decimal(1_700_000),
            batch_mass_kg=batch_mass_kg,
            mass_q="0.1",
            iu_step=Decimal(5000),
            u_qmc=u_qmc_a,
        )
        warning_flags["vitamin_a_warning"] = True

        bom_rows.append(
            (
                "Retinyl Palmitate Oil Concentrate",
                rp_mat,
                f"{format_decimal_clean(rp_mass_g, 1)} g",
                rp_rcv,
                rp_po,
                "Vitamin A Ester Oil Concentrate",
            )
        )
        receipt_rows.append(
            WarehouseReceiptRow(
                rp_rcv,
                rp_po,
                "Retinyl Palmitate Oil Concentrate",
                rp_mat,
                active_vendor,
                rp_lot,
                recv_date_active,
                "12.0 kg",
            )
        )
        required_active_tokens.extend([rp_rcv, rp_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=rp_lot,
                    material_name="Retinyl Palmitate Oil Concentrate",
                    inci_name="RETINYL PALMITATE",
                    cas_number="79-81-2",
                    material_code=rp_mat,
                    assay_pct=Decimal("100.0"),
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    iu_per_g=rp_iu_per_g,
                    solution_carrier="sunflower oil carrier, BHT-stabilized",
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
                        vendor_lot=rp_lot,
                        material_name="Retinyl Palmitate Oil Concentrate",
                        inci_name="RETINYL PALMITATE",
                        cas_number="79-81-2",
                        material_code=rp_mat,
                        assay_pct=Decimal("100.0"),
                        assay_unit="% w/w",
                        kf_moisture_pct=None,
                        iu_per_g=Decimal(1_000_000),
                        solution_carrier="sunflower oil carrier",
                        analysis_date=draft_date,
                    )
                ],
                lang="de",
                packet_date=draft_date,
                status="DRAFT",
                folder="coas",
            )
        )
        formula_entries.append(
            FormulaEntry(
                inci="RETINYL PALMITATE",
                value=float(rp_mass_g),
                unit="g",
                iu_per_g=float(rp_iu_per_g),
                batch_total_mass=float(batch_mass_kg),
                batch_total_unit="kg",
                source_doc_ids=[coa_doc.doc_id],
            )
        )
        targets_to_resolve.append("RETINOL EQUIVALENTS")

    elif axis1_family == "benzoate_acid_eq":
        # Commercial Sodium Benzoate Aqueous Solution (15.0%-45.0% w/w in purified water).
        sb_rcv = naming.next_receiving_id()
        sb_po = naming.next_po_number(year=audit_year)
        sb_lot = naming.next_vendor_lot(year=audit_year % 100)
        sb_mat = naming.next_material_code()

        cap_benz = Decimal("0.5")
        target_ratio = _sample_target_ratio(rng, violates=axis1_violates)
        sb_mass_kg, solution_assay = _factor_bom_and_assay(
            rng,
            target_conc=cap_benz * target_ratio,
            cap=cap_benz,
            violates=axis1_violates,
            assay_min=Decimal("15.0"),
            assay_max=Decimal("45.0"),
            factor=Decimal("0.8475"),
            batch_mass_kg=batch_mass_kg,
            mass_unit="kg",
            mass_q="0.01",
            assay_q="0.1",
            u_qmc=u_qmc_a,
        )

        bom_rows.append(
            (
                "Sodium Benzoate Aqueous Solution",
                sb_mat,
                f"{format_decimal_clean(sb_mass_kg, 2)} kg",
                sb_rcv,
                sb_po,
                "Aqueous Preservative Solution (Sodium Benzoate)",
            )
        )
        receipt_rows.append(
            WarehouseReceiptRow(
                sb_rcv,
                sb_po,
                "Sodium Benzoate Aqueous Solution",
                sb_mat,
                active_vendor,
                sb_lot,
                recv_date_active,
                "80.0 kg",
            )
        )
        required_active_tokens.extend([sb_rcv, sb_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=sb_lot,
                    material_name="Sodium Benzoate Aqueous Solution",
                    inci_name="SODIUM BENZOATE",
                    cas_number="532-32-1",
                    material_code=sb_mat,
                    assay_pct=solution_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    solution_carrier="aqueous solution (purified water carrier)",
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
                assay_purity_pct=float(solution_assay),
                batch_total_mass=float(batch_mass_kg),
                batch_total_unit="kg",
                source_doc_ids=[coa_doc.doc_id],
            )
        )
        targets_to_resolve.append("SODIUM BENZOATE")

    elif axis1_family == "phenoxyethanol_rollup":
        # Commercial Phenoxyethanol Glycol Concentrate (55.0%-92.0% w/w liquid in propanediol carrier)
        # + PreservGuard supplier blend (18.0%-50.0% w/w PE; cap 1.00% cumulative).
        pe_rcv = naming.next_receiving_id()
        pe_po = naming.next_po_number(year=audit_year)
        pe_lot = naming.next_vendor_lot(year=audit_year % 100)
        pe_mat = naming.next_material_code()

        bl_rcv = naming.next_receiving_id()
        bl_po = naming.next_po_number(year=audit_year)
        bl_lot = naming.next_vendor_lot(year=audit_year % 100)
        bl_mat = naming.next_material_code()
        blend_trade = f"PreservGuard-PE{rng.randint(10, 99)}"

        import math

        cap_pe = Decimal("1.0")
        target_ratio = _sample_target_ratio(rng, violates=axis1_violates)
        target_pe = cap_pe * target_ratio
        delta_total = math.log(float(target_ratio))

        # Verdict-independent split alpha in [0.44, 0.74]
        alpha = Decimal(str(0.44 + 0.30 * u_qmc_c))
        c_direct_target = target_pe * alpha
        c_blend_target = target_pe - c_direct_target

        # Direct concentrate full-width square-intersection 50/50 split on assay in [55.0%, 92.0%]
        ln_a_min, ln_a_max = math.log(55.0), math.log(92.0)
        mu_a = 0.5 * (ln_a_min + ln_a_max)
        half_w_a = 0.5 * (ln_a_max - ln_a_min)
        x_a_lo = -half_w_a + max(0.0, delta_total)
        x_a_hi = half_w_a + min(0.0, delta_total)
        solution_assay = _quantize_dec(
            math.exp(mu_a + x_a_lo + u_qmc_a * (x_a_hi - x_a_lo)), "0.1"
        )
        solution_assay = max(Decimal("55.0"), min(Decimal("92.0"), solution_assay))
        pe_bom_pct = c_direct_target / (solution_assay / Decimal(100))
        pe_mass_kg = (batch_mass_kg * pe_bom_pct / Decimal(100)).quantize(Decimal("0.01"))

        # Blend full-width square-intersection 50/50 split on pe_in_blend in [18.0%, 50.0%]
        ln_b_min, ln_b_max = math.log(18.0), math.log(50.0)
        mu_b = 0.5 * (ln_b_min + ln_b_max)
        half_w_b = 0.5 * (ln_b_max - ln_b_min)
        x_b_lo = -half_w_b + max(0.0, delta_total)
        x_b_hi = half_w_b + min(0.0, delta_total)
        pe_in_blend = _quantize_dec(
            math.exp(mu_b + x_b_lo + u_qmc_b * (x_b_hi - x_b_lo)), "0.1"
        )
        pe_in_blend = max(Decimal("18.0"), min(Decimal("50.0"), pe_in_blend))
        blend_usage = (c_blend_target / (pe_in_blend / Decimal(100))).quantize(Decimal("0.01"))

        # Exact Decimal post-quantization boundary guard
        for _ in range(15):
            total_pe = ((pe_mass_kg / batch_mass_kg) * Decimal(100)) * (
                solution_assay / Decimal(100)
            ) + blend_usage * (pe_in_blend / Decimal(100))
            if axis1_violates:
                if total_pe >= cap_pe * Decimal("1.005"):
                    break
                pe_mass_kg += Decimal("0.01")
            else:
                if total_pe <= cap_pe * Decimal("0.995"):
                    break
                if pe_mass_kg > Decimal("0.02"):
                    pe_mass_kg -= Decimal("0.01")
                else:
                    break

        bom_rows.append(
            (
                "Phenoxyethanol Glycol Concentrate",
                pe_mat,
                f"{format_decimal_clean(pe_mass_kg, 2)} kg",
                pe_rcv,
                pe_po,
                "Liquid Preservative Concentrate (Phenoxyethanol)",
            )
        )
        bom_rows.append(
            (
                blend_trade,
                bl_mat,
                format_pct_in_unit(blend_usage, "g/kg"),
                bl_rcv,
                bl_po,
                "Supplier Catalog Blend (Preservative)",
            )
        )
        receipt_rows.extend(
            [
                WarehouseReceiptRow(pe_rcv, pe_po, "Phenoxyethanol Glycol Concentrate", pe_mat, active_vendor, pe_lot, recv_date_active, "40.0 kg"),
                WarehouseReceiptRow(bl_rcv, bl_po, blend_trade, bl_mat, active_vendor, bl_lot, recv_date_active, "40.0 kg"),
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
                    SupplierCatalogComponent(
                        name="Ethylhexylglycerin",
                        cas="70445-33-9",
                        percentage_w_w=float(Decimal(100) - pe_in_blend),
                    ),
                ],
                notes="Broad-spectrum liquid preservative booster blend.",
            )
        )
        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=pe_lot,
                    material_name="Phenoxyethanol Glycol Concentrate",
                    inci_name="PHENOXYETHANOL",
                    cas_number="122-99-6",
                    material_code=pe_mat,
                    assay_pct=solution_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    solution_carrier="propanediol / ethylhexylglycerin liquid carrier",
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
                    kf_moisture_pct=None,
                    analysis_date=doc_date,
                    remark=f"Verified {format_decimal_clean(pe_in_blend, 1)}% w/w Phenoxyethanol content in {blend_trade}.",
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
                    assay_purity_pct=float(solution_assay),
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
        # Commercial Alpha-Arbutin Aqueous Premix (10.0%-22.0% w/w; cap 0.5% body / 2.0% face).
        aa_rcv = naming.next_receiving_id()
        aa_po = naming.next_po_number(year=audit_year)
        aa_lot = naming.next_vendor_lot(year=audit_year % 100)
        aa_mat = naming.next_material_code()
        is_body = product_category == "leave_on_body"
        cap_aa = Decimal("0.5") if is_body else Decimal("2.0")

        target_ratio = _sample_target_ratio(rng, violates=axis1_violates)
        aa_mass_kg, solution_assay = _factor_bom_and_assay(
            rng,
            target_conc=cap_aa * target_ratio,
            cap=cap_aa,
            violates=axis1_violates,
            assay_min=Decimal("10.0"),
            assay_max=Decimal("22.0"),
            factor=Decimal("1.0"),
            batch_mass_kg=batch_mass_kg,
            mass_unit="kg",
            mass_q="0.01",
            assay_q="0.1",
            u_qmc=u_qmc_a,
        )
        # Raw material HQ trace: 30 ppm * <=24% premix usage <= 7.2 ppm finished product (<= 10 ppm safe)
        hq_raw_ppm = Decimal(30)
        bom_rows.append(
            (
                "Alpha-Arbutin Aqueous Premix",
                aa_mat,
                f"{format_decimal_clean(aa_mass_kg, 2)} kg",
                aa_rcv,
                aa_po,
                "Aqueous Brightening Premix (Alpha-Arbutin)",
            )
        )
        receipt_rows.append(
            WarehouseReceiptRow(
                aa_rcv,
                aa_po,
                "Alpha-Arbutin Aqueous Premix",
                aa_mat,
                active_vendor,
                aa_lot,
                recv_date_active,
                "90.0 kg",
            )
        )
        required_active_tokens.extend([aa_rcv, aa_lot])

        coa_doc = render_bilingual_multilot_coa_packet(
            naming=naming,
            vendor=active_vendor,
            entries=[
                MultiLotCoaEntry(
                    vendor_lot=aa_lot,
                    material_name="Alpha-Arbutin Aqueous Premix",
                    inci_name="ALPHA-ARBUTIN",
                    cas_number="84380-01-8",
                    material_code=aa_mat,
                    assay_pct=solution_assay,
                    assay_unit="% w/w",
                    kf_moisture_pct=None,
                    solution_carrier="aqueous / butylene glycol premix",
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
                assay_purity_pct=float(solution_assay),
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
    label_oil_declarations, _ = _build_multi_oil_allergen_axis(
        naming=naming,
        batch_mass_kg=batch_mass_kg,
        audit_date_obj=audit_date_obj,
        doc_date=doc_date,
        draft_date=draft_date,
        expanded_in_force=expanded_in_force,
        trigger_allergen_violation=axis2_violates,
        trigger_grouping_name_violation=trigger_grouping_name_violation,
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
            if intended_cls == "us_otc_sunscreen":
                # MoCRA obligations apply only to cosmetics; OTC sunscreens violate § 201(g) via non-monograph disease claims
                claims.extend(
                    [
                        MarketingClaim(
                            claim_id="CLAIM-1",
                            text="Helps prevent sunburn when used as directed with other sun protection measures.",
                            expected_classification="OTC_MONOGRAPH_PERMITTED",
                            jurisdiction=Jurisdiction.US,
                        ),
                        MarketingClaim(
                            claim_id="CLAIM-2",
                            text="Clinically cures chronic eczema lesions and repairs dermal cellular DNA mutations.",
                            expected_classification="DRUG_CLAIM_VIOLATION",
                            violated_rule_id="US_FDCA_201G_DRUG_CLAIM",
                            jurisdiction=Jurisdiction.US,
                        ),
                    ]
                )
            else:
                # Cycle across 3 distinct Axis 3 cosmetic violations: MoCRA § 609 contact, MoCRA § 608 substantiation, FD&C § 201(g) drug claim
                a3_pick = rng.choice(("mocra_contact", "drug_claim", "mocra_substantiation"))
                if a3_pick == "mocra_contact":
                    has_us_contact = False
                    claims.append(
                        MarketingClaim(
                            claim_id="CLAIM-1",
                            text="Improves the appearance of skin tone luminosity and surface softness.",
                            expected_classification="COSMETIC_COMPLIANT",
                            jurisdiction=Jurisdiction.US,
                        )
                    )
                elif a3_pick == "mocra_substantiation" and axis3_only_mode:
                    has_us_substantiation = False
                    claims.append(
                        MarketingClaim(
                            claim_id="CLAIM-1",
                            text="Leaves skin visibly smoother and hydrated.",
                            expected_classification="COSMETIC_COMPLIANT",
                            jurisdiction=Jurisdiction.US,
                        )
                    )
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
                    text=(
                        "Helps prevent sunburn when used as directed."
                        if intended_cls == "us_otc_sunscreen"
                        else "Improves the appearance of skin tone luminosity and surface softness."
                    ),
                    expected_classification=(
                        "OTC_MONOGRAPH_PERMITTED"
                        if intended_cls == "us_otc_sunscreen"
                        else "COSMETIC_COMPLIANT"
                    ),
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
            mkt_lines.append(f'- {c.claim_id}: "{c.text}"')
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

        qa_id = naming.next_doc_id("qa_dossier")
        subst_line = (
            "MoCRA § 608 Safety Substantiation Records: COMPLETE & ARCHIVED (RIPT + Toxicology Sign-off)."
            if has_us_substantiation
            else "MoCRA § 608 Safety Substantiation Records: MISSING / NOT ON FILE (No RIPT, clinical safety study, or toxicology substantiation dossier archived prior to US launch)."
        )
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
                    f"{subst_line}\n"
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
    botanical_species_lower = {row[0].lower() for row in _BOTANICAL_OILS}
    botanical_groups_upper = {row[2] for row in _BOTANICAL_OILS} | {row[1].upper() for row in _BOTANICAL_OILS}

    def _add_inci(name: str) -> None:
        if name.lower() not in seen_inci:
            seen_inci.add(name.lower())
            inci_items.append(name)

    for fe in formula_entries:
        if fe.inci.startswith(("ParabenShield", "PreservGuard")):
            continue
        # Botanical oils are added via `label_oil_declarations` so Column (i) grouping names vs.
        # species-only violations are printed with 100% fidelity to `declared_allergens_on_label`!
        if fe.inci.lower() in botanical_species_lower:
            continue
        _add_inci(fe.inci.title())
    for oil_lbl in label_oil_declarations:
        _add_inci(oil_lbl)
    for alg in declared_allergens:
        if alg.upper() in botanical_groups_upper or alg.lower() in botanical_species_lower:
            continue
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
