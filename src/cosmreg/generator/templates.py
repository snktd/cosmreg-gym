"""Unified symmetric QMS naming factory, naturalistic templates, and procedural distractor generator.

Anti-shortcut invariant: active scenario files and distractor files share IDENTICAL
``doc_id``, ``lot_number``, ``material_code``, ``sku``, ``filename``, and ``vendor``
naming grammars—zero ``GLOT-``, ``GDIST-``, ``DIST-``, ``DLOT-``, ``ACT-``, or ``SIB-``
giveaway prefixes anywhere in a Gate 3 workspace.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from cosmreg.generator.config import DifficultyPreset, SplitName
from cosmreg.schemas import DocumentArtifact, SupplierCatalogComponent, SupplierCatalogEntry

# Safe, zero-trigger cosmetic excipients used to pad realistic 4-24 ingredient BOMs.
# None of these trigger any EU Annex II/III/V/VI or US FDA rule, nor any OOD holdout family.
SAFE_EXCIPIENTS: tuple[tuple[str, str, float, str], ...] = (
    ("Aqua (Water)", "Solvent", 55.0, "AQ"),
    ("Glycerin", "Humectant", 5.0, "GL"),
    ("Caprylic/Capric Triglyceride", "Emollient", 4.5, "CT"),
    ("Squalane", "Emollient", 3.5, "SQ"),
    ("Propanediol", "Humectant", 3.0, "PR"),
    ("Butylene Glycol", "Humectant", 2.5, "BG"),
    ("Pentylene Glycol", "Solvent / Humectant", 2.0, "PG"),
    ("Cetearyl Alcohol", "Emulsifier / Thickener", 2.5, "CA"),
    ("Glyceryl Stearate", "Emulsifier", 2.0, "GS"),
    ("Cetearyl Olivate", "Emulsifier", 1.8, "CO"),
    ("Sorbitan Olivate", "Emulsifier", 1.2, "SO"),
    ("Dimethicone", "Skin Conditioning", 2.0, "DM"),
    ("Butyrospermum Parkii (Shea) Butter", "Emollient", 2.2, "SH"),
    ("Simmondsia Chinensis (Jojoba) Seed Oil", "Emollient", 1.5, "JO"),
    ("Niacinamide", "Skin Conditioning", 2.0, "NI"),
    ("Panthenol", "Humectant", 1.0, "PA"),
    ("Allantoin", "Skin Soothing", 0.3, "AL"),
    ("Bisabolol", "Skin Soothing", 0.2, "BI"),
    ("Tocopherol", "Antioxidant", 0.25, "TO"),
    ("Sodium Hyaluronate", "Humectant", 0.15, "HA"),
    ("Xanthan Gum", "Viscosity Controlling", 0.35, "XA"),
    ("Carbomer", "Viscosity Controlling", 0.25, "CB"),
    ("Cetyl Alcohol", "Emulsion Stabilizer", 1.2, "CE"),
    ("Disodium EDTA", "Chelating Agent", 0.10, "ED"),
    ("Ethylhexylglycerin", "Skin Conditioning", 0.40, "EG"),
    ("Coco-Glucoside", "Mild Surfactant", 4.0, "CG"),
    ("Sodium Cocoyl Glutamate", "Mild Surfactant", 3.5, "SC"),
)

SAFE_EXCIPIENT_NAMES_LOWER: frozenset[str] = frozenset(e[0].lower() for e in SAFE_EXCIPIENTS)

TRAIN_VAL_BRANDS: tuple[str, ...] = (
    "Aurelia Derm Laboratories",
    "Verve Botanicals SAS",
    "Solis Clinical Skincare",
    "NaturaPure Formulations",
    "Lumiere Derma GmbH",
    "CeraMedix Labs",
    "Boreal Skin Science",
    "Marais Cosmetiques",
)

OOD_BRANDS: tuple[str, ...] = (
    "Helios Apothecary BV",
    "Nordic Veil Cosmetics",
    "Kinetix Derma Research",
    "Alba Botanica Europa",
)

TRAIN_VAL_VENDORS: tuple[str, ...] = (
    "ChemNova Specialty Ingredients",
    "RheinBio Actives GmbH",
    "Provence AromaTech SAS",
    "SynCore Materials Inc.",
    "Alpine Formulation Supply",
    "NordChem Functional Polymers",
)

OOD_VENDORS: tuple[str, ...] = (
    "Iberia Fine Chemicals SL",
    "Vanguard UV & Ester Labs",
    "Celtic Botanical Extracts Ltd.",
    "Helvetia Fine Actives AG",
)

TRAIN_VAL_QA_LEADS: tuple[str, ...] = (
    "Dr. H. Moreau, EU Regulatory Affairs",
    "S. Lindholm, Senior Formulation Chemist",
    "M. Patel, QA Release Manager",
    "E. Kowalski, Supply Chain QA",
    "L. Rossi, Stability & QC Lead",
)

OOD_QA_LEADS: tuple[str, ...] = (
    "Dr. A. Van Der Berg, Regulatory Director",
    "K. Takahashi, Principal Formulator",
    "C. O'Connor, Batch Disposition QA",
)

_DOC_TYPE_TO_ID_TAG: dict[str, str] = {
    "formula_sheet": "MF",
    "supplier_coa": "COA",
    "supplier_tds": "TDS",
    "fragrance_allergen_cert": "ALG",
    "marketing_copy": "MKT",
    "revision_email": "EML",
    "label_draft": "LBL",
    "qc_lab_report": "QC",
    "qa_dossier": "QA",
    "change_control": "CC",
    "receiving_log": "RCV",
    "shipping_doc": "SHP",
}

_DOC_TYPE_TO_FILE_PREFIX: dict[str, str] = {
    "formula_sheet": "mf",
    "supplier_coa": "coa",
    "supplier_tds": "tds",
    "fragrance_allergen_cert": "allergen",
    "marketing_copy": "claims",
    "revision_email": "email",
    "label_draft": "label",
    "qc_lab_report": "qc",
    "qa_dossier": "qa",
    "change_control": "cc",
    "receiving_log": "rcv",
    "shipping_doc": "shipping",
}

_SKU_TAGS: tuple[str, ...] = ("SER", "CRM", "BDY", "TON", "WSH", "RET", "FLD", "UVF", "BLM", "LIP")


@dataclass
class QmsNamingFactory:
    """Single source of truth for all active and distractor QMS identifiers in an episode.

    Guarantees collision-free generation and 100% format symmetry between active files
    and distractor files across ``doc_id``, ``lot_number``, ``material_code``, ``sku``,
    ``filename``, and ``vendor``.
    """

    rng: random.Random
    split: SplitName
    used_doc_ids: set[str] = field(default_factory=set)
    used_lots: set[str] = field(default_factory=set)
    used_mat_codes: set[str] = field(default_factory=set)
    used_skus: set[str] = field(default_factory=set)
    used_filenames: set[str] = field(default_factory=set)
    used_rcv_ids: set[str] = field(default_factory=set)
    used_pos: set[str] = field(default_factory=set)
    used_vendor_lots: set[str] = field(default_factory=set)

    def pick_vendor(self) -> str:
        pool = OOD_VENDORS if self.split in ("ood_test", "ood_heldout_only") else TRAIN_VAL_VENDORS
        return self.rng.choice(pool)

    def pick_brand(self) -> str:
        pool = OOD_BRANDS if self.split in ("ood_test", "ood_heldout_only") else TRAIN_VAL_BRANDS
        return self.rng.choice(pool)

    def pick_qa_lead(self) -> str:
        pool = OOD_QA_LEADS if self.split in ("ood_test", "ood_heldout_only") else TRAIN_VAL_QA_LEADS
        return self.rng.choice(pool)

    def next_doc_id(self, doc_type: str) -> str:
        """Emit symmetric opaque QMS document ID: ``QMS-<TAG>-<4 digits>``."""
        tag = _DOC_TYPE_TO_ID_TAG.get(doc_type, "DOC")
        for _ in range(500):
            cand = f"QMS-{tag}-{self.rng.randint(1000, 9999)}"
            if cand not in self.used_doc_ids:
                self.used_doc_ids.add(cand)
                return cand
        raise RuntimeError(f"Exhausted doc_id space for {doc_type}")

    def next_lot_id(self, material_prefix: str = "RM", *, year: int = 25) -> str:
        """Emit symmetric material lot ID: ``<2L>-<YY>-<3 digits><1L>`` (e.g. ``PE-25-418A``)."""
        pref = "".join(ch for ch in material_prefix.upper() if ch.isalpha())[:2].ljust(2, "X")
        for _ in range(500):
            letter = chr(ord("A") + self.rng.randint(0, 25))
            cand = f"{pref}-{year:02d}-{self.rng.randint(100, 999)}{letter}"
            if cand not in self.used_lots:
                self.used_lots.add(cand)
                return cand
        raise RuntimeError(f"Exhausted lot_id space for prefix {pref}")

    def next_receiving_id(self) -> str:
        """Emit symmetric internal warehouse receiving ID: ``RCV-<4 digits>``."""
        for _ in range(500):
            cand = f"RCV-{self.rng.randint(1000, 9999)}"
            if cand not in self.used_rcv_ids:
                self.used_rcv_ids.add(cand)
                return cand
        raise RuntimeError("Exhausted receiving_id space")

    def next_po_number(self, *, year: int = 2026) -> str:
        """Emit symmetric purchase order reference: ``PO-<YYYY>-<4 digits>``."""
        for _ in range(500):
            cand = f"PO-{year}-{self.rng.randint(1000, 9999)}"
            if cand not in self.used_pos:
                self.used_pos.add(cand)
                return cand
        raise RuntimeError("Exhausted PO number space")

    def next_vendor_lot(self, *, year: int = 26) -> str:
        """Emit symmetric supplier vendor lot code: ``VL-<YY>-<3 digits><1L>`` (e.g. ``VL-26-814D``)."""
        for _ in range(500):
            letter = chr(ord("A") + self.rng.randint(0, 25))
            cand = f"VL-{year:02d}-{self.rng.randint(100, 999)}{letter}"
            if cand not in self.used_vendor_lots and cand not in self.used_lots:
                self.used_vendor_lots.add(cand)
                return cand
        raise RuntimeError("Exhausted vendor_lot space")

    def next_material_code(self) -> str:
        """Emit symmetric material code: ``MAT-<4 digits>``."""
        for _ in range(500):
            cand = f"MAT-{self.rng.randint(1000, 9999)}"
            if cand not in self.used_mat_codes:
                self.used_mat_codes.add(cand)
                return cand
        raise RuntimeError("Exhausted material_code space")

    def next_sku(self, tag: str | None = None) -> str:
        """Emit symmetric finished-product SKU: ``SKU-<3L>-<3 digits>``."""
        t = (tag or self.rng.choice(_SKU_TAGS)).upper()[:3]
        for _ in range(500):
            cand = f"SKU-{t}-{self.rng.randint(100, 999)}"
            if cand not in self.used_skus:
                self.used_skus.add(cand)
                return cand
        raise RuntimeError(f"Exhausted SKU space for tag {t}")

    def make_filename(self, doc_type: str, key: str) -> str:
        """Emit symmetric filename: ``<type_prefix>_<normalized_key>.txt``."""
        pref = _DOC_TYPE_TO_FILE_PREFIX.get(doc_type, "doc")
        slug = key.lower().replace("-", "_").replace(" ", "_")
        cand = f"{pref}_{slug}.txt"
        if cand not in self.used_filenames:
            self.used_filenames.add(cand)
            return cand
        for idx in range(2, 500):
            alt = f"{pref}_{slug}_{idx}.txt"
            if alt not in self.used_filenames:
                self.used_filenames.add(alt)
                return alt
        raise RuntimeError(f"Exhausted filename space for {cand}")


@dataclass(frozen=True)
class EpisodeIdentity:
    scenario_id: str
    sku: str
    brand: str
    vendor: str
    qa_lead: str
    product_name: str
    sku_slug: str
    batch_id: str


def build_episode_identity(
    naming: QmsNamingFactory,
    *,
    seed: int,
    split: SplitName,
    product_noun: str,
    sku_tag: str,
) -> EpisodeIdentity:
    """Build deterministic, split-disjoint brand/SKU/batch identifiers via ``QmsNamingFactory``."""
    adjectives_tv = (
        "HydraCalm",
        "VelvetBarrier",
        "PureBalance",
        "ClearRestore",
        "SilkyRepair",
        "BotaniShield",
        "DermaSmooth",
        "LumiCalm",
    )
    adjectives_ood = (
        "SolarVanguard",
        "GlacierShield",
        "PrismGuard",
        "KinetiBright",
    )
    adj = naming.rng.choice(
        adjectives_ood if split in ("ood_test", "ood_heldout_only") else adjectives_tv
    )
    split_code = {"train": "TR", "val": "VL", "ood_test": "OD", "ood_heldout_only": "HO"}[split]
    sku = naming.next_sku(sku_tag)
    sku_slug = sku.lower().replace("-", "_")
    batch_id = f"B-{naming.rng.randint(100000, 999999)}"
    scenario_id = f"G3-{split_code}-{seed:06d}"

    return EpisodeIdentity(
        scenario_id=scenario_id,
        sku=sku,
        brand=naming.pick_brand(),
        vendor=naming.pick_vendor(),
        qa_lead=naming.pick_qa_lead(),
        product_name=f"{adj} {product_noun}",
        sku_slug=sku_slug,
        batch_id=batch_id,
    )


def pick_filler_rows(
    naming: QmsNamingFactory,
    *,
    preset: DifficultyPreset,
    active_count: int,
    exclude_incis: set[str] | None = None,
) -> list[tuple[str, str, float, str, str]]:
    """Select realistic excipient filler rows sized to the preset's BOM range.

    Returns tuples of ``(inci_display, function, pct_w_w, mat_code, lot_id)`` using
    the same unified ``QmsNamingFactory`` as active rows.
    """
    excl = {e.upper() for e in (exclude_incis or set())}
    lo, hi = preset.bom_ingredient_range
    target_total = naming.rng.randint(lo, hi)
    needed = max(2, target_total - active_count)

    pool = [
        item
        for item in SAFE_EXCIPIENTS
        if item[0].upper() not in excl and item[0] != "Aqua (Water)"
    ]
    naming.rng.shuffle(pool)
    chosen = pool[: max(1, needed - 1)]

    rows: list[tuple[str, str, float, str, str]] = []
    rows.append(
        (
            "Aqua (Water)",
            "Solvent",
            58.0,
            naming.next_material_code(),
            naming.next_lot_id("AQ"),
        )
    )
    for inci, func, base_pct, pref in chosen:
        jitter = round(base_pct * naming.rng.uniform(0.75, 1.25), 2)
        rows.append(
            (
                inci,
                func,
                max(0.05, jitter),
                naming.next_material_code(),
                naming.next_lot_id(pref),
            )
        )
    return rows


@dataclass(frozen=True)
class FormulaLineItem:
    material_name: str
    inci_or_note: str
    amount_display: str
    material_code: str
    lot_number: str
    function: str = "Active / Functional"


def render_formula_sheet(
    rng: random.Random,
    *,
    identity: EpisodeIdentity,
    revision: str,
    effective_date: str,
    product_category: str,
    batch_header: str,
    items: list[FormulaLineItem],
    extra_notes: list[str] | None = None,
) -> str:
    """Render a naturalistic Master Formula / Batch Ticket using 1 of 3 randomized layouts."""
    style = rng.choice(("markdown_table", "ascii_ticket", "kv_cards"))
    lines: list[str] = [
        f"MASTER FORMULA / MANUFACTURING RECORD — {identity.sku} ({identity.product_name})",
        f"Brand Owner: {identity.brand} | Revision: {revision} | Date: {effective_date}",
        f"Batch Ticket: {identity.batch_id} | Category: {product_category} | {batch_header}",
        "",
    ]

    if style == "markdown_table":
        lines.append("| Material / Trade Name | INCI / Spec | Qty / Conc | Material Code | Lot ID | Function |")
        lines.append("|---|---|---|---|---|---|")
        for it in items:
            lines.append(
                f"| {it.material_name} | {it.inci_or_note} | {it.amount_display} | "
                f"{it.material_code} | {it.lot_number} | {it.function} |"
            )
    elif style == "ascii_ticket":
        lines.append("LINE  MATERIAL                      QTY / CONC         MAT CODE      LOT ID          SPEC / NOTES")
        lines.append("-" * 98)
        for idx, it in enumerate(items, start=1):
            lines.append(
                f"{idx:02d}    {it.material_name:<28}  {it.amount_display:<17}  "
                f"{it.material_code:<12}  {it.lot_number:<14}  {it.inci_or_note}"
            )
    else:
        for idx, it in enumerate(items, start=1):
            lines.append(
                f"[{idx:02d}] {it.material_name} ({it.inci_or_note}) — Amount: {it.amount_display} "
                f"| Code: {it.material_code} | Lot: {it.lot_number} | Role: {it.function}"
            )

    if extra_notes:
        lines.append("")
        lines.append("PROCESSING & FORMULATION NOTES:")
        for note in extra_notes:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"


def build_procedural_distractors(
    naming: QmsNamingFactory,
    *,
    preset: DifficultyPreset,
    forbidden_tokens: list[str],
) -> tuple[list[DocumentArtifact], list[SupplierCatalogEntry]]:
    """Generate realistic QMS distractor documents + safe supplier catalog entries using ``naming``.

    All distractor ``doc_id``, ``lot_number``, ``material_code``, ``sku``, ``filename``,
    and ``vendor`` values come from the EXACT same ``QmsNamingFactory`` as active scenario
    documents—preventing any prefix-based shortcutting.
    """
    lo, hi = preset.extra_procedural_distractors
    count = naming.rng.randint(lo, hi)
    forbidden_low = [t.lower() for t in forbidden_tokens if t.strip()]

    # Realistic multi-folder QMS document blueprints sharing prefixes with active materials
    raw_specs: tuple[tuple[str, str, str, str, str], ...] = (
        ("Glycerin USP 99.7%", "GL", "coas", "supplier_coa", "GC Assay Purity: 99.7% w/w; Heavy metals < 1 ppm; Disposition: RELEASED."),
        ("Squalane Botanical Grade", "SQ", "coas", "supplier_coa", "HPLC Purity: 99.3% w/w; Peroxide value < 1.0 meq/kg; Disposition: RELEASED."),
        ("Niacinamide PC Cosmetic Grade", "NI", "coas", "supplier_coa", "HPLC Assay Purity: 99.5% w/w; Nicotinic acid < 60 ppm; Disposition: RELEASED."),
        ("Propanediol Bio-Fermented", "PR", "coas", "supplier_coa", "Assay Purity: 99.8% w/w; Karl Fischer moisture 0.04%; Disposition: RELEASED."),
        ("Phenoxyethanol Cosmetic Grade", "PE", "coas", "supplier_coa", "GC Assay Purity: 99.4% w/w; Free phenol < 3 ppm; Disposition: RELEASED."),
        ("Salicylic Acid Fine Powder", "SA", "coas", "supplier_coa", "HPLC Assay Purity: 99.6% w/w; Melting range 158-161 C; Disposition: RELEASED."),
        ("Sodium Benzoate NF Granular", "SB", "coas", "supplier_coa", "Assay Purity: 99.2% w/w; Loss on drying 0.3%; Disposition: RELEASED."),
        ("Alpha-Arbutin Crystalline", "AA", "coas", "supplier_coa", "HPLC Assay Purity: 99.1% w/w; Free hydroquinone < 1 ppm; Disposition: RELEASED."),
        ("Caprylic/Capric Triglyceride", "CT", "tds", "supplier_tds", "Specific Gravity (20 C): 0.945 g/mL; Acid value < 0.1 mg KOH/g."),
        ("Panthenol D-75 Aqueous Solution", "PA", "tds", "supplier_tds", "Active D-Panthenol: 75.0% w/w in deionized water; SG (20 C): 1.11 g/mL."),
        ("Benzoic Acid Solution 10%", "BA", "tds", "supplier_tds", "Specific Gravity (20 C): 1.04 g/mL; pH 3.2; Shelf life 24 months."),
        ("Sorbitan Olivate Emulsifier", "SO", "tds", "supplier_tds", "HLB Value: 4.7; Melting range 62-66 C; Plant-derived ester wax."),
        ("BotaniMist Fragrance Base", "FR", "allergens", "fragrance_allergen_cert", "GC-MS Reg (EU) 2023/1545 Panel: Linalool 0.06% w/w; Limonene 0.05% w/w; All others ND."),
        ("CedarLeaf Aromatic Oil", "FR", "allergens", "fragrance_allergen_cert", "GC-MS Reg (EU) 2023/1545 Panel: Citronellol 0.03% w/w; Geraniol 0.02% w/w; All others ND."),
        ("Chamomile Steam Extract", "EX", "allergens", "fragrance_allergen_cert", "GC-MS Reg (EU) 2023/1545 Panel: All 81 regulated allergens < 0.0005% w/w (Not Detected)."),
        ("Microbial & Water Activity Panel", "QC", "qc_labs", "qc_lab_report", "TAMC < 10 CFU/g; TYMC < 10 CFU/g; Specified pathogens absent; PASS."),
        ("Stability Viscosity & pH Check (T=3M)", "QC", "qc_labs", "qc_lab_report", "40 C / 75% RH 12-week pull: pH 5.45 (spec 5.2-5.8); Viscosity 18,400 cP; PASS."),
        ("Headspace Volatile Screening", "DM", "qc_labs", "qc_lab_report", "GC-HS Screening: Total volatile organics within internal QC specification; PASS."),
        ("Xanthan Gum Cosmetic Clear", "XA", "receiving", "receiving_log", "Received 4 fiber drums (100 kg net); Seal intact; QA receiving inspection PASS."),
        ("Shea Butter Refined Grade", "SH", "receiving", "receiving_log", "Received 10 cartons (250 kg net); Ambient warehouse bay 3; Released for use."),
        ("Allantoin Micronized USP", "AL", "receiving", "receiving_log", "Received 2 drums (50 kg net); COA matched at dock; Released to inventory."),
        ("Supplier Portal Maintenance Notice", "EM", "emails", "revision_email", "Scheduled QMS document portal index refresh completed with zero missing attachments."),
        ("Packaging Artwork Proof Routing", "EM", "emails", "revision_email", "Secondary carton typography proof signed off by Regulatory & Brand Marketing."),
        ("Filling Line Calibration Record", "CC", "change_control", "change_control", "Routine gravimetric filler calibration verified within +/- 0.4% tolerance; no formula impact."),
        ("Vendor Packaging Carton Spec Update", "CC", "change_control", "change_control", "Updated FSC paperboard gsm from 300 to 320 gsm on outer folding carton; zero formula change."),
    )

    # Also build 2-3 sibling finished-product SKU formula/label pairs so even SKU-level folders look symmetric
    sibling_skus = [naming.next_sku() for _ in range(3)]
    distractors: list[DocumentArtifact] = []

    is_messy = preset.name == "messy_compound"
    for sib_idx, sib_sku in enumerate(sibling_skus):
        if len(distractors) >= count:
            break
        sib_slug = sib_sku.lower().replace("-", "_")
        sib_brand = naming.pick_brand()
        sib_date = f"2026-{naming.rng.randint(1, 9):02d}-{naming.rng.randint(1, 27):02d}" if is_messy else f"2025-{naming.rng.randint(1, 9):02d}-{naming.rng.randint(1, 27):02d}"
        sib_lot_g = naming.next_receiving_id() if is_messy else naming.next_lot_id("GL")
        sib_lot_p = naming.next_receiving_id() if is_messy else naming.next_lot_id("PE")
        sib_mat_g = naming.next_material_code()
        sib_mat_p = naming.next_material_code()
        mf_id = naming.next_doc_id("formula_sheet")
        if is_messy:
            mf_content = (
                f"MASTER FORMULA / MANUFACTURING RECORD — {sib_sku} (HydraLine Standard Cream {sib_idx + 1})\n"
                f"Brand Owner: {sib_brand} | Revision: Rev 1.0 | Date: {sib_date}\n"
                f"Batch Ticket: B-{naming.rng.randint(100000, 999999)} | Category: leave_on_face | Basis: 100.0% w/w\n\n"
                f"- Aqua (Water): 84.30% w/w | {naming.next_material_code()} | {naming.next_receiving_id()} ({naming.next_po_number(year=2026)})\n"
                f"- Glycerin: 6.00% w/w | {sib_mat_g} | {sib_lot_g} ({naming.next_po_number(year=2026)})\n"
                f"- Squalane: 4.00% w/w | {naming.next_material_code()} | {naming.next_receiving_id()} ({naming.next_po_number(year=2026)})\n"
                f"- Cetearyl Alcohol: 5.00% w/w | {naming.next_material_code()} | {naming.next_receiving_id()} ({naming.next_po_number(year=2026)})\n"
                f"- Phenoxyethanol: 0.70% w/w | {sib_mat_p} | {sib_lot_p} ({naming.next_po_number(year=2026)})\n"
            )
        else:
            mf_content = (
                f"MASTER FORMULA / MANUFACTURING RECORD — {sib_sku} (HydraLine Standard Cream {sib_idx + 1})\n"
                f"Brand Owner: {sib_brand} | Revision: Rev 1.0 | Date: {sib_date}\n"
                f"Batch Ticket: B-{naming.rng.randint(100000, 999999)} | Category: leave_on_face | Basis: 100.0% w/w\n\n"
                f"- Aqua (Water): 84.30% w/w | {naming.next_material_code()} | {naming.next_lot_id('AQ')}\n"
                f"- Glycerin: 6.00% w/w | {sib_mat_g} | {sib_lot_g}\n"
                f"- Squalane: 4.00% w/w | {naming.next_material_code()} | {naming.next_lot_id('SQ')}\n"
                f"- Cetearyl Alcohol: 5.00% w/w | {naming.next_material_code()} | {naming.next_lot_id('CA')}\n"
                f"- Phenoxyethanol: 0.70% w/w | {sib_mat_p} | {sib_lot_p}\n"
            )
        if not any(tok in mf_content.lower() for tok in forbidden_low):
            distractors.append(
                DocumentArtifact(
                    doc_id=mf_id,
                    doc_type="formula_sheet",
                    title=f"Master Formula — {sib_sku} (HydraLine Standard Cream {sib_idx + 1})",
                    date=sib_date,
                    status="ACTIVE",
                    content=mf_content,
                    filename=naming.make_filename("formula_sheet", f"{sib_slug}_rev1"),
                    folder="formulas",
                    sku=sib_sku,
                )
            )
        if len(distractors) < count:
            lbl_id = naming.next_doc_id("label_draft")
            lbl_content = (
                f"HYDRALINE STANDARD CREAM {sib_idx + 1} — 50 mL e\n"
                "INCI: Aqua, Glycerin, Squalane, Cetearyl Alcohol, Phenoxyethanol.\n"
                f"Responsible Person: {sib_brand}, Paris, France.\n"
            )
            if not any(tok in lbl_content.lower() for tok in forbidden_low):
                distractors.append(
                    DocumentArtifact(
                        doc_id=lbl_id,
                        doc_type="label_draft",
                        title=f"EU Label Artwork — {sib_sku}",
                        date=sib_date,
                        status="ACTIVE",
                        content=lbl_content,
                        filename=naming.make_filename("label_draft", f"{sib_slug}_eu"),
                        folder="labels",
                        sku=sib_sku,
                    )
                )

    attempts = 0
    while len(distractors) < count and attempts < count * 3:
        attempts += 1
        mat_name, lot_pref, folder, doc_type, detail = naming.rng.choice(raw_specs)
        vendor = naming.pick_vendor()
        qa_lead = naming.pick_qa_lead()
        use_vlot = is_messy and doc_type in ("supplier_coa", "fragrance_allergen_cert", "receiving_log", "qc_lab_report")
        lot_id = (
            naming.next_vendor_lot(year=naming.rng.choice((25, 26)))
            if use_vlot
            else naming.next_lot_id(lot_pref, year=naming.rng.choice((24, 25)))
        )
        mat_code = naming.next_material_code()
        date_str = (
            f"2026-{naming.rng.randint(8, 10):02d}-{naming.rng.randint(1, 27):02d}"
            if is_messy
            else f"2025-{naming.rng.randint(1, 10):02d}-{naming.rng.randint(1, 27):02d}"
        )
        sku_val = None if preset.lot_indexed_raw_docs else naming.rng.choice(sibling_skus)

        if doc_type == "change_control":
            cc_code = f"{naming.rng.choice(('ECO', 'CAPA'))}-{'2026' if is_messy else '2025'}-{naming.rng.randint(100, 999)}"
            title = f"{cc_code} — {mat_name}"
            file_key = cc_code
            content = (
                f"QUALITY CHANGE RECORD — {cc_code}\n"
                f"Date: {date_str} | QA Sign-off: {qa_lead}\n"
                f"Reference Material: {mat_name} ({mat_code}) | Lot: {lot_id}\n"
                f"Summary: {detail}\n"
            )
            lot_field: str | None = None if is_messy else lot_id
            mat_field: str | None = mat_code
        elif doc_type == "revision_email":
            ref_sku = naming.rng.choice(sibling_skus)
            title = f"{mat_name} — {ref_sku}"
            file_key = f"{ref_sku.lower()}_{naming.rng.randint(10, 99)}"
            content = (
                f"From: {qa_lead}\nDate: {date_str}\nSubject: {mat_name} ({ref_sku})\n"
                f"Reference Lot: {lot_id} ({mat_code})\n{detail}\n"
            )
            lot_field = None
            mat_field = mat_code
        elif is_messy and doc_type == "receiving_log":
            ledger_num = naming.rng.randint(100, 999)
            title = f"Warehouse Receiving Inspection Ledger #2026-{ledger_num}"
            file_key = f"wh_2026_{ledger_num}"
            rows_txt = [
                f"WAREHOUSE GOODS RECEIVING LEDGER  —  LOG #2026-{ledger_num}",
                f"Facility: Central GMP Quarantine & Receiving Dock   |   Export Date: {date_str}",
                "--- Page 1 of 1 ---",
                "RCV ID   | PO Number    | Mat Code | Material Description            | Supplier Vendor                | Vendor Lot | Recv Date  | Qty      | Status",
                "---------+--------------+----------+---------------------------------+--------------------------------+------------+------------+----------+------------",
            ]
            for _ in range(8):
                r_mat = naming.rng.choice(raw_specs)[0][:31]
                r_rcv = naming.next_receiving_id()
                r_po = naming.next_po_number(year=2026)
                r_mc = naming.next_material_code()
                r_v = naming.pick_vendor()[:30]
                r_vl = naming.next_vendor_lot(year=26)
                r_dt = f"2026-{naming.rng.randint(7, 9):02d}-{naming.rng.randint(1, 27):02d}"
                rows_txt.append(
                    f"{r_rcv:<8} | {r_po:<12} | {r_mc} | {r_mat:<31} | {r_v:<30} | {r_vl:<10} | {r_dt} | {naming.rng.randint(25, 400)}.0 kg | RELEASED"
                )
            content = "\n".join(rows_txt) + "\n"
            lot_field = None
            mat_field = None
        elif is_messy and doc_type == "supplier_coa":
            lang_pick = naming.rng.choice(("en", "fr", "de"))
            title_lbl = (
                "Certificat d Analyse"
                if lang_pick == "fr"
                else ("Prüfbericht" if lang_pick == "de" else "Supplier COA Packet")
            )
            title = f"{title_lbl} — {vendor} ({date_str[:7]})"
            file_key = f"pkt_2026_{naming.rng.randint(1000, 9999)}"
            lot_b = naming.next_vendor_lot(year=26)
            content = (
                f"{title_lbl.upper()} — {vendor} | Issued: {date_str}\n"
                f"Status: ACTIVE — Approved & Signed by QA ({qa_lead})\n"
                f"Lot {lot_id}: {mat_name} ({mat_code}) — {detail}\n"
                f"Lot {lot_b}: Squalane Cosmetic Grade ({naming.next_material_code()}) — Assay: 99.4% w/w; PASS.\n"
            )
            lot_field = None
            mat_field = None
        elif is_messy and doc_type == "fragrance_allergen_cert":
            lang_pick = naming.rng.choice(("en", "fr", "de"))
            title_lbl = (
                "Certificat Allergènes GC-MS"
                if lang_pick == "fr"
                else ("GC-MS Allergenzertifikat" if lang_pick == "de" else "GC-MS Allergen Cert")
            )
            title = f"{title_lbl} — {mat_name}"
            file_key = f"gcms_2026_{naming.rng.randint(1000, 9999)}"
            content = (
                f"{title_lbl.upper()} — {vendor} | Date: {date_str}\n"
                f"Material: {mat_name} ({mat_code}) | Supplier Vendor Lot: {lot_id}\n"
                f"Status: ACTIVE — Approved & Signed by QA ({qa_lead})\n"
                f"GC-MS Analytical Summary: {detail}\n"
            )
            lot_field = None
            mat_field = mat_code
        else:
            title_prefix = {
                "supplier_coa": "Supplier COA",
                "supplier_tds": "Supplier TDS",
                "fragrance_allergen_cert": "EU Allergen Certificate",
                "qc_lab_report": "QC Analytical Report",
                "receiving_log": "Receiving Inspection Log",
            }.get(doc_type, "QMS Record")
            title = f"{title_prefix} — {mat_name} Lot {lot_id}"
            file_key = lot_id
            content = (
                f"{title_prefix.upper()} — {vendor}\n"
                f"Material: {mat_name} ({mat_code}) | Lot Number: {lot_id} | Date: {date_str}\n"
                f"Analytical & QA Results: {detail}\n"
            )
            lot_field = lot_id
            mat_field = mat_code

        blob = f"{title}\n{content}".lower()
        if any(tok in blob for tok in forbidden_low):
            continue

        doc_id = naming.next_doc_id(doc_type)
        distractors.append(
            DocumentArtifact(
                doc_id=doc_id,
                doc_type=doc_type,  # type: ignore[arg-type]
                title=title,
                date=date_str,
                status="ACTIVE",
                content=content,
                filename=naming.make_filename(doc_type, file_key),
                folder=folder,
                sku=sku_val,
                lot_number=lot_field,
                material_code=mat_field,
            )
        )

    # Neutral excipient supplier catalog distractors using the exact same vendors
    distractor_catalog = [
        SupplierCatalogEntry(
            trade_name=f"HydraSilk-Base-{naming.rng.randint(10, 99)}",
            vendor=naming.pick_vendor(),
            vendor_code=f"VC-{naming.rng.randint(1000, 9999)}",
            components=[
                SupplierCatalogComponent(name="Glycerin", cas="56-81-5", percentage_w_w=60.0),
                SupplierCatalogComponent(name="Propanediol", cas="504-63-2", percentage_w_w=40.0),
            ],
            notes="Standard humectant base blend.",
        ),
        SupplierCatalogEntry(
            trade_name=f"VelvetEmul-OL{naming.rng.randint(10, 99)}",
            vendor=naming.pick_vendor(),
            vendor_code=f"VC-{naming.rng.randint(1000, 9999)}",
            components=[
                SupplierCatalogComponent(name="Cetearyl Olivate", cas="85116-80-9", percentage_w_w=65.0),
                SupplierCatalogComponent(name="Sorbitan Olivate", cas="223706-40-9", percentage_w_w=35.0),
            ],
            notes="Plant-derived PEG-free oil-in-water emulsifier blend.",
        ),
    ]

    return distractors, distractor_catalog
