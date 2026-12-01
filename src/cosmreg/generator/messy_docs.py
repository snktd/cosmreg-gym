"""Heterogeneous, realistically messy & bilingual QMS document renderers for Stage 2B (`messy_compound`).

Design invariants:
- Exact `Decimal` ground-truth preservation: mixed units (`% w/w`, `ppm`, `mg/kg`, `g/kg`, `mg/100g`)
  are rendered deterministically from exact `Decimal` values without ever corrupting numeric digits.
- ZERO algebraic formula spoilers in Karl Fischer moisture footnotes (English, French, or German).
- Unambiguous per-lot footnote scoping in every multi-lot COA / GC-MS packet.
- Symmetric warehouse receiving IDs (`RCV-XXXX`), PO numbers (`PO-YYYY-XXXX`), and supplier vendor
  lots (`V-YY-XXXA`) across active and distractor rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

from cosmreg.generator.templates import SAFE_EXCIPIENTS, EpisodeIdentity, QmsNamingFactory
from cosmreg.schemas import DocumentArtifact

DocLang = Literal["en", "fr", "de"]
MassUnit = Literal["% w/w", "ppm", "mg/kg", "g/kg", "mg/100g"]

# Exact Decimal multipliers from % w/w -> target display unit
_PCT_WW_TO_DISPLAY: dict[MassUnit, Decimal] = {
    "% w/w": Decimal(1),
    "ppm": Decimal(10000),
    "mg/kg": Decimal(10000),
    "g/kg": Decimal(10),
    "mg/100g": Decimal(1000),
}


def format_pct_in_unit(pct_w_w: Decimal, unit: MassUnit) -> str:
    """Convert an exact `% w/w` Decimal into `unit` cleanly without scientific notation."""
    val = (pct_w_w * _PCT_WW_TO_DISPLAY[unit]).normalize()
    text = format(val, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return f"{text} {unit}"


def format_decimal_clean(val: Decimal, max_decimals: int = 4) -> str:
    q = Decimal(10) ** -max_decimals
    rounded = val.quantize(q)
    text = format(rounded, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


def compute_as_is_purity_pct(anhydrous_assay_pct: Decimal, kf_moisture_pct: Decimal) -> Decimal:
    """Exact Decimal as-is potency from anhydrous-basis assay and Karl Fischer moisture % w/w."""
    factor = Decimal(1) - (kf_moisture_pct / Decimal(100))
    return (anhydrous_assay_pct * factor).quantize(Decimal("0.0001"))


@dataclass(frozen=True)
class WarehouseReceiptRow:
    rcv_id: str
    po_number: str
    material_name: str
    material_code: str
    vendor: str
    vendor_lot: str
    received_date: str
    qty_kg: str
    disposition: str = "QA RELEASED"


@dataclass(frozen=True)
class MultiLotCoaEntry:
    vendor_lot: str
    material_name: str
    inci_name: str
    cas_number: str
    material_code: str
    assay_pct: Decimal
    assay_unit: MassUnit = "% w/w"
    kf_moisture_pct: Decimal | None = None
    iu_per_g: Decimal | None = None
    solution_carrier: str | None = None
    impurity_name: str | None = None
    impurity_ppm: Decimal | None = None
    impurity_unit: MassUnit = "ppm"
    analysis_date: str = "2026-08-18"
    remark: str = ""


def render_messy_master_formula_indirect(
    *,
    identity: EpisodeIdentity,
    doc_id: str,
    filename: str,
    revision: str,
    effective_date: str,
    batch_mass_kg: Decimal,
    active_bom_rows: list[tuple[str, str, str, str, str, str]],
    # Each tuple: (material_name, mat_code, qty_display, rcv_id, po_number, notes)
    pad_count: int,
    naming: QmsNamingFactory,
    status: Literal["ACTIVE", "DRAFT", "SUPERSEDED"] = "ACTIVE",
    approval_banner: str = "STATUS: ACTIVE — APPROVED & SIGNED BY QA",
    batch_mass_unit_note: str = "",
) -> DocumentArtifact:
    """Render an 18-24 ingredient Master Formula referencing ONLY RCV-*/PO-* (NO vendor lots!)."""
    used_names = {r[0].lower() for r in active_bom_rows}
    excipients = [e for e in SAFE_EXCIPIENTS if e[0].lower() not in used_names]
    naming.rng.shuffle(excipients)
    chosen_exc = excipients[:pad_count]

    lines: list[str] = [
        "==========================================================================",
        f"  MASTER FORMULA / BATCH MANUFACTURING TICKET  —  {identity.sku}",
        f"  {identity.product_name}  |  Brand Owner: {identity.brand}",
        f"  Document ID: {doc_id}   |   Revision: {revision}   |   Date: {effective_date}",
        f"  Batch Ticket: {identity.batch_id}   |   Standard Batch Size: {format_decimal_clean(batch_mass_kg, 2)} kg",
        f"  {approval_banner}",
        f"  QA Sign-off: {identity.qa_lead if status == 'ACTIVE' else 'PENDING — UNSIGNED DRAFT'}",
        "==========================================================================",
    ]
    if batch_mass_unit_note:
        lines.append(f"  NOTE: {batch_mass_unit_note}")
    lines.extend(
        [
            "",
            "--- Page 1 of 2 ---",
            "Line | Material / Trade Name           | Mat Code | Charge Qty      | Warehouse Ref (RCV / PO)      | Notes",
            "-----+---------------------------------+----------+-----------------+-------------------------------+-----------------------",
        ]
    )

    all_rows: list[tuple[str, str, str, str, str]] = []
    for mat_name, mat_code, qty_disp, rcv_id, po_num, notes in active_bom_rows:
        ref_str = f"{rcv_id} / {po_num}"
        all_rows.append((mat_name, mat_code, qty_disp, ref_str, notes))

    for exc_name, exc_fn, exc_pct, _ in chosen_exc:
        mcode = naming.next_material_code()
        rcv_d = naming.next_receiving_id()
        po_d = naming.next_po_number(year=int(effective_date[:4]))
        # Vary excipient quantity display across % w/w, kg, and g/kg for realistic unit heterogeneity
        mode = naming.rng.choice(("kg", "pct", "gkg"))
        exc_dec = Decimal(str(exc_pct))
        if mode == "kg":
            kg_val = (batch_mass_kg * exc_dec / Decimal(100)).quantize(Decimal("0.01"))
            qty_str = f"{format_decimal_clean(kg_val, 2)} kg"
        elif mode == "gkg":
            qty_str = format_pct_in_unit(exc_dec, "g/kg")
        else:
            qty_str = f"{format_decimal_clean(exc_dec, 2)} % w/w"
        all_rows.append((exc_name, mcode, qty_str, f"{rcv_d} / {po_d}", exc_fn))

    # Deterministic interleave so regulated items are spread across Page 1 and Page 2
    naming.rng.shuffle(all_rows)
    split_idx = max(8, len(all_rows) // 2)
    for idx, (mname, mcode, qdisp, ref_str, notes) in enumerate(all_rows, start=1):
        if idx == split_idx + 1:
            lines.extend(
                [
                    "",
                    f"Controlled Copy — {identity.brand} QMS   |   {doc_id} ({revision})   |   Page 1 of 2",
                    "--- Page 2 of 2 ---",
                    "Line | Material / Trade Name           | Mat Code | Charge Qty      | Warehouse Ref (RCV / PO)      | Notes",
                    "-----+---------------------------------+----------+-----------------+-------------------------------+-----------------------",
                ]
            )
        # Mild ragged spacing (never corrupting any numeric digit or ID)
        pad_sp = "  " if idx % 3 == 0 else " "
        lines.append(
            f"{idx:02d}{pad_sp}| {mname:<31} | {mcode} | {qdisp:<15} | {ref_str:<29} | {notes}"
        )

    lines.extend(
        [
            "",
            "TRACEABILITY POLICY: Supplier vendor lot numbers are NOT printed on batch tickets.",
            "Cross-reference Warehouse Ref (RCV-* / PO-*) against Receiving Inspection Logs (receiving/)",
            "to obtain Supplier Vendor Lot IDs prior to COA / GC-MS verification.",
            f"Controlled Copy — {identity.brand} QMS   |   {doc_id} ({revision})   |   Page 2 of 2",
        ]
    )

    return DocumentArtifact(
        doc_id=doc_id,
        doc_type="formula_sheet",
        title=f"Master Formula ({revision}) — {identity.sku} ({'Signed Active' if status == 'ACTIVE' else 'Unsigned Draft'})",
        date=effective_date,
        status=status,
        content="\n".join(lines) + "\n",
        filename=filename,
        folder="formulas",
        sku=identity.sku,
        lot_number=identity.batch_id,
        material_code=None,
    )


def render_multi_row_receiving_log(
    *,
    naming: QmsNamingFactory,
    active_rows: list[WarehouseReceiptRow],
    log_date: str,
    distractor_row_count: int = 12,
    year: int = 2026,
) -> DocumentArtifact:
    """Render a warehouse receiving ledger mapping RCV-*/PO-* -> Supplier Vendor Lot V-YY-XXXA."""
    doc_id = naming.next_doc_id("receiving_log")
    ledger_num = naming.rng.randint(100, 999)
    filename = naming.make_filename("receiving_log", f"wh_{year}_{ledger_num}")

    dist_materials = (
        ("Glycerin USP", "GL"),
        ("Squalane Botanical", "SQ"),
        ("Cetearyl Alcohol NF", "CA"),
        ("Propanediol Bio", "PR"),
        ("Niacinamide PC", "NI"),
        ("Panthenol D-75", "PA"),
        ("Dimethicone 100 cSt", "DM"),
        ("Shea Butter Refined", "SH"),
        ("Jojoba Seed Oil", "JO"),
        ("Xanthan Gum Clear", "XA"),
        ("Caprylic/Capric Triglyceride", "CT"),
        ("Sodium Hyaluronate HMW", "HA"),
    )

    all_rows: list[WarehouseReceiptRow] = list(active_rows)
    for i in range(distractor_row_count):
        mname, _ = dist_materials[i % len(dist_materials)]
        all_rows.append(
            WarehouseReceiptRow(
                rcv_id=naming.next_receiving_id(),
                po_number=naming.next_po_number(year=year),
                material_name=mname,
                material_code=naming.next_material_code(),
                vendor=naming.pick_vendor(),
                vendor_lot=naming.next_vendor_lot(year=year % 100),
                received_date=f"{year}-{naming.rng.randint(1, 8):02d}-{naming.rng.randint(1, 27):02d}",
                qty_kg=f"{naming.rng.randint(25, 450)}.0 kg",
            )
        )
    naming.rng.shuffle(all_rows)

    lines: list[str] = [
        f"WAREHOUSE GOODS RECEIVING LEDGER  —  LOG #{year}-{ledger_num}",
        f"Facility: Central GMP Quarantine & Receiving Dock   |   Export Date: {log_date}",
        f"Document ID: {doc_id}   |   Status: ACTIVE (Verified by Warehouse QA)",
        "",
        "--- Page 1 of 1 ---",
        "RCV ID   | PO Number    | Mat Code | Material Description            | Supplier Vendor                | Vendor Lot | Recv Date  | Qty      | Status",
        "---------+--------------+----------+---------------------------------+--------------------------------+------------+------------+----------+------------",
    ]
    for row in all_rows:
        lines.append(
            f"{row.rcv_id:<8} | {row.po_number:<12} | {row.material_code} | "
            f"{row.material_name:<31} | {row.vendor:<30} | {row.vendor_lot:<10} | "
            f"{row.received_date} | {row.qty_kg:<8} | {row.disposition}"
        )
    lines.append("")
    lines.append(f"End of Receiving Ledger {doc_id} — {len(all_rows)} receipts logged.")

    return DocumentArtifact(
        doc_id=doc_id,
        doc_type="receiving_log",
        title=f"Warehouse Receiving Inspection Ledger #{year}-{ledger_num}",
        date=log_date,
        status="ACTIVE",
        content="\n".join(lines) + "\n",
        filename=filename,
        folder="receiving",
        sku=None,
        lot_number=None,
        material_code=None,
    )


def render_bilingual_multilot_coa_packet(
    *,
    naming: QmsNamingFactory,
    vendor: str,
    entries: list[MultiLotCoaEntry],
    lang: DocLang,
    packet_date: str,
    status: Literal["ACTIVE", "DRAFT", "SUPERSEDED"] = "ACTIVE",
    folder: str = "coas",
    doc_type: Literal["supplier_coa", "change_control", "revision_email"] = "supplier_coa",
    packet_title_override: str | None = None,
    qa_signer: str | None = None,
) -> DocumentArtifact:
    """Render a realistic 2-page multi-lot supplier COA packet (EN/FR/DE) with lot-scoped footnotes.

    STRICT ANTI-SPOILER: Karl Fischer footnotes state ONLY the anhydrous-basis qualification and
    Karl Fischer moisture percentage scoped to the exact Vendor Lot ID — NEVER any formula hint.
    """
    doc_id = naming.next_doc_id(doc_type)
    pkt_year = packet_date[:4] if len(packet_date) >= 4 else "2026"
    filename = naming.make_filename(doc_type, f"pkt_{pkt_year}_{naming.rng.randint(1000, 9999)}")

    if lang == "fr":
        header_title = "CERTIFICAT D'ANALYSE MULTI-LOTS (Fournisseur)"
        lot_hdr = "N° de lot fournisseur"
        mat_hdr = "Matière / INCI"
        assay_hdr = "Teneur en actif (HPLC)"
        imp_hdr = "Impuretés / Résidus"
        date_hdr = "Date d'analyse"
        status_line = (
            f"Statut : APPROUVÉ & SIGNÉ QA ({qa_signer or naming.pick_qa_lead()})"
            if status == "ACTIVE"
            else "Statut : BROUILLON NON SIGNÉ — EN ATTENTE DE VALIDATION QA (DRAFT / UNSIGNED)"
        )
        fn_hdr = "REMARQUES ET NOTES DE BAS DE PAGE (Applicabilité stricte par N° de lot) :"
    elif lang == "de":
        header_title = "PRÜFBERICHT / ANALYSENZERTIFIKAT (Sammelbericht)"
        lot_hdr = "Chargennummer (Partie-Nr.)"
        mat_hdr = "Rohstoff / INCI"
        assay_hdr = "Wirkstoffgehalt (HPLC)"
        imp_hdr = "Verunreinigungen"
        date_hdr = "Prüfdatum"
        status_line = (
            f"Status: FREIGEGEBEN & QA-UNTERZEICHNET ({qa_signer or naming.pick_qa_lead()})"
            if status == "ACTIVE"
            else "Status: ENTWURF UNGEPRÜFT — OHNE QA-UNTERSCHRIFT (DRAFT / UNSIGNED)"
        )
        fn_hdr = "FUSSNOTEN UND ANALYTISCHE HINWEISE (Gültig nur für die genannte Chargennummer):"
    else:
        header_title = "MULTI-LOT SUPPLIER CERTIFICATE OF ANALYSIS"
        lot_hdr = "Vendor Lot No."
        mat_hdr = "Material / INCI"
        assay_hdr = "HPLC Assay"
        imp_hdr = "Trace / Impurity"
        date_hdr = "Test Date"
        status_line = (
            f"Status: ACTIVE — Approved & Signed by QA ({qa_signer or naming.pick_qa_lead()})"
            if status == "ACTIVE"
            else "Status: DRAFT — PENDING QA SIGNATURE / UNAPPROVED (DO NOT USE FOR RELEASE)"
        )
        fn_hdr = "FOOTNOTES & ANALYTICAL REMARKS (Strictly scoped by Vendor Lot No.):"

    lines: list[str] = [
        "==========================================================================",
        f"  {header_title}",
        f"  Supplier: {vendor}   |   Document ID: {doc_id}   |   Issued: {packet_date}",
        f"  {status_line}",
        "==========================================================================",
        "",
        "--- Page 1 of 2 ---",
        f"{lot_hdr:<26} | {mat_hdr:<34} | {assay_hdr:<18} | {imp_hdr:<20} | {date_hdr}",
        "-" * 116,
    ]

    footnotes: list[str] = []
    fn_idx = 1

    for idx, item in enumerate(entries):
        if idx == max(1, len(entries) // 2):
            lines.extend(
                [
                    "",
                    f"{vendor} Analytical Quality Control   |   {doc_id}   |   Page 1 of 2",
                    "--- Page 2 of 2 ---",
                    f"{lot_hdr:<26} | {mat_hdr:<34} | {assay_hdr:<18} | {imp_hdr:<20} | {date_hdr}",
                    "-" * 116,
                ]
            )

        if item.iu_per_g is not None:
            iu_int = int(item.iu_per_g)
            assay_disp = f"{iu_int:,} IU/g"
        else:
            assay_disp = format_pct_in_unit(item.assay_pct, item.assay_unit)
        marker = ""
        if item.iu_per_g is not None:
            marker = f"[{fn_idx}]"
            iu_int = int(item.iu_per_g)
            carrier_lbl = item.solution_carrier or "sunflower oil carrier"
            if lang == "fr":
                footnotes.append(
                    f"[{fn_idx}] Lot {item.vendor_lot} uniquement : Activité biologique "
                    f"(HPLC / Ph. Eur.) mesurée sur le concentré huileux ({carrier_lbl}) : "
                    f"{iu_int:,} IU/g (UI/g) tel que fourni."
                )
            elif lang == "de":
                footnotes.append(
                    f"[{fn_idx}] Nur gültig für Charge {item.vendor_lot}: Biologische Aktivität "
                    f"(HPLC / Ph. Eur.) des Ölkonzentrats ({carrier_lbl}): "
                    f"{iu_int:,} IU/g (IE/g) wie geliefert."
                )
            else:
                footnotes.append(
                    f"[{fn_idx}] Applies exclusively to Vendor Lot {item.vendor_lot}: "
                    f"Potency (HPLC / USP) of supplied oil concentrate ({carrier_lbl}): "
                    f"{iu_int:,} IU/g as supplied."
                )
            fn_idx += 1
        elif item.solution_carrier is not None:
            marker = f"[{fn_idx}]"
            if lang == "fr":
                footnotes.append(
                    f"[{fn_idx}] Lot {item.vendor_lot} uniquement : Solution commerciale "
                    f"({item.solution_carrier}). La teneur HPLC indique la concentration en "
                    f"substance active (% p/p) dans le liquide tel que fourni."
                )
            elif lang == "de":
                footnotes.append(
                    f"[{fn_idx}] Nur gültig für Charge {item.vendor_lot}: Handelslösung "
                    f"({item.solution_carrier}). Der HPLC-Wert gibt den Wirkstoffgehalt (% w/w) "
                    f"in der gelieferten Lösung an."
                )
            else:
                footnotes.append(
                    f"[{fn_idx}] Applies exclusively to Vendor Lot {item.vendor_lot}: "
                    f"Commercial active solution ({item.solution_carrier}). HPLC assay reports "
                    f"active substance concentration (% w/w) in the supplied liquid concentrate."
                )
            fn_idx += 1
        elif item.kf_moisture_pct is not None:
            marker = f"[{fn_idx}]"
            kf_str = format_decimal_clean(item.kf_moisture_pct, 2)
            if lang == "fr":
                footnotes.append(
                    f"[{fn_idx}] Lot {item.vendor_lot} uniquement : Teneur en actif (HPLC) "
                    f"exprimée sur base anhydre. Teneur en eau (Karl Fischer, Ph. Eur. 2.5.12) "
                    f"pour le lot {item.vendor_lot} : {kf_str}% w/w."
                )
            elif lang == "de":
                footnotes.append(
                    f"[{fn_idx}] Nur gültig für Charge {item.vendor_lot}: Wirkstoffgehalt (HPLC) "
                    f"bezogen auf wasserfreie Substanz. Wassergehalt nach Karl Fischer "
                    f"für Partie-Nr. {item.vendor_lot}: {kf_str}% w/w."
                )
            else:
                footnotes.append(
                    f"[{fn_idx}] Applies exclusively to Vendor Lot {item.vendor_lot}: "
                    f"HPLC assay reported on an anhydrous basis (dried substance). "
                    f"Karl Fischer water content (Ph. Eur. 2.5.12) for Lot {item.vendor_lot}: {kf_str}% w/w."
                )
            fn_idx += 1

        imp_disp = "ND (< 0.1 ppm)"
        if item.impurity_name and item.impurity_ppm is not None:
            # Place impurity detail in footnote on ~50% of cases for realistic buried-footnote testing
            imp_pct = item.impurity_ppm / Decimal(10000)
            imp_formatted = format_pct_in_unit(imp_pct, item.impurity_unit)
            imp_disp = f"See Note [{fn_idx}]"
            if lang == "fr":
                footnotes.append(
                    f"[{fn_idx}] Lot {item.vendor_lot} uniquement : Analyse des traces ({item.impurity_name}) = {imp_formatted}."
                )
            elif lang == "de":
                footnotes.append(
                    f"[{fn_idx}] Nur gültig für Charge {item.vendor_lot}: Spurenanalyse ({item.impurity_name}) = {imp_formatted}."
                )
            else:
                footnotes.append(
                    f"[{fn_idx}] Applies exclusively to Vendor Lot {item.vendor_lot}: "
                    f"Analytical trace result — {item.impurity_name}: {imp_formatted}."
                )
            fn_idx += 1

        if item.remark:
            footnotes.append(f"[{fn_idx}] Lot {item.vendor_lot}: {item.remark}")
            fn_idx += 1

        mat_col = f"{item.material_name} ({item.inci_name}, CAS {item.cas_number})"
        # Mild wrapped continuation line simulating PDF-to-text extraction
        lines.append(
            f"{item.vendor_lot:<26} | {mat_col[:34]:<34} | {(assay_disp + marker):<18} | {imp_disp:<20} | {item.analysis_date}"
        )
        if len(mat_col) > 34:
            lines.append(f"{'':<26} | {mat_col[34:]:<34} | {'':<18} | {'':<20} |")

    lines.extend(["", fn_hdr])
    if footnotes:
        lines.extend(f"  {f}" for f in footnotes)
    else:
        lines.append("  None / Néant / Keine.")
    lines.append(f"\n{vendor} Analytical Quality Control   |   {doc_id}   |   Page 2 of 2")

    title = packet_title_override or (
        f"{'Certificat d Analyse' if lang == 'fr' else ('Prüfbericht' if lang == 'de' else 'Supplier COA Packet')} — "
        f"{vendor} ({packet_date[:7]})"
    )
    if status != "ACTIVE":
        title = f"[UNSIGNED DRAFT] {title}"

    return DocumentArtifact(
        doc_id=doc_id,
        doc_type=doc_type,
        title=title,
        date=packet_date,
        status=status,
        content="\n".join(lines) + "\n",
        filename=filename,
        folder=folder,
        sku=None,
        # Multi-lot packet intentionally does NOT advertise a single lot_number in metadata
        # so agents cannot bypass search_qms_text / read_document via list_qms_documents metadata!
        lot_number=None,
        material_code=entries[0].material_code if len(entries) == 1 else None,
    )


def render_bilingual_gcms_allergen_cert(
    *,
    naming: QmsNamingFactory,
    vendor: str,
    oil_or_fragrance_name: str,
    oil_inci: str,
    vendor_lot: str,
    material_code: str,
    cert_date: str,
    lang: DocLang,
    allergen_rows: list[tuple[str, str, Decimal, MassUnit]],
    # (allergen_inci, cas_number, pct_w_w_in_raw_oil, display_unit)
    footnote_unit_override: MassUnit | None = None,
    status: Literal["ACTIVE", "DRAFT", "SUPERSEDED"] = "ACTIVE",
    folder: str = "allergens",
    doc_type: Literal["fragrance_allergen_cert", "change_control"] = "fragrance_allergen_cert",
    qa_signer: str | None = None,
    extra_distractor_lots: list[tuple[str, str]] | None = None,
) -> DocumentArtifact:
    """Render a realistic bilingual (EN/FR/DE) GC-MS fragrance allergen certificate with mixed units."""
    doc_id = naming.next_doc_id(doc_type)
    cert_year = cert_date[:4] if len(cert_date) >= 4 else "2026"
    filename = naming.make_filename(doc_type, f"gcms_{cert_year}_{naming.rng.randint(1000, 9999)}")

    if lang == "fr":
        hdr = "CERTIFICAT D'ALLERGÈNES GC-MS — RÈGLEMENT (UE) 2023/1545"
        mat_lbl = "Matière première / Huile essentielle"
        lot_lbl = "N° de lot fournisseur"
        sub_col = "Allergène (INCI)"
        val_col = "Concentration brute"
        status_txt = (
            f"Statut : APPROUVÉ & SIGNÉ ({qa_signer or naming.pick_qa_lead()})"
            if status == "ACTIVE"
            else "Statut : BROUILLON NON SIGNÉ — NE PAS UTILISER (UNSIGNED DRAFT)"
        )
    elif lang == "de":
        hdr = "GC-MS ALLERGENZERTIFIKAT — VERORDNUNG (EU) 2023/1545"
        mat_lbl = "Rohstoff / Ätherisches Öl"
        lot_lbl = "Chargennummer (Partie-Nr.)"
        sub_col = "Allergen (INCI)"
        val_col = "Gehalt im Rohstoff"
        status_txt = (
            f"Status: FREIGEGEBEN & QA-UNTERZEICHNET ({qa_signer or naming.pick_qa_lead()})"
            if status == "ACTIVE"
            else "Status: ENTWURF UNGEPRÜFT — OHNE UNTERSCHRIFT (UNSIGNED DRAFT)"
        )
    else:
        hdr = "GC-MS FRAGRANCE ALLERGEN CERTIFICATE — REG. (EU) 2023/1545"
        mat_lbl = "Raw Material / Essential Oil"
        lot_lbl = "Supplier Vendor Lot"
        sub_col = "Allergen (INCI)"
        val_col = "Raw Material Conc."
        status_txt = (
            f"Status: ACTIVE — Approved & Signed by QA ({qa_signer or naming.pick_qa_lead()})"
            if status == "ACTIVE"
            else "Status: DRAFT — PENDING QA SIGNATURE / UNAPPROVED (DO NOT USE)"
        )

    dagger = "†" if footnote_unit_override is not None else ""
    lines: list[str] = [
        "========================================================================",
        f"  {hdr}",
        f"  Supplier: {vendor}   |   Doc ID: {doc_id}   |   Date: {cert_date}",
        f"  {mat_lbl}: {oil_or_fragrance_name} (INCI: {oil_inci}, {material_code})",
        f"  {lot_lbl}: {vendor_lot}",
        f"  {status_txt}",
        "========================================================================",
        "",
        "--- Page 1 of 1 ---",
        f"{sub_col:<34} | {'CAS No.':<14} | {val_col + dagger:<20}",
        "-" * 74,
    ]

    for alg_inci, cas, pct_in_raw, disp_unit in allergen_rows:
        if footnote_unit_override is not None:
            # Display raw numeric value in the footnote-declared unit (unit only stated in footnote †!)
            scaled = (pct_in_raw * _PCT_WW_TO_DISPLAY[footnote_unit_override]).normalize()
            num_txt = format(scaled, "f")
            if "." in num_txt:
                num_txt = num_txt.rstrip("0").rstrip(".")
            val_txt = f"{num_txt}{dagger}"
        else:
            val_txt = format_pct_in_unit(pct_in_raw, disp_unit)
        lines.append(f"{alg_inci:<34} | {cas:<14} | {val_txt:<20}")

    lines.append("")
    if footnote_unit_override is not None:
        if lang == "fr":
            lines.append(
                f"†Note (Lot {vendor_lot} uniquement) : Toutes les concentrations marquées † dans "
                f"le tableau ci-dessus sont exprimées en {footnote_unit_override} dans la matière première brute."
            )
        elif lang == "de":
            lines.append(
                f"†Fußnote (Nur gültig für Charge {vendor_lot}): Alle mit † gekennzeichneten "
                f"Werte in der Tabelle sind in {footnote_unit_override} im Rohstoff angegeben."
            )
        else:
            lines.append(
                f"†Footnote (Applies exclusively to Vendor Lot {vendor_lot}): All values marked † "
                f"in the table above are reported in {footnote_unit_override} in the raw material as supplied."
            )
    else:
        lines.append(
            f"Note (Lot {vendor_lot}): Values reported in the raw material as supplied (GC-MS FID/MS)."
        )

    if extra_distractor_lots:
        lines.append("")
        lines.append("Archived Reference Lots (Other Shipments — Not Applicable to Current Lot):")
        for dlot, dnote in extra_distractor_lots:
            lines.append(f"  - Lot {dlot}: {dnote}")

    title_base = (
        f"GC-MS Allergen Cert — {oil_or_fragrance_name}"
        if lang == "en"
        else (
            f"Certificat Allergènes GC-MS — {oil_or_fragrance_name}"
            if lang == "fr"
            else f"GC-MS Allergenzertifikat — {oil_or_fragrance_name}"
        )
    )
    if status != "ACTIVE":
        title_base = f"[UNSIGNED DRAFT] {title_base}"

    return DocumentArtifact(
        doc_id=doc_id,
        doc_type=doc_type,
        title=title_base,
        date=cert_date,
        status=status,
        content="\n".join(lines) + "\n",
        filename=filename,
        folder=folder,
        sku=None,
        # Intentionally omit lot_number in metadata on multi-hop messy_compound to weaken metadata shortcuts
        lot_number=None,
        material_code=material_code,
    )
