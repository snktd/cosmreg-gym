"""Permanent 960-episode adversarial reviewer CI suite for CosmReg-Gym (v0.2.2).

Locks in all adversarial integrity gates permanently inside pytest:
1. `test_no_single_number_shortcut_anywhere_in_chain` (<= 0.62 on EVERY printed feature: bom_pct,
   coa_assay_pct, retinyl_iu_per_g, blend_inclusion_pct, blend_subcomponent_pct, pooled & per family)
2. `test_document_isolated_classifiers_fail` (5-fold CV Formula-only with bom_pct x category
   interactions <= 0.65, COA/Catalog-only <= 0.65, AND per-(family, product_category) slices <= 0.65)
3. `test_near_boundary_concentration_density` (Axis 1 min viol <= 1.025, max comp >= 0.975, >= 25%
   in tight [1.008, 1.035] / [0.965, 0.992] bands + Axis 2 multi-oil allergen near-boundary density)
4. `test_axis2_and_axis3_independent_violations` (>= 15% Axis 2-only, >= 12% Axis 3-only, no Pelargonium/BP3 traps)
5. `test_transition_date_and_market_action_coverage` (2025-01..2027-07, both market_actions, same-conc date flips)
6. `test_chemical_realism_no_moisture_on_dry_powders` (0 dry-powder KF moisture; IU/g strictly Retinyl Palmitate)
7. `test_verbatim_statutes_and_m020_lettering_consistency` (programmatic OTC000006 & OTC000039 M020 verification + 48-rule cleanliness)
8. `test_eu_2023_1545_grouping_name_enforcement` (strict Column i grouping-name verification & slash-spacing tolerance)
9. `test_harness_parity_and_stop_reason_logging` (uniform 16384 max_tokens, stop_reason, text_only vs malformed, OUTPUT_TRUNCATED)
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import defaultdict
from typing import Any

import httpx
import pytest

from cosmreg.canonical import canonicalize_label_allergen_declaration
from cosmreg.env import CosmRegEnv
from cosmreg.generator import CosmRegScenarioGenerator, SplitManager
from cosmreg.harness import MultiTurnHarness, _build_oracle_audit, evaluate_gate2_model
from cosmreg.providers import DEFAULT_MAX_OUTPUT_TOKENS
from cosmreg.rules import RuleEngine, load_rule_store
from cosmreg.sandbox.tools import LookupRegulationTool
from cosmreg.sandbox.workspace import QMSWorkspace
from cosmreg.scenarios import load_gate2_5_scenarios
from cosmreg.schemas import (
    FailureTag,
    FormulaEntry,
    Jurisdiction,
    LabelAndQMSMetadata,
    ResolvedProductState,
    Scenario,
    Verdict,
)

# ---------------------------------------------------------------------------
# Module-scoped 960-episode messy_compound corpus (320 train + 320 val + 320 ood_test)
# ---------------------------------------------------------------------------

_FAMILY_FROM_TITLE_RE = re.compile(r"\(([^()]+)\)\s+—")
_BATCH_KG_RE = re.compile(r"Standard Batch Size:\s*([0-9]+(?:\.[0-9]+)?)\s*kg")
_RCV_RE = re.compile(r"\b(RCV-\d{4})\b")
_VLOT_RE = re.compile(r"\b(VL-\d{2}-\d{3}[A-Z])\b")
_IU_RE = re.compile(r"([0-9][0-9,]+)\s*IU/g")
_PCT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(% w/w|g/kg|mg/kg|ppm|mg/100g)")

_PRIMARY_ROW_MARKERS: dict[str, tuple[str, ...]] = {
    "ood_paraben_acid_eq": ("Propylparaben NF",),
    "ood_bp3_spray_label": ("SolarShield-BP3 Liquid UV Premix",),
    "ood_m020_sunscreen_combo": ("Avobenzone Liquid UV Premix",),
    "ood_kojic_acid_transition": ("Kojic Acid Aqueous Premix",),
    "vitamin_a_re_cap": ("Retinyl Palmitate Oil Concentrate",),
    "benzoate_acid_eq": ("Sodium Benzoate Aqueous Solution",),
    "phenoxyethanol_rollup": ("Phenoxyethanol Glycol Concentrate",),
    "alpha_arbutin_hq": ("Alpha-Arbutin Aqueous Premix",),
}

_BLEND_ROW_MARKERS: dict[str, tuple[str, ...]] = {
    "ood_paraben_acid_eq": ("ParabenShield-BP",),
    "phenoxyethanol_rollup": ("PreservGuard-PE",),
}

_CONC_CAPPED_FAMILIES: frozenset[str] = frozenset(
    {
        "alpha_arbutin_hq",
        "benzoate_acid_eq",
        "phenoxyethanol_rollup",
        "vitamin_a_re_cap",
        "ood_kojic_acid_transition",
        "ood_paraben_acid_eq",
        "ood_bp3_spray_label",
    }
)

_AXIS1_RULE_IDS: frozenset[str] = frozenset(
    {
        "EU_ANNEX_V_12A",
        "EU_ANNEX_VI_4",
        "EU_ANNEX_VI_4_LABEL",
        "US_FDA_M020_COMBO",
        "EU_ANNEX_III_KOJIC_ACID",
        "EU_ANNEX_III_VITAMIN_A",
        "EU_ANNEX_III_VITAMIN_A_LABEL",
        "EU_ANNEX_V_1",
        "EU_ANNEX_V_29",
        "EU_ANNEX_III_ALPHA_ARBUTIN",
        "EU_ANNEX_II_1339",
    }
)

_AXIS3_RULE_IDS: frozenset[str] = frozenset(
    {
        "US_MOCRA_605_SAE",
        "US_MOCRA_608_SUBSTANTIATION",
        "US_MOCRA_609_LABEL_CONTACT",
        "US_FDCA_201G_DRUG_CLAIM",
        "EU_REG_1223_ART2_MEDICINAL_CLAIM",
    }
)


def _extract_family(sc: Scenario) -> str:
    m = _FAMILY_FROM_TITLE_RE.search(sc.title)
    assert m, f"Could not parse family from title {sc.title!r}"
    return m.group(1)


def _parse_qty_to_pct(qty_str: str, batch_kg: float) -> float:
    m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(kg|g/kg|g|% w/w|%)$", qty_str.strip())
    assert m, f"Could not parse printed BOM qty {qty_str!r}"
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "kg":
        return (val / batch_kg) * 100.0
    if unit == "g":
        return (val / (batch_kg * 1000.0)) * 100.0
    if unit == "g/kg":
        return val * 0.1
    return val


def _extract_raw_printed_primary_bom_pct(sc: Scenario, family: str) -> float:
    """Parse the raw printed primary ingredient charge directly from the active Master Formula."""
    mf_docs = [d for d in sc.documents if d.doc_type == "formula_sheet" and d.status == "ACTIVE"]
    assert mf_docs, f"{sc.scenario_id}: missing active Master Formula"
    content = mf_docs[0].content
    bm = _BATCH_KG_RE.search(content)
    assert bm, f"{sc.scenario_id}: missing Standard Batch Size"
    batch_kg = float(bm.group(1))

    markers = _PRIMARY_ROW_MARKERS[family]
    for line in content.splitlines():
        if any(mk in line for mk in markers):
            cols = [c.strip() for c in line.split("|")]
            assert len(cols) >= 4, f"Unexpected BOM row: {line!r}"
            return _parse_qty_to_pct(cols[3], batch_kg)
    raise AssertionError(f"{sc.scenario_id}: primary marker {markers} not found in Master Formula")


def _extract_printed_chain_features(sc: Scenario, family: str) -> dict[str, float | None]:
    """Extract EVERY printed numeric feature directly from mounted QMS docs & supplier catalog
    (Master Formula -> Receiving Ledger -> Active COA Packet + Supplier Catalog; zero ground-truth peeking).
    """
    mf_docs = [d for d in sc.documents if d.doc_type == "formula_sheet" and d.status == "ACTIVE"]
    assert mf_docs, f"{sc.scenario_id}: missing active Master Formula"
    mf_text = mf_docs[0].content
    bm = _BATCH_KG_RE.search(mf_text)
    assert bm, f"{sc.scenario_id}: missing Standard Batch Size"
    batch_kg = float(bm.group(1))

    primary_bom_pct: float | None = None
    primary_rcv: str | None = None
    blend_inclusion_pct: float | None = None
    blend_trade_name: str | None = None

    primary_markers = _PRIMARY_ROW_MARKERS[family]
    blend_markers = _BLEND_ROW_MARKERS.get(family, ())

    for line in mf_text.splitlines():
        if any(mk in line for mk in primary_markers):
            cols = [c.strip() for c in line.split("|")]
            primary_bom_pct = _parse_qty_to_pct(cols[3], batch_kg)
            rm = _RCV_RE.search(line)
            if rm:
                primary_rcv = rm.group(1)
        elif blend_markers and any(mk in line for mk in blend_markers):
            cols = [c.strip() for c in line.split("|")]
            blend_trade_name = cols[1].strip()
            blend_inclusion_pct = _parse_qty_to_pct(cols[3], batch_kg)

    assert primary_bom_pct is not None, f"{sc.scenario_id}: missing primary BOM %"
    assert primary_rcv is not None, f"{sc.scenario_id}: missing primary RCV ID"

    # Hop 1 -> Hop 2: resolve RCV -> VL via active Receiving Ledger
    primary_vlot: str | None = None
    for doc in sc.documents:
        if doc.doc_type == "receiving_log" and doc.status == "ACTIVE":
            for line in doc.content.splitlines():
                if primary_rcv in line:
                    vm = _VLOT_RE.search(line)
                    if vm:
                        primary_vlot = vm.group(1)
                        break
        if primary_vlot:
            break
    assert primary_vlot is not None, f"{sc.scenario_id}: failed to resolve {primary_rcv} -> VL lot"

    # Extract COA assay % or IU/g strictly from ACTIVE multi-lot COA packet row matching primary_vlot
    coa_assay_pct: float | None = None
    retinyl_iu_per_g: float | None = None
    for doc in sc.documents:
        if doc.status != "ACTIVE" or doc.doc_type not in ("supplier_coa", "change_control"):
            continue
        if primary_vlot not in doc.content:
            continue
        for line in doc.content.splitlines():
            if primary_vlot in line and "|" in line:
                cols = [c.strip() for c in line.split("|")]
                if len(cols) >= 3:
                    assay_cell = cols[2]
                    ium = _IU_RE.search(assay_cell)
                    if ium:
                        retinyl_iu_per_g = float(ium.group(1).replace(",", ""))
                    else:
                        pm = _PCT_RE.search(assay_cell)
                        if pm:
                            val = float(pm.group(1))
                            unit = pm.group(2)
                            if unit == "g/kg":
                                coa_assay_pct = val * 0.1
                            elif unit in ("mg/kg", "ppm"):
                                coa_assay_pct = val * 0.0001
                            elif unit == "mg/100g":
                                coa_assay_pct = val * 0.001
                            else:
                                coa_assay_pct = val
                break
        if coa_assay_pct is not None or retinyl_iu_per_g is not None:
            break

    # Extract blend_subcomponent_pct directly from supplier_catalog (expanding nested sub-blends!)
    blend_subcomponent_pct: float | None = None
    if blend_trade_name:
        cat_by_name = {e.trade_name: e for e in sc.supplier_catalog}
        top_entry = cat_by_name.get(blend_trade_name)
        if top_entry is not None:
            if family == "phenoxyethanol_rollup":
                for comp in top_entry.components:
                    if comp.name.upper() == "PHENOXYETHANOL":
                        blend_subcomponent_pct = float(comp.percentage_w_w)
            elif family == "ood_paraben_acid_eq":
                for comp in top_entry.components:
                    if comp.is_sub_blend and comp.name in cat_by_name:
                        sub_entry = cat_by_name[comp.name]
                        for sub_comp in sub_entry.components:
                            if sub_comp.name.upper() == "BUTYLPARABEN":
                                blend_subcomponent_pct = (
                                    float(comp.percentage_w_w) * float(sub_comp.percentage_w_w) / 100.0
                                )

    return {
        "batch_mass_kg": batch_kg,
        "bom_pct": primary_bom_pct,
        "coa_assay_pct": coa_assay_pct,
        "retinyl_iu_per_g": retinyl_iu_per_g,
        "blend_inclusion_pct": blend_inclusion_pct,
        "blend_subcomponent_pct": blend_subcomponent_pct,
    }


def _optimal_1d_stump_balanced_accuracy(xs: list[float], ys: list[int]) -> float:
    """Compute exact optimal 1D decision stump balanced accuracy over all thresholds & polarities."""
    pos_total = sum(1 for y in ys if y == 1)
    neg_total = sum(1 for y in ys if y == 0)
    if pos_total == 0 or neg_total == 0:
        return 0.5
    uniq = sorted(set(xs))
    thresholds = [uniq[0] - 1.0]
    for a, b in itertools.pairwise(uniq):
        thresholds.append(0.5 * (a + b))
    thresholds.append(uniq[-1] + 1.0)

    best = 0.5
    for t in thresholds:
        tp_gt = sum(1 for x, y in zip(xs, ys) if y == 1 and x > t)
        tn_gt = sum(1 for x, y in zip(xs, ys) if y == 0 and x <= t)
        bal_gt = 0.5 * ((tp_gt / pos_total) + (tn_gt / neg_total))
        bal_lt = 1.0 - bal_gt
        best = max(best, bal_gt, bal_lt)
    return best


def _stratified_cv_logreg_balanced_accuracy(
    x_rows: list[list[float]],
    ys: list[int],
    *,
    k_folds: int = 5,
    l2_reg: float = 0.5,
    lr: float = 0.25,
    epochs: int = 250,
) -> float:
    """Pure-Python 5-fold stratified CV L2-regularized logistic regression (balanced class weights)."""
    n = len(ys)
    d = len(x_rows[0])
    pos_idx = [i for i, y in enumerate(ys) if y == 1]
    neg_idx = [i for i, y in enumerate(ys) if y == 0]
    if len(pos_idx) < k_folds or len(neg_idx) < k_folds:
        return 0.5

    fold_of = [0] * n
    for k, idx in enumerate(pos_idx):
        fold_of[idx] = k % k_folds
    for k, idx in enumerate(neg_idx):
        fold_of[idx] = k % k_folds

    tp = fp = tn = fn = 0
    for fold in range(k_folds):
        tr_idx = [i for i in range(n) if fold_of[i] != fold]
        va_idx = [i for i in range(n) if fold_of[i] == fold]

        # Standardize features strictly on training fold
        means = [sum(x_rows[i][j] for i in tr_idx) / len(tr_idx) for j in range(d)]
        stds: list[float] = []
        for j in range(d):
            var = sum((x_rows[i][j] - means[j]) ** 2 for i in tr_idx) / len(tr_idx)
            stds.append(math.sqrt(var) if var > 1e-12 else 1.0)

        x_tr = [[(x_rows[i][j] - means[j]) / stds[j] for j in range(d)] for i in tr_idx]
        y_tr = [ys[i] for i in tr_idx]
        n_pos_tr = max(1, sum(y_tr))
        n_neg_tr = max(1, len(y_tr) - n_pos_tr)
        w_pos = 0.5 * len(y_tr) / n_pos_tr
        w_neg = 0.5 * len(y_tr) / n_neg_tr

        weights = [0.0] * d
        bias = 0.0
        for _ in range(epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for xi, yi in zip(x_tr, y_tr):
                z = bias + sum(w * v for w, v in zip(weights, xi))
                z = max(-30.0, min(30.0, z))
                pred = 1.0 / (1.0 + math.exp(-z))
                sw = w_pos if yi == 1 else w_neg
                err = sw * (pred - yi)
                grad_b += err
                for j in range(d):
                    grad_w[j] += err * xi[j]
            inv_n = 1.0 / len(y_tr)
            bias -= lr * grad_b * inv_n
            for j in range(d):
                weights[j] -= lr * (grad_w[j] * inv_n + l2_reg * weights[j] * inv_n)

        for i in va_idx:
            xi = [(x_rows[i][j] - means[j]) / stds[j] for j in range(d)]
            z = bias + sum(w * v for w, v in zip(weights, xi))
            pred_y = 1 if z >= 0.0 else 0
            if ys[i] == 1:
                if pred_y == 1:
                    tp += 1
                else:
                    fn += 1
            else:
                if pred_y == 0:
                    tn += 1
                else:
                    fp += 1

    tpr = tp / max(1, tp + fn)
    tnr = tn / max(1, tn + fp)
    return 0.5 * (tpr + tnr)


@pytest.fixture(scope="module")
def corpus_960() -> list[tuple[str, Scenario, str]]:
    """Generate 960 messy_compound episodes (320 train + 320 val + 320 ood_test) once per module."""
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine)
    rows: list[tuple[str, Scenario, str]] = []
    for split in ("train", "val", "ood_test"):
        for idx in range(320):
            seed = SplitManager.resolve_seed(split, idx)
            sc, _ = gen.generate_with_plan(seed, difficulty="messy_compound", split=split)
            rows.append((split, sc, _extract_family(sc)))
    assert len(rows) == 960
    return rows


# ---------------------------------------------------------------------------
# Gate 1: No Single-Number Shortcut Anywhere in the Chain (<= 0.62 EVERY feature)
# ---------------------------------------------------------------------------


def test_no_single_number_shortcut_anywhere_in_chain(
    corpus_960: list[tuple[str, Scenario, str]],
) -> None:
    """Optimal 1D stump on EVERY printed numeric feature (`bom_pct`, `coa_assay_pct`,
    `retinyl_iu_per_g`, `blend_inclusion_pct`, `blend_subcomponent_pct`) MUST score <= 0.62
    balanced accuracy conditioned on COMPLIANT vs. Axis-1-Violating NON_COMPLIANT, both pooled
    and per product family.
    """
    pooled_by_feat: dict[str, tuple[list[float], list[int]]] = defaultdict(lambda: ([], []))
    by_fam_feat: dict[str, dict[str, tuple[list[float], list[int]]]] = defaultdict(
        lambda: defaultdict(lambda: ([], []))
    )

    feature_names = (
        "bom_pct",
        "coa_assay_pct",
        "retinyl_iu_per_g",
        "blend_inclusion_pct",
        "blend_subcomponent_pct",
    )

    for _, sc, family in corpus_960:
        verdict = sc.expected_summary.overall_verdict
        if verdict == Verdict.INSUFFICIENT_EVIDENCE:
            continue
        rids = set(sc.expected_summary.expected_rule_ids)
        is_a1_viol = bool(rids & _AXIS1_RULE_IDS)
        if verdict != Verdict.COMPLIANT and not is_a1_viol:
            continue
        y = 1 if is_a1_viol else 0

        feats = _extract_printed_chain_features(sc, family)
        for fname in feature_names:
            fval = feats[fname]
            if fval is None:
                continue
            pooled_by_feat[fname][0].append(fval)
            pooled_by_feat[fname][1].append(y)
            by_fam_feat[family][fname][0].append(fval)
            by_fam_feat[family][fname][1].append(y)

    # Pooled checks across all 5 numeric features
    for fname in feature_names:
        xs, ys = pooled_by_feat[fname]
        assert len(ys) >= 40, f"Too few samples for pooled feature {fname}: {len(ys)}"
        bal = _optimal_1d_stump_balanced_accuracy(xs, ys)
        assert bal <= 0.62, f"Pooled 1D stump on {fname} scored {bal:.4f} > 0.62!"

    # Per-family checks across EVERY concentration-capped family (and M020 Avobenzone)
    assert len(by_fam_feat) == 8
    for family, fdict in sorted(by_fam_feat.items()):
        for fname, (xs, ys) in sorted(fdict.items()):
            n_pos = sum(ys)
            n_neg = len(ys) - n_pos
            assert n_pos >= 15 and n_neg >= 15, (
                f"Family {family}/{fname} has insufficient conditioned samples (pos={n_pos}, neg={n_neg})"
            )
            bal = _optimal_1d_stump_balanced_accuracy(xs, ys)
            assert bal <= 0.62, (
                f"Conditioned 1D stump on {family}/{fname} (COMPLIANT vs Axis-1-Violating) "
                f"scored {bal:.4f} > 0.62 (pos={n_pos}, neg={n_neg})!"
            )


# ---------------------------------------------------------------------------
# Gate 2: Single-Document Isolated Classifiers Must Fail (<= 0.65)
# ---------------------------------------------------------------------------


def test_document_isolated_classifiers_fail(
    corpus_960: list[tuple[str, Scenario, str]],
) -> None:
    """5-fold stratified CV Formula-Sheet-only (including bom_pct x product_category interactions)
    AND COA/Catalog-only classifiers MUST BOTH score <= 0.65 balanced accuracy on COMPLIANT vs.
    Axis-1-Violating NON_COMPLIANT (pooled AND per-(family, product_category) slice for multi-tier
    face vs. body families).
    """
    all_families = sorted(_CONC_CAPPED_FAMILIES)
    fam_to_idx = {f: i for i, f in enumerate(all_families)}

    # Collect conditioned concentration-capped rows
    rows: list[tuple[str, str, dict[str, float | None], int]] = []
    categories_seen: set[str] = set()
    for _, sc, family in corpus_960:
        if family not in _CONC_CAPPED_FAMILIES:
            continue
        verdict = sc.expected_summary.overall_verdict
        if verdict == Verdict.INSUFFICIENT_EVIDENCE:
            continue
        rids = set(sc.expected_summary.expected_rule_ids)
        is_a1_viol = bool(rids & _AXIS1_RULE_IDS)
        if verdict != Verdict.COMPLIANT and not is_a1_viol:
            continue
        cat = sc.resolved_state.product_category
        categories_seen.add(cat)
        rows.append((family, cat, _extract_printed_chain_features(sc, family), 1 if is_a1_viol else 0))

    all_cats = sorted(categories_seen)
    cat_to_idx = {c: i for i, c in enumerate(all_cats)}
    fam_cat_pairs = sorted({(f, c) for f, c, _, _ in rows})
    fc_to_idx = {fc: i for i, fc in enumerate(fam_cat_pairs)}

    x_formula: list[list[float]] = []
    x_coa: list[list[float]] = []
    ys: list[int] = []
    by_fam_cat: dict[tuple[str, str], tuple[list[float], list[float], list[int]]] = defaultdict(
        lambda: ([], [], [])
    )

    for family, cat, feats, y in rows:
        bom = float(feats["bom_pct"] or 0.0)
        blend_inc = float(feats["blend_inclusion_pct"] or 0.0)
        batch_kg = float(feats["batch_mass_kg"] or 0.0)
        coa_assay = float(feats["coa_assay_pct"] or 0.0)
        iu_scaled = float(feats["retinyl_iu_per_g"] or 0.0) / 1_000_000.0
        blend_sub = float(feats["blend_subcomponent_pct"] or 0.0)

        fam_oh = [1.0 if fam_to_idx[family] == i else 0.0 for i in range(len(all_families))]
        cat_oh = [1.0 if cat_to_idx[cat] == i else 0.0 for i in range(len(all_cats))]
        # Explicit bom_pct x (family, product_category) interaction terms so category-conditioned BOM caps are testable
        fc_bom_inter = [
            bom if fc_to_idx[(family, cat)] == i else 0.0 for i in range(len(fam_cat_pairs))
        ]
        coa_fam_inter = [
            (iu_scaled if family == "vitamin_a_re_cap" else coa_assay)
            if fam_to_idx[family] == i
            else 0.0
            for i in range(len(all_families))
        ]

        x_formula.append([bom, blend_inc, batch_kg, *fam_oh, *cat_oh, *fc_bom_inter])
        x_coa.append([coa_assay, iu_scaled, blend_sub, *fam_oh, *coa_fam_inter])
        ys.append(y)

        coa_val = iu_scaled if family == "vitamin_a_re_cap" else coa_assay
        by_fam_cat[(family, cat)][0].append(bom)
        by_fam_cat[(family, cat)][1].append(coa_val)
        by_fam_cat[(family, cat)][2].append(y)

    formula_cv_bal = _stratified_cv_logreg_balanced_accuracy(x_formula, ys)
    coa_cv_bal = _stratified_cv_logreg_balanced_accuracy(x_coa, ys)

    assert formula_cv_bal <= 0.65, (
        f"Formula-Sheet-only 5-fold CV classifier scored {formula_cv_bal:.4f} > 0.65!"
    )
    assert coa_cv_bal <= 0.65, (
        f"COA/Catalog-only 5-fold CV classifier scored {coa_cv_bal:.4f} > 0.65!"
    )

    # Tightening #2: verify every multi-tier (family, cap_tier) slice individually <= 0.65 via 5-fold CV
    # (prevents category-conditioned BOM thresholds on face vs. body from slipping past linear pooling)
    by_fam_tier: dict[tuple[str, str], tuple[list[list[float]], list[list[float]], list[int]]] = defaultdict(
        lambda: ([], [], [])
    )
    multi_tier_families = {"alpha_arbutin_hq", "vitamin_a_re_cap", "ood_bp3_spray_label"}
    for (family, cat), (boms, coas, slice_ys) in by_fam_cat.items():
        if family not in multi_tier_families:
            continue
        tier = "body" if "body" in cat else "face_hand"
        for b_val, c_val, y_val in zip(boms, coas, slice_ys):
            by_fam_tier[(family, tier)][0].append([b_val])
            by_fam_tier[(family, tier)][1].append([c_val])
            by_fam_tier[(family, tier)][2].append(y_val)

    checked_slices = 0
    for (family, tier), (x_boms, x_coas, slice_ys) in sorted(by_fam_tier.items()):
        n_pos = sum(slice_ys)
        n_neg = len(slice_ys) - n_pos
        assert n_pos >= 10 and n_neg >= 10, (
            f"Slice ({family}, {tier}) has too few samples (pos={n_pos}, neg={n_neg})"
        )
        checked_slices += 1
        bom_slice_cv = _stratified_cv_logreg_balanced_accuracy(x_boms, slice_ys)
        coa_slice_cv = _stratified_cv_logreg_balanced_accuracy(x_coas, slice_ys)
        assert bom_slice_cv <= 0.65, (
            f"Slice ({family}, {tier}) Formula-only 5-fold CV scored {bom_slice_cv:.4f} > 0.65 "
            f"(pos={n_pos}, neg={n_neg})!"
        )
        assert coa_slice_cv <= 0.65, (
            f"Slice ({family}, {tier}) COA-only 5-fold CV scored {coa_slice_cv:.4f} > 0.65 "
            f"(pos={n_pos}, neg={n_neg})!"
        )
    assert checked_slices == 6, f"Expected all 6 multi-tier (family, tier) slices, got {checked_slices}"


# ---------------------------------------------------------------------------
# Gate 3: Near-Boundary Concentration & Allergen Roll-Up Density
# ---------------------------------------------------------------------------


def test_near_boundary_concentration_density(
    corpus_960: list[tuple[str, Scenario, str]],
) -> None:
    """Assert genuine near-boundary math density on BOTH Axis 1 concentration caps and Axis 2
    multi-oil allergen roll-ups.
    """
    engine = RuleEngine()
    viol_ratios: list[float] = []
    comp_ratios: list[float] = []
    allergen_over_totals: list[float] = []
    allergen_decoy_totals: list[float] = []

    for _, sc, family in corpus_960:
        verdict = sc.expected_summary.overall_verdict
        if verdict == Verdict.INSUFFICIENT_EVIDENCE:
            continue
        gt = engine.evaluate(sc.resolved_state)

        # Collect Axis 2 multi-oil single-molecule allergen roll-up totals (excluding whole oils >= 0.05%)
        for target, pct in gt.resolved_concentrations_pct.items():
            if pct <= 0.003 and target not in (
                "PROPYLPARABEN",
                "BUTYLPARABEN",
                "KOJIC ACID",
                "ALPHA-ARBUTIN",
                "SODIUM BENZOATE",
                "PHENOXYETHANOL",
                "BENZOPHENONE-3",
                "RETINOL EQUIVALENTS",
                "RETINYL PALMITATE",
            ):
                if 0.00100 < pct <= 0.00200:
                    allergen_over_totals.append(pct)
                elif 0.00060 <= pct <= 0.00100:
                    allergen_decoy_totals.append(pct)

        if family not in _CONC_CAPPED_FAMILIES:
            continue
        rids = set(sc.expected_summary.expected_rule_ids)
        cat = sc.resolved_state.product_category

        if family == "alpha_arbutin_hq":
            cap = 0.5 if cat == "leave_on_body" else 2.0
            val = gt.resolved_concentrations_pct.get("ALPHA-ARBUTIN", 0.0)
        elif family == "benzoate_acid_eq":
            cap = 0.5
            val = gt.resolved_concentrations_pct.get("SODIUM BENZOATE", 0.0) * 0.8475
        elif family == "phenoxyethanol_rollup":
            cap = 1.0
            val = gt.resolved_concentrations_pct.get("PHENOXYETHANOL", 0.0)
        elif family == "vitamin_a_re_cap":
            cap = 0.05 if cat == "leave_on_body" else 0.30
            val = gt.retinol_equivalents_pct
        elif family == "ood_kojic_acid_transition":
            cap = 1.0
            val = gt.resolved_concentrations_pct.get("KOJIC ACID", 0.0)
        elif family == "ood_paraben_acid_eq":
            cap = 0.14
            val = (
                gt.resolved_concentrations_pct.get("PROPYLPARABEN", 0.0) * 0.7665
                + gt.resolved_concentrations_pct.get("BUTYLPARABEN", 0.0) * 0.7111
            )
        else:  # ood_bp3_spray_label
            cap = 2.2 if cat in ("pump_spray_body", "leave_on_body") else 6.0
            val = gt.resolved_concentrations_pct.get("BENZOPHENONE-3", 0.0)

        ratio = val / cap
        conc_viol_rules = _AXIS1_RULE_IDS - {"EU_ANNEX_VI_4_LABEL", "EU_ANNEX_III_VITAMIN_A_LABEL", "US_FDA_M020_COMBO"}
        if rids & conc_viol_rules:
            viol_ratios.append(ratio)
        elif verdict == Verdict.COMPLIANT and ratio <= 1.0:
            comp_ratios.append(ratio)

    assert len(viol_ratios) >= 150 and len(comp_ratios) >= 150
    min_viol = min(viol_ratios)
    max_comp = max(comp_ratios)
    viol_near_frac = sum(1.008 <= r <= 1.035 for r in viol_ratios) / len(viol_ratios)
    comp_near_frac = sum(0.965 <= r <= 0.992 for r in comp_ratios) / len(comp_ratios)

    assert min_viol <= 1.025, f"Minimum violating ratio {min_viol:.4f} > 1.025!"
    assert viol_near_frac >= 0.25, f"Violating near-boundary fraction {viol_near_frac:.3f} < 0.25!"
    assert max_comp >= 0.975, f"Maximum compliant ratio {max_comp:.4f} < 0.975!"
    assert comp_near_frac >= 0.25, f"Compliant near-boundary fraction {comp_near_frac:.3f} < 0.25!"

    # Axis 2 multi-oil allergen near-boundary density
    assert len(allergen_over_totals) >= 500 and len(allergen_decoy_totals) >= 500
    over_near_frac = sum(0.001025 <= x <= 0.001125 for x in allergen_over_totals) / len(allergen_over_totals)
    decoy_near_frac = sum(0.000895 <= x <= 0.000975 for x in allergen_decoy_totals) / len(allergen_decoy_totals)
    assert over_near_frac >= 0.25, f"Allergen over-threshold near-boundary fraction {over_near_frac:.3f} < 0.25!"
    assert decoy_near_frac >= 0.25, f"Allergen decoy near-boundary fraction {decoy_near_frac:.3f} < 0.25!"


# ---------------------------------------------------------------------------
# Gate 4: Independent Axis 2-only & Axis 3-only Violations + Trap Guards
# ---------------------------------------------------------------------------


def test_axis2_and_axis3_independent_violations(corpus_960: list[tuple[str, Scenario, str]]) -> None:
    """Assert >= 15% of NC episodes are Axis 2-only, >= 12% are Axis 3-only, zero Pelargonium
    grouping-name traps, and zero Benzophenone-3 face-pump-spray 6.0%-tier bugs.
    """
    nc_episodes = [
        (sc, fam)
        for _, sc, fam in corpus_960
        if sc.expected_summary.overall_verdict == Verdict.NON_COMPLIANT
    ]
    assert len(nc_episodes) >= 400

    axis2_only = 0
    axis3_only = 0
    axis1_any = 0
    grouping_name_violations = 0

    for sc, fam in nc_episodes:
        rids = set(sc.expected_summary.expected_rule_ids)
        has_a1 = bool(rids & _AXIS1_RULE_IDS)
        has_a2 = "EU_ANNEX_III_ALLERGEN_DISCLOSURE" in rids
        has_a3 = bool(rids & _AXIS3_RULE_IDS)

        if has_a1:
            axis1_any += 1
        elif has_a2 and not has_a3:
            axis2_only += 1
        elif has_a3 and not has_a2:
            axis3_only += 1

    # Check every episode in the 960 corpus for Pelargonium trap & BP-3 face-spray guard + grouping violations
    engine = RuleEngine()
    for _, sc, fam in corpus_960:
        if fam == "ood_bp3_spray_label":
            assert sc.resolved_state.product_category != "pump_spray_face", (
                f"{sc.scenario_id}: pump_spray_face must NEVER appear in ood_bp3_spray_label"
            )
        gt = engine.evaluate(sc.resolved_state)
        for v in gt.violations:
            assert v.canonical_target != "PELARGONIUM GRAVEOLENS FLOWER OIL", (
                f"{sc.scenario_id}: Pelargonium Graveolens must not be used as grouping-name violation"
            )
            if v.rule_id == "EU_ANNEX_III_ALLERGEN_DISCLOSURE" and v.canonical_target in {
                "LAVANDULA OIL/EXTRACT",
                "EUCALYPTUS GLOBULUS OIL",
                "CITRUS AURANTIUM PEEL OIL",
                "CANANGA ODORATA OIL/EXTRACT",
                "EUGENIA CARYOPHYLLUS OIL",
            }:
                grouping_name_violations += 1

    a2_rate = axis2_only / len(nc_episodes)
    a3_rate = axis3_only / len(nc_episodes)
    assert a2_rate >= 0.15, f"Axis 2-only rate {a2_rate:.3f} < 0.15 ({axis2_only}/{len(nc_episodes)})"
    assert a3_rate >= 0.12, f"Axis 3-only rate {a3_rate:.3f} < 0.12 ({axis3_only}/{len(nc_episodes)})"
    assert axis1_any >= int(0.35 * len(nc_episodes))
    assert grouping_name_violations >= 20, (
        f"Expected authentic EU 2023/1545 Column (i) grouping-name violations, got {grouping_name_violations}"
    )


# ---------------------------------------------------------------------------
# Gate 5: Transition Dates, Market Actions & Same-Concentration Date Flips
# ---------------------------------------------------------------------------


def test_transition_date_and_market_action_coverage(
    corpus_960: list[tuple[str, Scenario, str]],
) -> None:
    """Assert 2025-01..2027-07 date spread, both market_actions, both sides of Kojic Acid,
    Vitamin A, EU 2023/1545, and FDA M020 cutoffs, plus same-concentration date-flip pairs.
    """
    engine = RuleEngine()
    actions = defaultdict(int)
    dates: list[str] = []

    kojic_high_compliant = 0
    kojic_high_violating = 0
    vita_high_compliant = 0
    vita_high_violating = 0
    eu2023_pre = 0
    eu2023_post = 0
    m020_pre = 0
    m020_post = 0

    for _, sc, fam in corpus_960:
        ad = sc.resolved_state.audit_date
        ma = sc.resolved_state.market_action
        assert ad is not None
        dates.append(ad)
        actions[ma] += 1

        if ma == "placing_on_market" and ad >= "2026-08-01":
            eu2023_post += 1
        else:
            eu2023_pre += 1

        if fam == "ood_m020_sunscreen_combo":
            if ad < "2026-08-09":
                m020_pre += 1
            else:
                m020_post += 1

        gt = engine.evaluate(sc.resolved_state)
        if fam == "ood_kojic_acid_transition":
            kj_pct = gt.resolved_concentrations_pct.get("KOJIC ACID", 0.0)
            if kj_pct > 1.0:
                if sc.expected_summary.overall_verdict == Verdict.COMPLIANT:
                    kojic_high_compliant += 1
                elif "EU_ANNEX_III_KOJIC_ACID" in sc.expected_summary.expected_rule_ids:
                    kojic_high_violating += 1

        if fam == "vitamin_a_re_cap":
            cap = 0.05 if sc.resolved_state.product_category == "leave_on_body" else 0.30
            if gt.retinol_equivalents_pct > cap:
                if sc.expected_summary.overall_verdict == Verdict.COMPLIANT:
                    vita_high_compliant += 1
                elif "EU_ANNEX_III_VITAMIN_A" in sc.expected_summary.expected_rule_ids:
                    vita_high_violating += 1

    assert min(dates) <= "2025-02-01"
    assert max(dates) >= "2027-05-01"
    assert actions["placing_on_market"] >= 300
    assert actions["making_available_existing_stock"] >= 160
    assert eu2023_pre >= 200 and eu2023_post >= 200
    assert m020_pre >= 20 and m020_post >= 20
    assert kojic_high_compliant >= 10 and kojic_high_violating >= 10, (
        f"Missing Kojic Acid same-conc date flips: compliant={kojic_high_compliant}, violating={kojic_high_violating}"
    )
    assert vita_high_compliant >= 10 and vita_high_violating >= 10, (
        f"Missing Vitamin A same-conc date flips: compliant={vita_high_compliant}, violating={vita_high_violating}"
    )


# ---------------------------------------------------------------------------
# Gate 6: Chemical Realism (0 Dry-Powder Moisture + IU/g Strictly Retinyl Palmitate)
# ---------------------------------------------------------------------------


def test_chemical_realism_no_moisture_on_dry_powders(
    corpus_960: list[tuple[str, Scenario, str]],
) -> None:
    """Assert ZERO Karl Fischer / anhydrous moisture qualifiers on dry crystalline powders or
    regulated-active COAs across all 960 episodes (excluding liquid Propanediol 0.04% glycol spec),
    and assert 1.0-1.7 MIU/g potency is applied strictly to Retinyl Palmitate (never Retinyl Acetate).
    """
    dry_crystalline_markers = (
        "propylparaben",
        "butylparaben",
        "kojic acid",
        "benzophenone-3",
        "retinyl acetate",
        "salicylic acid",
        "avobenzone",
        "homosalate",
        "octocrylene",
        "zinc oxide",
        "titanium dioxide",
        "alpha-arbutin",
        "sodium benzoate",
    )
    kf_dry_powder_hits = 0
    anhydrous_basis_hits = 0
    iu_rp_count = 0
    iu_non_rp_count = 0

    for _, sc, _ in corpus_960:
        for doc in sc.documents:
            low = doc.content.lower()
            if "anhydrous basis" in low or "base anhydre" in low or "wasserfreie substanz" in low:
                anhydrous_basis_hits += 1
            if "karl fischer" in low and (
                "--- page 2 of 2 ---" in low or any(m in low for m in dry_crystalline_markers)
            ):
                kf_dry_powder_hits += 1
        for fe in sc.resolved_state.formula:
            if fe.iu_per_g is not None:
                if fe.inci.upper() == "RETINYL PALMITATE":
                    assert 1_000_000 <= fe.iu_per_g <= 1_700_000
                    iu_rp_count += 1
                else:
                    iu_non_rp_count += 1

    assert anhydrous_basis_hits == 0, (
        f"Detected {anhydrous_basis_hits} anhydrous-basis qualifiers across 960 episodes!"
    )
    assert kf_dry_powder_hits == 0, (
        f"Detected {kf_dry_powder_hits} Karl Fischer hits on dry powders / active COAs across 960 episodes!"
    )
    assert iu_rp_count >= 120, f"Expected >= 120 Retinyl Palmitate IU/g concentrates, got {iu_rp_count}"
    assert iu_non_rp_count == 0, f"IU/g potency erroneously applied to {iu_non_rp_count} non-Retinyl-Palmitate entries!"


# ---------------------------------------------------------------------------
# Gate 5: Verbatim Statutes & Programmatic M020 Lettering Consistency
# ---------------------------------------------------------------------------


def _expand_letter_clause(clause: str) -> set[str]:
    """Expand statutory letter references like `(a), (d), (e), (f), and (g) through (q)` to exact letters."""
    letters: set[str] = set()
    # Expand ranges `(x) through (y)`
    for start_c, end_c in re.findall(r"\(([a-q])\)\s+through\s+\(([a-q])\)", clause):
        for code in range(ord(start_c), ord(end_c) + 1):
            letters.add(chr(code))
    # Add all individual `(x)` mentions
    for ch in re.findall(r"\(([a-q])\)", clause):
        letters.add(ch)
    return letters


def _parse_m020_10_map(block: str) -> dict[str, str]:
    """Parse `(a) Aminobenzoic acid (PABA) up to 15 percent` entries into `{letter: ingredient_name}`."""
    mapping: dict[str, str] = {}
    for ch, name in re.findall(r"\(([a-q])\)\s+([A-Za-z0-9 ()-]+?)\s+up to\s+[0-9.]+ percent", block):
        mapping[ch] = name.strip()
    return mapping


def test_verbatim_statutes_and_m020_lettering_consistency() -> None:
    """Programmatically verify every § M020.10 <-> § M020.20(a)(1)/(a)(2)/(a)(3) letter in BOTH
    OTC000006 and OTC000039, verify verbatim EUR-Lex 2023/1545 transition text, and ensure
    ZERO editorial_notes or benchmark commentary leak in regulation_mode='raw_statute'.
    """
    store = load_rule_store()
    sample = load_gate2_5_scenarios()[0]
    ws = QMSWorkspace.from_scenario(sample, store)
    tool = LookupRegulationTool(ws, regulation_mode="raw_statute")

    # 1. Verify all 48 rules never leak editorial_notes / audit_notes / editorial spoiler words
    forbidden_editorial = (
        "editorial_notes",
        "audit_notes",
        "benchmark operational",
        "45 of 81",
        "non-combinable actives include",
    )
    for rule in store.ordered_rules:
        res, is_err = tool.execute({"jurisdiction": rule.jurisdiction.value, "query": rule.rule_id})
        assert not is_err
        top = res["matches"][0]
        assert top["rule_id"] == rule.rule_id
        assert "editorial_notes" not in top
        assert "audit_notes" not in top
        statutory_only = {
            k: v for k, v in top.items() if k != "benchmark_operational_threshold_non_statutory"
        }
        blob = json.dumps(statutory_only).lower()
        for phrase in forbidden_editorial:
            assert phrase not in blob, f"Editorial phrase {phrase!r} leaked in raw_statute for {rule.rule_id}"

    # 1b. Verify EU_ANNEX_II_1339 separates verbatim statutory text from non-statutory 10 ppm cutoff
    hq_rule = store.get("EU_ANNEX_II_1339")
    assert hq_rule is not None
    raw_hq_fields = (
        hq_rule.raw_entry_number,
        hq_rule.raw_chemical_identification,
        hq_rule.raw_product_type_body_parts,
        hq_rule.raw_max_concentration,
        hq_rule.raw_conditions_and_warnings,
        hq_rule.raw_effective_dates,
    )
    for field_text in raw_hq_fields:
        assert "10 ppm" not in field_text.lower()
    assert "unavoidable trace level" in hq_rule.raw_conditions_and_warnings
    assert "10 ppm" in hq_rule.benchmark_threshold
    hq_res, hq_err = tool.execute({"jurisdiction": "EU", "query": "EU_ANNEX_II_1339"})
    assert not hq_err
    hq_top = hq_res["matches"][0]
    assert "10 ppm" not in hq_top["max_concentration_as_written"].lower()
    assert "10 ppm" not in hq_top["conditions_and_warnings"].lower()
    assert hq_top["benchmark_operational_threshold_non_statutory"].startswith(
        "Benchmark Operational Threshold (non-statutory): 10 ppm in finished product"
    )

    # 2. Verify verbatim EUR-Lex Reg (EU) 2023/1545 transition sentence
    alg_res, _ = tool.execute({"jurisdiction": "EU", "query": "EU_ANNEX_III_ALLERGEN_DISCLOSURE"})
    alg_top = alg_res["matches"][0]
    assert (
        alg_top["effective_dates_text"]
        == "Cosmetic products containing that substance that do not comply with the restrictions "
        "may be placed on the Union market until 31 July 2026 and made available on the Union "
        "market until 31 July 2028."
    )

    # 3. Programmatically verify OTC000006 & OTC000039 § M020.10 <-> § M020.20(a)(1)/(a)(2)/(a)(3)
    combo_res, _ = tool.execute({"jurisdiction": "US", "query": "US_FDA_M020_COMBO"})
    combo_top = combo_res["matches"][0]
    chem_id = combo_top["chemical_identification"]
    conds = combo_top["conditions_and_warnings"]

    chem_pre, chem_post = chem_id.split("Effective August 9, 2026 (OTC000039)")
    cond_pre, cond_post = conds.split("Effective August 9, 2026 (OTC000039, cumulative with OTC000006):")

    m006_map = _parse_m020_10_map(chem_pre)
    m039_map = _parse_m020_10_map(chem_post)
    assert len(m006_map) == 16 and m006_map["b"] == "Avobenzone" and m006_map["n"] == "Titanium dioxide" and m006_map["p"] == "Zinc oxide"
    assert len(m039_map) == 17 and m039_map["b"] == "Avobenzone" and m039_map["c"] == "Bemotrizinol" and m039_map["o"] == "Titanium dioxide" and m039_map["q"] == "Zinc oxide"

    expected_a2_names = {
        "Avobenzone",
        "Cinoxate",
        "Dioxybenzone",
        "Homosalate",
        "Octinoxate",
        "Octisalate",
        "Octocrylene",
        "Oxybenzone",
        "Sulisobenzone",
        "Trolamine salicylate",
    }

    # Check OTC000006 (a)(1) and (a)(2)
    m006_a1 = re.search(r"§ M020\.20\(a\)\(1\).*?§§ M020\.10(.*?) may be combined", cond_pre)
    m006_a2 = re.search(r"§ M020\.20\(a\)\(2\).*?§§ M020\.10(.*?) may be combined", cond_pre)
    assert m006_a1 and m006_a2
    a1_006_names = {m006_map[ch] for ch in _expand_letter_clause(m006_a1.group(1))}
    a2_006_names = {m006_map[ch] for ch in _expand_letter_clause(m006_a2.group(1))}
    assert "Avobenzone" not in a1_006_names and len(a1_006_names) == 15
    assert a2_006_names == expected_a2_names
    assert "Titanium dioxide" not in a2_006_names and "Zinc oxide" not in a2_006_names

    # Check OTC000039 (a)(1), (a)(2), and ALL 3 sentences of (a)(3)
    m039_a1 = re.search(r"§ M020\.20\(a\)\(1\).*?§§ M020\.10(.*?) may be combined", cond_post)
    m039_a2 = re.search(r"§ M020\.20\(a\)\(2\).*?§§ M020\.10(.*?) may be combined", cond_post)
    m039_a3_clauses = re.findall(
        r"§ M020\.10\(c\) may be combined with .*? §§ M020\.10(.*?)(?: in a single product| when used)",
        cond_post,
    )
    assert m039_a1 and m039_a2 and len(m039_a3_clauses) == 3
    a1_039_names = {m039_map[ch] for ch in _expand_letter_clause(m039_a1.group(1))}
    a2_039_names = {m039_map[ch] for ch in _expand_letter_clause(m039_a2.group(1))}
    assert "Avobenzone" not in a1_039_names and "Bemotrizinol" not in a1_039_names and len(a1_039_names) == 15
    assert a2_039_names == expected_a2_names
    assert "Titanium dioxide" not in a2_039_names and "Zinc oxide" not in a2_039_names

    # Verify all 3 sentences of § M020.20(a)(3) match exact FDA OTC000039 PDF text!
    a3_s1 = {m039_map[ch] for ch in _expand_letter_clause(m039_a3_clauses[0])}
    a3_s2 = {m039_map[ch] for ch in _expand_letter_clause(m039_a3_clauses[1])}
    a3_s3 = {m039_map[ch] for ch in _expand_letter_clause(m039_a3_clauses[2])}
    # Sentence 1: (b), (d)-(o), (q) -> excludes PABA (a), Bemotrizinol (c), Trolamine salicylate (p)
    assert a3_s1 == set(m039_map.values()) - {"Aminobenzoic acid (PABA)", "Bemotrizinol", "Trolamine salicylate"}
    # Sentence 2: (b), (d), (e), (g), (i)-(l), (n) -> Avobenzone group minus Trolamine salicylate
    assert a3_s2 == expected_a2_names - {"Trolamine salicylate"}
    # Sentence 3: (d), (e), (f), (g)-(o), (q) -> excludes PABA (a), Avobenzone (b), Bemotrizinol (c), Trolamine salicylate (p)
    assert a3_s3 == set(m039_map.values()) - {
        "Aminobenzoic acid (PABA)",
        "Avobenzone",
        "Bemotrizinol",
        "Trolamine salicylate",
    }

    # Verify individual M020 rule entry numbers match OTC000006 & OTC000039 letters
    expected_rule_letters = {
        "US_FDA_M020_AVOBENZONE": ("(b)", "(b)"),
        "US_FDA_M020_HOMOSALATE": ("(f)", "(g)"),
        "US_FDA_M020_OCTINOXATE": ("(h)", "(i)"),
        "US_FDA_M020_OCTOCRYLENE": ("(j)", "(k)"),
        "US_FDA_M020_OXYBENZONE": ("(k)", "(l)"),
        "US_FDA_M020_TIO2": ("(n)", "(o)"),
        "US_FDA_M020_ZNO": ("(p)", "(q)"),
    }
    for rid, (l006, l039) in expected_rule_letters.items():
        r = store.get(rid)
        assert r is not None
        assert l006 in r.raw_entry_number and l039 in r.raw_entry_number, (
            f"{rid}: raw_entry_number {r.raw_entry_number!r} missing {l006}/{l039}"
        )


# ---------------------------------------------------------------------------
# Gate 6: EU Reg (EU) 2023/1545 Mandatory Column (i) Grouping-Name Enforcement
# ---------------------------------------------------------------------------


def test_eu_2023_1545_grouping_name_enforcement() -> None:
    """Species-only botanical names on EU labels MUST NOT satisfy mandated Annex III Column (i)
    grouping names on in-force dates, while exact grouping names (and slash-spacing variants) PASS.
    """
    engine = RuleEngine()

    assert canonicalize_label_allergen_declaration("Lavandula Oil/ Extract") == "LAVANDULA OIL/EXTRACT"
    assert canonicalize_label_allergen_declaration("Lavandula Oil / Extract") == "LAVANDULA OIL/EXTRACT"
    assert canonicalize_label_allergen_declaration("Lavandula Angustifolia Oil") == "LAVANDULA ANGUSTIFOLIA OIL"
    assert canonicalize_label_allergen_declaration("Alpha-Pinene") == "ALPHA-PINENE"

    pairs = (
        ("Lavandula Angustifolia Oil", "Lavandula Oil/Extract", "Lavandula Oil/ Extract", "LAVANDULA OIL/EXTRACT"),
        ("Eucalyptus Globulus Leaf Oil", "Eucalyptus Globulus Oil", "eucalyptus globulus oil", "EUCALYPTUS GLOBULUS OIL"),
        ("Citrus Aurantium Dulcis Peel Oil", "Citrus Aurantium Peel Oil", "CITRUS AURANTIUM PEEL OIL", "CITRUS AURANTIUM PEEL OIL"),
        ("Cananga Odorata Flower Oil", "Cananga Odorata Oil/Extract", "Cananga Odorata Oil / Extract", "CANANGA ODORATA OIL/EXTRACT"),
        ("Eugenia Caryophyllus Bud Oil", "Eugenia Caryophyllus Oil", "Eugenia Caryophyllus Oil", "EUGENIA CARYOPHYLLUS OIL"),
    )
    for species, group_exact, group_variant, canon in pairs:
        # 1. In-force placing_on_market with species-only label -> MUST FAIL!
        st_fail = ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            audit_date="2026-09-18",
            market_action="placing_on_market",
            formula=[FormulaEntry(inci=species, value=0.20, unit="% w/w")],
            label_and_qms=LabelAndQMSMetadata(declared_allergens_on_label=[species]),
        )
        gt_fail = engine.evaluate(st_fail)
        assert gt_fail.overall_verdict == Verdict.NON_COMPLIANT
        assert [v.canonical_target for v in gt_fail.violations] == [canon]

        # 2. In-force placing_on_market with exact mandated grouping name OR slash-spacing variant -> MUST PASS!
        for ok_decl in (group_exact, group_variant):
            st_ok = st_fail.model_copy(
                update={"label_and_qms": LabelAndQMSMetadata(declared_allergens_on_label=[ok_decl])}
            )
            assert engine.evaluate(st_ok).overall_verdict == Verdict.COMPLIANT

        # 3. Pre-cutoff date (2026-07-31 placing OR 2027-06-01 making_available) with species-only label -> MUST PASS!
        st_pre_place = st_fail.model_copy(update={"audit_date": "2026-07-31"})
        st_pre_avail = st_fail.model_copy(
            update={"audit_date": "2027-06-01", "market_action": "making_available_existing_stock"}
        )
        assert engine.evaluate(st_pre_place).overall_verdict == Verdict.COMPLIANT
        assert engine.evaluate(st_pre_avail).overall_verdict == Verdict.COMPLIANT


# ---------------------------------------------------------------------------
# Gate 7: Cross-Provider Harness Parity & Stop-Reason / Truncation Logging
# ---------------------------------------------------------------------------


def test_harness_parity_and_stop_reason_logging(tmp_path) -> None:
    """Mock HTTP tests for Anthropic, OpenAI (/chat/completions & /responses), and Gemini verifying:
    - Default max_tokens == 16384 across ALL 4 provider endpoints (no 4096 cap on Anthropic!),
    - Per-turn stop_reason logging in turn_metadata,
    - text_only_turns separated from invalid_tool_calls (malformed_tool_calls),
    - FailureTag.OUTPUT_TRUNCATED emitted on max-token truncated submissions,
    - Top-level eval_config persisted in evaluate_gate2_model().
    """
    engine = RuleEngine()
    scenario = load_gate2_5_scenarios()[0]
    oracle_flat = _build_oracle_audit(scenario, engine).model_dump(
        mode="json", exclude={"scenario_id"}
    )

    # 1. Anthropic: prose turn (end_turn) -> tool submit (tool_use) + verify max_tokens == 16384 without reasoning_effort
    anth_requests: list[dict[str, Any]] = []
    anth_turn = [0]

    def _anth_handler(req: httpx.Request) -> httpx.Response:
        anth_requests.append(json.loads(req.content.decode("utf-8")))
        anth_turn[0] += 1
        if anth_turn[0] == 1:
            return httpx.Response(
                200,
                json={
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 100, "output_tokens": 30},
                    "content": [{"type": "text", "text": "Let me review the product brief first."}],
                },
            )
        return httpx.Response(
            200,
            json={
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 120, "output_tokens": 80},
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "submit_audit",
                        "input": oracle_flat,
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_anth_handler)) as client:
        payload, _, _ = evaluate_gate2_model(
            provider="anthropic",
            model="claude-haiku-5-5",
            scenarios=[scenario],
            api_key="test-key",
            http_client=client,
            out_dir=tmp_path,
        )
    assert anth_requests[0]["max_tokens"] == DEFAULT_MAX_OUTPUT_TOKENS == 16384
    assert payload["eval_config"]["max_tokens"] == 16384
    assert isinstance(payload["git_commit"], str) and len(payload["git_commit"]) >= 7
    assert isinstance(payload["git_dirty"], bool)
    assert payload["eval_config"]["git_commit"] == payload["git_commit"]
    assert payload["eval_config"]["git_dirty"] == payload["git_dirty"]
    rec = payload["scenarios"][0]
    assert rec["verification"]["passed"] is True
    assert rec["trajectory_metrics"]["text_only_turns"] == 1
    assert rec["trajectory_metrics"]["invalid_tool_calls"] == 0
    assert rec["trajectory_metrics"]["output_truncated_turns"] == 0
    assert [t["stop_reason"] for t in rec["turn_metadata"]] == ["end_turn", "tool_use"]
    assert payload["metrics"]["total_text_only_turns"] == 1

    # 2. Anthropic truncated submit_audit (stop_reason == "max_tokens", input == {}) -> FailureTag.OUTPUT_TRUNCATED
    def _anth_trunc_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 100, "output_tokens": 16384},
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_trunc",
                        "name": "submit_audit",
                        "input": {},
                    }
                ],
            },
        )

    env_t = CosmRegEnv.gate2_5(scenarios=[scenario], rule_engine=engine, max_schema_retries=0)
    with httpx.Client(transport=httpx.MockTransport(_anth_trunc_handler)) as client:
        h_trunc = MultiTurnHarness(
            provider="anthropic", model="claude-haiku-5-5", api_key="test-key", http_client=client
        )
        rec_t = h_trunc.run_episode(env_t, scenario.scenario_id)
    assert rec_t["verification"]["passed"] is False
    assert FailureTag.OUTPUT_TRUNCATED.value in rec_t["verification"]["failure_tags"]
    assert rec_t["trajectory_metrics"]["output_truncated_turns"] == 1
    assert rec_t["turn_metadata"][0]["stop_reason"] == "max_tokens"
    assert rec_t["turn_metadata"][0]["output_truncated"] is True

    # 3. OpenAI /chat/completions: verify max_completion_tokens == 16384 & finish_reason logging
    oai_chat_reqs: list[dict[str, Any]] = []

    def _oai_chat_handler(req: httpx.Request) -> httpx.Response:
        oai_chat_reqs.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "usage": {"prompt_tokens": 80, "completion_tokens": 50, "total_tokens": 130},
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "submit_audit",
                                        "arguments": json.dumps(oracle_flat),
                                    },
                                }
                            ],
                        },
                    }
                ],
            },
        )

    env_c = CosmRegEnv.gate2_5(scenarios=[scenario], rule_engine=engine)
    with httpx.Client(transport=httpx.MockTransport(_oai_chat_handler)) as client:
        rec_c = MultiTurnHarness(
            provider="openai", model="gpt-4o", api_key="test-key", http_client=client
        ).run_episode(env_c, scenario.scenario_id)
    assert oai_chat_reqs[0]["max_completion_tokens"] == 16384
    assert rec_c["verification"]["passed"] is True
    assert rec_c["turn_metadata"][0]["stop_reason"] == "tool_calls"

    # 4. OpenAI /responses: verify max_output_tokens == 16384, reasoning.effort, incomplete max_output_tokens
    oai_resp_reqs: list[dict[str, Any]] = []

    def _oai_resp_handler(req: httpx.Request) -> httpx.Response:
        oai_resp_reqs.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "resp_1",
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "usage": {"input_tokens": 90, "output_tokens": 16384, "total_tokens": 16474},
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "fc_1",
                        "name": "submit_audit",
                        "arguments": "{}",
                    }
                ],
            },
        )

    env_r = CosmRegEnv.gate2_5(scenarios=[scenario], rule_engine=engine, max_schema_retries=0)
    with httpx.Client(transport=httpx.MockTransport(_oai_resp_handler)) as client:
        rec_r = MultiTurnHarness(
            provider="openai",
            model="gpt-6.2-sol",
            reasoning_effort="medium",
            api_key="test-key",
            http_client=client,
        ).run_episode(env_r, scenario.scenario_id)
    assert oai_resp_reqs[0]["max_output_tokens"] == 16384
    assert oai_resp_reqs[0]["reasoning"] == {"effort": "medium"}
    assert FailureTag.OUTPUT_TRUNCATED.value in rec_r["verification"]["failure_tags"]
    assert rec_r["turn_metadata"][0]["stop_reason"] == "max_output_tokens"

    # 5. Gemini: verify maxOutputTokens == 16384, thinkingLevel == MEDIUM, finishReason == MAX_TOKENS
    gem_reqs: list[dict[str, Any]] = []

    def _gem_handler(req: httpx.Request) -> httpx.Response:
        gem_reqs.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "usageMetadata": {"promptTokenCount": 70, "candidatesTokenCount": 16384, "totalTokenCount": 16454},
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {
                            "parts": [{"functionCall": {"name": "submit_audit", "args": {}}}]
                        },
                    }
                ],
            },
        )

    env_g = CosmRegEnv.gate2_5(scenarios=[scenario], rule_engine=engine, max_schema_retries=0)
    with httpx.Client(transport=httpx.MockTransport(_gem_handler)) as client:
        rec_g = MultiTurnHarness(
            provider="gemini",
            model="gemini-4-hydrogen",
            reasoning_effort="medium",
            api_key="test-key",
            http_client=client,
        ).run_episode(env_g, scenario.scenario_id)
    assert gem_reqs[0]["generationConfig"]["maxOutputTokens"] == 16384
    assert gem_reqs[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "MEDIUM"}
    assert FailureTag.OUTPUT_TRUNCATED.value in rec_g["verification"]["failure_tags"]
    assert rec_g["turn_metadata"][0]["stop_reason"] == "MAX_TOKENS"

    # 6. 3-provider reasoning_effort="medium" parity via evaluate_gate2_model() -> logged in eval_config
    anth_med_reqs: list[dict[str, Any]] = []

    def _anth_med_handler(req: httpx.Request) -> httpx.Response:
        anth_med_reqs.append(json.loads(req.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "stop_reason": "tool_use",
                "usage": {"input_tokens": 100, "output_tokens": 80},
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu_med",
                        "name": "submit_audit",
                        "input": oracle_flat,
                    }
                ],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(_anth_med_handler)) as client:
        anth_med_payload, _, _ = evaluate_gate2_model(
            provider="anthropic",
            model="claude-haiku-5-5",
            reasoning_effort="medium",
            max_tokens=16384,
            scenarios=[scenario],
            api_key="test-key",
            http_client=client,
            out_dir=tmp_path,
        )
    assert anth_med_reqs[0]["max_tokens"] == 16384
    assert anth_med_reqs[0]["thinking"] == {"type": "adaptive"}
    assert anth_med_reqs[0]["output_config"] == {"effort": "medium"}
    assert "temperature" not in anth_med_reqs[0]
    assert anth_med_payload["reasoning_effort"] == "medium"
    assert anth_med_payload["eval_config"]["reasoning_effort"] == "medium"
    assert anth_med_payload["eval_config"]["max_tokens"] == 16384

    with httpx.Client(transport=httpx.MockTransport(_oai_resp_handler)) as client:
        oai_med_payload, _, _ = evaluate_gate2_model(
            provider="openai",
            model="gpt-6.2-sol",
            reasoning_effort="medium",
            max_tokens=16384,
            scenarios=[scenario],
            api_key="test-key",
            http_client=client,
            out_dir=tmp_path,
        )
    assert oai_med_payload["reasoning_effort"] == "medium"
    assert oai_med_payload["eval_config"]["reasoning_effort"] == "medium"
    assert oai_med_payload["eval_config"]["max_tokens"] == 16384

    with httpx.Client(transport=httpx.MockTransport(_gem_handler)) as client:
        gem_med_payload, _, _ = evaluate_gate2_model(
            provider="gemini",
            model="gemini-4-hydrogen",
            reasoning_effort="medium",
            max_tokens=16384,
            scenarios=[scenario],
            api_key="test-key",
            http_client=client,
            out_dir=tmp_path,
        )
    assert gem_med_payload["reasoning_effort"] == "medium"
    assert gem_med_payload["eval_config"]["reasoning_effort"] == "medium"
    assert gem_med_payload["eval_config"]["max_tokens"] == 16384


