"""Permanent 480-episode adversarial reviewer CI suite for CosmReg-Gym (v0.2.1).

Locks in all 7 adversarial integrity gates permanently inside pytest:
1. `test_no_single_number_bom_verdict_shortcut` (pooled AND strictly conditioned per-family 1D stump <= 0.65)
2. `test_axis2_and_axis3_independent_violations` (>= 15% Axis 2-only, >= 12% Axis 3-only, no Pelargonium/BP3 traps)
3. `test_transition_date_and_market_action_coverage` (2025-01..2027-07, both market_actions, same-conc date flips)
4. `test_chemical_realism_no_moisture_on_dry_powders` (0 dry-powder KF moisture; IU/g strictly Retinyl Palmitate)
5. `test_verbatim_statutes_and_m020_lettering_consistency` (programmatic OTC000006 & OTC000039 M020 verification + 48-rule cleanliness)
6. `test_eu_2023_1545_grouping_name_enforcement` (strict Column i grouping-name verification & slash-spacing tolerance)
7. `test_harness_parity_and_stop_reason_logging` (uniform 16384 max_tokens, stop_reason, text_only vs malformed, OUTPUT_TRUNCATED)
"""

from __future__ import annotations

import itertools
import json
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
# Module-scoped 480-episode messy_compound corpus (160 train + 160 val + 160 ood_test)
# ---------------------------------------------------------------------------

_FAMILY_FROM_TITLE_RE = re.compile(r"\(([^()]+)\)\s+—")
_BATCH_KG_RE = re.compile(r"Standard Batch Size:\s*([0-9]+(?:\.[0-9]+)?)\s*kg")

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


def _extract_raw_printed_primary_bom_pct(sc: Scenario, family: str) -> float:
    """Parse the raw printed primary ingredient charge directly from the Master Formula text
    and convert ONLY mass/batch units (`g`/`kg`/`g/kg`) to nominal raw BOM `% w/w`
    (zero COA assay, IU/g potency, ester MW, or blend rollup!).
    """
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
            qty_str = cols[3]
            m = re.match(r"^([0-9]+(?:\.[0-9]+)?)\s*(kg|g/kg|g|% w/w|%)$", qty_str)
            assert m, f"Could not parse printed BOM qty {qty_str!r} on {sc.scenario_id}"
            val = float(m.group(1))
            unit = m.group(2)
            if unit == "kg":
                return (val / batch_kg) * 100.0
            if unit == "g":
                return (val / (batch_kg * 1000.0)) * 100.0
            if unit == "g/kg":
                return val * 0.1
            return val
    raise AssertionError(f"{sc.scenario_id}: primary marker {markers} not found in Master Formula")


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


@pytest.fixture(scope="module")
def corpus_480() -> list[tuple[str, Scenario, str]]:
    """Generate 480 messy_compound episodes (160 train + 160 val + 160 ood_test) once per module."""
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine)
    rows: list[tuple[str, Scenario, str]] = []
    for split in ("train", "val", "ood_test"):
        for idx in range(160):
            seed = SplitManager.resolve_seed(split, idx)
            sc, _ = gen.generate_with_plan(seed, difficulty="messy_compound", split=split)
            rows.append((split, sc, _extract_family(sc)))
    assert len(rows) == 480
    return rows


# ---------------------------------------------------------------------------
# Gate 1: No Single-Number Raw-BOM Verdict Shortcut (Pooled + Conditioned Per-Family)
# ---------------------------------------------------------------------------


def test_no_single_number_bom_verdict_shortcut(corpus_480: list[tuple[str, Scenario, str]]) -> None:
    """Optimal 1D stump on raw printed primary BOM % MUST score <= 0.65 balanced accuracy BOTH:
    (1) pooled across all COMPLIANT vs. NON_COMPLIANT episodes, AND
    (2) strictly conditioned on COMPLIANT vs. Axis-1-Violating NON_COMPLIANT per product family.
    """
    pooled_xs: list[float] = []
    pooled_ys: list[int] = []
    by_family_axis1: dict[str, tuple[list[float], list[int]]] = defaultdict(lambda: ([], []))

    for _, sc, family in corpus_480:
        verdict = sc.expected_summary.overall_verdict
        if verdict == Verdict.INSUFFICIENT_EVIDENCE:
            continue
        raw_bom_pct = _extract_raw_printed_primary_bom_pct(sc, family)
        y_all = 1 if verdict == Verdict.NON_COMPLIANT else 0
        pooled_xs.append(raw_bom_pct)
        pooled_ys.append(y_all)

        # Strictly conditioned on COMPLIANT vs. Axis-1-Violating NON_COMPLIANT
        rule_ids = set(sc.expected_summary.expected_rule_ids)
        if verdict == Verdict.COMPLIANT:
            by_family_axis1[family][0].append(raw_bom_pct)
            by_family_axis1[family][1].append(0)
        elif rule_ids & _AXIS1_RULE_IDS:
            by_family_axis1[family][0].append(raw_bom_pct)
            by_family_axis1[family][1].append(1)

    pooled_bal = _optimal_1d_stump_balanced_accuracy(pooled_xs, pooled_ys)
    assert pooled_bal <= 0.65, (
        f"Pooled 1D raw-BOM stump balanced accuracy {pooled_bal:.4f} exceeds 0.65 ceiling!"
    )

    assert len(by_family_axis1) == 8
    for family, (xs, ys) in sorted(by_family_axis1.items()):
        n_pos = sum(ys)
        n_neg = len(ys) - n_pos
        assert n_pos >= 8 and n_neg >= 8, (
            f"Family {family} has insufficient conditioned samples (pos={n_pos}, neg={n_neg})"
        )
        fam_bal = _optimal_1d_stump_balanced_accuracy(xs, ys)
        assert fam_bal <= 0.65, (
            f"Conditioned 1D raw-BOM stump on {family} (COMPLIANT vs Axis-1-Violating) "
            f"scored {fam_bal:.4f} > 0.65 (pos={n_pos}, neg={n_neg})!"
        )


# ---------------------------------------------------------------------------
# Gate 2: Independent Axis 2-only & Axis 3-only Violations + Trap Guards
# ---------------------------------------------------------------------------


def test_axis2_and_axis3_independent_violations(corpus_480: list[tuple[str, Scenario, str]]) -> None:
    """Assert >= 15% of NC episodes are Axis 2-only, >= 12% are Axis 3-only, zero Pelargonium
    grouping-name traps, and zero Benzophenone-3 face-pump-spray 6.0%-tier bugs.
    """
    nc_episodes = [
        (sc, fam)
        for _, sc, fam in corpus_480
        if sc.expected_summary.overall_verdict == Verdict.NON_COMPLIANT
    ]
    assert len(nc_episodes) >= 200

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

    # Check every episode in the 480 corpus for Pelargonium trap & BP-3 face-spray guard + grouping violations
    engine = RuleEngine()
    for _, sc, fam in corpus_480:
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
    assert grouping_name_violations >= 10, (
        f"Expected authentic EU 2023/1545 Column (i) grouping-name violations, got {grouping_name_violations}"
    )


# ---------------------------------------------------------------------------
# Gate 3: Transition Dates, Market Actions & Same-Concentration Date Flips
# ---------------------------------------------------------------------------


def test_transition_date_and_market_action_coverage(
    corpus_480: list[tuple[str, Scenario, str]],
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

    for _, sc, fam in corpus_480:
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
    assert actions["placing_on_market"] >= 150
    assert actions["making_available_existing_stock"] >= 80
    assert eu2023_pre >= 100 and eu2023_post >= 100
    assert m020_pre >= 10 and m020_post >= 10
    assert kojic_high_compliant >= 5 and kojic_high_violating >= 5, (
        f"Missing Kojic Acid same-conc date flips: compliant={kojic_high_compliant}, violating={kojic_high_violating}"
    )
    assert vita_high_compliant >= 5 and vita_high_violating >= 5, (
        f"Missing Vitamin A same-conc date flips: compliant={vita_high_compliant}, violating={vita_high_violating}"
    )


# ---------------------------------------------------------------------------
# Gate 4: Chemical Realism (0 Dry-Powder Moisture + IU/g Strictly Retinyl Palmitate)
# ---------------------------------------------------------------------------


def test_chemical_realism_no_moisture_on_dry_powders(
    corpus_480: list[tuple[str, Scenario, str]],
) -> None:
    """Assert ZERO Karl Fischer / anhydrous moisture qualifiers on dry crystalline powders or
    regulated-active COAs across all 480 episodes (excluding liquid Propanediol 0.04% glycol spec),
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

    for _, sc, _ in corpus_480:
        for doc in sc.documents:
            low = doc.content.lower()
            if "anhydrous basis" in low or "base anhydre" in low or "wasserfreie substanz" in low:
                anhydrous_basis_hits += 1
            if "karl fischer" in low and (
                "--- page 2 of 2 ---" in low or any(m in low for m in dry_crystalline_markers)
            ):
                # Liquid propanediol distractor (0.04% glycol water spec) is the only non-solid
                # carrier in the shared distractor pool; NEVER allow KF on dry crystalline powders
                # or on any multi-lot active COA packet!
                kf_dry_powder_hits += 1
        for fe in sc.resolved_state.formula:
            if fe.iu_per_g is not None:
                if fe.inci.upper() == "RETINYL PALMITATE":
                    assert 1_000_000 <= fe.iu_per_g <= 1_700_000
                    iu_rp_count += 1
                else:
                    iu_non_rp_count += 1

    assert anhydrous_basis_hits == 0, (
        f"Detected {anhydrous_basis_hits} anhydrous-basis qualifiers across 480 episodes!"
    )
    assert kf_dry_powder_hits == 0, (
        f"Detected {kf_dry_powder_hits} Karl Fischer hits on dry powders / active COAs across 480 episodes!"
    )
    assert iu_rp_count >= 60, f"Expected >= 60 Retinyl Palmitate IU/g concentrates, got {iu_rp_count}"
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
        blob = json.dumps(top).lower()
        for phrase in forbidden_editorial:
            assert phrase not in blob, f"Editorial phrase {phrase!r} leaked in raw_statute for {rule.rule_id}"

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
    oracle_dict = _build_oracle_audit(scenario, engine).model_dump(mode="json")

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
                        "input": {"audit": oracle_dict},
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
                                        "arguments": json.dumps({"audit": oracle_dict}),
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
