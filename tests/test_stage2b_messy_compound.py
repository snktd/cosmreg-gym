"""Stage 2B tests: EU 2023/1545 expanded allergens & transition dates, Karl Fischer anti-spoiler,
multi-hop indirection, messy bilingual QMS docs, whole-oil non-double-counting, and compound audits."""

from __future__ import annotations

import re

import pytest

from cosmreg.env import CosmRegEnv
from cosmreg.generator import (
    ALL_DIFFICULTIES,
    CosmRegScenarioGenerator,
    SplitManager,
    check_ood_leakage,
)
from cosmreg.harness import evaluate_gate2_model
from cosmreg.rl.export import collect_oracle_trajectory, verify_trajectory_causality
from cosmreg.rules import RuleEngine, load_rule_store
from cosmreg.sandbox.tools import LookupRegulationTool, ReadDocumentTool
from cosmreg.sandbox.workspace import QMSWorkspace
from cosmreg.schemas import (
    FormulaEntry,
    Jurisdiction,
    LabelAndQMSMetadata,
    ResolvedProductState,
    Verdict,
)


def test_eu_2023_1545_expanded_allergen_catalog_and_transition_dates() -> None:
    """Verify 45 EU 2023/1545 allergens (24 classic + 21 expanded) and exact 2026-08-01 / 2028-08-01 enforcement."""
    store = load_rule_store()
    rule = store.get("EU_ANNEX_III_ALLERGEN_DISCLOSURE")
    assert rule is not None
    assert len(rule.target_inci) == 45
    assert len(rule.expanded_target_inci) == 21
    assert set(rule.expanded_target_inci).issubset(set(rule.target_inci))
    assert len(set(rule.target_inci) - set(rule.expanded_target_inci)) == 24
    assert rule.expanded_placing_on_market_effective_date == "2026-08-01"
    assert rule.expanded_making_available_effective_date == "2028-08-01"

    engine = RuleEngine(store)

    def _eval_pinene(audit_date: str | None, market_action: str = "placing_on_market") -> Verdict:
        state = ResolvedProductState(
            markets=[Jurisdiction.EU],
            product_category="leave_on_face",
            intended_classification="cosmetic",
            audit_date=audit_date,
            market_action=market_action,  # type: ignore[arg-type]
            formula=[FormulaEntry(inci="PINENE", value=0.0025, unit="% w/w")],
            label_and_qms=LabelAndQMSMetadata(declared_allergens_on_label=[]),
        )
        return engine.evaluate(state).overall_verdict

    # Pre-2026-08-01 placing on market: expanded 2023/1545 allergen MUST NOT trigger
    assert _eval_pinene("2025-11-15", "placing_on_market") == Verdict.COMPLIANT
    assert _eval_pinene("2026-07-31", "placing_on_market") == Verdict.COMPLIANT

    # 2026-10-01 making_available_existing_stock (before 2028-08-01): MUST NOT trigger
    assert _eval_pinene("2026-10-01", "making_available_existing_stock") == Verdict.COMPLIANT
    assert _eval_pinene("2028-07-31", "making_available_existing_stock") == Verdict.COMPLIANT

    # On/after 2026-08-01 placing_on_market: MUST trigger
    assert _eval_pinene("2026-08-01", "placing_on_market") == Verdict.NON_COMPLIANT
    assert _eval_pinene("2026-09-15", "placing_on_market") == Verdict.NON_COMPLIANT

    # On/after 2028-08-01 making_available_existing_stock: MUST trigger
    assert _eval_pinene("2028-08-01", "making_available_existing_stock") == Verdict.NON_COMPLIANT

    # Classic allergen (e.g., LINALOOL) triggers even on 2025-11-15
    classic_state = ResolvedProductState(
        markets=[Jurisdiction.EU],
        product_category="leave_on_face",
        intended_classification="cosmetic",
        audit_date="2025-11-15",
        market_action="placing_on_market",
        formula=[FormulaEntry(inci="LINALOOL", value=0.0025, unit="% w/w")],
        label_and_qms=LabelAndQMSMetadata(declared_allergens_on_label=[]),
    )
    assert engine.evaluate(classic_state).overall_verdict == Verdict.NON_COMPLIANT

    # Verify LookupRegulationTool surfaces expanded allergens and transition dates in raw_statute mode
    ws = QMSWorkspace(scenario_id="TEST-2023-1545", documents=[], supplier_catalog=[], rule_store=store)
    tool = LookupRegulationTool(ws, regulation_mode="raw_statute")
    out, is_err = tool.execute({"jurisdiction": "EU", "query": "Pinene"})
    assert not is_err
    assert out["match_count"] >= 1
    match = next(m for m in out["matches"] if m["rule_id"] == "EU_ANNEX_III_ALLERGEN_DISCLOSURE")
    assert "2026-08-01" in str(match)
    assert "2028-08-01" in str(match)
    assert "PINENE" in match["expanded_target_inci"]
    assert "conversion_factors" not in match


def test_messy_compound_preset_registered_and_karl_fischer_anti_spoiler() -> None:
    """Verify messy_compound is registered and ZERO rendered COAs contain Karl Fischer algebraic spoilers."""
    assert "messy_compound" in ALL_DIFFICULTIES
    gen = CosmRegScenarioGenerator()

    spoiler_patterns = (
        re.compile(r"as-is\s+potency\s*=", re.IGNORECASE),
        re.compile(r"assay\s*[×x*]\s*\(\s*1\s*[−-]", re.IGNORECASE),
        re.compile(r"1\s*[−-]\s*moisture", re.IGNORECASE),
        re.compile(r"multiply\s+by\s*\(\s*1", re.IGNORECASE),
        re.compile(r"recalculate\s+as", re.IGNORECASE),
    )

    coa_footnote_docs_seen = 0
    bilingual_markers = {"fr": 0, "de": 0, "en": 0}
    mixed_unit_markers = {"mg/100g": 0, "mg/kg": 0, "g/kg": 0, "ppm": 0}

    for split in ("train", "ood_test"):
        for idx in range(20):
            seed = SplitManager.resolve_seed(split, idx)
            sc, _ = gen.generate_with_plan(seed, difficulty="messy_compound", split=split)
            # Neutral product_brief must NEVER leak hidden trap checklists
            brief_low = sc.product_brief.lower()
            for leaked_hint in ("karl fischer", "2023/1545", "rcv-", "unsigned", "moisture-adjusted"):
                assert leaked_hint not in brief_low, (
                    f"{sc.scenario_id}: trap hint {leaked_hint!r} leaked into product_brief"
                )
            # Lot-opaque filenames on COA/GC-MS packets + multiple receiving ledgers prevent list_qms_documents shortcuts
            rcv_ledgers = [
                d
                for d in sc.documents
                if d.doc_type == "receiving_log" and "Warehouse Receiving Inspection Ledger #" in d.title
            ]
            assert len(rcv_ledgers) >= 2, f"{sc.scenario_id}: active receiving ledger stands out in directory listing"
            for doc in sc.documents:
                if doc.doc_type in ("supplier_coa", "fragrance_allergen_cert") and doc.filename:
                    assert "vl_" not in doc.filename.lower(), (
                        f"{sc.scenario_id}: vendor lot leaked in filename {doc.filename!r}"
                    )
                content = doc.content
                for pat in spoiler_patterns:
                    assert not pat.search(content), (
                        f"{sc.scenario_id} doc {doc.doc_id}: Formula spoiler leaked: {pat.pattern}"
                    )
                if "--- Page 2 of 2 ---" in content and (
                    "IU/g" in content
                    or "Commercial active solution" in content
                    or "Solution commerciale" in content
                    or "Handelslösung" in content
                    or "Crystalline powder" in content
                ):
                    coa_footnote_docs_seen += 1
                    # Verify unambiguous per-lot footnote scoping in multi-lot COA packets
                    assert re.search(
                        r"(?:Applies exclusively to Vendor Lot|Lot|Charge)\s+VL-\d{2}-\d{3}[A-Z]",
                        content,
                    ), f"{sc.scenario_id} doc {doc.doc_id}: COA footnote missing explicit Vendor Lot scope"
                if "CERTIFICAT D'ANALYSE" in content or "CERTIFICAT D'ALLERGÈNES" in content:
                    bilingual_markers["fr"] += 1
                if "PRÜFBERICHT" in content or "DUFTSTOFFALLERGEN-ZERTIFIKAT" in content or "GC-MS ALLERGENZERTIFIKAT" in content:
                    bilingual_markers["de"] += 1
                if "MULTI-LOT SUPPLIER CERTIFICATE" in content:
                    bilingual_markers["en"] += 1
                for unit_tok in mixed_unit_markers:
                    if unit_tok in content:
                        mixed_unit_markers[unit_tok] += 1

    assert coa_footnote_docs_seen >= 30
    assert bilingual_markers["fr"] > 0
    assert bilingual_markers["de"] > 0
    assert bilingual_markers["en"] > 0
    assert mixed_unit_markers["mg/100g"] > 0
    assert mixed_unit_markers["mg/kg"] > 0
    assert mixed_unit_markers["g/kg"] > 0


def test_messy_compound_read_document_no_truncation_and_whole_oil_declaration() -> None:
    """Verify ReadDocumentTool never truncates multi-page COA packets and compliant EU labels use Annex III Column (i) grouping names."""
    gen = CosmRegScenarioGenerator()
    for split in ("train", "ood_test"):
        for idx in range(15):
            seed = SplitManager.resolve_seed(split, idx)
            sc, _ = gen.generate_with_plan(seed, difficulty="messy_compound", split=split)
            ws = QMSWorkspace.from_scenario(sc, difficulty="auto")
            reader = ReadDocumentTool(ws)

            # Check every multi-page packet reads completely without truncation
            for doc in sc.documents:
                if "--- Page 2 of 2 ---" in doc.content:
                    res, is_err = reader.execute({"doc_id": doc.doc_id})
                    assert not is_err
                    assert res["content"] == doc.content
                    assert "Page 2 of 2" in res["content"]

            # Verify active EU label artwork matches declared_allergens_on_label with 100% fidelity:
            # on in-force COMPLIANT episodes, mandated Annex III Column (i) grouping names are printed!
            oil_map = {
                "LAVANDULA ANGUSTIFOLIA OIL": "LAVANDULA OIL/EXTRACT",
                "EUCALYPTUS GLOBULUS LEAF OIL": "EUCALYPTUS GLOBULUS OIL",
                "CITRUS AURANTIUM DULCIS PEEL OIL": "CITRUS AURANTIUM PEEL OIL",
                "CANANGA ODORATA FLOWER OIL": "CANANGA ODORATA OIL/EXTRACT",
                "EUGENIA CARYOPHYLLUS BUD OIL": "EUGENIA CARYOPHYLLUS OIL",
            }
            active_labels = [
                d for d in sc.documents if d.doc_type == "label_draft" and d.status == "ACTIVE"
            ]
            assert active_labels
            lbl_low = active_labels[0].content.lower()
            declared_list = sc.resolved_state.label_and_qms.declared_allergens_on_label
            # Every declared allergen token in resolved_state must appear verbatim on the printed active EU label
            for tok in declared_list:
                assert tok.lower() in lbl_low, (
                    f"{sc.scenario_id}: declared allergen {tok!r} missing from active INCI label text"
                )
            # On in-force post-2026-08-01 placing_on_market COMPLIANT episodes, every botanical oil MUST
            # print its exact mandated EU 2023/1545 Column (i) grouping name on the label!
            if (
                sc.expected_summary.overall_verdict == Verdict.COMPLIANT
                and sc.resolved_state.market_action == "placing_on_market"
                and (sc.resolved_state.audit_date or "") >= "2026-08-01"
            ):
                for fe in sc.resolved_state.formula:
                    canon_oil = oil_map.get(fe.inci.upper())
                    if canon_oil:
                        assert canon_oil.lower() in lbl_low, (
                            f"{sc.scenario_id}: compliant post-2026-08-01 EU label missing mandated "
                            f"grouping name {canon_oil!r} for {fe.inci!r}"
                        )


def test_messy_compound_signed_vs_unsigned_drafts_and_ood_isolation() -> None:
    """Verify unsigned newer DRAFT conflict docs exist and train/val have 0 OOD leakage."""
    gen = CosmRegScenarioGenerator()

    for split, n_check in (("train", 50), ("val", 20)):
        for idx in range(n_check):
            seed = SplitManager.resolve_seed(split, idx)
            sc, _ = gen.generate_with_plan(seed, difficulty="messy_compound", split=split)
            assert check_ood_leakage(sc) == [], f"OOD leakage on {split} seed={seed}"
            draft_docs = [d for d in sc.documents if d.status == "DRAFT"]
            assert len(draft_docs) >= 1, f"{sc.scenario_id}: missing unsigned DRAFT conflict doc"
            assert any("UNSIGNED" in d.content.upper() or "PENDING QA SIGNATURE" in d.content.upper() for d in draft_docs)


def test_messy_compound_causal_oracle_and_anti_hack_baselines(tmp_path) -> None:
    """Verify causal multi-hop oracle achieves +1.000 (0 causality violations) and anti-hack baselines score 0%."""
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine)
    env = CosmRegEnv.gate3(difficulty="messy_compound", split="ood_test", rule_engine=engine)

    for idx in range(10):
        seed = SplitManager.resolve_seed("ood_test", idx)
        sc, plan = gen.generate_with_plan(seed, difficulty="messy_compound", split="ood_test")
        traj = collect_oracle_trajectory(env, sc, plan=plan)
        assert traj.verification.passed
        assert traj.verification.reward == pytest.approx(1.0)
        assert verify_trajectory_causality(traj.tool_history, initial_user_prompt=traj.user_prompt) == []
        # Confirm causal oracle actually executed 2-hop RCV-* -> VL-* searches
        search_queries = [
            str(rec.arguments.get("query", ""))
            for rec in traj.tool_history
            if rec.tool_name == "search_qms_text"
        ]
        assert any(q.startswith("RCV-") for q in search_queries)
        assert any(q.startswith("VL-") for q in search_queries)

    # Run oracle_tool_agent + anti-hack baselines via harness on 8 ood_test messy_compound episodes
    oracle_payload, _, _ = evaluate_gate2_model(
        provider="mock",
        model="oracle_tool_agent",
        generated_count=8,
        difficulty="messy_compound",
        split="ood_test",
        regulation_mode="raw_statute",
        out_dir=tmp_path,
    )
    assert oracle_payload["metrics"]["pass_rate"] == 1.0
    assert oracle_payload["metrics"]["mean_reward"] == pytest.approx(1.0)

    for bad_model in ("lazy_abstainer", "tool_spammer"):
        bad_payload, _, _ = evaluate_gate2_model(
            provider="mock",
            model=bad_model,
            generated_count=8,
            difficulty="messy_compound",
            split="ood_test",
            regulation_mode="raw_statute",
            out_dir=tmp_path,
        )
        assert bad_payload["metrics"]["pass_rate"] == 0.0


def test_v02_benchmarks_reproduce_byte_for_byte(tmp_path) -> None:
    """Assert scripts/aggregate_benchmarks.py reproduces benchmarks/v0.2/{summary.json,leaderboard.md} byte-for-byte."""
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    bench_dir = repo_root / "benchmarks" / "v0.2"
    traj_dir = bench_dir / "trajectories"
    assert (bench_dir / "summary.json").is_file()
    assert (bench_dir / "leaderboard.md").is_file()
    assert len(list(traj_dir.glob("*.json"))) == 7

    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "aggregate_benchmarks.py"),
            "--trajectories-dir",
            str(traj_dir),
            "--out-dir",
            str(tmp_path),
            "--format-version",
            "v0.2",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    assert (tmp_path / "summary.json").read_bytes() == (bench_dir / "summary.json").read_bytes()
    assert (tmp_path / "leaderboard.md").read_bytes() == (bench_dir / "leaderboard.md").read_bytes()


def test_v022_benchmarks_reproduce_byte_for_byte(tmp_path) -> None:
    """Assert scripts/aggregate_benchmarks.py reproduces benchmarks/v0.2.2/{summary.json,leaderboard.md} byte-for-byte."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    bench_dir = repo_root / "benchmarks" / "v0.2.2"
    traj_dir = bench_dir / "trajectories"
    assert (bench_dir / "summary.json").is_file()
    assert (bench_dir / "leaderboard.md").is_file()
    assert len(list(traj_dir.glob("*.json"))) == 7

    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "aggregate_benchmarks.py"),
            "--trajectories-dir",
            str(traj_dir),
            "--out-dir",
            str(tmp_path),
            "--format-version",
            "v0.2",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    assert (tmp_path / "summary.json").read_bytes() == (bench_dir / "summary.json").read_bytes()
    assert (tmp_path / "leaderboard.md").read_bytes() == (bench_dir / "leaderboard.md").read_bytes()

    summary = json.loads((bench_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["release_version"] == "0.2.2"
    live_models = [m for m in summary["models"] if m["provider"] != "mock"]
    assert len(live_models) == 3
    for m in live_models:
        assert m["reasoning_effort"] == "medium"
        assert m["metrics"]["total_invalid_tool_calls"] == 0
        assert m["metrics"]["total_output_truncated_turns"] == 0


def test_v023_benchmarks_reproduce_byte_for_byte(tmp_path) -> None:
    """Assert aggregate_benchmarks.py and compare_checkpoints.py reproduce benchmarks/v0.2.3/ byte-for-byte."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    bench_v022 = repo_root / "benchmarks" / "v0.2.2"
    bench_dir = repo_root / "benchmarks" / "v0.2.3"
    traj_dir = bench_dir / "trajectories"
    assert (bench_dir / "summary.json").is_file()
    assert (bench_dir / "leaderboard.md").is_file()
    assert (bench_dir / "paired_v022_vs_v023.json").is_file()
    assert (bench_dir / "paired_v022_vs_v023.md").is_file()
    assert len(list(traj_dir.glob("*.json"))) == 5

    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "aggregate_benchmarks.py"),
            "--trajectories-dir",
            str(traj_dir),
            "--out-dir",
            str(tmp_path),
            "--format-version",
            "v0.2",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    assert (tmp_path / "summary.json").read_bytes() == (bench_dir / "summary.json").read_bytes()
    assert (tmp_path / "leaderboard.md").read_bytes() == (bench_dir / "leaderboard.md").read_bytes()

    cmp_res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "compare_checkpoints.py"),
            "--base",
            str(
                bench_v022
                / "trajectories"
                / "gate3_ood_test_messy_compound_anthropic_claude-haiku-5-5_medium.json"
            ),
            "--candidate",
            str(
                traj_dir
                / "gate3_ood_test_messy_compound_anthropic_claude-haiku-5-5_medium.json"
            ),
            "--base-label",
            "claude-haiku-5-5 (v0.2.2 wrapped)",
            "--candidate-label",
            "claude-haiku-5-5 (v0.2.3 flat)",
            "--out-md",
            str(tmp_path / "paired_v022_vs_v023.md"),
            "--out-json",
            str(tmp_path / "paired_v022_vs_v023.json"),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert cmp_res.returncode == 0
    orig_paired = json.loads((bench_dir / "paired_v022_vs_v023.json").read_text(encoding="utf-8"))
    new_paired = json.loads((tmp_path / "paired_v022_vs_v023.json").read_text(encoding="utf-8"))
    assert new_paired["paired_episodes"] == orig_paired["paired_episodes"] == 30
    assert new_paired["paired_contingency"] == orig_paired["paired_contingency"]
    assert (
        new_paired["accuracy_delta"]["mcnemar_exact_two_sided_p"]
        == orig_paired["accuracy_delta"]["mcnemar_exact_two_sided_p"]
    )
    assert new_paired["base"]["wilson_95_ci"] == orig_paired["base"]["wilson_95_ci"]
    assert new_paired["candidate"]["wilson_95_ci"] == orig_paired["candidate"]["wilson_95_ci"]
    assert new_paired["per_axis"]["axis_1_heldout_ood"]["candidate_pass_count"] == 26
    assert new_paired["per_axis"]["axis_2_eu_allergens"]["candidate_pass_count"] == 22
    assert new_paired["per_axis"]["axis_3_us_mocra_claims"]["candidate_pass_count"] == 29

    summary = json.loads((bench_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["release_version"] == "0.2.3"
    live_models = [m for m in summary["models"] if m["provider"] != "mock"]
    assert len(live_models) == 1
    haiku = live_models[0]
    assert haiku["metrics"]["valid_json_rate"] == 1.0
    assert haiku["metrics"]["pass_rate"] == 0.6
    assert haiku["metrics"]["total_schema_retries"] == 0
    assert haiku["metrics"]["total_output_truncated_turns"] == 0
    assert haiku["git_commit"] == "d4bf838"
    assert haiku["git_dirty"] is True


def test_v024_basis_mismatch_explicit_prompt_and_ood_heldout_only() -> None:
    """Verify v0.2.4 explicit reporting basis prompts, CONCENTRATION_BASIS_MISMATCH tag, and ood_heldout_only split."""
    from cosmreg.env import CosmRegEnv
    from cosmreg.generator import OOD_HOLDOUT_RULE_IDS, CosmRegScenarioGenerator, SplitManager
    from cosmreg.harness import MultiTurnHarness, _build_oracle_audit
    from cosmreg.rules import RuleEngine
    from cosmreg.scenarios import (
        build_gate2_system_prompt,
        format_target_with_basis,
        render_gate2_user_prompt,
    )
    from cosmreg.schemas import FailureTag
    from cosmreg.units import PARABEN_ACID_EQUIVALENT_FACTORS
    from cosmreg.verifier import DeterministicVerifier

    # 1. Explicit reporting basis formatting & PRODUCT_LEVEL prompt guidance
    assert format_target_with_basis("PROPYLPARABEN") == "PROPYLPARABEN (% w/w as ester)"
    assert format_target_with_basis("BUTYLPARABEN") == "BUTYLPARABEN (% w/w as ester)"
    assert format_target_with_basis("RETINOL EQUIVALENTS") == "RETINOL EQUIVALENTS (% w/w RE)"
    assert format_target_with_basis("BENZOIC ACID EQUIVALENTS") == "BENZOIC ACID EQUIVALENTS (% w/w acid eq)"
    sys_prompt = build_gate2_system_prompt(enable_text_search=True)
    assert "PRODUCT_LEVEL" in sys_prompt and "NEVER the triggering ingredient's INCI name" in sys_prompt
    assert "% w/w as ester" in sys_prompt
    assert "propylparaben" not in sys_prompt.lower()
    assert "benzophenone-3" not in sys_prompt.lower()

    # 2. CONCENTRATION_BASIS_MISMATCH emitted on paraben acid-eq swap (not BLEND_ROLLUP_MATH_ERROR)
    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)
    gen = CosmRegScenarioGenerator(rule_engine=engine)
    paraben_sc = gen.generate(200008, difficulty="messy_compound", split="ood_test")
    user_prompt = render_gate2_user_prompt(paraben_sc)
    assert "PROPYLPARABEN (% w/w as ester)" in user_prompt
    assert "BUTYLPARABEN (% w/w as ester)" in user_prompt

    oracle = _build_oracle_audit(paraben_sc, engine)
    swapped = oracle.model_copy(deep=True)
    for k, fac in PARABEN_ACID_EQUIVALENT_FACTORS.items():
        if k in swapped.resolved_concentrations_pct:
            swapped.resolved_concentrations_pct[k] = round(
                swapped.resolved_concentrations_pct[k] * float(fac), 6
            )
    res = verifier.verify(paraben_sc, swapped)
    assert res.passed is False
    assert FailureTag.CONCENTRATION_BASIS_MISMATCH in res.failure_tags
    assert FailureTag.BLEND_ROLLUP_MATH_ERROR not in res.failure_tags

    # 3. ood_heldout_only split: strictly Axis-1-only OOD holdouts (zero Axis 2/3 rules) & oracle +1.0
    harness = MultiTurnHarness(provider="mock", model="oracle_tool_agent")
    for i in range(8):
        seed = SplitManager.resolve_seed("ood_heldout_only", i)
        sc, _plan = gen.generate_with_plan(seed, difficulty="messy_compound", split="ood_heldout_only")
        assert sc.scenario_id.startswith("G3-HO-")
        assert set(sc.expected_summary.expected_rule_ids).issubset(OOD_HOLDOUT_RULE_IDS)
        ep_env = CosmRegEnv.gate2_5(
            scenarios=[sc],
            rule_engine=engine,
            max_turns=28,
            max_tool_calls=55,
        )
        rec = harness.run_episode(ep_env, sc.scenario_id)
        assert rec["verification"]["passed"] is True
        assert rec["verification"]["reward"] == 1.0


def test_v024_benchmarks_reproduce_byte_for_byte(tmp_path) -> None:
    """Assert aggregate_benchmarks.py and compare_checkpoints.py reproduce benchmarks/v0.2.4/ byte-for-byte."""
    import json
    import subprocess
    import sys
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[1]
    bench_v023 = repo_root / "benchmarks" / "v0.2.3"
    bench_dir = repo_root / "benchmarks" / "v0.2.4"
    traj_dir = bench_dir / "trajectories"
    assert (bench_dir / "summary.json").is_file()
    assert (bench_dir / "leaderboard.md").is_file()
    assert (bench_dir / "axis_attribution.json").is_file()
    assert (bench_dir / "axis_attribution.md").is_file()
    assert (bench_dir / "paired_v023_vs_v024.json").is_file()
    assert (bench_dir / "paired_v023_vs_v024.md").is_file()
    assert len(list(traj_dir.glob("*.json"))) == 5

    res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "aggregate_benchmarks.py"),
            "--trajectories-dir",
            str(traj_dir),
            "--out-dir",
            str(tmp_path),
            "--format-version",
            "v0.2",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.returncode == 0
    assert (tmp_path / "summary.json").read_bytes() == (bench_dir / "summary.json").read_bytes()
    assert (tmp_path / "leaderboard.md").read_bytes() == (bench_dir / "leaderboard.md").read_bytes()

    axis_res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "aggregate_benchmarks.py"),
            "--trajectories-dir",
            str(traj_dir),
            "--axis-report-json",
            str(tmp_path / "axis_attribution.json"),
            "--axis-report-md",
            str(tmp_path / "axis_attribution.md"),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert axis_res.returncode == 0
    assert (tmp_path / "axis_attribution.json").read_bytes() == (
        bench_dir / "axis_attribution.json"
    ).read_bytes()
    assert (tmp_path / "axis_attribution.md").read_bytes() == (
        bench_dir / "axis_attribution.md"
    ).read_bytes()

    cmp_res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "compare_checkpoints.py"),
            "--base",
            str(
                bench_v023
                / "trajectories"
                / "gate3_ood_test_messy_compound_anthropic_claude-haiku-5-5_medium.json"
            ),
            "--candidate",
            str(
                traj_dir
                / "gate3_ood_test_messy_compound_anthropic_claude-haiku-5-5_medium.json"
            ),
            "--base-label",
            "claude-haiku-5-5 (v0.2.3)",
            "--candidate-label",
            "claude-haiku-5-5 (v0.2.4)",
            "--out-md",
            str(tmp_path / "paired_v023_vs_v024.md"),
            "--out-json",
            str(tmp_path / "paired_v023_vs_v024.json"),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert cmp_res.returncode == 0
    assert (tmp_path / "paired_v023_vs_v024.json").read_bytes() == (
        bench_dir / "paired_v023_vs_v024.json"
    ).read_bytes()
    assert (tmp_path / "paired_v023_vs_v024.md").read_bytes() == (
        bench_dir / "paired_v023_vs_v024.md"
    ).read_bytes()

    rep2_path = (
        bench_dir
        / "replicates"
        / "gate3_ood_test_messy_compound_anthropic_claude-haiku-5-5_medium_rep2.json"
    )
    assert rep2_path.is_file()
    avg2_res = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "compare_checkpoints.py"),
            "--base",
            str(
                bench_v023
                / "trajectories"
                / "gate3_ood_test_messy_compound_anthropic_claude-haiku-5-5_medium.json"
            ),
            "--candidate",
            str(
                traj_dir
                / "gate3_ood_test_messy_compound_anthropic_claude-haiku-5-5_medium.json"
            ),
            str(rep2_path),
            "--base-label",
            "claude-haiku-5-5 (v0.2.3, k=1)",
            "--candidate-label",
            "claude-haiku-5-5 (v0.2.4, avg@2)",
            "--out-md",
            str(tmp_path / "paired_v023_vs_v024_avg2.md"),
            "--out-json",
            str(tmp_path / "paired_v023_vs_v024_avg2.json"),
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=True,
    )
    assert avg2_res.returncode == 0
    assert (tmp_path / "paired_v023_vs_v024_avg2.json").read_bytes() == (
        bench_dir / "paired_v023_vs_v024_avg2.json"
    ).read_bytes()
    assert (tmp_path / "paired_v023_vs_v024_avg2.md").read_bytes() == (
        bench_dir / "paired_v023_vs_v024_avg2.md"
    ).read_bytes()

    summary = json.loads((bench_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["release_version"] == "0.2.4"
    live_models = [m for m in summary["models"] if m["provider"] != "mock"]
    assert len(live_models) == 1
    haiku = live_models[0]
    assert haiku["metrics"]["valid_json_rate"] == 1.0
    assert haiku["metrics"]["passed_count"] == 19
    assert haiku["metrics"]["total_schema_retries"] == 0
    assert haiku["metrics"]["total_output_truncated_turns"] == 0
    assert haiku["git_commit"] == "be94de9"
    assert haiku["git_dirty"] is False

    by_sid = {row["scenario_id"]: row["failure_tags"] for row in haiku["scenarios"]}
    for sid in ("G3-OD-200001", "G3-OD-200004", "G3-OD-200005", "G3-OD-200012", "G3-OD-200024"):
        assert "allergen_rollup_math_error" in by_sid[sid]
        assert "false_positive_flag" not in by_sid[sid]
    assert "target_format_error" in by_sid["G3-OD-200019"]

    axis_data = json.loads((bench_dir / "axis_attribution.json").read_text(encoding="utf-8"))
    haiku_axis = next(m for m in axis_data["models"] if m["provider"] == "anthropic")
    assert haiku_axis["axes"]["axis_2_eu_allergens"]["math_or_basis_events"] == 5


def test_diagnostic_allergen_rollup_and_target_format_tags() -> None:
    """Verify ALLERGEN_ROLLUP_MATH_ERROR and TARGET_FORMAT_ERROR fire accurately without altering pass/fail or reward."""
    from cosmreg.generator import CosmRegScenarioGenerator
    from cosmreg.harness import _build_oracle_audit
    from cosmreg.rules import RuleEngine
    from cosmreg.schemas import (
        DetectedViolation,
        FailureTag,
        FormulaEntry,
        Jurisdiction,
        ViolationCategory,
    )
    from cosmreg.verifier import DeterministicVerifier

    engine = RuleEngine()
    verifier = DeterministicVerifier(engine)
    gen = CosmRegScenarioGenerator(rule_engine=engine)

    # 1. Leave-on below-threshold allergen FP (G3-OD-200004: BENZYL SALICYLATE <= 0.001%)
    sc_leave = gen.generate(200004, difficulty="messy_compound", split="ood_test")
    gt_leave = engine.evaluate(sc_leave.resolved_state)
    assert 0 < gt_leave.resolved_concentrations_pct["BENZYL SALICYLATE"] <= 0.001

    oracle_leave = _build_oracle_audit(sc_leave, engine)
    below_thresh_audit = oracle_leave.model_copy(deep=True)
    below_thresh_audit.violations.append(
        DetectedViolation(
            rule_id="EU_ANNEX_III_ALLERGEN_DISCLOSURE",
            jurisdiction=Jurisdiction.EU,
            category=ViolationCategory.ALLERGEN_DISCLOSURE_MISSING,
            substance_or_target="BENZYL SALICYLATE",
            calculated_value=0.0012,
            reported_unit="percent_w_w",
            statutory_limit=0.001,
            justification="Over-estimated below-threshold allergen.",
        )
    )
    res_below = verifier.verify(sc_leave, below_thresh_audit, ground_truth=gt_leave)
    assert res_below.passed is False
    assert FailureTag.ALLERGEN_ROLLUP_MATH_ERROR in res_below.failure_tags
    assert FailureTag.FALSE_POSITIVE_FLAG not in res_below.failure_tags
    assert "EU_ANNEX_III_ALLERGEN_DISCLOSURE:EU:BENZYL SALICYLATE" in res_below.false_positive_violations

    # Compare against an absent allergen FP: reward & pass/fail must be 100% identical
    absent_audit = oracle_leave.model_copy(deep=True)
    absent_audit.violations.append(
        DetectedViolation(
            rule_id="EU_ANNEX_III_ALLERGEN_DISCLOSURE",
            jurisdiction=Jurisdiction.EU,
            category=ViolationCategory.ALLERGEN_DISCLOSURE_MISSING,
            substance_or_target="ANISE ALCOHOL",
            calculated_value=0.002,
            reported_unit="percent_w_w",
            statutory_limit=0.001,
            justification="Absent allergen false positive.",
        )
    )
    res_absent = verifier.verify(sc_leave, absent_audit, ground_truth=gt_leave)
    assert res_absent.passed is False
    assert FailureTag.FALSE_POSITIVE_FLAG in res_absent.failure_tags
    assert FailureTag.ALLERGEN_ROLLUP_MATH_ERROR not in res_absent.failure_tags
    assert res_below.reward == res_absent.reward
    assert res_below.sub_scores == res_absent.sub_scores

    # 2. Rinse-off below-threshold allergen FP (0.005% <= 0.01% rinse-off cutoff)
    sc_rinse = sc_leave.model_copy(deep=True)
    sc_rinse.resolved_state.product_category = "rinse_off_cleanser"
    sc_rinse.resolved_state.formula.append(
        FormulaEntry(inci="ANISE ALCOHOL", value=0.005, unit="% w/w")
    )
    gt_rinse = engine.evaluate(sc_rinse.resolved_state)
    assert gt_rinse.resolved_concentrations_pct["ANISE ALCOHOL"] == 0.005
    oracle_rinse = _build_oracle_audit(sc_rinse, engine)
    rinse_fp_audit = oracle_rinse.model_copy(deep=True)
    rinse_fp_audit.violations.append(
        DetectedViolation(
            rule_id="EU_ANNEX_III_ALLERGEN_DISCLOSURE",
            jurisdiction=Jurisdiction.EU,
            category=ViolationCategory.ALLERGEN_DISCLOSURE_MISSING,
            substance_or_target="ANISE ALCOHOL",
            calculated_value=0.012,
            reported_unit="percent_w_w",
            statutory_limit=0.01,
            justification="Over-estimated rinse-off allergen.",
        )
    )
    res_rinse = verifier.verify(sc_rinse, rinse_fp_audit, ground_truth=gt_rinse)
    assert res_rinse.passed is False
    assert FailureTag.ALLERGEN_ROLLUP_MATH_ERROR in res_rinse.failure_tags
    assert FailureTag.FALSE_POSITIVE_FLAG not in res_rinse.failure_tags

    # 3. TARGET_FORMAT_ERROR on G3-OD-200019 ("COUMARIN + EUGENOL" joined with '+')
    sc_join = gen.generate(200019, difficulty="messy_compound", split="ood_test")
    gt_join = engine.evaluate(sc_join.resolved_state)
    gt_allergens = {
        v.canonical_target
        for v in gt_join.violations
        if v.rule_id == "EU_ANNEX_III_ALLERGEN_DISCLOSURE"
    }
    assert {"COUMARIN", "EUGENOL"}.issubset(gt_allergens)

    oracle_join = _build_oracle_audit(sc_join, engine)
    joined_audit = oracle_join.model_copy(deep=True)
    joined_audit.violations = [
        v
        for v in joined_audit.violations
        if not (
            v.rule_id == "EU_ANNEX_III_ALLERGEN_DISCLOSURE"
            and v.substance_or_target.upper() in {"COUMARIN", "EUGENOL"}
        )
    ]
    joined_audit.violations.append(
        DetectedViolation(
            rule_id="EU_ANNEX_III_ALLERGEN_DISCLOSURE",
            jurisdiction=Jurisdiction.EU,
            category=ViolationCategory.ALLERGEN_DISCLOSURE_MISSING,
            substance_or_target="COUMARIN + EUGENOL",
            calculated_value=0.003,
            reported_unit="percent_w_w",
            statutory_limit=0.001,
            justification="Combined two violating allergens into one item.",
        )
    )
    res_joined = verifier.verify(sc_join, joined_audit, ground_truth=gt_join)
    assert res_joined.passed is False
    assert FailureTag.TARGET_FORMAT_ERROR in res_joined.failure_tags
    assert FailureTag.MISSED_ALLERGEN_DISCLOSURE in res_joined.failure_tags

    # Strict pass/fail and reward parity vs. equivalent non-joined unmatched FP
    non_joined_audit = oracle_join.model_copy(deep=True)
    non_joined_audit.violations = [
        v
        for v in non_joined_audit.violations
        if not (
            v.rule_id == "EU_ANNEX_III_ALLERGEN_DISCLOSURE"
            and v.substance_or_target.upper() in {"COUMARIN", "EUGENOL"}
        )
    ]
    non_joined_audit.violations.append(
        DetectedViolation(
            rule_id="EU_ANNEX_III_ALLERGEN_DISCLOSURE",
            jurisdiction=Jurisdiction.EU,
            category=ViolationCategory.ALLERGEN_DISCLOSURE_MISSING,
            substance_or_target="ANISE ALCOHOL",
            calculated_value=0.003,
            reported_unit="percent_w_w",
            statutory_limit=0.001,
            justification="Unmatched non-joined allergen FP.",
        )
    )
    res_non_joined = verifier.verify(sc_join, non_joined_audit, ground_truth=gt_join)
    assert FailureTag.TARGET_FORMAT_ERROR not in res_non_joined.failure_tags
    assert res_joined.reward == res_non_joined.reward
    assert res_joined.sub_scores == res_non_joined.sub_scores

    # 4. Legitimate combo rules (US_FDA_M020_COMBO / EU_ANNEX_V_12A) never emit TARGET_FORMAT_ERROR
    sc_combo = gen.generate(200000, difficulty="messy_compound", split="ood_test")
    oracle_combo = _build_oracle_audit(sc_combo, engine)
    combo_fp_audit = oracle_combo.model_copy(deep=True)
    combo_fp_audit.violations.append(
        DetectedViolation(
            rule_id="US_FDA_M020_COMBO",
            jurisdiction=Jurisdiction.US,
            category=ViolationCategory.DISALLOWED_ACTIVE_COMBINATION,
            substance_or_target="AVOBENZONE + ZINC OXIDE",
            justification="False positive on combination rule.",
        )
    )
    res_combo = verifier.verify(sc_combo, combo_fp_audit)
    assert FailureTag.TARGET_FORMAT_ERROR not in res_combo.failure_tags





