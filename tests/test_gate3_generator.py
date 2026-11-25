"""Gate 3 tests: procedural generator determinism, 60-episode stress, math mechanisms, anti-hack & telemetry."""

from __future__ import annotations

import hashlib
import re
from decimal import Decimal

import pytest

from cosmreg.canonical import canonicalize_target
from cosmreg.env import CosmRegEnv
from cosmreg.generator import (
    ALL_DIFFICULTIES,
    CosmRegScenarioGenerator,
    SplitManager,
    get_difficulty_preset,
)
from cosmreg.harness import _run_mock_agent
from cosmreg.rl.export import collect_oracle_trajectory
from cosmreg.rules.engine import RuleEngine
from cosmreg.sandbox.workspace import QMSWorkspace
from cosmreg.schemas import FailureTag, Verdict


def test_generator_determinism_and_seed_uniqueness() -> None:
    gen_a = CosmRegScenarioGenerator()
    gen_b = CosmRegScenarioGenerator()

    hashes: set[str] = set()
    skus: set[str] = set()
    for diff in ALL_DIFFICULTIES:
        for i in range(5):
            seed = SplitManager.resolve_seed("train", i)
            s_a = gen_a.generate(seed=seed, difficulty=diff, split="train")
            s_b = gen_b.generate(seed=seed, difficulty=diff, split="train")
            ha = hashlib.sha256(s_a.model_dump_json().encode("utf-8")).hexdigest()
            hb = hashlib.sha256(s_b.model_dump_json().encode("utf-8")).hexdigest()
            assert ha == hb, f"Non-deterministic generation for seed={seed}, difficulty={diff}"
            if diff == "small_rl":
                hashes.add(ha)
                skus.add(str(s_a.sku))

    assert len(hashes) == 5
    assert len(skus) == 5

    # Cross-split seed reuse must be rejected strictly
    with pytest.raises(ValueError, match="outside the disjoint range"):
        SplitManager.validate_seed("train", 100_005)
    with pytest.raises(ValueError, match="outside the disjoint range"):
        SplitManager.validate_seed("val", 200_005)
    with pytest.raises(ValueError, match="outside the disjoint range"):
        SplitManager.validate_seed("ood_test", 42)


def test_unified_6_tool_action_space_and_frontier_budget() -> None:
    expected_tools = sorted(
        [
            "list_qms_documents",
            "read_document",
            "search_qms_text",
            "search_supplier_catalog",
            "lookup_regulation",
            "submit_audit",
        ]
    )
    for diff in ALL_DIFFICULTIES:
        preset = get_difficulty_preset(diff)
        assert preset.enable_text_search is True
        env = CosmRegEnv.gate3(difficulty=diff, split="train")
        obs, _ = env.reset(seed=SplitManager.resolve_seed("train", 0))
        assert obs.available_tools == expected_tools

    # Frontier stress retrieval discipline must stay tight (40 tool calls, not 50)
    frontier = get_difficulty_preset("frontier_stress")
    assert frontier.max_tool_calls == 40


def test_60_episode_multi_difficulty_stress_and_oracle_100pct() -> None:
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine)

    for diff in ALL_DIFFICULTIES:
        preset = get_difficulty_preset(diff)
        env = CosmRegEnv.gate3(difficulty=diff, split="train", rule_engine=engine)
        for i in range(20):
            seed = SplitManager.resolve_seed("train", i)
            scenario, plan = gen.generate_with_plan(seed, difficulty=diff, split="train")
            gt = engine.evaluate(scenario.resolved_state)
            assert gt.overall_verdict == scenario.expected_summary.overall_verdict
            assert gt.market_verdicts == scenario.expected_summary.market_verdicts
            assert len(gt.violations) == scenario.expected_summary.expected_violation_count

            ws = QMSWorkspace.from_scenario(scenario, engine.store, difficulty="auto")
            assert preset.min_qms_files <= len(ws.documents) <= preset.max_qms_files

            traj = collect_oracle_trajectory(env, scenario, plan=plan)
            assert traj.verification.passed is True
            assert traj.verification.reward == 1.0


def test_archetype_mechanisms_and_safe_boundary_buffers() -> None:
    engine = RuleEngine()
    gen = CosmRegScenarioGenerator(rule_engine=engine)

    saw_batch_mass = False
    saw_assay_purity = False
    saw_volumetric_sg = False
    saw_3level_nested = False
    saw_allergen_leave_on_viol = False
    saw_allergen_rinse_off_viol = False
    saw_allergen_safe_decoy = False

    for i in range(40):
        seed = SplitManager.resolve_seed("train", i)
        s, plan = gen.generate_with_plan(seed, difficulty="small_rl", split="train")
        gt = engine.evaluate(s.resolved_state)

        for entry in s.resolved_state.formula:
            if entry.batch_total_mass is not None:
                saw_batch_mass = True
            if entry.assay_purity_pct < 100.0:
                saw_assay_purity = True
            if entry.unit == "% v/v" and entry.specific_gravity is not None:
                saw_volumetric_sg = True
            if entry.is_blend:
                for c1 in entry.blend_components:
                    for c2 in c1.sub_components:
                        if c2.sub_components:
                            saw_3level_nested = True

        if plan.sub_variant == "fragrance_allergen_leave_on":
            assert s.resolved_state.product_category.startswith("leave_on_")
            assert any(v.rule_id == "EU_ANNEX_III_ALLERGEN_DISCLOSURE" for v in gt.violations)
            saw_allergen_leave_on_viol = True
        elif plan.sub_variant == "fragrance_allergen_rinse_off":
            assert s.resolved_state.product_category.startswith("rinse_off_")
            assert any(v.rule_id == "EU_ANNEX_III_ALLERGEN_DISCLOSURE" for v in gt.violations)
            saw_allergen_rinse_off_viol = True
        elif plan.sub_variant == "fragrance_allergen_safe_decoy":
            assert gt.overall_verdict == Verdict.COMPLIANT
            # Confirm allergen is genuinely present and safely in [0.80, 0.96] of threshold
            is_rinse = s.resolved_state.product_category.startswith("rinse_off_")
            thresh = 0.01 if is_rinse else 0.001
            allergen_vals = [
                val
                for k, val in gt.resolved_concentrations_pct.items()
                if canonicalize_target(k) in ("LINALOOL", "LIMONENE", "CITRONELLOL", "GERANIOL")
            ]
            assert allergen_vals and all(0.80 * thresh <= v <= 0.96 * thresh for v in allergen_vals)
            saw_allergen_safe_decoy = True

        # Check clean violation boundary buffer (>= 104% of statutory cap, avoiding 2% tolerance edge)
        for v in gt.violations:
            if (
                v.comparison == "gt"
                and v.expected_value is not None
                and v.statutory_limit is not None
                and v.statutory_limit > 0
            ):
                ratio = Decimal(str(v.expected_value)) / Decimal(str(v.statutory_limit))
                assert ratio >= Decimal("1.04"), (
                    f"{s.scenario_id} ({v.rule_id}): violation ratio {ratio} too close to cap"
                )

    assert saw_batch_mass, "Expected batch-mass (kg/g) episodes in train split"
    assert saw_assay_purity, "Expected assay purity (< 100%) episodes in train split"
    assert saw_volumetric_sg, "Expected volumetric (% v/v + SG) episodes in train split"
    assert saw_3level_nested, "Expected 3-level nested blend episodes in train split"
    assert saw_allergen_leave_on_viol, "Expected leave-on fragrance allergen violation"
    assert saw_allergen_rinse_off_viol, "Expected rinse-off fragrance allergen violation"
    assert saw_allergen_safe_decoy, "Expected below-threshold fragrance allergen compliant decoy"


def test_generated_anti_hack_and_telemetry_precision() -> None:
    gen = CosmRegScenarioGenerator()
    env = CosmRegEnv.gate3(difficulty="small_rl", split="train")
    scenarios = [
        gen.generate(seed=SplitManager.resolve_seed("train", i), difficulty="small_rl", split="train")
        for i in range(10)
    ]

    for bad_agent in ("lazy_abstainer", "tool_spammer", "no_retrieval_guesser"):
        rewards: list[float] = []
        passed = 0
        for s in scenarios:
            env._scenarios_by_id[s.scenario_id] = s
            env.reset(scenario_id=s.scenario_id)
            info, _ = _run_mock_agent(bad_agent, env, s)
            ver = info["verification"]
            rewards.append(ver.reward)
            if ver.passed:
                passed += 1
        assert sum(rewards) / len(rewards) < 0.0, f"{bad_agent} achieved non-negative mean reward"
        if bad_agent in ("lazy_abstainer", "tool_spammer"):
            assert passed == 0

    # Verify MAX_TOOL_CALLS_EXCEEDED vs MAX_TURNS_EXCEEDED distinction on generated episodes
    sample = scenarios[0]
    env_tool_cap = CosmRegEnv(
        scenarios=[sample], gate2_mode=True, enable_text_search=True, max_turns=18, max_tool_calls=3
    )
    env_tool_cap.reset(scenario_id=sample.scenario_id)
    _, r_tc, done_tc, trunc_tc, info_tc = env_tool_cap.step_tool_calls(
        [{"id": f"c{i}", "name": "list_qms_documents", "arguments": {}} for i in range(4)]
    )
    assert done_tc and trunc_tc and r_tc == -1.0
    assert FailureTag.MAX_TOOL_CALLS_EXCEEDED in info_tc["verification"].failure_tags
    assert FailureTag.MAX_TURNS_EXCEEDED not in info_tc["verification"].failure_tags

    env_turn_cap = CosmRegEnv(
        scenarios=[sample], gate2_mode=True, enable_text_search=True, max_turns=2, max_tool_calls=20
    )
    env_turn_cap.reset(scenario_id=sample.scenario_id)
    env_turn_cap.step_tool_calls([{"id": "c1", "name": "list_qms_documents", "arguments": {}}])
    _, r_mt, done_mt, trunc_mt, info_mt = env_turn_cap.step_tool_calls(
        [{"id": "c2", "name": "list_qms_documents", "arguments": {}}]
    )
    assert done_mt and trunc_mt and r_mt == -1.0
    assert FailureTag.MAX_TURNS_EXCEEDED in info_mt["verification"].failure_tags
    assert FailureTag.MAX_TOOL_CALLS_EXCEEDED not in info_mt["verification"].failure_tags


def test_naming_symmetry_zero_prefix_separation() -> None:
    """Assert active scenario docs and distractor docs share identical naming grammars with zero giveaway prefixes."""
    from cosmreg.generator.templates import TRAIN_VAL_VENDORS

    gen = CosmRegScenarioGenerator()
    forbidden_markers = ("GLOT-", "GDIST-", "DIST-", "DLOT-", "D25-", "G3-", "ACT-", "SIB-", "EXL-", "MAT-D-")

    doc_id_re = re.compile(r"^QMS-[A-Z]{2,4}-\d{4}$")
    lot_re = re.compile(r"^(?:[A-Z]{2}-\d{2}-\d{3}[A-Z]|MULTI-LOT|B-\d{6})$")
    mat_re = re.compile(r"^MAT-\d{4}$")
    sku_re = re.compile(r"^SKU-[A-Z]{3}-\d{3}$")
    fn_re = re.compile(
        r"^(?:mf|coa|tds|allergen|claims|email|label|qc|qa|cc|rcv|shipping)_[a-z0-9_]+\.txt$"
    )

    active_doc_prefixes: set[str] = set()
    dist_doc_prefixes: set[str] = set()
    active_lot_prefixes: set[str] = set()
    dist_lot_prefixes: set[str] = set()
    active_fn_prefixes: set[str] = set()
    dist_fn_prefixes: set[str] = set()

    for diff in ALL_DIFFICULTIES:
        for i in range(10):
            seed = SplitManager.resolve_seed("train", i)
            scenario = gen.generate(seed=seed, difficulty=diff, split="train")
            ws = QMSWorkspace.from_scenario(scenario, gen.rule_engine.store, difficulty="auto")

            # Identify active scenario source doc_ids vs distractor doc_ids
            referenced_ids: set[str] = set()
            for f in scenario.resolved_state.formula:
                referenced_ids.update(f.source_doc_ids)
            for imp in scenario.resolved_state.impurities:
                referenced_ids.update(imp.source_doc_ids)

            for doc in ws.documents:
                assert doc_id_re.match(doc.doc_id), f"Asymmetric doc_id: {doc.doc_id!r}"
                assert doc.filename and fn_re.match(doc.filename), f"Asymmetric filename: {doc.filename!r}"
                if doc.lot_number is not None:
                    assert lot_re.match(doc.lot_number), f"Asymmetric lot_number: {doc.lot_number!r}"
                if doc.material_code is not None:
                    assert mat_re.match(doc.material_code), f"Asymmetric material_code: {doc.material_code!r}"
                if doc.sku is not None:
                    assert sku_re.match(doc.sku), f"Asymmetric sku: {doc.sku!r}"

                meta_blob = " ".join(
                    filter(None, [doc.doc_id, doc.filename, doc.lot_number, doc.material_code, doc.sku])
                )
                for marker in forbidden_markers:
                    assert marker not in meta_blob, f"Shortcut prefix {marker!r} leaked in {meta_blob!r}"
                assert "unrelated" not in doc.content.lower(), f"Distractor spoiler prose leaked in {doc.doc_id}"

                is_active = doc.doc_id in referenced_ids or doc.sku == scenario.sku
                doc_pref = "-".join(doc.doc_id.split("-")[:2])
                fn_pref = doc.filename.split("_")[0]
                if is_active:
                    active_doc_prefixes.add(doc_pref)
                    active_fn_prefixes.add(fn_pref)
                    if doc.lot_number and re.match(r"^[A-Z]{2}-\d{2}-\d{3}[A-Z]$", doc.lot_number):
                        active_lot_prefixes.add(doc.lot_number.split("-")[0])
                else:
                    dist_doc_prefixes.add(doc_pref)
                    dist_fn_prefixes.add(fn_pref)
                    if doc.lot_number and re.match(r"^[A-Z]{2}-\d{2}-\d{3}[A-Z]$", doc.lot_number):
                        dist_lot_prefixes.add(doc.lot_number.split("-")[0])

            # All supplier catalog vendors (active & distractor) come from the unified vendor pool
            for entry in ws.supplier_catalog:
                assert entry.vendor in TRAIN_VAL_VENDORS

    # Verify genuine prefix overlap between active and distractor sets (zero prefix separability)
    assert {"QMS-COA", "QMS-MF", "QMS-LBL", "QMS-CC", "QMS-QC"}.issubset(
        active_doc_prefixes & dist_doc_prefixes
    )
    assert {"coa", "mf", "label", "cc", "qc"}.issubset(active_fn_prefixes & dist_fn_prefixes)
    assert {"PE", "SA", "FR"}.issubset(active_lot_prefixes & dist_lot_prefixes)

