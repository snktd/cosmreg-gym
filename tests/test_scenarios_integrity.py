"""Dataset integrity tests: rule-engine equivalence, text-to-state drift checks, and audit sync."""

from __future__ import annotations

from pathlib import Path

from cosmreg.canonical import canonicalize_target
from cosmreg.rules import RuleEngine, generate_rules_audit_markdown, load_rule_store
from cosmreg.rules.loader import repo_root
from cosmreg.scenarios import load_scenarios, render_scenario_prompt
from cosmreg.schemas import Verdict


def test_thirty_scenarios_stratified_correctly() -> None:
    scenarios = load_scenarios()
    assert len(scenarios) == 30
    assert sum(1 for s in scenarios if s.tier == 1) == 10
    assert sum(1 for s in scenarios if s.tier == 2) == 10
    assert sum(1 for s in scenarios if s.tier == 3) == 10
    assert sum(1 for s in scenarios if s.is_compliant_decoy) == 5


def test_all_scenarios_match_rule_engine_and_pass_text_integrity() -> None:
    store = load_rule_store()
    engine = RuleEngine(store)
    scenarios = load_scenarios()

    for s in scenarios:
        gt = engine.evaluate(s.resolved_state)

        # 1. Exact rule-engine ground-truth equivalence
        assert gt.overall_verdict == s.expected_summary.overall_verdict, (
            f"{s.scenario_id}: verdict mismatch ({gt.overall_verdict} vs {s.expected_summary.overall_verdict})"
        )
        assert gt.market_verdicts == s.expected_summary.market_verdicts, (
            f"{s.scenario_id}: market verdicts mismatch ({gt.market_verdicts} vs {s.expected_summary.market_verdicts})"
        )
        assert len(gt.violations) == s.expected_summary.expected_violation_count, (
            f"{s.scenario_id}: violation count mismatch ({len(gt.violations)} vs {s.expected_summary.expected_violation_count}): {gt.violations}"
        )
        actual_rule_ids = sorted({v.rule_id for v in gt.violations})
        expected_rule_ids = sorted(set(s.expected_summary.expected_rule_ids))
        assert actual_rule_ids == expected_rule_ids, (
            f"{s.scenario_id}: rule IDs mismatch ({actual_rule_ids} vs {expected_rule_ids})"
        )
        assert (gt.overall_verdict == Verdict.COMPLIANT) == s.is_compliant_decoy, (
            f"{s.scenario_id}: is_compliant_decoy flag inconsistent with verdict"
        )

        # 2. Every targets_to_resolve key MUST resolve in ground truth
        assert len(s.targets_to_resolve) >= 1, f"{s.scenario_id}: missing targets_to_resolve"
        for target in s.targets_to_resolve:
            canon = canonicalize_target(target)
            assert canon in gt.resolved_concentrations_pct, (
                f"{s.scenario_id}: target {canon!r} not in resolved_concentrations_pct "
                f"({list(gt.resolved_concentrations_pct.keys())})"
            )

        # 3. Source doc IDs must reference ACTIVE documents
        docs_by_id = {d.doc_id: d for d in s.documents}
        for entry in s.resolved_state.formula:
            for doc_id in entry.source_doc_ids:
                assert doc_id in docs_by_id, f"{s.scenario_id}: unknown doc_id {doc_id}"
                assert docs_by_id[doc_id].status == "ACTIVE", (
                    f"{s.scenario_id}: formula cites non-ACTIVE doc {doc_id}"
                )
        for imp in s.resolved_state.impurities:
            for doc_id in imp.source_doc_ids:
                assert doc_id in docs_by_id, f"{s.scenario_id}: unknown impurity doc_id {doc_id}"
                assert docs_by_id[doc_id].status == "ACTIVE", (
                    f"{s.scenario_id}: impurity cites non-ACTIVE doc {doc_id}"
                )

        # 4. Text-to-state drift prevention
        active_corpus = "\n".join(
            f"{d.title}\n{d.content}" for d in s.documents if d.status == "ACTIVE"
        )
        superseded_corpus = "\n".join(
            f"{d.title}\n{d.content}" for d in s.documents if d.status == "SUPERSEDED"
        )
        for token in s.text_integrity_checks.required_in_active_docs:
            assert token in active_corpus, (
                f"{s.scenario_id}: required active token {token!r} missing from active documents"
            )
        for token in s.text_integrity_checks.required_only_in_superseded_docs:
            assert token in superseded_corpus, (
                f"{s.scenario_id}: obsolete token {token!r} missing from superseded documents"
            )
            assert token not in active_corpus, (
                f"{s.scenario_id}: obsolete token {token!r} leaked into active documents"
            )
        for claim in s.resolved_state.claims:
            assert claim.text in active_corpus, (
                f"{s.scenario_id}: claim text {claim.text!r} missing from active documents"
            )


def test_closed_book_prompts_inject_full_unfiltered_rule_index() -> None:
    store = load_rule_store()
    scenarios = load_scenarios()
    sys_prompt_0, user_prompt_0 = render_scenario_prompt(scenarios[0], store, open_book=False)
    sys_prompt_last, _ = render_scenario_prompt(scenarios[-1], store, open_book=False)

    # Identical unfiltered system prompt across every scenario (zero rule leakage)
    assert sys_prompt_0 == sys_prompt_last
    for rule in store.ordered_rules:
        assert rule.rule_id in sys_prompt_0

    # User prompt includes explicit Targets to Resolve
    assert "Targets to Resolve" in user_prompt_0
    assert scenarios[0].targets_to_resolve[0] in user_prompt_0


def test_rules_audit_markdown_is_in_sync() -> None:
    store = load_rule_store()
    expected = generate_rules_audit_markdown(store)
    audit_path: Path = repo_root() / "RULES_AUDIT.md"
    assert audit_path.is_file(), "RULES_AUDIT.md missing"
    assert audit_path.read_text(encoding="utf-8") == expected
