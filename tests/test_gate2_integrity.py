"""Dataset integrity, anti-spoiler, and rule-engine equivalence tests for all 15 Gate 2 scenarios."""

from __future__ import annotations

from cosmreg.rules import RuleEngine
from cosmreg.sandbox import QMSWorkspace
from cosmreg.scenarios import load_gate2_scenarios, render_gate2_prompt

_FORBIDDEN_SPOILER_PHRASES: tuple[str, ...] = (
    "note: no allergens",
    "status: missing",
    "does not include",
    "missing mandatory warning",
    "this exceeds the eu limit",
    "this violates fda",
)


def test_fifteen_gate2_scenarios_stratified_correctly() -> None:
    scenarios = load_gate2_scenarios()
    assert len(scenarios) == 15

    ids = [s.scenario_id for s in scenarios]
    group_a = [sid for sid in ids if sid.startswith("G2-M")]
    group_b = [sid for sid in ids if sid.startswith("G2-R")]
    group_c = [sid for sid in ids if sid.startswith("G2-E")]
    assert len(group_a) == 5
    assert len(group_b) == 5
    assert len(group_c) == 5

    # Verify mix of NON_COMPLIANT, COMPLIANT decoys, and genuine INSUFFICIENT_EVIDENCE
    verdicts = [s.expected_summary.overall_verdict.value for s in scenarios]
    assert verdicts.count("INSUFFICIENT_EVIDENCE") == 3
    assert verdicts.count("COMPLIANT") == 3
    assert verdicts.count("NON_COMPLIANT") == 9


def test_gate2_workspaces_have_15_to_25_files_and_no_spoilers() -> None:
    engine = RuleEngine()
    scenarios = load_gate2_scenarios()
    by_id = {s.scenario_id: s for s in scenarios}

    # Anti-spoiler targets_to_resolve checks (never leak hidden sub-blend actives or buried allergens)
    assert "LINALOOL" not in [t.upper() for t in by_id["G2-M04"].targets_to_resolve]
    assert "SALICYLIC ACID" not in [t.upper() for t in by_id["G2-R04"].targets_to_resolve]
    assert "CITRONELLOL" not in [t.upper() for t in by_id["G2-E04"].targets_to_resolve]

    for s in scenarios:
        ws = QMSWorkspace.from_scenario(s, engine.store)
        assert 15 <= len(ws.documents) <= 25, (
            f"{s.scenario_id}: expected 15-25 mounted QMS docs, got {len(ws.documents)}"
        )
        assert 7 <= s.optimal_turns <= 10, (
            f"{s.scenario_id}: expected optimal_turns in [7, 10], got {s.optimal_turns}"
        )

        # Ensure zero parenthetical spoiler phrases in raw QMS docs
        for doc in s.documents:
            low = doc.content.lower()
            for phrase in _FORBIDDEN_SPOILER_PHRASES:
                assert phrase not in low, (
                    f"{s.scenario_id}/{doc.doc_id} contains spoiler phrase {phrase!r}"
                )

        # Ensure Turn 0 prompt states release-doc scope and omits pre-attached documents/thresholds
        sys_prompt, user_prompt = render_gate2_prompt(s)
        assert "mandatory lot-specific release documentation" in sys_prompt.lower()
        assert "21 CFR § 700.13" in sys_prompt
        assert "ATTACHED DOCUMENTS" not in user_prompt
        assert "EU_ANNEX_V_29" not in sys_prompt


def test_all_gate2_scenarios_match_rule_engine_and_text_integrity() -> None:
    engine = RuleEngine()
    for s in load_gate2_scenarios():
        gt = engine.evaluate(s.resolved_state)
        assert gt.overall_verdict == s.expected_summary.overall_verdict, s.scenario_id
        assert gt.market_verdicts == s.expected_summary.market_verdicts, s.scenario_id
        assert len(gt.violations) == s.expected_summary.expected_violation_count, s.scenario_id
        assert sorted({v.rule_id for v in gt.violations}) == sorted(
            set(s.expected_summary.expected_rule_ids)
        ), s.scenario_id

        active_corpus = "\n".join(
            f"{d.title}\n{d.content}" for d in s.documents if d.status == "ACTIVE"
        )
        superseded_corpus = "\n".join(
            f"{d.title}\n{d.content}" for d in s.documents if d.status != "ACTIVE"
        )
        for token in s.text_integrity_checks.required_in_active_docs:
            assert token in active_corpus, f"{s.scenario_id}: missing active token {token!r}"
        for token in s.text_integrity_checks.required_only_in_superseded_docs:
            assert token in superseded_corpus, (
                f"{s.scenario_id}: missing superseded token {token!r}"
            )
            assert token not in active_corpus, (
                f"{s.scenario_id}: superseded-only token {token!r} leaked into active docs"
            )

        ws = QMSWorkspace.from_scenario(s, engine.store)
        full_qms = "\n".join(f"{d.title}\n{d.content}" for d in ws.documents).lower()
        for forbidden in s.text_integrity_checks.forbidden_anywhere_in_qms:
            assert forbidden.lower() not in full_qms, (
                f"{s.scenario_id}: forbidden token {forbidden!r} appeared in QMS"
            )
