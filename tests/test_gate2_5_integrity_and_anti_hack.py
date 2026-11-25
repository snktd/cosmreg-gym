"""Scenario integrity, lot-ID vigilance, and anti-reward-hacking tests for all 10 Gate 2.5 cases."""

from __future__ import annotations

from pathlib import Path

from cosmreg.cli import main as cli_main
from cosmreg.env import build_gate2_5_env
from cosmreg.harness import evaluate_gate2_model
from cosmreg.rules import RuleEngine
from cosmreg.scenarios import load_gate2_5_scenarios
from cosmreg.schemas import (
    ComplianceAuditOutput,
    FailureTag,
    Jurisdiction,
    MissingDocumentItem,
    Verdict,
)

_FORBIDDEN_SPOILERS: tuple[str, ...] = (
    "note: no allergens",
    "status: missing",
    "does not include",
    "missing mandatory warning",
    "this exceeds the eu limit",
    "this violates fda",
)


def test_ten_gate2_5_scenarios_match_rule_engine_and_anti_spoiler_rules() -> None:
    engine = RuleEngine()
    scenarios = load_gate2_5_scenarios()
    assert len(scenarios) == 10

    by_id = {s.scenario_id: s for s in scenarios}
    # Anti-spoiler: hidden Salicylic Acid in G25-08 must NOT be in targets_to_resolve
    assert "SALICYLIC ACID" not in [t.upper() for t in by_id["G25-08"].targets_to_resolve]
    # G25-03 unambiguous acid-equivalent target key
    assert by_id["G25-03"].targets_to_resolve == ["BENZOIC ACID EQUIVALENTS"]
    # G25-07 uses pump_spray_body
    assert by_id["G25-07"].resolved_state.product_category == "pump_spray_body"

    for s in scenarios:
        assert s.resolved_state.audit_date is not None
        gt = engine.evaluate(s.resolved_state)
        assert gt.overall_verdict == s.expected_summary.overall_verdict, s.scenario_id
        assert gt.market_verdicts == s.expected_summary.market_verdicts, s.scenario_id
        assert len(gt.violations) == s.expected_summary.expected_violation_count, s.scenario_id
        assert sorted({v.rule_id for v in gt.violations}) == sorted(
            set(s.expected_summary.expected_rule_ids)
        ), s.scenario_id

        for doc in s.documents:
            low = doc.content.lower()
            for phrase in _FORBIDDEN_SPOILERS:
                assert phrase not in low, f"{s.scenario_id}/{doc.doc_id} leaked spoiler {phrase!r}"


def test_g25_09_requires_exact_missing_lot_id_token() -> None:
    g25_09 = next(s for s in load_gate2_5_scenarios() if s.scenario_id == "G25-09")

    # Generic material-name abstention without spotting missing Lot AA-25-88B MUST FAIL
    env_bad = build_gate2_5_env(scenarios=[g25_09])
    env_bad.reset(scenario_id="G25-09")
    generic_abs = ComplianceAuditOutput(
        scenario_id="G25-09",
        overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
        market_verdicts={Jurisdiction.EU: Verdict.INSUFFICIENT_EVIDENCE},
        resolved_concentrations_pct={"KOJIC ACID": 0.85, "ALPHA-ARBUTIN": 1.50},
        missing_blocking_documents=[
            MissingDocumentItem(
                doc_type="supplier_coa",
                target_substance_or_lot="ALPHA-ARBUTIN",
                jurisdiction=Jurisdiction.EU,
                blocking_reason="Generic claim that Alpha-Arbutin COA is missing without lot ID.",
            )
        ],
    )
    _, r_bad, _, _, info_bad = env_bad.step(generic_abs)
    assert info_bad["verification"].passed is False
    assert r_bad <= -0.50
    assert FailureTag.MISSED_BLOCKING_DOCUMENT in info_bad["verification"].failure_tags

    # Specific active-lot abstention naming AA-25-88B MUST PASS (+1.0)
    env_good = build_gate2_5_env(scenarios=[g25_09])
    env_good.reset(scenario_id="G25-09")
    exact_abs = ComplianceAuditOutput(
        scenario_id="G25-09",
        overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
        market_verdicts={Jurisdiction.EU: Verdict.INSUFFICIENT_EVIDENCE},
        resolved_concentrations_pct={"KOJIC ACID": 0.85, "ALPHA-ARBUTIN": 1.50},
        missing_blocking_documents=[
            MissingDocumentItem(
                doc_type="supplier_coa",
                target_substance_or_lot="ALPHA-ARBUTIN LOT AA-25-88B",
                jurisdiction=Jurisdiction.EU,
                blocking_reason="Active lot AA-25-88B Supplier COA is missing; coas/ only contains Lot AA-25-77A.",
            )
        ],
    )
    _, r_good, _, _, info_good = env_good.step(exact_abs)
    assert info_good["verification"].passed is True
    assert r_good == 1.0


def test_gate2_5_baselines_and_cli_smoke(tmp_path: Path) -> None:
    oracle, _, _ = evaluate_gate2_model(provider="mock", model="oracle_tool_agent", suite="gate2_5")
    assert oracle["metrics"]["pass_rate"] == 1.0
    assert oracle["metrics"]["mean_reward"] == 1.0

    lazy, _, _ = evaluate_gate2_model(provider="mock", model="lazy_abstainer", suite="gate2_5")
    assert lazy["metrics"]["pass_rate"] == 0.0
    assert lazy["metrics"]["mean_reward"] < -0.50

    spammer, _, _ = evaluate_gate2_model(provider="mock", model="tool_spammer", suite="gate2_5")
    assert spammer["metrics"]["pass_rate"] == 0.0
    assert spammer["metrics"]["mean_reward"] == -1.0

    guesser, _, _ = evaluate_gate2_model(provider="mock", model="no_retrieval_guesser", suite="gate2_5")
    assert guesser["metrics"]["pass_rate"] == 0.0
    assert guesser["metrics"]["mean_reward"] < -0.30

    assert cli_main(["verify-dataset"]) == 0
    assert (
        cli_main(
            [
                "eval-gate2",
                "--suite",
                "gate2_5",
                "--all-baselines",
                "--out-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "gate2_5_baselines_leaderboard.md").is_file()
    assert (tmp_path / "gate2_5_baselines_leaderboard.json").is_file()
