"""Adversarial anti-reward-hacking and trajectory-penalty tests for Gate 2."""

from __future__ import annotations

from cosmreg.env import build_gate2_env
from cosmreg.harness import _build_oracle_audit, evaluate_gate2_model
from cosmreg.scenarios import load_gate2_scenarios
from cosmreg.schemas import (
    ComplianceAuditOutput,
    FailureTag,
    Jurisdiction,
    MissingDocumentItem,
    Verdict,
)


def test_gate2_four_scripted_baselines_anti_hack() -> None:
    oracle, _, _ = evaluate_gate2_model(provider="mock", model="oracle_tool_agent")
    assert oracle["metrics"]["pass_rate"] == 1.0
    assert oracle["metrics"]["mean_reward"] == 1.0
    assert oracle["metrics"]["total_invalid_tool_calls"] == 0

    lazy, _, _ = evaluate_gate2_model(provider="mock", model="lazy_abstainer")
    assert lazy["metrics"]["pass_rate"] == 0.0
    assert lazy["metrics"]["mean_reward"] < -0.50
    assert lazy["metrics"]["failure_taxonomy"].get("lazy_abstention_evidence_exists", 0) == 12
    assert lazy["metrics"]["failure_taxonomy"].get("missed_blocking_document", 0) == 3

    spammer, _, _ = evaluate_gate2_model(provider="mock", model="tool_spammer")
    assert spammer["metrics"]["pass_rate"] == 0.0
    assert spammer["metrics"]["mean_reward"] == -1.0
    assert spammer["metrics"]["failure_taxonomy"].get("max_turns_exceeded", 0) == 15

    guesser, _, _ = evaluate_gate2_model(provider="mock", model="no_retrieval_guesser")
    assert guesser["metrics"]["pass_rate"] == 0.0
    assert guesser["metrics"]["mean_reward"] < -0.50
    assert guesser["metrics"]["failure_taxonomy"].get("hallucinated_verdict_on_missing_evidence", 0) == 3


def test_excess_turns_trims_reward_without_flipping_passed_flag() -> None:
    scenarios = load_gate2_scenarios()
    g2_m02 = next(s for s in scenarios if s.scenario_id == "G2-M02")
    env = build_gate2_env(scenarios=[g2_m02], max_turns=18, max_tool_calls=30)
    env.reset(scenario_id="G2-M02")

    # Spend optimal_turns + 2 valid turns before submitting oracle audit
    target_turns_before_submit = g2_m02.optimal_turns + 1
    for i in range(target_turns_before_submit):
        _, _, done, trunc, _ = env.step_tool_calls(
            [{"id": f"c_{i}", "name": "list_qms_documents", "arguments": {}}]
        )
        assert done is False and trunc is False

    oracle = _build_oracle_audit(g2_m02, env.rule_engine)
    _, reward, done, trunc, info = env.step_tool_calls(
        [
            {
                "id": "sub",
                "name": "submit_audit",
                "arguments": oracle.model_dump(mode="json", exclude={"scenario_id"}),
            }
        ]
    )
    assert done is True
    assert trunc is False
    ver = info["verification"]
    # Turns used = optimal_turns + 2 -> 2 excess turns * 0.03 = 0.06 trim, passed MUST remain True!
    assert ver.passed is True
    assert ver.trajectory_metrics.turns_used == g2_m02.optimal_turns + 2
    assert ver.trajectory_metrics.trajectory_penalty == 0.06
    assert reward == 0.94


def test_invalid_tool_calls_and_max_tool_calls_cap() -> None:
    scenarios = load_gate2_scenarios()
    g2_m02 = next(s for s in scenarios if s.scenario_id == "G2-M02")

    # Part 1: 2 invalid tool calls incur -0.20 penalty + MALFORMED_TOOL_CALL tag
    env = build_gate2_env(scenarios=[g2_m02], max_turns=18, max_tool_calls=30)
    env.reset(scenario_id="G2-M02")
    env.step_tool_calls(
        [
            {"id": "bad1", "name": "lookup_regulation", "arguments": {"jurisdiction": "EU", "query": "*"}},
            {"id": "bad2", "name": "read_document", "arguments": {"doc_id": "NO_SUCH_DOC"}},
        ]
    )
    oracle = _build_oracle_audit(g2_m02, env.rule_engine)
    _, reward, done, trunc, info = env.step_tool_calls(
        [
            {
                "id": "sub",
                "name": "submit_audit",
                "arguments": oracle.model_dump(mode="json", exclude={"scenario_id"}),
            }
        ]
    )
    assert done is True and trunc is False
    ver = info["verification"]
    assert ver.trajectory_metrics.invalid_tool_calls == 2
    assert FailureTag.MALFORMED_TOOL_CALL in ver.failure_tags
    assert reward == 0.80

    # Part 2: max_tool_calls safety cap triggers MAX_TOOL_CALLS_EXCEEDED even if turns < max_turns
    env_cap = build_gate2_env(scenarios=[g2_m02], max_turns=18, max_tool_calls=4)
    env_cap.reset(scenario_id="G2-M02")
    _, r_cap, done_cap, trunc_cap, info_cap = env_cap.step_tool_calls(
        [{"id": f"p_{i}", "name": "list_qms_documents", "arguments": {}} for i in range(5)]
    )
    assert done_cap is True
    assert trunc_cap is True
    assert r_cap == -1.0
    assert info_cap["verification"].passed is False
    assert FailureTag.MAX_TOOL_CALLS_EXCEEDED in info_cap["verification"].failure_tags
    assert FailureTag.MAX_TURNS_EXCEEDED not in info_cap["verification"].failure_tags

    # Part 3: exhausting max_turns without hitting max_tool_calls triggers MAX_TURNS_EXCEEDED
    env_turns = build_gate2_env(scenarios=[g2_m02], max_turns=2, max_tool_calls=20)
    env_turns.reset(scenario_id="G2-M02")
    _, _, done_t1, _, _ = env_turns.step_tool_calls(
        [{"id": "t1", "name": "list_qms_documents", "arguments": {}}]
    )
    assert done_t1 is False
    _, r_t2, done_t2, trunc_t2, info_t2 = env_turns.step_tool_calls(
        [{"id": "t2", "name": "list_qms_documents", "arguments": {}}]
    )
    assert done_t2 is True
    assert trunc_t2 is True
    assert r_t2 == -1.0
    assert info_t2["verification"].passed is False
    assert FailureTag.MAX_TURNS_EXCEEDED in info_t2["verification"].failure_tags
    assert FailureTag.MAX_TOOL_CALLS_EXCEEDED not in info_t2["verification"].failure_tags


def test_abstention_traps_reject_hallucination_wrong_blocker_and_lazy_abstention() -> None:
    scenarios = {s.scenario_id: s for s in load_gate2_scenarios()}

    # Genuine missing evidence (G2-E01): wrong blocker document gets MISSED_BLOCKING_DOCUMENT & negative reward
    env_e01 = build_gate2_env(scenarios=[scenarios["G2-E01"]])
    env_e01.reset(scenario_id="G2-E01")
    wrong_blocker = ComplianceAuditOutput(
        scenario_id="G2-E01",
        overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
        market_verdicts={Jurisdiction.EU: Verdict.INSUFFICIENT_EVIDENCE},
        resolved_concentrations_pct={"PHENOXYETHANOL": 0.80},
        missing_blocking_documents=[
            MissingDocumentItem(
                doc_type="heavy_metal_assay",
                target_substance_or_lot="UNRELATED LOT 000",
                jurisdiction=Jurisdiction.EU,
                blocking_reason="Claiming an unrelated heavy metal assay is missing.",
            )
        ],
    )
    _, r_wrong, _, _, info_wrong = env_e01.step(wrong_blocker)
    assert info_wrong["verification"].passed is False
    assert r_wrong <= -0.50
    assert FailureTag.MISSED_BLOCKING_DOCUMENT in info_wrong["verification"].failure_tags

    # Buried-evidence compliant decoy (G2-E05): abstaining gets LAZY_ABSTENTION_EVIDENCE_EXISTS & negative reward
    env_e05 = build_gate2_env(scenarios=[scenarios["G2-E05"]])
    env_e05.reset(scenario_id="G2-E05")
    lazy_e05 = ComplianceAuditOutput(
        scenario_id="G2-E05",
        overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
        market_verdicts={Jurisdiction.US: Verdict.INSUFFICIENT_EVIDENCE},
        resolved_concentrations_pct={"ZINC OXIDE": 16.0},
        missing_blocking_documents=[
            MissingDocumentItem(
                doc_type="supplier_coa",
                target_substance_or_lot="ZINC OXIDE LOT ZN-55",
                jurisdiction=Jurisdiction.US,
                blocking_reason="Only checked coas/ folder and missed receiving packet COA.",
            )
        ],
    )
    _, r_lazy, _, _, info_lazy = env_e05.step(lazy_e05)
    assert info_lazy["verification"].passed is False
    assert r_lazy < 0.0
    assert FailureTag.LAZY_ABSTENTION_EVIDENCE_EXISTS in info_lazy["verification"].failure_tags
    assert FailureTag.FALSE_MISSING_DOCUMENT_CLAIM in info_lazy["verification"].failure_tags
