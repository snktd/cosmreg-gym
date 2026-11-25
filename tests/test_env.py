"""Tests for CosmRegEnv contract and Gate 2 / Gate 3 extension hooks."""

from __future__ import annotations

from typing import Any

from cosmreg.baselines import run_baseline
from cosmreg.env import CosmRegEnv
from cosmreg.scenarios import load_scenarios
from cosmreg.schemas import Scenario


class _DummyQmsLookupTool:
    name = "qms_lookup"
    description = "Mock Gate 2 QMS supplier COA lookup tool"

    def call(self, arguments: dict[str, Any]) -> dict[str, Any]:
        return {"lot": arguments.get("lot"), "status": "ACTIVE_QA_APPROVED"}


class _DummyScenarioGenerator:
    def __init__(self, base: Scenario) -> None:
        self._base = base

    def generate(self, seed: int, tier: int = 2) -> Scenario:
        return self._base.model_copy(
            update={"scenario_id": f"GEN-{tier}-{seed}", "tier": tier}
        )


def test_env_single_turn_reset_step_and_verify() -> None:
    env = CosmRegEnv(open_book=False)
    obs, info = env.reset(scenario_id="T1-01")
    assert obs.scenario_id == "T1-01"
    assert info["open_book"] is False
    assert "EU_ANNEX_III_98" in obs.system_prompt
    assert "US_MOCRA_605_SAE" in obs.system_prompt  # Full unfiltered index!

    scenario = next(s for s in load_scenarios() if s.scenario_id == "T1-01")
    oracle_action = run_baseline("oracle", scenario, env.rule_engine)

    next_obs, reward, terminated, truncated, step_info = env.step(oracle_action)
    assert next_obs.turn == 1
    assert reward == 1.0
    assert terminated is True
    assert truncated is False
    assert step_info["verification"].passed is True

    # Stateless Prime Intellect verifiers-compatible verify()
    direct = env.verify("T1-01", oracle_action.model_dump_json())
    assert direct.passed is True
    assert direct.reward == 1.0


def test_env_gate2_multi_turn_tool_hook() -> None:
    tool = _DummyQmsLookupTool()
    env = CosmRegEnv(tools={tool.name: tool}, max_turns=3)
    obs, _ = env.reset(scenario_id="T2-01")
    assert obs.available_tools == ["qms_lookup"]

    # Turn 1: tool call does NOT terminate episode
    obs1, r1, term1, trunc1, info1 = env.step(
        {"tool_call": {"name": "qms_lookup", "arguments": {"lot": "PG-19"}}}
    )
    assert term1 is False
    assert trunc1 is False
    assert r1 == 0.0
    assert info1["tool_result"]["status"] == "ACTIVE_QA_APPROVED"
    assert len(obs1.tool_history) == 1

    # Turn 2: final audit submission terminates and grades
    scenario = next(s for s in load_scenarios() if s.scenario_id == "T2-01")
    oracle_action = run_baseline("oracle", scenario, env.rule_engine)
    obs2, r2, term2, trunc2, info2 = env.step(oracle_action)
    assert term2 is True
    assert trunc2 is False
    assert r2 == 1.0
    assert obs2.turn == 2
    assert info2["verification"].passed is True


def test_env_gate3_procedural_generator_hook() -> None:
    base = load_scenarios()[0]
    gen = _DummyScenarioGenerator(base)
    env = CosmRegEnv(scenarios=[], generator=gen)

    obs, info = env.reset(seed=42, tier=3)
    assert obs.scenario_id == "GEN-3-42"
    assert info["tier"] == 3

    oracle_action = run_baseline(
        "oracle", base.model_copy(update={"scenario_id": "GEN-3-42"}), env.rule_engine
    )
    _, reward, terminated, _, step_info = env.step(oracle_action)
    assert terminated is True
    assert reward == 1.0
    assert step_info["verification"].passed is True
