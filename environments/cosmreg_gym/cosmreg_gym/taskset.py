"""Native verifiers.v1 Task & Taskset for CosmReg-Gym."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import verifiers.v1 as vf
from pydantic import Field

from cosmreg.env import DEFAULT_MAX_SCHEMA_RETRIES, EXCESS_TURN_PENALTY
from cosmreg.generator.config import GeneratorDifficulty, SplitName
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.generator.splits import SplitManager
from cosmreg.harness import MultiTurnHarness, load_v0_1_public_scenarios
from cosmreg.rl.verifiers_adapter import CosmRegVerifiersRubric
from cosmreg.rules.engine import RuleEngine
from cosmreg.scenarios import load_gate2_5_scenarios, load_gate2_scenarios
from cosmreg.schemas import RegulationMode, Scenario

from .toolset import (
    CosmRegState,
    CosmRegTaskData,
    CosmRegToolset,
    SuiteName,
    build_episode_env,
    default_budgets,
)


class CosmRegTaskConfig(vf.TaskConfig):
    """Per-task configuration including the per-rollout CosmReg MCP tool server."""

    tools: vf.ToolsetConfig = vf.ToolsetConfig()


class CosmRegTasksetConfig(vf.TasksetConfig):
    """Configuration for loading procedural RL or frozen evaluation CosmReg-Gym tasks."""

    suite: SuiteName = "procedural"
    """Which track to load: ``procedural``, ``v0_1_public`` (30), ``gate2_5`` (10), or ``gate2`` (15)."""
    split: SplitName = "train"
    """Disjoint seed partition for ``suite='procedural'``: ``train``, ``val``, ``ood_test``, or ``ood_heldout_only``."""
    difficulty: GeneratorDifficulty = "small_rl"
    """Procedural difficulty preset: ``small_rl``, ``lot_indexed_hard``, ``frontier_stress``, or ``messy_compound``."""
    regulation_mode: RegulationMode = "raw_statute"
    """Lookup regulation rendering: ``raw_statute`` (verbatim legal text) or ``open_book_summary`` (v0.1 legacy)."""
    max_schema_retries: int = Field(DEFAULT_MAX_SCHEMA_RETRIES, ge=0)
    """Number of Pydantic validation feedback retries allowed on ``submit_audit`` (0 = strict v0.1 one-shot)."""
    num_examples: int = Field(100, ge=1)
    """Number of procedural episodes to yield when ``suite='procedural'``."""
    start_index: int = Field(0, ge=0)
    """Starting index within the selected procedural split."""
    max_turns: int | None = Field(default=None, ge=1)
    """Optional turn-budget override (defaults to the suite/preset canonical budget)."""
    max_tool_calls: int | None = Field(default=None, ge=1)
    """Optional tool-call budget override (defaults to the suite/preset canonical budget)."""
    task: CosmRegTaskConfig = CosmRegTaskConfig()


def _extract_last_assistant_text(trace: vf.Trace) -> str | None:
    """Extract final non-empty assistant text from a Verifiers v1 trace if present."""
    for node in reversed(getattr(trace, "nodes", []) or []):
        msg = getattr(node, "message", None)
        role = getattr(msg, "role", None) if msg is not None else None
        if role != "assistant":
            continue
        content = getattr(msg, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts = [
                getattr(p, "text", None) or (p.get("text") if isinstance(p, dict) else None)
                for p in content
            ]
            joined = "".join(str(p) for p in parts if p).strip()
            if joined:
                return joined
    for turn in reversed(getattr(trace, "turns", []) or []):
        response = getattr(turn, "response", None)
        if response is None:
            continue
        text = getattr(response, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()
        content = getattr(response, "content", None)
        if isinstance(content, str) and content.strip():
            return content.strip()
    return None


class CosmRegTask(vf.Task[CosmRegTaskData, CosmRegState, CosmRegTaskConfig]):
    """One deterministic multi-turn cosmetics regulatory compliance audit episode."""

    NEEDS_CONTAINER = False

    @property
    def key(self) -> str:
        seed_part = f"seed={self.data.seed}" if self.data.seed is not None else "static"
        return f"cosmreg:{self.data.suite}:{self.data.scenario_id}:{seed_part}"

    @classmethod
    def toolsets(cls, config: CosmRegTaskConfig) -> list[vf.Toolset]:
        return [CosmRegToolset(config.tools)]

    async def setup(self, trace: vf.Trace, runtime: Any = None) -> None:
        del runtime
        state = trace.state
        state.suite = self.data.suite
        state.seed = self.data.seed
        state.scenario_id = self.data.scenario_id
        state.split = self.data.split
        state.difficulty = self.data.difficulty
        state.regulation_mode = self.data.regulation_mode
        state.max_schema_retries = self.data.max_schema_retries
        state.max_turns = self.data.max_turns
        state.max_tool_calls = self.data.max_tool_calls
        state.tool_calls_used = 0
        state.submitted_via_tool = False
        state.terminated = False
        state.truncated = False
        state.verification_summary = None

    @vf.stop
    def episode_terminated(self, trace: vf.Trace) -> bool:
        """Stop the rollout immediately once submit_audit finishes or a tool-call budget truncates."""
        return bool(trace.state.terminated)

    @vf.stop
    def max_turns_reached(self, trace: vf.Trace) -> bool:
        """Stop the rollout once real assistant turns reach max_turns (matching MultiTurnHarness)."""
        num_turns = int(getattr(trace, "num_turns", 0) or 0)
        return num_turns >= int(self.data.max_turns)

    def _ensure_scored(self, trace: vf.Trace) -> dict[str, Any]:
        num_turns = int(getattr(trace, "num_turns", 0) or 0)
        if trace.state.verification_summary is not None:
            summary = dict(trace.state.verification_summary)
            if summary.get("turn_penalty_applied") is False and "outcome_reward" in summary:
                excess_turns = max(0, num_turns - int(self.data.optimal_turns))
                base_pen = float(summary.get("base_trajectory_penalty", 0.0))
                total_pen = round(base_pen + EXCESS_TURN_PENALTY * excess_turns, 4)
                outcome_rew = float(summary["outcome_reward"])
                summary["trajectory_penalty"] = total_pen
                summary["turns_used"] = num_turns
                summary["reward"] = round(max(-1.0, min(1.0, outcome_rew - total_pen)), 4)
                summary["turn_penalty_applied"] = True
                trace.state.verification_summary = summary
            trace.info["cosmreg_turns_used"] = num_turns
            trace.info["cosmreg_trajectory_penalty"] = float(
                summary.get("trajectory_penalty", summary.get("base_trajectory_penalty", 0.0))
            )
            if "outcome_reward" in summary:
                trace.info["cosmreg_outcome_reward"] = float(summary["outcome_reward"])
            return summary

        # Fallback: if the model replied with raw ComplianceAuditOutput JSON instead of calling
        # submit_audit, grade it deterministically against a freshly constructed episode verifier.
        last_text = _extract_last_assistant_text(trace)
        if last_text:
            env, _, _, _ = build_episode_env(self.data)
            _, _, done, trunc, info = env.step(last_text)
            trace.state.terminated = bool(done)
            trace.state.truncated = bool(trunc)
            if "verification" in info:
                summary = CosmRegVerifiersRubric.score_verification(info["verification"])
                trace.state.verification_summary = summary
                return summary

        summary = CosmRegVerifiersRubric.score_verification(None)
        trace.state.verification_summary = summary
        return summary

    @vf.reward(weight=1.0)
    async def compliance_reward(self, trace: vf.Trace) -> float:
        """Deterministic compliance reward in [-1.0, +1.0]."""
        summary = self._ensure_scored(trace)
        trace.info["cosmreg_failure_tags"] = list(summary.get("failure_tags", []))
        return float(summary["reward"])

    @vf.metric
    async def compliance_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """Fine-grained deterministic audit sub-scores for telemetry and ablation analysis."""
        summary = self._ensure_scored(trace)
        return {
            "passed": 1.0 if summary.get("passed") else 0.0,
            "safety_recall": float(summary.get("safety_recall", 0.0)),
            "precision": float(summary.get("precision", 0.0)),
            "math_accuracy": float(summary.get("math_accuracy", 0.0)),
            "citation_accuracy": float(summary.get("citation_accuracy", 0.0)),
            "market_verdict_accuracy": float(summary.get("market_verdict_accuracy", 0.0)),
            "schema_retries": float(summary.get("schema_retries", 0)),
            "tool_calls_used": float(trace.state.tool_calls_used),
        }

    async def validate(self, trace: vf.Trace) -> bool:
        """Model-free gold check: run the deterministic oracle_tool_agent and confirm reward == +1.0."""
        env, _, _, scenario = build_episode_env(self.data)
        harness = MultiTurnHarness(provider="mock", model="oracle_tool_agent")
        record = harness.run_episode(env, scenario.scenario_id)
        v = record["verification"]
        ss = v["sub_scores"]
        tm = record.get("trajectory_metrics") or {}
        summary = {
            "reward": float(v["reward"]),
            "passed": bool(v["passed"]),
            "safety_recall": float(ss["safety_recall"]),
            "precision": float(ss["precision"]),
            "math_accuracy": float(ss["math_accuracy"]) if ss["math_accuracy"] is not None else 1.0,
            "citation_accuracy": float(ss["citation_accuracy"]),
            "market_verdict_accuracy": float(ss["market_verdict_accuracy"]),
            "schema_retries": int(tm.get("schema_retries", 0)),
            "failure_tags": list(v["failure_tags"]),
        }
        trace.state.tool_calls_used = len(record.get("tool_history", []))
        trace.state.submitted_via_tool = True
        trace.state.terminated = True
        trace.state.verification_summary = summary
        await self.score(trace)
        return bool(trace.reward >= 1.0 and trace.metrics.get("passed") == 1.0)


class CosmRegTaskset(vf.Taskset[CosmRegTask, CosmRegTasksetConfig]):
    """Native verifiers.v1 taskset for deterministic CosmReg-Gym multi-turn regulatory audits."""

    def _task_from_scenario(
        self,
        scenario: Scenario,
        *,
        seed: int | None,
        archetype: str | None,
        ood_family: str | None,
        max_turns: int,
        max_tool_calls: int,
        rule_engine: RuleEngine,
    ) -> CosmRegTask:
        data = CosmRegTaskData(
            id=scenario.scenario_id,
            name=f"{scenario.scenario_id}: {scenario.title}",
            description=scenario.title,
            suite=self.config.suite,
            seed=seed,
            scenario_id=scenario.scenario_id,
            split=self.config.split,
            difficulty=self.config.difficulty,
            regulation_mode=self.config.regulation_mode,
            max_schema_retries=self.config.max_schema_retries,
            archetype=archetype,
            ood_family=ood_family,
            expected_verdict=scenario.expected_summary.overall_verdict.value,
            expected_rule_ids=list(scenario.expected_summary.expected_rule_ids),
            optimal_turns=scenario.optimal_turns,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
        )
        _, sys_prompt, user_prompt, _ = build_episode_env(data, rule_engine=rule_engine)
        hydrated = data.model_copy(
            update={
                "system_prompt": sys_prompt,
                "prompt": user_prompt,
            }
        )
        return CosmRegTask(hydrated, self.config.task)

    def load(self) -> Iterator[CosmRegTask]:
        rule_engine = RuleEngine()
        default_turns, default_calls = default_budgets(
            self.config.suite, self.config.difficulty
        )
        max_turns = self.config.max_turns or default_turns
        max_tool_calls = self.config.max_tool_calls or default_calls

        if self.config.suite == "procedural":
            generator = CosmRegScenarioGenerator(
                rule_engine=rule_engine,
                default_difficulty=self.config.difficulty,
                default_split=self.config.split,
            )
            for idx in range(
                self.config.start_index, self.config.start_index + self.config.num_examples
            ):
                seed = SplitManager.resolve_seed(self.config.split, idx)
                scenario, plan = generator.generate_with_plan(
                    seed,
                    difficulty=self.config.difficulty,
                    split=self.config.split,
                )
                yield self._task_from_scenario(
                    scenario,
                    seed=seed,
                    archetype=plan.archetype,
                    ood_family=plan.ood_family,
                    max_turns=max_turns,
                    max_tool_calls=max_tool_calls,
                    rule_engine=rule_engine,
                )
            return

        if self.config.suite == "v0_1_public":
            scenarios = load_v0_1_public_scenarios(rule_engine=rule_engine)
        elif self.config.suite == "gate2_5":
            scenarios = load_gate2_5_scenarios()
        elif self.config.suite == "gate2":
            scenarios = load_gate2_scenarios()
        else:
            raise ValueError(f"Unsupported CosmReg suite: {self.config.suite!r}")

        for scenario in scenarios:
            yield self._task_from_scenario(
                scenario,
                seed=None,
                archetype=None,
                ood_family=None,
                max_turns=max_turns,
                max_tool_calls=max_tool_calls,
                rule_engine=rule_engine,
            )


def load_environment(
    *,
    suite: SuiteName = "procedural",
    split: SplitName = "train",
    difficulty: GeneratorDifficulty = "small_rl",
    regulation_mode: RegulationMode = "raw_statute",
    max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
    num_examples: int = 100,
    start_index: int = 0,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
) -> CosmRegTaskset:
    """Convenience Python entrypoint returning a configured native verifiers.v1 ``CosmRegTaskset``."""
    config = CosmRegTasksetConfig(
        suite=suite,
        split=split,
        difficulty=difficulty,
        regulation_mode=regulation_mode,
        max_schema_retries=max_schema_retries,
        num_examples=num_examples,
        start_index=start_index,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
    )
    return CosmRegTaskset(config)
