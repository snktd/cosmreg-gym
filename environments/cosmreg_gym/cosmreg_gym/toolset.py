"""Per-rollout MCP toolset for CosmReg-Gym (native verifiers.v1).

Each rollout runs an isolated ``CosmRegEnv`` + ``QMSWorkspace`` instance initialized from
``CosmRegTaskData`` via ``setup_task``, ensuring zero cross-rollout state leakage under
concurrent evaluation or GRPO/RLVR training.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal, cast

import verifiers.v1 as vf
from pydantic import Field

from cosmreg.env import DEFAULT_MAX_SCHEMA_RETRIES, CosmRegEnv
from cosmreg.generator.config import GeneratorDifficulty, SplitName, get_difficulty_preset
from cosmreg.harness import load_v0_1_public_scenarios
from cosmreg.rl.verifiers_adapter import CosmRegTaskset as CoreCosmRegTaskset
from cosmreg.rl.verifiers_adapter import CosmRegVerifiersRubric
from cosmreg.rules.engine import RuleEngine
from cosmreg.scenarios import load_gate2_5_scenarios, load_gate2_scenarios
from cosmreg.schemas import RegulationMode, Scenario

if TYPE_CHECKING:
    from mcp.server.mcpserver import Context, MCPServer
    from mcp.types import CallToolResult, Tool

SuiteName = Literal["procedural", "v0_1_public", "gate2_5", "gate2"]


class CosmRegTaskData(vf.TaskData):
    """Frozen wire data reproducing one deterministic CosmReg-Gym episode."""

    suite: SuiteName = "procedural"
    seed: int | None = None
    scenario_id: str = ""
    split: SplitName = "train"
    difficulty: GeneratorDifficulty = "small_rl"
    regulation_mode: RegulationMode = "raw_statute"
    max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES
    archetype: str | None = None
    ood_family: str | None = None
    expected_verdict: str = "PASS"
    expected_rule_ids: list[str] = Field(default_factory=list)
    optimal_turns: int = 5
    max_turns: int = 15
    max_tool_calls: int = 35


class CosmRegState(vf.State):
    """Per-rollout serializable state synchronized between CosmRegTask and CosmRegToolset."""

    suite: SuiteName = "procedural"
    seed: int | None = None
    scenario_id: str = ""
    split: SplitName = "train"
    difficulty: GeneratorDifficulty = "small_rl"
    regulation_mode: RegulationMode = "raw_statute"
    max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES
    max_turns: int = 15
    max_tool_calls: int = 35
    tool_calls_used: int = 0
    submitted_via_tool: bool = False
    terminated: bool = False
    truncated: bool = False
    verification_summary: dict[str, Any] | None = None


def build_episode_env(
    data: CosmRegTaskData,
    *,
    rule_engine: RuleEngine | None = None,
) -> tuple[CosmRegEnv, str, str, Scenario]:
    """Build an isolated ``CosmRegEnv`` + ``QMSWorkspace`` for one ``CosmRegTaskData``."""
    engine = rule_engine or RuleEngine()
    if data.suite == "procedural":
        if data.seed is None:
            raise ValueError("Procedural CosmRegTaskData requires a non-null integer seed.")
        core = CoreCosmRegTaskset(
            split=data.split,
            difficulty=data.difficulty,
            rule_engine=engine,
            max_turns=data.max_turns,
            max_tool_calls=data.max_tool_calls,
            regulation_mode=data.regulation_mode,
            max_schema_retries=data.max_schema_retries,
        )
        rollout = core.setup_episode_state(
            data.seed,
            split=data.split,
            difficulty=data.difficulty,
        )
        return rollout.env, rollout.system_prompt, rollout.user_prompt, rollout.scenario

    if data.suite == "v0_1_public":
        scenarios = load_v0_1_public_scenarios(rule_engine=engine)
        enable_text_search = True
    elif data.suite == "gate2_5":
        scenarios = load_gate2_5_scenarios()
        enable_text_search = True
    elif data.suite == "gate2":
        scenarios = load_gate2_scenarios()
        enable_text_search = False
    else:
        raise ValueError(f"Unsupported CosmReg suite: {data.suite!r}")

    by_id = {s.scenario_id: s for s in scenarios}
    if data.scenario_id not in by_id:
        raise KeyError(
            f"Scenario {data.scenario_id!r} not found in CosmReg suite {data.suite!r}."
        )
    scenario = by_id[data.scenario_id]
    ws_diff = (
        "hard"
        if (data.suite == "gate2_5" or scenario.scenario_id.startswith("G25-"))
        else "auto"
    )
    env = CosmRegEnv(
        scenarios=[scenario],
        rule_engine=engine,
        gate2_mode=True,
        enable_text_search=enable_text_search,
        workspace_difficulty=ws_diff,
        regulation_mode=data.regulation_mode,
        max_turns=data.max_turns,
        max_tool_calls=data.max_tool_calls,
        max_schema_retries=data.max_schema_retries,
    )
    obs, _ = env.reset(scenario_id=scenario.scenario_id)
    return env, obs.system_prompt, obs.user_prompt, scenario


class CosmRegToolset(vf.Toolset[vf.ToolsetConfig, CosmRegState]):
    """Per-task MCP server exposing CosmReg-Gym's canonical QMS tool schemas & dispatch."""

    TOOL_PREFIX = None

    def __init__(self, config: vf.ToolsetConfig) -> None:
        super().__init__(config)
        self._env: CosmRegEnv | None = None
        self._call_counter: int = 0
        self._truncated: bool = False
        self._submitted_via_tool: bool = False
        self._verification_summary: dict[str, Any] | None = None

    async def setup_task(self, task: CosmRegTaskData) -> None:
        self._env, _, _, _ = build_episode_env(task)
        # MCP invokes one tool call per request (parallel tool calls in a single assistant
        # turn arrive as separate _dispatch calls). Enforce max_tool_calls here, while real
        # assistant turn limits and excess_turn_penalty are enforced in CosmRegTask using
        # trace.num_turns for exact parity with MultiTurnHarness / CosmRegEnv.
        self._env.max_turns = max(int(task.max_turns), int(task.max_tool_calls) + 5)
        self._env.excess_turn_penalty = 0.0
        self._call_counter = 0
        self._truncated = False
        self._submitted_via_tool = False
        self._verification_summary = None

    def _ensure_env(self) -> CosmRegEnv:
        if self._env is None:
            raise RuntimeError("CosmRegToolset has not been initialized via setup_task().")
        return self._env

    def _sync_state(self) -> None:
        env = self._ensure_env()
        self.state.tool_calls_used = self._call_counter
        self.state.terminated = bool(env._done)
        self.state.truncated = bool(self._truncated)
        self.state.submitted_via_tool = bool(self._submitted_via_tool)
        if self._verification_summary is not None:
            self.state.verification_summary = dict(self._verification_summary)

    def _dispatch(self, tool_name: str, arguments: dict[str, Any]) -> str:
        env = self._ensure_env()
        if env._done or self.state.terminated:
            self._sync_state()
            return json.dumps(
                {"error": "Episode already terminated; no further tool calls accepted."}
            )
        self._call_counter += 1
        _, _, _done, trunc, info = env.step_tool_calls(
            [
                {
                    "id": f"vf_{self._call_counter}",
                    "name": tool_name,
                    "arguments": arguments,
                }
            ]
        )
        self._truncated = bool(trunc)
        if "verification" in info:
            ver = info["verification"]
            summary = CosmRegVerifiersRubric.score_verification(ver)
            tm = getattr(ver, "trajectory_metrics", None)
            if tm is not None:
                summary["outcome_reward"] = float(tm.outcome_reward)
                summary["base_trajectory_penalty"] = float(tm.trajectory_penalty)
                summary["invalid_tool_calls"] = int(tm.invalid_tool_calls)
            summary["turn_penalty_applied"] = False
            self._verification_summary = summary
            if tool_name == "submit_audit":
                self._submitted_via_tool = True
        self._sync_state()
        results = info.get("tool_results") or []
        if results:
            return json.dumps(results[0]["result"])
        return json.dumps({"error": "Episode truncated before tool execution."})

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return canonical tool definitions directly from the active CosmRegEnv."""
        return self._ensure_env().get_tool_definitions()

    def register(self, mcp: MCPServer) -> None:
        """Bind dynamic MCP list_tools/call_tool handlers preserving full CosmRegEnv schemas."""
        # MCPServer protocol handlers invoke list_tools/call_tool directly, matching
        # verifiers.v1's NeMoGymToolset pattern so full submit_audit JSON schemas (violation
        # fields, enums, descriptions) match SFT and MultiTurnHarness eval verbatim.
        server = cast(Any, mcp)
        server.list_tools = self._with_state(self.list_tools)
        server.call_tool = self._with_state(self.call_tool)

    async def list_tools(self) -> list[Tool]:
        from mcp.types import Tool

        return [
            Tool(
                name=spec["name"],
                description=spec.get("description") or None,
                input_schema=spec.get("parameters") or {},
            )
            for spec in self.get_tool_definitions()
        ]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        context: Context | None = None,
    ) -> CallToolResult:
        from mcp.types import CallToolResult, TextContent

        del context
        payload = dict(arguments) if isinstance(arguments, dict) else {}
        text = self._dispatch(name, payload)
        return CallToolResult(
            content=[TextContent(type="text", text=text)],
            is_error=False,
        )


def default_budgets(
    suite: SuiteName,
    difficulty: GeneratorDifficulty,
) -> tuple[int, int]:
    """Return canonical ``(max_turns, max_tool_calls)`` budgets for a suite/difficulty."""
    if suite == "procedural":
        preset = get_difficulty_preset(difficulty)
        return preset.max_turns, preset.max_tool_calls
    if suite in {"v0_1_public", "gate2_5"}:
        return 22, 45
    return 15, 30


if __name__ == "__main__":
    CosmRegToolset.run()
