"""Per-rollout MCP toolset for CosmReg-Gym (native verifiers.v1).

Each rollout runs an isolated ``CosmRegEnv`` + ``QMSWorkspace`` instance initialized from
``CosmRegTaskData`` via ``setup_task``, ensuring zero cross-rollout state leakage under
concurrent evaluation or GRPO/RLVR training.
"""

from __future__ import annotations

import json
from typing import Any, Literal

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
    """Per-task MCP server exposing CosmReg-Gym's unified 6-tool regulatory QMS action space."""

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

    @vf.tool
    def list_qms_documents(
        self,
        folder: str | None = None,
        sku: str | None = None,
        query: str | None = None,
    ) -> str:
        """List QMS repository document metadata filtered by optional folder, sku, or query."""
        args = {
            k: v
            for k, v in {"folder": folder, "sku": sku, "query": query}.items()
            if v is not None
        }
        return self._dispatch("list_qms_documents", args)

    @vf.tool
    def read_document(self, doc_id: str) -> str:
        """Read full raw text content of a single QMS document by exact doc_id."""
        return self._dispatch("read_document", {"doc_id": doc_id})

    @vf.tool
    def search_qms_text(self, query: str, folder: str | None = None) -> str:
        """Full-text search across QMS document titles, lot numbers, material codes, and bodies."""
        args: dict[str, Any] = {"query": query}
        if folder is not None:
            args["folder"] = folder
        return self._dispatch("search_qms_text", args)

    @vf.tool
    def search_supplier_catalog(self, query: str) -> str:
        """Search raw-material supplier specification catalog by trade name, code, INCI, or CAS."""
        return self._dispatch("search_supplier_catalog", {"query": query})

    @vf.tool
    def lookup_regulation(self, jurisdiction: str, query: str) -> str:
        """Look up statutory EU 1223/2009 or US FDA/MoCRA/OTC rules for a substance or regime."""
        return self._dispatch(
            "lookup_regulation",
            {"jurisdiction": jurisdiction, "query": query},
        )

    @vf.tool
    def submit_audit(
        self,
        overall_verdict: str,
        market_verdicts: dict[str, str],
        violations: list[dict[str, Any]] | None = None,
        claim_audits: list[dict[str, Any]] | None = None,
        resolved_concentrations_pct: dict[str, float] | None = None,
        missing_blocking_documents: list[dict[str, Any]] | None = None,
    ) -> str:
        """Submit the final structured compliance audit as flat top-level arguments (scenario_id is injected automatically)."""
        args: dict[str, Any] = {
            "overall_verdict": overall_verdict,
            "market_verdicts": market_verdicts,
            "violations": violations if violations is not None else [],
            "claim_audits": claim_audits if claim_audits is not None else [],
            "resolved_concentrations_pct": (
                resolved_concentrations_pct if resolved_concentrations_pct is not None else {}
            ),
            "missing_blocking_documents": (
                missing_blocking_documents if missing_blocking_documents is not None else []
            ),
        }
        return self._dispatch("submit_audit", args)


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
