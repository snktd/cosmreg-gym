"""Concurrency-safe per-rollout RL taskset & Prime Intellect verifiers StatefulToolEnv adapter.

Design invariants:
- ZERO mandatory ML training dependencies in ``pyproject.toml`` (``verifiers`` is lazy-imported).
- NEVER wraps a single shared ``CosmRegEnv`` in stateless ``vf.ToolEnv`` (which corrupts state
  under concurrent rollouts). Every rollout allocates an isolated ``EpisodeRolloutState`` keyed
  by ``(seed, split, difficulty)`` with its own ``CosmRegEnv`` and ``QMSWorkspace``.
- Targets ``vf.StatefulToolEnv`` (``setup_state`` + ``update_tool_args``) when ``verifiers`` is
  installed, while exposing the pure-Python ``verifiers.v1``-ready ``CosmRegTaskset`` directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from cosmreg.env import DEFAULT_MAX_SCHEMA_RETRIES, CosmRegEnv
from cosmreg.generator.config import GeneratorDifficulty, SplitName, get_difficulty_preset
from cosmreg.generator.engine import CosmRegScenarioGenerator
from cosmreg.generator.splits import EpisodePlan, SplitManager
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import RegulationMode, Scenario, VerificationResult


@dataclass
class EpisodeRolloutState:
    """Isolated per-rollout container holding one episode's CosmRegEnv & QMSWorkspace."""

    seed: int
    split: SplitName
    difficulty: GeneratorDifficulty
    scenario: Scenario
    plan: EpisodePlan
    env: CosmRegEnv
    system_prompt: str
    user_prompt: str
    done: bool = False
    truncated: bool = False
    terminal_verification: VerificationResult | None = None
    call_counter: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


class CosmRegVerifiersRubric:
    """Pure-Python reward & sub-score rubric functions compatible with verifiers & RLVR harnesses."""

    @staticmethod
    def score_verification(verification: VerificationResult | None) -> dict[str, Any]:
        if verification is None:
            return {
                "reward": -1.0,
                "passed": False,
                "safety_recall": 0.0,
                "precision": 0.0,
                "math_accuracy": 0.0,
                "citation_accuracy": 0.0,
                "market_verdict_accuracy": 0.0,
                "schema_retries": 0,
                "failure_tags": ["max_turns_exceeded"],
            }
        ss = verification.sub_scores
        tm = verification.trajectory_metrics
        return {
            "reward": verification.reward,
            "passed": verification.passed,
            "safety_recall": ss.safety_recall,
            "precision": ss.precision,
            "math_accuracy": ss.math_accuracy if ss.math_accuracy is not None else 1.0,
            "citation_accuracy": ss.citation_accuracy,
            "market_verdict_accuracy": ss.market_verdict_accuracy,
            "schema_retries": tm.schema_retries if tm is not None else 0,
            "failure_tags": [t.value for t in verification.failure_tags],
        }

    @classmethod
    def outcome_reward(cls, state: dict[str, Any] | EpisodeRolloutState, **_: Any) -> float:
        rollout = state if isinstance(state, EpisodeRolloutState) else state.get("cosmreg_rollout")
        if not isinstance(rollout, EpisodeRolloutState):
            return -1.0
        return float(cls.score_verification(rollout.terminal_verification)["reward"])

    @classmethod
    def safety_recall_metric(cls, state: dict[str, Any] | EpisodeRolloutState, **_: Any) -> float:
        rollout = state if isinstance(state, EpisodeRolloutState) else state.get("cosmreg_rollout")
        if not isinstance(rollout, EpisodeRolloutState):
            return 0.0
        return float(cls.score_verification(rollout.terminal_verification)["safety_recall"])

    @classmethod
    def math_accuracy_metric(cls, state: dict[str, Any] | EpisodeRolloutState, **_: Any) -> float:
        rollout = state if isinstance(state, EpisodeRolloutState) else state.get("cosmreg_rollout")
        if not isinstance(rollout, EpisodeRolloutState):
            return 0.0
        return float(cls.score_verification(rollout.terminal_verification)["math_accuracy"])

    @classmethod
    def tool_efficiency_metric(cls, state: dict[str, Any] | EpisodeRolloutState, **_: Any) -> float:
        rollout = state if isinstance(state, EpisodeRolloutState) else state.get("cosmreg_rollout")
        if not isinstance(rollout, EpisodeRolloutState) or rollout.terminal_verification is None:
            return 0.0
        tm = rollout.terminal_verification.trajectory_metrics
        if tm is None or tm.max_turns <= 0:
            return 0.0
        return round(max(0.0, 1.0 - max(0, tm.turns_used - tm.optimal_turns) / tm.max_turns), 4)


class CosmRegTaskset:
    """``verifiers.v1``-ready, concurrency-safe per-rollout taskset interface (zero ML deps)."""

    def __init__(
        self,
        *,
        split: SplitName = "train",
        difficulty: GeneratorDifficulty = "small_rl",
        rule_engine: RuleEngine | None = None,
        max_turns: int | None = None,
        max_tool_calls: int | None = None,
        regulation_mode: RegulationMode = "raw_statute",
        max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
    ) -> None:
        self.split: SplitName = split
        self.difficulty: GeneratorDifficulty = difficulty
        self.preset = get_difficulty_preset(difficulty)
        self.rule_engine = rule_engine or RuleEngine()
        self.max_turns = max_turns if max_turns is not None else self.preset.max_turns
        self.max_tool_calls = (
            max_tool_calls if max_tool_calls is not None else self.preset.max_tool_calls
        )
        self.regulation_mode: RegulationMode = regulation_mode
        self.max_schema_retries: int = max(0, max_schema_retries)
        self.generator = CosmRegScenarioGenerator(
            rule_engine=self.rule_engine,
            default_difficulty=difficulty,
            default_split=split,
        )

    def setup_episode_state(
        self,
        seed: int,
        *,
        split: SplitName | None = None,
        difficulty: GeneratorDifficulty | None = None,
    ) -> EpisodeRolloutState:
        """Instantiate an isolated ``CosmRegEnv`` + ``QMSWorkspace`` dedicated to one rollout."""
        eff_split = split or self.split
        eff_diff = difficulty or self.difficulty
        preset = get_difficulty_preset(eff_diff)
        scenario, plan = self.generator.generate_with_plan(
            seed, difficulty=eff_diff, split=eff_split
        )
        env = CosmRegEnv(
            scenarios=[scenario],
            rule_engine=self.rule_engine,
            gate2_mode=True,
            enable_text_search=preset.enable_text_search,
            workspace_difficulty="auto",
            regulation_mode=self.regulation_mode,
            max_turns=self.max_turns if eff_diff == self.difficulty else preset.max_turns,
            max_tool_calls=(
                self.max_tool_calls if eff_diff == self.difficulty else preset.max_tool_calls
            ),
            max_schema_retries=self.max_schema_retries,
        )
        obs, _ = env.reset(scenario_id=scenario.scenario_id)
        return EpisodeRolloutState(
            seed=seed,
            split=eff_split,
            difficulty=eff_diff,
            scenario=scenario,
            plan=plan,
            env=env,
            system_prompt=obs.system_prompt,
            user_prompt=obs.user_prompt,
        )

    def build_rl_records(
        self,
        count: int,
        *,
        start_index: int = 0,
    ) -> list[dict[str, Any]]:
        """Build deterministic RL dataset rows compatible with ``verifiers`` / ``verl`` / ``TRL``."""
        records: list[dict[str, Any]] = []
        for idx in range(start_index, start_index + count):
            seed = SplitManager.resolve_seed(self.split, idx)
            rollout = self.setup_episode_state(seed)
            records.append(
                {
                    "task": "cosmreg-gym",
                    "prompt": [
                        {"role": "system", "content": rollout.system_prompt},
                        {"role": "user", "content": rollout.user_prompt},
                    ],
                    "answer": rollout.scenario.expected_summary.overall_verdict.value,
                    "info": {
                        "seed": seed,
                        "split": self.split,
                        "difficulty": self.difficulty,
                        "regulation_mode": self.regulation_mode,
                        "max_schema_retries": self.max_schema_retries,
                        "scenario_id": rollout.scenario.scenario_id,
                        "archetype": rollout.plan.archetype,
                        "ood_family": rollout.plan.ood_family,
                        "expected_verdict": rollout.scenario.expected_summary.overall_verdict.value,
                        "expected_rule_ids": list(
                            rollout.scenario.expected_summary.expected_rule_ids
                        ),
                        "optimal_turns": rollout.scenario.optimal_turns,
                        "max_turns": self.max_turns,
                        "max_tool_calls": self.max_tool_calls,
                    },
                }
            )
        return records

    @staticmethod
    def get_tool_definitions(rollout: EpisodeRolloutState) -> list[dict[str, Any]]:
        """Return the unified 6-tool provider-neutral schema list for this rollout."""
        return rollout.env.get_tool_definitions()

    @staticmethod
    def call_tool(
        rollout: EpisodeRolloutState,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:
        """Dispatch a single tool call strictly inside ``rollout.env`` (concurrency-safe)."""
        if rollout.done:
            return {"error": "Episode already terminated; no further tool calls accepted."}
        rollout.call_counter += 1
        _, _, done, trunc, info = rollout.env.step_tool_calls(
            [
                {
                    "id": f"vf_{rollout.call_counter}",
                    "name": tool_name,
                    "arguments": arguments,
                }
            ]
        )
        rollout.done = done
        rollout.truncated = trunc
        if "verification" in info:
            rollout.terminal_verification = info["verification"]
        results = info.get("tool_results") or []
        if results:
            return dict(results[0]["result"])
        return {"error": "Episode truncated before tool execution."}

    @staticmethod
    def score_rollout(
        rollout: EpisodeRolloutState,
        audit_payload: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Compute deterministic reward, pass flag, sub-scores, and failure tags for a rollout."""
        if rollout.terminal_verification is None and audit_payload is not None and not rollout.done:
            _, _, done, trunc, info = rollout.env.step(audit_payload)
            rollout.done = done
            rollout.truncated = trunc
            if "verification" in info:
                rollout.terminal_verification = info["verification"]
        return CosmRegVerifiersRubric.score_verification(rollout.terminal_verification)


def build_verifiers_env(
    *,
    split: SplitName = "train",
    difficulty: GeneratorDifficulty = "small_rl",
    num_examples: int = 100,
    start_index: int = 0,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    regulation_mode: RegulationMode = "raw_statute",
    max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
) -> Any:
    """Build a concurrency-safe Prime Intellect ``verifiers.StatefulToolEnv`` (lazy import).

    Each rollout initializes its own isolated ``EpisodeRolloutState`` inside ``setup_state``
    and injects it per call via ``update_tool_args``, ensuring zero cross-rollout state leakage.
    """
    try:
        import verifiers as vf  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Optional dependency 'verifiers' is not installed. Install it in your RL training "
            "environment (e.g. `pip install verifiers`) to use `build_verifiers_env`, or use "
            "the zero-dependency `CosmRegTaskset` directly."
        ) from exc

    if not hasattr(vf, "StatefulToolEnv"):
        raise ImportError(
            "Installed 'verifiers' version does not expose `StatefulToolEnv` required for "
            "per-rollout QMS workspace isolation. Upgrade `verifiers` or use `CosmRegTaskset`."
        )

    taskset = CosmRegTaskset(
        split=split,
        difficulty=difficulty,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        regulation_mode=regulation_mode,
        max_schema_retries=max_schema_retries,
    )
    records = taskset.build_rl_records(num_examples, start_index=start_index)

    def list_qms_documents(
        folder: str | None = None,
        sku: str | None = None,
        query: str | None = None,
        _rollout_state: EpisodeRolloutState | None = None,
    ) -> str:
        """List QMS repository document metadata filtered by optional folder, sku, or query."""
        assert _rollout_state is not None
        args = {k: v for k, v in {"folder": folder, "sku": sku, "query": query}.items() if v is not None}
        return json.dumps(taskset.call_tool(_rollout_state, "list_qms_documents", args))

    def read_document(
        doc_id: str,
        _rollout_state: EpisodeRolloutState | None = None,
    ) -> str:
        """Read full raw text content of a single QMS document by exact doc_id."""
        assert _rollout_state is not None
        return json.dumps(taskset.call_tool(_rollout_state, "read_document", {"doc_id": doc_id}))

    def search_qms_text(
        query: str,
        folder: str | None = None,
        _rollout_state: EpisodeRolloutState | None = None,
    ) -> str:
        """Full-text search across QMS document titles, lot numbers, material codes, and bodies."""
        assert _rollout_state is not None
        args: dict[str, Any] = {"query": query}
        if folder is not None:
            args["folder"] = folder
        return json.dumps(taskset.call_tool(_rollout_state, "search_qms_text", args))

    def search_supplier_catalog(
        query: str,
        _rollout_state: EpisodeRolloutState | None = None,
    ) -> str:
        """Search raw-material supplier specification catalog by trade name, code, INCI, or CAS."""
        assert _rollout_state is not None
        return json.dumps(
            taskset.call_tool(_rollout_state, "search_supplier_catalog", {"query": query})
        )

    def lookup_regulation(
        jurisdiction: str,
        query: str,
        _rollout_state: EpisodeRolloutState | None = None,
    ) -> str:
        """Look up statutory EU 1223/2009 or US FDA/MoCRA/OTC rules for a substance or regime."""
        assert _rollout_state is not None
        return json.dumps(
            taskset.call_tool(
                _rollout_state,
                "lookup_regulation",
                {"jurisdiction": jurisdiction, "query": query},
            )
        )

    def submit_audit(
        overall_verdict: str,
        market_verdicts: dict[str, str],
        violations: list[dict[str, Any]] | None = None,
        claim_audits: list[dict[str, Any]] | None = None,
        resolved_concentrations_pct: dict[str, float] | None = None,
        missing_blocking_documents: list[dict[str, Any]] | None = None,
        _rollout_state: EpisodeRolloutState | None = None,
    ) -> str:
        """Submit the final structured compliance audit as flat top-level arguments (scenario_id is injected automatically)."""
        assert _rollout_state is not None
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
        return json.dumps(taskset.call_tool(_rollout_state, "submit_audit", args))

    class CosmRegStatefulToolEnv(vf.StatefulToolEnv):  # type: ignore[misc]
        def __init__(self) -> None:
            rubric = vf.Rubric(
                funcs=[
                    CosmRegVerifiersRubric.outcome_reward,
                    CosmRegVerifiersRubric.safety_recall_metric,
                    CosmRegVerifiersRubric.math_accuracy_metric,
                    CosmRegVerifiersRubric.tool_efficiency_metric,
                ],
                weights=[1.0, 0.0, 0.0, 0.0],
            )
            super().__init__(
                dataset=records,
                rubric=rubric,
                max_turns=taskset.max_turns,
            )
            for fn in (
                list_qms_documents,
                read_document,
                search_qms_text,
                search_supplier_catalog,
                lookup_regulation,
                submit_audit,
            ):
                self.add_tool(fn, args_to_skip=["_rollout_state"])

        async def setup_state(self, state: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
            info = state.get("info", {})
            state["cosmreg_rollout"] = taskset.setup_episode_state(
                seed=int(info["seed"]),
                split=info.get("split", split),
                difficulty=info.get("difficulty", difficulty),
            )
            return state

        def update_tool_args(
            self,
            tool_name: str,
            tool_args: dict[str, Any],
            messages: Any,
            state: dict[str, Any],
            **kwargs: Any,
        ) -> dict[str, Any]:
            updated = dict(tool_args)
            updated["_rollout_state"] = state["cosmreg_rollout"]
            return updated

    return CosmRegStatefulToolEnv()
