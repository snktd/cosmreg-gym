"""Gymnasium-compatible and Prime Intellect verifiers-friendly RL environment contract."""

from __future__ import annotations

import json
import random
from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel, Field, ValidationError

from cosmreg.rules.engine import RuleEngine
from cosmreg.sandbox.tools import BaseGate2Tool, build_gate2_tools
from cosmreg.sandbox.workspace import QMSWorkspace, WorkspaceDifficulty
from cosmreg.scenarios import (
    load_gate2_5_scenarios,
    load_gate2_scenarios,
    load_scenarios,
    render_gate2_prompt,
    render_scenario_prompt,
)
from cosmreg.schemas import (
    ComplianceAuditOutput,
    FailureTag,
    RegulationMode,
    Scenario,
    SubScores,
    TrajectoryMetrics,
    VerificationResult,
)
from cosmreg.verifier import DeterministicVerifier

DEFAULT_GATE2_MAX_TURNS = 18
DEFAULT_GATE2_MAX_TOOL_CALLS = 30
DEFAULT_GATE2_5_MAX_TURNS = 22
DEFAULT_GATE2_5_MAX_TOOL_CALLS = 45
DEFAULT_MAX_SCHEMA_RETRIES = 1
INVALID_TOOL_PENALTY = 0.10
EXCESS_TURN_PENALTY = 0.03
SCHEMA_RETRY_PENALTY = 0.10


@runtime_checkable
class SandboxTool(Protocol):
    """Gate 2 extension hook: stateful QMS / CosIng / COA lookup tool."""

    name: str
    description: str

    def call(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a deterministic sandbox tool call and return JSON-serializable output."""
        ...


@runtime_checkable
class ScenarioGenerator(Protocol):
    """Gate 3 extension hook: parameterized procedural scenario synthesizer for RL training."""

    def generate(
        self,
        seed: int,
        tier: int = 2,
        *,
        difficulty: str | None = None,
        split: str = "train",
    ) -> Scenario:
        """Deterministically synthesize a Scenario (messy docs + ResolvedProductState)."""
        ...


class ToolCallRecord(BaseModel):
    turn: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    is_invalid: bool = False
    call_id: str | None = None


class EnvObservation(BaseModel):
    scenario_id: str
    tier: int
    turn: int
    max_turns: int
    system_prompt: str
    user_prompt: str
    available_tools: list[str] = Field(default_factory=list)
    tool_history: list[ToolCallRecord] = Field(default_factory=list)


class CosmRegEnv:
    """RL-ready compliance verification environment with Gate 1, Gate 2, Gate 2.5 & Gate 3 support.

    - Gate 1 (default): Single-turn static compliance evaluation (`max_turns=1`).
    - Gate 2 (`CosmRegEnv.gate2(...)`): Per-episode isolated `QMSWorkspace` with 5 SandboxTools.
    - Gate 2.5 (`CosmRegEnv.gate2_5(...)`): 60-80 file lot-indexed `QMSWorkspace` with 6 SandboxTools
      (adds `search_qms_text`), `max_turns=22`, `max_tool_calls=45`.
    - Gate 3 hook: Pass `generator=ScenarioGenerator` + `workspace_difficulty='medium'|'hard'`
      to synthesize unlimited seeded multi-turn scenarios for RL post-training.
    """

    def __init__(
        self,
        *,
        scenarios: list[Scenario] | None = None,
        rule_engine: RuleEngine | None = None,
        open_book: bool = False,
        tools: dict[str, SandboxTool] | None = None,
        generator: ScenarioGenerator | None = None,
        max_turns: int = 1,
        gate2_mode: bool = False,
        enable_text_search: bool = False,
        workspace_difficulty: WorkspaceDifficulty = "auto",
        regulation_mode: RegulationMode = "raw_statute",
        max_tool_calls: int = DEFAULT_GATE2_MAX_TOOL_CALLS,
        max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
        invalid_tool_penalty: float = INVALID_TOOL_PENALTY,
        excess_turn_penalty: float = EXCESS_TURN_PENALTY,
        schema_retry_penalty: float = SCHEMA_RETRY_PENALTY,
    ) -> None:
        self.rule_engine = rule_engine or RuleEngine()
        self.verifier = DeterministicVerifier(self.rule_engine)
        self.open_book = open_book
        self.gate2_mode = gate2_mode
        self.enable_text_search = enable_text_search
        self.workspace_difficulty: WorkspaceDifficulty = workspace_difficulty
        self.regulation_mode: RegulationMode = regulation_mode
        self._static_tools: dict[str, SandboxTool] = dict(tools or {})
        self.tools: dict[str, SandboxTool] = dict(self._static_tools)
        self.generator = generator
        self.max_turns = max(1, max_turns)
        self.max_tool_calls = max(1, max_tool_calls)
        self.max_schema_retries = max(0, max_schema_retries)
        self.invalid_tool_penalty = invalid_tool_penalty
        self.excess_turn_penalty = excess_turn_penalty
        self.schema_retry_penalty = schema_retry_penalty

        if scenarios is not None:
            loaded = scenarios
        elif gate2_mode and workspace_difficulty == "hard":
            loaded = load_gate2_5_scenarios()
        elif gate2_mode:
            loaded = load_gate2_scenarios()
        else:
            loaded = load_scenarios()

        self._scenarios: list[Scenario] = list(loaded)
        self._scenarios_by_id: dict[str, Scenario] = {s.scenario_id: s for s in self._scenarios}

        self._cursor: int = 0
        self._current_scenario: Scenario | None = None
        self._current_workspace: QMSWorkspace | None = None
        self._current_obs: EnvObservation | None = None
        self._turn: int = 0
        self._done: bool = False
        self._total_tool_calls: int = 0
        self._invalid_tool_calls: int = 0
        self._text_only_turns: int = 0
        self._output_truncated_turns: int = 0
        self._last_output_truncated: bool = False
        self._schema_retries: int = 0
        self._docs_read: list[str] = []
        self._catalog_queries: int = 0
        self._regulation_lookups: int = 0

    @classmethod
    def gate2(
        cls,
        *,
        scenarios: list[Scenario] | None = None,
        rule_engine: RuleEngine | None = None,
        max_turns: int = DEFAULT_GATE2_MAX_TURNS,
        max_tool_calls: int = DEFAULT_GATE2_MAX_TOOL_CALLS,
        enable_text_search: bool = False,
        workspace_difficulty: WorkspaceDifficulty = "auto",
        regulation_mode: RegulationMode = "raw_statute",
        max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
    ) -> CosmRegEnv:
        """Factory wiring an isolated multi-turn Gate 2 QMS investigation environment."""
        return cls(
            scenarios=scenarios,
            rule_engine=rule_engine,
            gate2_mode=True,
            enable_text_search=enable_text_search,
            workspace_difficulty=workspace_difficulty,
            regulation_mode=regulation_mode,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            max_schema_retries=max_schema_retries,
        )

    @classmethod
    def gate2_5(
        cls,
        *,
        scenarios: list[Scenario] | None = None,
        rule_engine: RuleEngine | None = None,
        max_turns: int = DEFAULT_GATE2_5_MAX_TURNS,
        max_tool_calls: int = DEFAULT_GATE2_5_MAX_TOOL_CALLS,
        regulation_mode: RegulationMode = "raw_statute",
        max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
    ) -> CosmRegEnv:
        """Factory wiring an isolated Gate 2.5 lot-indexed QMS environment (6 tools, 60-80 files)."""
        return cls(
            scenarios=scenarios if scenarios is not None else load_gate2_5_scenarios(),
            rule_engine=rule_engine,
            gate2_mode=True,
            enable_text_search=True,
            workspace_difficulty="hard",
            regulation_mode=regulation_mode,
            max_turns=max_turns,
            max_tool_calls=max_tool_calls,
            max_schema_retries=max_schema_retries,
        )

    @classmethod
    def gate3(
        cls,
        *,
        difficulty: str = "small_rl",
        split: str = "train",
        rule_engine: RuleEngine | None = None,
        max_turns: int | None = None,
        max_tool_calls: int | None = None,
        regulation_mode: RegulationMode = "raw_statute",
        max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
    ) -> CosmRegEnv:
        """Factory wiring a seeded Gate 3 procedural RL environment (unified 6-tool action space)."""
        from cosmreg.generator.config import get_difficulty_preset
        from cosmreg.generator.engine import CosmRegScenarioGenerator

        preset = get_difficulty_preset(difficulty)
        engine = rule_engine or RuleEngine()
        generator = CosmRegScenarioGenerator(
            rule_engine=engine,
            default_difficulty=preset.name,
            default_split=split,  # type: ignore[arg-type]
        )
        return cls(
            scenarios=[],
            rule_engine=engine,
            generator=generator,
            gate2_mode=True,
            enable_text_search=preset.enable_text_search,
            workspace_difficulty="auto",
            regulation_mode=regulation_mode,
            max_turns=max_turns if max_turns is not None else preset.max_turns,
            max_tool_calls=max_tool_calls if max_tool_calls is not None else preset.max_tool_calls,
            max_schema_retries=max_schema_retries,
        )

    @property
    def scenario_ids(self) -> list[str]:
        return [s.scenario_id for s in self._scenarios]

    @property
    def current_scenario(self) -> Scenario | None:
        return self._current_scenario

    @property
    def current_workspace(self) -> QMSWorkspace | None:
        return self._current_workspace

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Return provider-neutral JSON Schema definitions for currently active tools."""
        defs: list[dict[str, Any]] = []
        for name in sorted(self.tools.keys()):
            tool = self.tools[name]
            params = (
                tool.parameters_schema
                if isinstance(tool, BaseGate2Tool)
                else {"type": "object", "properties": {}}
            )
            defs.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": params,
                }
            )
        return defs

    def reset(
        self,
        *,
        scenario_id: str | None = None,
        seed: int | None = None,
        tier: int = 2,
        difficulty: str | None = None,
        split: str | None = None,
    ) -> tuple[EnvObservation, dict[str, Any]]:
        """Reset environment to a specific static scenario or a Gate 3 generated scenario."""
        if scenario_id is not None:
            if scenario_id not in self._scenarios_by_id:
                raise KeyError(f"Unknown scenario_id: {scenario_id!r}")
            scenario = self._scenarios_by_id[scenario_id]
        elif self.generator is not None:
            effective_seed = seed if seed is not None else self._cursor
            self._cursor += 1
            gen_kwargs: dict[str, Any] = {}
            if difficulty is not None:
                gen_kwargs["difficulty"] = difficulty
            if split is not None:
                gen_kwargs["split"] = split
            if gen_kwargs:
                scenario = self.generator.generate(seed=effective_seed, tier=tier, **gen_kwargs)
            else:
                scenario = self.generator.generate(seed=effective_seed, tier=tier)
            self._scenarios_by_id[scenario.scenario_id] = scenario
        else:
            if not self._scenarios:
                raise RuntimeError("CosmRegEnv has no scenarios loaded and no generator configured")
            if seed is not None:
                rng = random.Random(seed)
                scenario = rng.choice(self._scenarios)
            else:
                scenario = self._scenarios[self._cursor % len(self._scenarios)]
                self._cursor += 1

        self._current_scenario = scenario
        self._turn = 0
        self._done = False
        self._total_tool_calls = 0
        self._invalid_tool_calls = 0
        self._text_only_turns = 0
        self._output_truncated_turns = 0
        self._last_output_truncated = False
        self._schema_retries = 0
        self._docs_read = []
        self._catalog_queries = 0
        self._regulation_lookups = 0

        if self.gate2_mode:
            ws = QMSWorkspace.from_scenario(
                scenario,
                self.rule_engine.store,
                difficulty=self.workspace_difficulty,
            )
            self._current_workspace = ws
            self.tools = dict(
                build_gate2_tools(
                    ws,
                    enable_text_search=self.enable_text_search,
                    regulation_mode=self.regulation_mode,
                )
            )
            sys_prompt, user_prompt = render_gate2_prompt(
                scenario, enable_text_search=self.enable_text_search
            )
        else:
            self._current_workspace = None
            self.tools = dict(self._static_tools)
            sys_prompt, user_prompt = render_scenario_prompt(
                scenario, self.rule_engine.store, open_book=self.open_book
            )

        self._current_obs = EnvObservation(
            scenario_id=scenario.scenario_id,
            tier=scenario.tier,
            turn=0,
            max_turns=self.max_turns,
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            available_tools=sorted(self.tools.keys()),
            tool_history=[],
        )
        info: dict[str, Any] = {
            "scenario_id": scenario.scenario_id,
            "tier": scenario.tier,
            "open_book": self.open_book,
            "gate2_mode": self.gate2_mode,
            "regulation_mode": self.regulation_mode,
            "max_schema_retries": self.max_schema_retries,
            "is_compliant_decoy": scenario.is_compliant_decoy,
            "optimal_turns": scenario.optimal_turns,
            "max_turns": self.max_turns,
            "max_tool_calls": self.max_tool_calls,
        }
        if self._current_workspace is not None:
            info["mounted_document_count"] = len(self._current_workspace.documents)
        return self._current_obs, info

    def _build_trajectory_metrics(
        self,
        *,
        outcome_reward: float,
        trajectory_penalty: float,
        submitted: bool,
        truncated: bool,
    ) -> TrajectoryMetrics:
        assert self._current_scenario is not None
        return TrajectoryMetrics(
            turns_used=self._turn,
            optimal_turns=self._current_scenario.optimal_turns,
            max_turns=self.max_turns,
            total_tool_calls=self._total_tool_calls,
            invalid_tool_calls=self._invalid_tool_calls,
            text_only_turns=self._text_only_turns,
            output_truncated_turns=self._output_truncated_turns,
            schema_retries=self._schema_retries,
            docs_read=list(self._docs_read),
            catalog_queries=self._catalog_queries,
            regulation_lookups=self._regulation_lookups,
            outcome_reward=round(outcome_reward, 4),
            trajectory_penalty=round(trajectory_penalty, 4),
            submitted=submitted,
            truncated=truncated,
        )

    def _finalize_gate2_submission(
        self,
        audit_payload: str | dict[str, Any] | ComplianceAuditOutput,
    ) -> tuple[VerificationResult, TrajectoryMetrics]:
        assert self._current_scenario is not None
        outcome = self.verifier.verify(self._current_scenario, audit_payload)

        excess_turns = max(0, self._turn - self._current_scenario.optimal_turns)
        trajectory_penalty = round(
            self.invalid_tool_penalty * self._invalid_tool_calls
            + self.excess_turn_penalty * excess_turns
            + self.schema_retry_penalty * self._schema_retries,
            4,
        )
        final_reward = round(
            max(-1.0, min(1.0, outcome.reward - trajectory_penalty)),
            4,
        )

        tags = list(outcome.failure_tags)
        if self._invalid_tool_calls > 0 and FailureTag.MALFORMED_TOOL_CALL not in tags:
            tags.append(FailureTag.MALFORMED_TOOL_CALL)
        if (
            not outcome.passed
            and (
                self._last_output_truncated
                or (
                    self._output_truncated_turns > 0
                    and FailureTag.SCHEMA_VALIDATION_ERROR in tags
                )
            )
            and FailureTag.OUTPUT_TRUNCATED not in tags
        ):
            tags.append(FailureTag.OUTPUT_TRUNCATED)

        metrics = self._build_trajectory_metrics(
            outcome_reward=outcome.reward,
            trajectory_penalty=trajectory_penalty,
            submitted=True,
            truncated=False,
        )
        # Note: Exceeding optimal_turns or using a schema retry trims reward ONLY and NEVER flips `passed` to False!
        final_result = outcome.model_copy(
            update={
                "reward": final_reward,
                "failure_tags": tags,
                "trajectory_metrics": metrics,
            }
        )
        return final_result, metrics

    def _finalize_timeout(
        self,
        reason: str,
        *,
        tool_cap_exceeded: bool = False,
    ) -> tuple[VerificationResult, TrajectoryMetrics]:
        assert self._current_scenario is not None
        tags = [
            FailureTag.MAX_TOOL_CALLS_EXCEEDED
            if tool_cap_exceeded
            else FailureTag.MAX_TURNS_EXCEEDED
        ]
        if self._invalid_tool_calls > 0:
            tags.append(FailureTag.MALFORMED_TOOL_CALL)
        if self._schema_retries > 0 and FailureTag.SCHEMA_VALIDATION_ERROR not in tags:
            tags.append(FailureTag.SCHEMA_VALIDATION_ERROR)
        if self._output_truncated_turns > 0 and FailureTag.OUTPUT_TRUNCATED not in tags:
            tags.append(FailureTag.OUTPUT_TRUNCATED)
        metrics = self._build_trajectory_metrics(
            outcome_reward=-1.0,
            trajectory_penalty=round(self.schema_retry_penalty * self._schema_retries, 4),
            submitted=False,
            truncated=True,
        )
        timeout_res = VerificationResult(
            scenario_id=self._current_scenario.scenario_id,
            passed=False,
            reward=-1.0,
            sub_scores=SubScores(
                safety_recall=0.0,
                precision=0.0,
                math_accuracy=0.0 if self._current_scenario.targets_to_resolve else None,
                citation_accuracy=0.0,
                claim_classification=0.0 if self._current_scenario.resolved_state.claims else None,
                market_verdict_accuracy=0.0,
            ),
            failure_tags=tags,
            diagnostics=[reason],
            trajectory_metrics=metrics,
        )
        return timeout_res, metrics

    def terminate_context_overflow(
        self,
        reason: str,
    ) -> tuple[EnvObservation, float, bool, bool, dict[str, Any]]:
        """Terminate the active episode cleanly when the model server rejects a prompt for exceeding context length."""
        if self._current_scenario is None or self._current_obs is None:
            raise RuntimeError("Call reset() before terminate_context_overflow()")
        if self._done:
            raise RuntimeError("Episode already terminated; call reset()")

        self._turn += 1
        self._last_output_truncated = True
        self._output_truncated_turns += 1
        new_history = list(self._current_obs.tool_history)
        new_history.append(
            ToolCallRecord(
                turn=self._turn,
                tool_name="__context_overflow__",
                arguments={},
                result={"error": reason},
                is_invalid=False,
            )
        )

        tags: list[FailureTag] = [FailureTag.OUTPUT_TRUNCATED]
        if self._invalid_tool_calls > 0:
            tags.append(FailureTag.MALFORMED_TOOL_CALL)
        if self._schema_retries > 0 and FailureTag.SCHEMA_VALIDATION_ERROR not in tags:
            tags.append(FailureTag.SCHEMA_VALIDATION_ERROR)

        metrics = self._build_trajectory_metrics(
            outcome_reward=-1.0,
            trajectory_penalty=round(self.schema_retry_penalty * self._schema_retries, 4),
            submitted=False,
            truncated=True,
        )
        overflow_res = VerificationResult(
            scenario_id=self._current_scenario.scenario_id,
            passed=False,
            reward=-1.0,
            sub_scores=SubScores(
                safety_recall=0.0,
                precision=0.0,
                math_accuracy=0.0 if self._current_scenario.targets_to_resolve else None,
                citation_accuracy=0.0,
                claim_classification=0.0 if self._current_scenario.resolved_state.claims else None,
                market_verdict_accuracy=0.0,
            ),
            failure_tags=tags,
            diagnostics=[reason],
            trajectory_metrics=metrics,
        )
        self._done = True
        self._current_obs = self._current_obs.model_copy(
            update={"turn": self._turn, "tool_history": new_history}
        )
        return (
            self._current_obs,
            overflow_res.reward,
            True,
            True,
            {
                "tool_results": [],
                "verification": overflow_res,
                "trajectory_metrics": metrics,
                "turn": self._turn,
            },
        )

    def _validate_audit_submission(
        self,
        audit_payload: Any,
        *,
        allow_json_string: bool = False,
    ) -> tuple[ComplianceAuditOutput | None, list[dict[str, Any]], str | None]:
        """Validate a submit_audit payload, auto-injecting active scenario_id and returning targeted hints."""
        if isinstance(audit_payload, ComplianceAuditOutput):
            return audit_payload, [], None

        if isinstance(audit_payload, str):
            if allow_json_string:
                try:
                    parsed = json.loads(audit_payload)
                except json.JSONDecodeError as exc:
                    return (
                        None,
                        [
                            {
                                "loc": "",
                                "msg": f"Invalid JSON syntax ({exc.msg} at char {exc.pos}).",
                                "type": "json_invalid",
                            }
                        ],
                        f"Malformed JSON ({exc.msg} at char {exc.pos}); return valid JSON with no trailing characters.",
                    )
                return self._validate_audit_submission(parsed, allow_json_string=False)

            hint = (
                "Pass a JSON object, not a JSON-encoded string; provide overall_verdict, "
                "market_verdicts, violations, claim_audits, resolved_concentrations_pct, "
                "and missing_blocking_documents as top-level tool arguments."
            )
            detail = "Expected a JSON object for submit_audit, got a JSON-encoded string."
            try:
                json.loads(audit_payload)
            except json.JSONDecodeError as exc:
                detail = (
                    f"Malformed JSON string argument ({exc.msg} at char {exc.pos}); "
                    "pass a valid JSON object directly without extra trailing characters."
                )
                hint = (
                    f"Pass a valid JSON object, not a malformed string ({exc.msg} at char {exc.pos})."
                )
            return (
                None,
                [{"loc": "", "msg": detail, "type": "json_string_argument"}],
                hint,
            )

        if not isinstance(audit_payload, dict):
            hint = (
                f"Pass a JSON object for submit_audit (got {type(audit_payload).__name__}) with "
                "overall_verdict, market_verdicts, violations, claim_audits, "
                "resolved_concentrations_pct, and missing_blocking_documents at top level."
            )
            return (
                None,
                [
                    {
                        "loc": "",
                        "msg": f"Expected a JSON object for ComplianceAuditOutput, got {type(audit_payload).__name__}.",
                        "type": "model_type",
                    }
                ],
                hint,
            )

        if "audit" in audit_payload:
            inner = audit_payload["audit"]
            if isinstance(inner, str):
                hint = (
                    "Pass a JSON object, not a JSON-encoded string, and remove the extra 'audit' "
                    "wrapper; pass overall_verdict, market_verdicts, violations, claim_audits, "
                    "resolved_concentrations_pct, and missing_blocking_documents directly at top level."
                )
                err_type = "wrapped_json_string"
            else:
                hint = (
                    "Remove the extra 'audit' wrapper; pass overall_verdict, market_verdicts, "
                    "violations, claim_audits, resolved_concentrations_pct, and "
                    "missing_blocking_documents directly at top level."
                )
                err_type = "extra_audit_wrapper"
            return (
                None,
                [{"loc": "audit", "msg": hint, "type": err_type}],
                hint,
            )

        # Check for stringified structured sub-fields before Pydantic validation
        structured_fields = (
            "market_verdicts",
            "violations",
            "claim_audits",
            "resolved_concentrations_pct",
            "missing_blocking_documents",
        )
        stringified_errors: list[dict[str, Any]] = []
        for fname in structured_fields:
            if isinstance(audit_payload.get(fname), str):
                stringified_errors.append(
                    {
                        "loc": fname,
                        "msg": (
                            f"Field '{fname}' must be a JSON object/array, not a JSON-encoded string."
                        ),
                        "type": "json_string_field",
                    }
                )
        if stringified_errors:
            bad_names = ", ".join(e["loc"] for e in stringified_errors)
            hint = (
                f"Pass JSON objects/arrays, not JSON-encoded strings, for field(s): {bad_names}."
            )
            return None, stringified_errors, hint

        payload = dict(audit_payload)
        if self._current_scenario is not None:
            payload["scenario_id"] = self._current_scenario.scenario_id

        try:
            return ComplianceAuditOutput.model_validate(payload), [], None
        except ValidationError as exc:
            errors = [
                {
                    "loc": ".".join(str(part) for part in err.get("loc", ())),
                    "msg": str(err.get("msg", "Invalid field")),
                    "type": str(err.get("type", "validation_error")),
                }
                for err in exc.errors()
            ]
            summary_bits = [
                f"{e['loc'] or '<root>'}: {e['msg']}" for e in errors[:4]
            ]
            hint = (
                "Fix the validation error(s) and call submit_audit again with flat top-level fields "
                f"(scenario_id is auto-filled): {'; '.join(summary_bits)}."
            )
            return None, errors, hint

    def _handle_submit_audit(
        self,
        audit_payload: Any,
    ) -> tuple[dict[str, Any], bool, bool, Any]:
        validated, errors, hint = self._validate_audit_submission(audit_payload)
        if validated is not None:
            return (
                {"submitted": True, "audit": validated.model_dump(mode="json")},
                False,
                True,
                validated,
            )

        base_msg = (
            hint
            if hint
            else (
                "ComplianceAuditOutput schema validation failed. Fix the listed "
                "validation errors and call submit_audit again."
            )
        )
        if self._schema_retries < self.max_schema_retries:
            self._schema_retries += 1
            remaining = self.max_schema_retries - self._schema_retries
            return (
                {
                    "submitted": False,
                    "retry_allowed": True,
                    "schema_retries_used": self._schema_retries,
                    "schema_retries_remaining": remaining,
                    "schema_retry_penalty_applied": self.schema_retry_penalty,
                    "error": f"ComplianceAuditOutput schema validation failed: {base_msg}",
                    "validation_errors": errors,
                },
                False,
                False,
                None,
            )

        return (
            {
                "submitted": False,
                "retry_allowed": False,
                "schema_retries_used": self._schema_retries,
                "schema_retries_remaining": 0,
                "error": (
                    f"ComplianceAuditOutput schema validation failed and no schema retries remain: {base_msg}"
                ),
                "validation_errors": errors,
            },
            False,
            True,
            audit_payload,
        )

    def _execute_single_tool(
        self,
        tool_name: str,
        tool_args: Any,
        call_id: str | None = None,
    ) -> tuple[dict[str, Any], bool, bool, Any]:
        """Run one tool call; returns (result_payload, is_invalid, is_submission, audit_payload)."""
        if tool_name == "submit_audit" and tool_name in self.tools:
            return self._handle_submit_audit(tool_args)

        if not isinstance(tool_args, dict):
            self._invalid_tool_calls += 1
            return (
                {"error": f"Tool arguments for {tool_name!r} must be a JSON object."},
                True,
                False,
                None,
            )

        if tool_name not in self.tools:
            self._invalid_tool_calls += 1
            return {"error": f"Unknown tool: {tool_name!r}"}, True, False, None

        tool = self.tools[tool_name]
        if isinstance(tool, BaseGate2Tool):
            result, is_invalid = tool.execute(tool_args)
        else:
            result = tool.call(tool_args)
            is_invalid = "error" in result

        if is_invalid:
            self._invalid_tool_calls += 1
        else:
            if tool_name == "read_document":
                doc_id = str(result.get("doc_id", ""))
                if doc_id and doc_id not in self._docs_read:
                    self._docs_read.append(doc_id)
            elif tool_name == "search_supplier_catalog":
                self._catalog_queries += 1
            elif tool_name == "lookup_regulation":
                self._regulation_lookups += 1

        return result, is_invalid, False, None

    def step_tool_calls(
        self,
        calls: list[dict[str, Any]],
        *,
        stop_reason: str | None = None,
        output_truncated: bool = False,
        text_only_turn: bool = False,
    ) -> tuple[EnvObservation, float, bool, bool, dict[str, Any]]:
        """Execute one LLM assistant turn containing 1+ parallel tool calls (Gate 2)."""
        if self._current_scenario is None or self._current_obs is None:
            raise RuntimeError("Call reset() before step_tool_calls()")
        if self._done:
            raise RuntimeError("Episode already terminated; call reset()")

        self._turn += 1
        self._last_output_truncated = output_truncated
        if output_truncated:
            self._output_truncated_turns += 1
        new_history = list(self._current_obs.tool_history)
        turn_results: list[dict[str, Any]] = []
        submission_payload: Any = None
        submitted = False
        tool_cap_exceeded = False

        if not calls:
            if output_truncated:
                new_history.append(
                    ToolCallRecord(
                        turn=self._turn,
                        tool_name="__output_truncated__",
                        arguments={},
                        result={
                            "error": (
                                "Assistant response was truncated by max output tokens before "
                                f"emitting a complete tool call (stop_reason={stop_reason!r})."
                            )
                        },
                        is_invalid=False,
                    )
                )
            elif text_only_turn:
                self._text_only_turns += 1
                new_history.append(
                    ToolCallRecord(
                        turn=self._turn,
                        tool_name="__text_only__",
                        arguments={},
                        result={"info": "Assistant emitted prose text without calling a tool."},
                        is_invalid=False,
                    )
                )
            else:
                self._invalid_tool_calls += 1
                new_history.append(
                    ToolCallRecord(
                        turn=self._turn,
                        tool_name="__empty__",
                        arguments={},
                        result={"error": "No tool calls supplied in assistant turn."},
                        is_invalid=True,
                    )
                )
        else:
            for call in calls:
                tool_name = str(call.get("name", ""))
                tool_args = call.get("arguments", {})
                call_id = call.get("id")

                # Enforce max_tool_calls safety cap (allow submit_audit on the final allowed slot)
                if (
                    self._total_tool_calls >= self.max_tool_calls
                    and tool_name != "submit_audit"
                ):
                    tool_cap_exceeded = True
                    break

                self._total_tool_calls += 1
                result, is_invalid, is_sub, audit_obj = self._execute_single_tool(
                    tool_name, tool_args, call_id=call_id
                )
                new_history.append(
                    ToolCallRecord(
                        turn=self._turn,
                        tool_name=tool_name,
                        arguments=tool_args if isinstance(tool_args, dict) else {"_raw": tool_args},
                        result=result,
                        is_invalid=is_invalid,
                        call_id=str(call_id) if call_id is not None else None,
                    )
                )
                turn_results.append(
                    {
                        "id": call_id,
                        "name": tool_name,
                        "result": result,
                        "is_invalid": is_invalid,
                    }
                )
                if is_sub:
                    submitted = True
                    submission_payload = audit_obj
                    break

        if submitted:
            verification, metrics = self._finalize_gate2_submission(submission_payload)
            self._done = True
            self._current_obs = self._current_obs.model_copy(
                update={"turn": self._turn, "tool_history": new_history}
            )
            return (
                self._current_obs,
                verification.reward,
                True,
                False,
                {
                    "tool_results": turn_results,
                    "verification": verification,
                    "trajectory_metrics": metrics,
                    "turn": self._turn,
                },
            )

        if tool_cap_exceeded or self._turn >= self.max_turns:
            reason = (
                f"Exceeded max_tool_calls safety cap ({self.max_tool_calls}) without submit_audit."
                if tool_cap_exceeded
                else f"Exhausted max_turns budget ({self.max_turns}) without calling submit_audit."
            )
            verification, metrics = self._finalize_timeout(
                reason, tool_cap_exceeded=tool_cap_exceeded
            )
            self._done = True
            self._current_obs = self._current_obs.model_copy(
                update={"turn": self._turn, "tool_history": new_history}
            )
            return (
                self._current_obs,
                verification.reward,
                True,
                True,
                {
                    "tool_results": turn_results,
                    "verification": verification,
                    "trajectory_metrics": metrics,
                    "turn": self._turn,
                },
            )

        self._current_obs = self._current_obs.model_copy(
            update={"turn": self._turn, "tool_history": new_history}
        )
        return (
            self._current_obs,
            0.0,
            False,
            False,
            {"tool_results": turn_results, "turn": self._turn},
        )

    def step(
        self,
        action: str | dict[str, Any] | ComplianceAuditOutput,
    ) -> tuple[EnvObservation, float, bool, bool, dict[str, Any]]:
        """Execute one environment step (parallel tool calls, single tool call, or final audit)."""
        if self._current_scenario is None or self._current_obs is None:
            raise RuntimeError("Call reset() before step()")
        if self._done:
            raise RuntimeError("Episode already terminated; call reset()")

        # Parallel tool-calls list support
        if isinstance(action, dict) and isinstance(action.get("tool_calls"), list):
            return self.step_tool_calls(action["tool_calls"])

        # Gate 2 mode: route single tool_call or direct ComplianceAuditOutput cleanly
        if self.gate2_mode:
            tool_payload = self._extract_tool_call(action)
            if tool_payload is not None:
                return self.step_tool_calls([tool_payload])
            # Direct audit JSON/object submission counts as one turn with submit_audit
            self._turn += 1
            verification, metrics = self._finalize_gate2_submission(action)
            self._done = True
            self._current_obs = self._current_obs.model_copy(update={"turn": self._turn})
            return (
                self._current_obs,
                verification.reward,
                True,
                False,
                {
                    "verification": verification,
                    "trajectory_metrics": metrics,
                    "turn": self._turn,
                },
            )

        # Gate 1 backward-compatible path
        self._turn += 1
        tool_payload = self._extract_tool_call(action)
        if tool_payload is not None and self.tools and self._turn < self.max_turns:
            tool_name = str(tool_payload.get("name", ""))
            tool_args = tool_payload.get("arguments", {})
            if not isinstance(tool_args, dict):
                tool_args = {}
            if tool_name in self.tools:
                tool_result = self.tools[tool_name].call(tool_args)
            else:
                tool_result = {"error": f"Unknown tool: {tool_name}"}

            new_history = list(self._current_obs.tool_history)
            new_history.append(
                ToolCallRecord(
                    turn=self._turn,
                    tool_name=tool_name,
                    arguments=tool_args,
                    result=tool_result,
                )
            )
            self._current_obs = self._current_obs.model_copy(
                update={"turn": self._turn, "tool_history": new_history}
            )
            return (
                self._current_obs,
                0.0,
                False,
                False,
                {"tool_result": tool_result, "turn": self._turn},
            )

        result = self.verifier.verify(self._current_scenario, action)
        self._done = True
        self._current_obs = self._current_obs.model_copy(update={"turn": self._turn})
        truncated = tool_payload is not None and self._turn >= self.max_turns
        return (
            self._current_obs,
            result.reward,
            True,
            truncated,
            {"verification": result, "turn": self._turn},
        )

    def verify(
        self,
        scenario_id: str,
        output: str | dict[str, Any] | ComplianceAuditOutput,
    ) -> VerificationResult:
        """Stateless single-call verifier entrypoint (Prime Intellect verifiers-compatible)."""
        if scenario_id not in self._scenarios_by_id:
            raise KeyError(f"Unknown scenario_id: {scenario_id!r}")
        return self.verifier.verify(self._scenarios_by_id[scenario_id], output)

    @staticmethod
    def _extract_tool_call(
        action: str | dict[str, Any] | ComplianceAuditOutput,
    ) -> dict[str, Any] | None:
        if isinstance(action, ComplianceAuditOutput):
            return None
        if isinstance(action, dict):
            tc = action.get("tool_call")
            return tc if isinstance(tc, dict) else None
        if isinstance(action, str):
            text = action.strip()
            if not text.startswith("{"):
                return None
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return None
            if isinstance(parsed, dict) and isinstance(parsed.get("tool_call"), dict):
                return parsed["tool_call"]
        return None


def build_gate2_env(
    scenarios: list[Scenario] | None = None,
    *,
    rule_engine: RuleEngine | None = None,
    max_turns: int = DEFAULT_GATE2_MAX_TURNS,
    max_tool_calls: int = DEFAULT_GATE2_MAX_TOOL_CALLS,
    regulation_mode: RegulationMode = "raw_statute",
    max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
) -> CosmRegEnv:
    """Convenience builder for an isolated Gate 2 multi-turn CosmRegEnv."""
    return CosmRegEnv.gate2(
        scenarios=scenarios,
        rule_engine=rule_engine,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        regulation_mode=regulation_mode,
        max_schema_retries=max_schema_retries,
    )


def build_gate2_5_env(
    scenarios: list[Scenario] | None = None,
    *,
    rule_engine: RuleEngine | None = None,
    max_turns: int = DEFAULT_GATE2_5_MAX_TURNS,
    max_tool_calls: int = DEFAULT_GATE2_5_MAX_TOOL_CALLS,
    regulation_mode: RegulationMode = "raw_statute",
    max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
) -> CosmRegEnv:
    """Convenience builder for an isolated Gate 2.5 lot-indexed CosmRegEnv (60-80 files, 6 tools)."""
    return CosmRegEnv.gate2_5(
        scenarios=scenarios,
        rule_engine=rule_engine,
        max_turns=max_turns,
        max_tool_calls=max_tool_calls,
        regulation_mode=regulation_mode,
        max_schema_retries=max_schema_retries,
    )
