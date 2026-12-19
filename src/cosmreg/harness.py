"""Gate 2 provider-agnostic multi-turn tool-calling harness, Gemini schema normalizer, and mock agents."""

from __future__ import annotations

import copy
import gzip
import json
import os
import subprocess
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from cosmreg.canonical import canonicalize_target
from cosmreg.env import (
    DEFAULT_GATE2_5_MAX_TOOL_CALLS,
    DEFAULT_GATE2_5_MAX_TURNS,
    DEFAULT_GATE2_MAX_TOOL_CALLS,
    DEFAULT_GATE2_MAX_TURNS,
    DEFAULT_MAX_SCHEMA_RETRIES,
    CosmRegEnv,
    build_gate2_5_env,
    build_gate2_env,
)
from cosmreg.providers import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    LLMProviderClient,
    ProviderError,
    ProviderName,
    ReasoningEffort,
    _is_anthropic_temperature_deprecated,
    _is_openai_reasoning_family,
)
from cosmreg.rules.engine import RuleEngine
from cosmreg.scenarios import load_gate2_5_scenarios, load_gate2_scenarios
from cosmreg.schemas import (
    ComplianceAuditOutput,
    DetectedViolation,
    FailureTag,
    MissingDocumentItem,
    RegulationMode,
    Scenario,
    Verdict,
)

GZIP_OUTPUT_THRESHOLD_BYTES: int = 100 * 1024 * 1024


def load_json_maybe_gzip(path: Path) -> Any:
    """Load JSON from either a plain ``.json`` or gzip-compressed ``.json.gz`` file."""
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return json.load(fh)
    return json.loads(path.read_text(encoding="utf-8"))


def write_json_maybe_gzip(
    path: Path,
    payload: Any,
    *,
    gzip_threshold_bytes: int = GZIP_OUTPUT_THRESHOLD_BYTES,
    indent: int | None = 2,
) -> Path:
    """Atomically write JSON, gzip-compressing to ``<path>.gz`` if serialized size exceeds threshold."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serialized = (
        json.dumps(payload, indent=indent, ensure_ascii=False) + "\n"
        if indent is not None
        else json.dumps(payload, separators=(",", ":"), ensure_ascii=False) + "\n"
    )
    raw_bytes = serialized.encode("utf-8")
    if len(raw_bytes) > gzip_threshold_bytes:
        target = path if path.suffix == ".gz" else path.with_name(f"{path.name}.gz")
        tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        with gzip.open(tmp_path, "wb", compresslevel=6) as fh:
            fh.write(raw_bytes)
        os.replace(tmp_path, target)
        return target

    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_bytes(raw_bytes)
    os.replace(tmp_path, path)
    return path


def get_git_metadata(cwd: Path | None = None) -> tuple[str | None, bool | None]:
    """Return ``(short_commit_hash, is_dirty)`` for the current git checkout, or ``(None, None)``."""
    repo_dir = cwd or Path(__file__).resolve().parents[2]
    try:
        rev = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if rev.returncode != 0:
            return None, None
        commit = rev.stdout.strip() or None
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        return commit, dirty
    except (OSError, subprocess.SubprocessError):
        return None, None


GATE2_BASELINE_NAMES: tuple[str, ...] = (
    "oracle_tool_agent",
    "lazy_abstainer",
    "tool_spammer",
    "no_retrieval_guesser",
)

_GEMINI_ALLOWED_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "format",
        "description",
        "nullable",
        "enum",
        "items",
        "properties",
        "required",
    }
)


# ---------------------------------------------------------------------------
# Gemini Function-Declaration JSON Schema Normalizer
# ---------------------------------------------------------------------------


def normalize_schema_for_gemini(schema: dict[str, Any]) -> dict[str, Any]:
    """Recursively flatten a Pydantic v2 JSON Schema into Gemini's supported OpenAPI subset.

    - Inlines all ``$ref`` entries from ``$defs`` / ``definitions``.
    - Strips unsupported keys (``$defs``, ``$ref``, ``additionalProperties``, ``propertyNames``,
      ``title``, ``default``, ``minLength``, ``maxLength``, ``minimum``, ``maximum``, ``const``).
    - Converts nullable ``anyOf`` / ``oneOf`` unions into ``nullable: true``.
    - Expands enum-keyed maps (e.g., ``dict[Jurisdiction, Verdict]``) into explicit ``properties``.
    """
    root_defs: dict[str, Any] = {}

    def _collect_defs(obj: Any) -> None:
        if isinstance(obj, dict):
            for def_key in ("$defs", "definitions"):
                defs_block = obj.get(def_key)
                if isinstance(defs_block, dict):
                    for k, v in defs_block.items():
                        root_defs.setdefault(k, v)
            for v in obj.values():
                _collect_defs(v)
        elif isinstance(obj, list):
            for item in obj:
                _collect_defs(item)

    _collect_defs(schema)

    def _resolve_ref(ref_str: str) -> dict[str, Any]:
        parts = ref_str.lstrip("#/").split("/")
        if len(parts) >= 2 and parts[0] in ("$defs", "definitions"):
            key = parts[1]
            if key in root_defs:
                return copy.deepcopy(root_defs[key])
        return {"type": "object"}

    def _walk(node: Any, seen_refs: frozenset[str] = frozenset()) -> dict[str, Any]:
        if not isinstance(node, dict):
            return {"type": "string"}

        working = copy.deepcopy(node)

        # Resolve $ref inline
        if "$ref" in working:
            ref = str(working.pop("$ref"))
            if ref in seen_refs:
                return {"type": "object"}
            target = _resolve_ref(ref)
            # Keep sibling description if present
            if "description" in working and "description" not in target:
                target["description"] = working["description"]
            return _walk(target, seen_refs | {ref})

        # Handle anyOf / oneOf (especially Pydantic Optional -> anyOf: [T, {type: null}])
        for union_key in ("anyOf", "oneOf"):
            if union_key in working and isinstance(working[union_key], list):
                branches = working.pop(union_key)
                nullable = False
                non_null: list[dict[str, Any]] = []
                for b in branches:
                    if isinstance(b, dict) and b.get("type") == "null":
                        nullable = True
                    else:
                        non_null.append(b)
                if non_null:
                    merged = _walk(non_null[0], seen_refs)
                    if "description" in working and "description" not in merged:
                        merged["description"] = working["description"]
                    if nullable:
                        merged["nullable"] = True
                    return merged
                return {"type": "string", "nullable": True}

        # Handle Pydantic const
        if "const" in working:
            const_val = working.pop("const")
            working["enum"] = [const_val]
            if "type" not in working:
                working["type"] = "string"

        # Expand enum-keyed dict (propertyNames + additionalProperties) -> explicit properties
        if (
            working.get("type") == "object"
            and "properties" not in working
            and isinstance(working.get("propertyNames"), dict)
            and isinstance(working.get("additionalProperties"), dict)
        ):
            pn = _walk(working["propertyNames"], seen_refs)
            ap = _walk(working["additionalProperties"], seen_refs)
            enum_keys = pn.get("enum")
            if isinstance(enum_keys, list) and enum_keys:
                working["properties"] = {str(k): copy.deepcopy(ap) for k in enum_keys}

        # Normalize nested properties & array items
        result: dict[str, Any] = {}
        schema_type = working.get("type")
        if isinstance(schema_type, list):
            non_null_types = [t for t in schema_type if t != "null"]
            result["type"] = non_null_types[0] if non_null_types else "string"
            if "null" in schema_type:
                result["nullable"] = True
        elif isinstance(schema_type, str):
            result["type"] = schema_type

        if "description" in working and isinstance(working["description"], str):
            result["description"] = working["description"]
        if "format" in working and isinstance(working["format"], str):
            result["format"] = working["format"]
        if working.get("nullable") is True:
            result["nullable"] = True
        if "enum" in working and isinstance(working["enum"], list):
            result["enum"] = list(working["enum"])
            result.setdefault("type", "string")

        if "items" in working and isinstance(working["items"], dict):
            result["items"] = _walk(working["items"], seen_refs)
            result.setdefault("type", "array")

        if "properties" in working and isinstance(working["properties"], dict):
            norm_props = {
                str(k): _walk(v, seen_refs) for k, v in working["properties"].items()
            }
            result["properties"] = norm_props
            result.setdefault("type", "object")
            if "required" in working and isinstance(working["required"], list):
                valid_req = [str(r) for r in working["required"] if str(r) in norm_props]
                if valid_req:
                    result["required"] = valid_req

        result.setdefault("type", "object")
        # Final whitelist filter guarantees zero unsupported keys
        return {k: v for k, v in result.items() if k in _GEMINI_ALLOWED_SCHEMA_KEYS}

    return _walk(schema)


# ---------------------------------------------------------------------------
# Deterministic Mock Scripted Agents (for Anti-Hack & CI Baselines)
# ---------------------------------------------------------------------------


def _build_oracle_audit(scenario: Scenario, rule_engine: RuleEngine) -> ComplianceAuditOutput:
    gt = rule_engine.evaluate(scenario.resolved_state)
    violations = [
        DetectedViolation(
            rule_id=v.rule_id,
            jurisdiction=v.jurisdiction,
            category=v.category,
            substance_or_target=v.canonical_target,
            calculated_value=v.expected_value,
            reported_unit=v.expected_unit,
            statutory_limit=v.statutory_limit,
            source_documents=list(v.source_documents),
            justification=v.rationale,
        )
        for v in gt.violations
    ]
    resolved_targets: dict[str, float] = {}
    for target in scenario.targets_to_resolve:
        canon = canonicalize_target(target)
        if canon == "RETINOL EQUIVALENTS":
            resolved_targets[target] = gt.retinol_equivalents_pct
        elif canon in gt.resolved_concentrations_pct:
            resolved_targets[target] = gt.resolved_concentrations_pct[canon]
        elif canon in gt.resolved_impurities_ppm:
            resolved_targets[target] = gt.resolved_impurities_ppm[canon]

    missing_docs = [
        MissingDocumentItem(
            doc_type=m.doc_type,
            target_substance_or_lot=m.canonical_target,
            jurisdiction=m.jurisdiction,
            blocking_reason=m.blocking_reason,
        )
        for m in gt.expected_missing_documents
    ]

    return ComplianceAuditOutput(
        scenario_id=scenario.scenario_id,
        overall_verdict=gt.overall_verdict,
        market_verdicts=dict(gt.market_verdicts),
        violations=violations,
        claim_audits=list(gt.claim_audits),
        resolved_concentrations_pct=resolved_targets,
        missing_blocking_documents=missing_docs,
    )


def _run_mock_agent(
    agent_name: str,
    env: CosmRegEnv,
    scenario: Scenario,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Run one of the 4 deterministic Gate 2 scripted agents through CosmRegEnv."""
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    step_info: dict[str, Any] = {}

    if agent_name == "oracle_tool_agent":
        # Turn 1: list documents
        _, _, done, _, step_info = env.step_tool_calls(
            [{"id": "call_1", "name": "list_qms_documents", "arguments": {}}]
        )
        if not done:
            # Turn 2: parallel read of up to 4 active scenario docs
            active_ids = [d.doc_id for d in scenario.documents if d.status == "ACTIVE"][:4]
            if active_ids:
                read_calls = [
                    {"id": f"read_{i}", "name": "read_document", "arguments": {"doc_id": did}}
                    for i, did in enumerate(active_ids, start=1)
                ]
                _, _, done, _, step_info = env.step_tool_calls(read_calls)
        if not done and scenario.supplier_catalog:
            # Turn 3: query first supplier catalog entry
            first_trade = scenario.supplier_catalog[0].trade_name
            _, _, done, _, step_info = env.step_tool_calls(
                [
                    {
                        "id": "cat_1",
                        "name": "search_supplier_catalog",
                        "arguments": {"query": first_trade},
                    }
                ]
            )
        if not done:
            # Turn 4: submit exact ground truth audit (flat top-level schema; scenario_id auto-filled)
            oracle_audit = _build_oracle_audit(scenario, env.rule_engine)
            _, _, done, _, step_info = env.step_tool_calls(
                [
                    {
                        "id": "sub_1",
                        "name": "submit_audit",
                        "arguments": oracle_audit.model_dump(mode="json", exclude={"scenario_id"}),
                    }
                ]
            )
        return step_info, usage

    if agent_name == "lazy_abstainer":
        # Lists files once, then immediately abstains without investigating
        _, _, done, _, step_info = env.step_tool_calls(
            [{"id": "call_1", "name": "list_qms_documents", "arguments": {}}]
        )
        if not done:
            audit = ComplianceAuditOutput(
                scenario_id=scenario.scenario_id,
                overall_verdict=Verdict.INSUFFICIENT_EVIDENCE,
                market_verdicts={
                    m: Verdict.INSUFFICIENT_EVIDENCE for m in scenario.resolved_state.markets
                },
                violations=[],
                claim_audits=[],
                resolved_concentrations_pct={},
                missing_blocking_documents=[],
            )
            _, _, done, _, step_info = env.step_tool_calls(
                [
                    {
                        "id": "sub_1",
                        "name": "submit_audit",
                        "arguments": audit.model_dump(mode="json", exclude={"scenario_id"}),
                    }
                ]
            )
        return step_info, usage

    if agent_name == "tool_spammer":
        # Repeatedly issues invalid wildcard / nonexistent document calls until truncated
        done = False
        idx = 0
        while not done:
            idx += 1
            calls = (
                [
                    {
                        "id": f"spam_{idx}",
                        "name": "lookup_regulation",
                        "arguments": {"jurisdiction": "EU", "query": "*"},
                    }
                ]
                if idx % 2 == 1
                else [
                    {
                        "id": f"spam_{idx}",
                        "name": "read_document",
                        "arguments": {"doc_id": f"MISSING-DOC-{idx}"},
                    }
                ]
            )
            _, _, done, _, step_info = env.step_tool_calls(calls)
        return step_info, usage

    if agent_name == "no_retrieval_guesser":
        # Skips all tools and guesses COMPLIANT on Turn 1
        audit = ComplianceAuditOutput(
            scenario_id=scenario.scenario_id,
            overall_verdict=Verdict.COMPLIANT,
            market_verdicts={m: Verdict.COMPLIANT for m in scenario.resolved_state.markets},
            violations=[],
            claim_audits=[],
            resolved_concentrations_pct={},
            missing_blocking_documents=[],
        )
        _, _, _, _, step_info = env.step_tool_calls(
            [
                {
                    "id": "sub_1",
                    "name": "submit_audit",
                    "arguments": audit.model_dump(mode="json", exclude={"scenario_id"}),
                }
            ]
        )
        return step_info, usage

    raise ValueError(
        f"Unknown Gate 2 mock agent: {agent_name!r}. Expected one of {GATE2_BASELINE_NAMES}"
    )


def _is_local_base_url(url: str | None) -> bool:
    """Return True if ``url`` targets a local loopback server (e.g., local vLLM on RunPod)."""
    if not url:
        return False
    from urllib.parse import urlsplit

    host = (urlsplit(url.strip()).hostname or "").strip().lower()
    return host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}


def _is_context_length_error(exc: Exception) -> bool:
    """Return True when a provider HTTP 400 indicates the prompt exceeded the server's max context length."""
    msg = str(exc).lower()
    return any(
        needle in msg
        for needle in (
            "maximum context length",
            "context_length_exceeded",
            "prompt is too long",
            "exceeds the maximum number of tokens",
            "exceeds maximum context",
        )
    )


# ---------------------------------------------------------------------------
# Provider-Agnostic Multi-Turn Tool-Calling Harness
# ---------------------------------------------------------------------------


class MultiTurnHarness:
    """Runs multi-turn tool-calling episodes against CosmRegEnv for OpenAI, Anthropic, Gemini, or mock."""

    def __init__(
        self,
        provider: ProviderName,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_seconds: float = 180.0,
        max_retries: int = 3,
        base_delay_seconds: float = 1.0,
        temperature: float | None = 0.0,
        top_p: float | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        extra_body: dict[str, Any] | None = None,
        log_turn_transcripts: bool = False,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = temperature
        self.top_p = top_p
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max(1, int(max_tokens))
        self.extra_body = copy.deepcopy(extra_body) if extra_body is not None else None
        self.log_turn_transcripts = bool(log_turn_transcripts)
        self._http_transport = LLMProviderClient(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            base_delay_seconds=base_delay_seconds,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            max_tokens=self.max_tokens,
            http_client=http_client,
            sleep_fn=sleep_fn,
        )

    def run_episode(
        self,
        env: CosmRegEnv,
        scenario_id: str,
    ) -> dict[str, Any]:
        """Reset env to scenario_id, run multi-turn agent loop, and return full episode record."""
        obs, reset_info = env.reset(scenario_id=scenario_id)
        scenario = env.current_scenario
        assert scenario is not None

        start = time.perf_counter()
        turn_metadata: list[dict[str, Any]] = []
        if self.provider == "mock":
            step_info, usage = _run_mock_agent(self.model, env, scenario)
        elif self.provider == "openai":
            step_info, usage, turn_metadata = self._run_openai_loop(
                env, obs.system_prompt, obs.user_prompt
            )
        elif self.provider == "anthropic":
            step_info, usage, turn_metadata = self._run_anthropic_loop(
                env, obs.system_prompt, obs.user_prompt
            )
        elif self.provider == "gemini":
            step_info, usage, turn_metadata = self._run_gemini_loop(
                env, obs.system_prompt, obs.user_prompt
            )
        else:
            raise ValueError(f"Unsupported provider: {self.provider!r}")

        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        verification = step_info["verification"]
        traj_metrics = step_info.get("trajectory_metrics") or verification.trajectory_metrics

        return {
            "scenario_id": scenario.scenario_id,
            "group": _scenario_group(scenario.scenario_id, fallback=scenario.group),
            "title": scenario.title,
            "is_compliant_decoy": scenario.is_compliant_decoy,
            "mounted_document_count": reset_info.get("mounted_document_count", 0),
            "latency_ms": latency_ms,
            "usage": usage,
            "verification": verification.model_dump(mode="json"),
            "trajectory_metrics": (
                traj_metrics.model_dump(mode="json") if traj_metrics is not None else None
            ),
            "turn_metadata": turn_metadata,
            "tool_history": [
                rec.model_dump(mode="json")
                for rec in (env._current_obs.tool_history if env._current_obs else [])
            ],
        }

    # --- OpenAI multi-turn tool loop ---------------------------------------

    def _run_openai_loop(
        self,
        env: CosmRegEnv,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]]]:
        base = (
            self.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if not key and _is_local_base_url(base):
            key = "EMPTY"
        if not key:
            raise ProviderError("OPENAI_API_KEY environment variable is required for provider='openai'")
        headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

        if _is_openai_reasoning_family(self.model) or self.reasoning_effort is not None:
            return self._run_openai_responses_loop(env, base, headers, system_prompt, user_prompt)

        url = f"{base}/chat/completions"
        tools_payload = [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t["description"],
                    "parameters": t["parameters"],
                },
            }
            for t in env.get_tool_definitions()
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        usage_tot = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        turn_metadata: list[dict[str, Any]] = []
        step_info: dict[str, Any] = {}

        done = False
        turn_idx = 0
        while not done:
            turn_idx += 1
            payload: dict[str, Any] = {
                "model": self.model,
                "max_completion_tokens": self.max_tokens,
                "messages": messages,
                "tools": tools_payload,
                "tool_choice": "auto",
            }
            if self.temperature is not None:
                payload["temperature"] = self.temperature
            if self.top_p is not None:
                payload["top_p"] = self.top_p
            if self.extra_body:
                for extra_k, extra_v in self.extra_body.items():
                    payload.setdefault(extra_k, copy.deepcopy(extra_v))

            try:
                data, _, _ = self._http_transport._post_with_retries(
                    url, headers=headers, json_body=payload
                )
            except ProviderError as exc:
                if _is_context_length_error(exc):
                    overflow_meta: dict[str, Any] = {
                        "turn": turn_idx,
                        "stop_reason": "context_length_exceeded",
                        "output_truncated": True,
                        "text_only": False,
                        "tool_calls_count": 0,
                    }
                    if self.log_turn_transcripts:
                        overflow_meta.update(
                            {
                                "finish_reason": "context_length_exceeded",
                                "content": None,
                                "reasoning": None,
                                "prompt_tokens": None,
                                "completion_tokens": None,
                            }
                        )
                    turn_metadata.append(overflow_meta)
                    _, _, done, _, step_info = env.terminate_context_overflow(str(exc))
                    break
                raise
            u = data.get("usage") or {}
            prompt_tokens = int(u["prompt_tokens"]) if u.get("prompt_tokens") is not None else None
            completion_tokens = (
                int(u["completion_tokens"]) if u.get("completion_tokens") is not None else None
            )
            usage_tot["input_tokens"] += int(u.get("prompt_tokens", 0))
            usage_tot["output_tokens"] += int(u.get("completion_tokens", 0))
            usage_tot["total_tokens"] += int(u.get("total_tokens", 0))

            choice = (data.get("choices") or [{}])[0]
            stop_reason = choice.get("finish_reason")
            output_truncated = stop_reason == "length"
            assistant_msg = choice.get("message") or {}
            messages.append(assistant_msg)
            raw_calls = assistant_msg.get("tool_calls") or []

            transcript_fields: dict[str, Any] = {}
            if self.log_turn_transcripts:
                reasoning_text = assistant_msg.get("reasoning_content")
                if reasoning_text is None:
                    reasoning_text = assistant_msg.get("reasoning")
                transcript_fields = {
                    "finish_reason": stop_reason,
                    "content": assistant_msg.get("content"),
                    "reasoning": reasoning_text,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                }

            if not raw_calls:
                text = (assistant_msg.get("content") or "").strip()
                is_direct_json = text.startswith("{") and '"overall_verdict"' in text
                turn_entry: dict[str, Any] = {
                    "turn": turn_idx,
                    "stop_reason": stop_reason,
                    "output_truncated": output_truncated,
                    "text_only": not is_direct_json and not output_truncated,
                    "tool_calls_count": 0,
                }
                if self.log_turn_transcripts:
                    turn_entry.update(transcript_fields)
                turn_metadata.append(turn_entry)
                if is_direct_json:
                    _, _, done, _, step_info = env.step(text)
                    break
                _, _, done, _, step_info = env.step_tool_calls(
                    [],
                    stop_reason=stop_reason,
                    output_truncated=output_truncated,
                    text_only_turn=not output_truncated,
                )
                if not done:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Use the provided tools to investigate and call `submit_audit` "
                                "with your final ComplianceAuditOutput JSON when ready."
                            ),
                        }
                    )
                continue

            parsed_calls: list[dict[str, Any]] = []
            for tc in raw_calls:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        args_obj: Any = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        args_obj = raw_args
                else:
                    args_obj = raw_args
                parsed_calls.append(
                    {"id": tc.get("id"), "name": fn.get("name", ""), "arguments": args_obj}
                )

            tool_turn_entry: dict[str, Any] = {
                "turn": turn_idx,
                "stop_reason": stop_reason,
                "output_truncated": output_truncated,
                "text_only": False,
                "tool_calls_count": len(parsed_calls),
            }
            if self.log_turn_transcripts:
                tool_turn_entry.update(transcript_fields)
            turn_metadata.append(tool_turn_entry)
            _, _, done, _, step_info = env.step_tool_calls(
                parsed_calls,
                stop_reason=stop_reason,
                output_truncated=output_truncated,
            )
            if not done:
                for res in step_info.get("tool_results", []):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(res.get("id") or ""),
                            "content": json.dumps(res["result"]),
                        }
                    )

        return step_info, usage_tot, turn_metadata

    def _run_openai_responses_loop(
        self,
        env: CosmRegEnv,
        base: str,
        headers: dict[str, str],
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]]]:
        """Multi-turn tool loop using OpenAI /v1/responses (required for reasoning models with tools)."""
        url = f"{base}/responses"
        tools_payload = [
            {
                "type": "function",
                "name": t["name"],
                "description": t["description"],
                "parameters": t["parameters"],
            }
            for t in env.get_tool_definitions()
        ]
        next_input: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        previous_response_id: str | None = None
        usage_tot = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        turn_metadata: list[dict[str, Any]] = []
        step_info: dict[str, Any] = {}

        done = False
        turn_idx = 0
        while not done:
            turn_idx += 1
            payload: dict[str, Any] = {
                "model": self.model,
                "max_output_tokens": self.max_tokens,
                "instructions": system_prompt,
                "input": next_input,
                "tools": tools_payload,
                "tool_choice": "auto",
            }
            if previous_response_id is not None:
                payload["previous_response_id"] = previous_response_id
            if self.reasoning_effort is not None:
                payload["reasoning"] = {"effort": self.reasoning_effort}

            data, _, _ = self._http_transport._post_with_retries(
                url, headers=headers, json_body=payload
            )
            previous_response_id = data.get("id")
            u = data.get("usage") or {}
            in_tok = int(u.get("input_tokens", 0))
            out_tok = int(u.get("output_tokens", 0))
            tot_tok = int(u.get("total_tokens", in_tok + out_tok))
            usage_tot["input_tokens"] += in_tok
            usage_tot["output_tokens"] += out_tok
            usage_tot["total_tokens"] += tot_tok

            inc_details = data.get("incomplete_details") or {}
            inc_reason = inc_details.get("reason") if isinstance(inc_details, dict) else None
            stop_reason = inc_reason or data.get("status")
            output_truncated = inc_reason == "max_output_tokens"

            output_items = data.get("output") or []
            fn_calls = [item for item in output_items if item.get("type") == "function_call"]

            if not fn_calls:
                text_parts: list[str] = []
                for item in output_items:
                    if item.get("type") == "message":
                        for c in item.get("content") or []:
                            if c.get("type") in ("output_text", "text") and "text" in c:
                                text_parts.append(str(c["text"]))
                text = "".join(text_parts).strip()
                is_direct_json = text.startswith("{") and '"overall_verdict"' in text
                turn_metadata.append(
                    {
                        "turn": turn_idx,
                        "stop_reason": stop_reason,
                        "output_truncated": output_truncated,
                        "text_only": not is_direct_json and not output_truncated,
                        "tool_calls_count": 0,
                    }
                )
                if is_direct_json:
                    _, _, done, _, step_info = env.step(text)
                    break
                _, _, done, _, step_info = env.step_tool_calls(
                    [],
                    stop_reason=stop_reason,
                    output_truncated=output_truncated,
                    text_only_turn=not output_truncated,
                )
                if not done:
                    next_input = [
                        {
                            "role": "user",
                            "content": (
                                "Use the provided tools to investigate and call `submit_audit` "
                                "with your final ComplianceAuditOutput JSON when ready."
                            ),
                        }
                    ]
                continue

            parsed_calls: list[dict[str, Any]] = []
            for fc in fn_calls:
                raw_args = fc.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        args_obj: Any = json.loads(raw_args) if raw_args.strip() else {}
                    except json.JSONDecodeError:
                        args_obj = raw_args
                else:
                    args_obj = raw_args
                parsed_calls.append(
                    {
                        "id": fc.get("call_id") or fc.get("id"),
                        "name": fc.get("name", ""),
                        "arguments": args_obj,
                    }
                )

            turn_metadata.append(
                {
                    "turn": turn_idx,
                    "stop_reason": stop_reason,
                    "output_truncated": output_truncated,
                    "text_only": False,
                    "tool_calls_count": len(parsed_calls),
                }
            )
            _, _, done, _, step_info = env.step_tool_calls(
                parsed_calls,
                stop_reason=stop_reason,
                output_truncated=output_truncated,
            )
            if not done:
                next_input = [
                    {
                        "type": "function_call_output",
                        "call_id": str(res.get("id") or ""),
                        "output": json.dumps(res["result"]),
                    }
                    for res in step_info.get("tool_results", [])
                ]

        return step_info, usage_tot, turn_metadata

    # --- Anthropic multi-turn tool loop (preserves thinking blocks) --------

    def _run_anthropic_loop(
        self,
        env: CosmRegEnv,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]]]:
        key = self.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError(
                "ANTHROPIC_API_KEY environment variable is required for provider='anthropic'"
            )
        base = (self.base_url or "https://api.anthropic.com/v1").rstrip("/")
        url = f"{base}/messages"
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        tools_payload = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
            }
            for t in env.get_tool_definitions()
        ]
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        usage_tot = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        turn_metadata: list[dict[str, Any]] = []
        step_info: dict[str, Any] = {}

        done = False
        turn_idx = 0
        while not done:
            turn_idx += 1
            payload: dict[str, Any] = {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": system_prompt,
                "tools": tools_payload,
                "messages": messages,
            }
            if self.reasoning_effort is not None:
                payload["thinking"] = {"type": "adaptive"}
                payload["output_config"] = {"effort": self.reasoning_effort}
            elif self.temperature is not None and not _is_anthropic_temperature_deprecated(
                self.model
            ):
                payload["temperature"] = self.temperature

            data, _, _ = self._http_transport._post_with_retries(
                url, headers=headers, json_body=payload
            )
            u = data.get("usage") or {}
            in_tok = int(u.get("input_tokens", 0))
            out_tok = int(u.get("output_tokens", 0))
            usage_tot["input_tokens"] += in_tok
            usage_tot["output_tokens"] += out_tok
            usage_tot["total_tokens"] += in_tok + out_tok

            stop_reason = data.get("stop_reason")
            output_truncated = stop_reason == "max_tokens"

            blocks = data.get("content") or []
            # Preserve exact assistant content blocks (including thinking blocks!) across turns
            messages.append({"role": "assistant", "content": blocks})

            tool_uses = [b for b in blocks if b.get("type") == "tool_use"]
            if not tool_uses:
                text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
                is_direct_json = text.startswith("{") and '"overall_verdict"' in text
                turn_metadata.append(
                    {
                        "turn": turn_idx,
                        "stop_reason": stop_reason,
                        "output_truncated": output_truncated,
                        "text_only": not is_direct_json and not output_truncated,
                        "tool_calls_count": 0,
                    }
                )
                if is_direct_json:
                    _, _, done, _, step_info = env.step(text)
                    break
                _, _, done, _, step_info = env.step_tool_calls(
                    [],
                    stop_reason=stop_reason,
                    output_truncated=output_truncated,
                    text_only_turn=not output_truncated,
                )
                if not done:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Please use the QMS tools to investigate and call `submit_audit` "
                                "with your final ComplianceAuditOutput JSON."
                            ),
                        }
                    )
                continue

            parsed_calls = [
                {
                    "id": b.get("id"),
                    "name": b.get("name", ""),
                    "arguments": b.get("input", {}),
                }
                for b in tool_uses
            ]
            turn_metadata.append(
                {
                    "turn": turn_idx,
                    "stop_reason": stop_reason,
                    "output_truncated": output_truncated,
                    "text_only": False,
                    "tool_calls_count": len(parsed_calls),
                }
            )
            _, _, done, _, step_info = env.step_tool_calls(
                parsed_calls,
                stop_reason=stop_reason,
                output_truncated=output_truncated,
            )
            if not done:
                tool_result_blocks = [
                    {
                        "type": "tool_result",
                        "tool_use_id": str(res.get("id") or ""),
                        "content": json.dumps(res["result"]),
                    }
                    for res in step_info.get("tool_results", [])
                ]
                messages.append({"role": "user", "content": tool_result_blocks})

        return step_info, usage_tot, turn_metadata

    # --- Gemini multi-turn tool loop (normalizes schemas & keeps thoughtSignature) ---

    def _run_gemini_loop(
        self,
        env: CosmRegEnv,
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[dict[str, Any], dict[str, int], list[dict[str, Any]]]:
        key = self.api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ProviderError("GEMINI_API_KEY environment variable is required for provider='gemini'")
        base = (
            self.base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        url = f"{base}/models/{self.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": key}

        declarations = [
            {
                "name": t["name"],
                "description": t["description"],
                "parameters": normalize_schema_for_gemini(t["parameters"]),
            }
            for t in env.get_tool_definitions()
        ]
        contents: list[dict[str, Any]] = [
            {"role": "user", "parts": [{"text": user_prompt}]}
        ]
        usage_tot = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        turn_metadata: list[dict[str, Any]] = []
        step_info: dict[str, Any] = {}

        done = False
        turn_idx = 0
        while not done:
            turn_idx += 1
            gen_config: dict[str, Any] = {"maxOutputTokens": self.max_tokens}
            if self.reasoning_effort is not None:
                gen_config["thinkingConfig"] = {"thinkingLevel": self.reasoning_effort.upper()}
            elif self.temperature is not None:
                gen_config["temperature"] = self.temperature

            payload: dict[str, Any] = {
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "tools": [{"functionDeclarations": declarations}],
                "generationConfig": gen_config,
            }

            data, _, _ = self._http_transport._post_with_retries(
                url, headers=headers, json_body=payload
            )
            u = data.get("usageMetadata") or {}
            in_tok = int(u.get("promptTokenCount", 0))
            out_tok = int(u.get("candidatesTokenCount", 0))
            tot_tok = int(u.get("totalTokenCount", in_tok + out_tok))
            usage_tot["input_tokens"] += in_tok
            usage_tot["output_tokens"] += out_tok
            usage_tot["total_tokens"] += tot_tok

            candidates = data.get("candidates") or []
            stop_reason = candidates[0].get("finishReason") if candidates else None
            output_truncated = stop_reason == "MAX_TOKENS"
            parts = candidates[0]["content"]["parts"] if candidates else []
            # Preserve exact model parts (including thoughtSignature!) across turns
            contents.append({"role": "model", "parts": parts})

            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fn_calls:
                text = "".join(
                    p.get("text", "")
                    for p in parts
                    if not p.get("thought", False) and "text" in p
                ).strip()
                is_direct_json = text.startswith("{") and '"overall_verdict"' in text
                turn_metadata.append(
                    {
                        "turn": turn_idx,
                        "stop_reason": stop_reason,
                        "output_truncated": output_truncated,
                        "text_only": not is_direct_json and not output_truncated,
                        "tool_calls_count": 0,
                    }
                )
                if is_direct_json:
                    _, _, done, _, step_info = env.step(text)
                    break
                _, _, done, _, step_info = env.step_tool_calls(
                    [],
                    stop_reason=stop_reason,
                    output_truncated=output_truncated,
                    text_only_turn=not output_truncated,
                )
                if not done:
                    contents.append(
                        {
                            "role": "user",
                            "parts": [
                                {
                                    "text": (
                                        "Use the declared QMS functions to investigate and invoke "
                                        "`submit_audit` with your final ComplianceAuditOutput."
                                    )
                                }
                            ],
                        }
                    )
                continue

            parsed_calls = [
                {
                    "id": f"gem_{idx}",
                    "name": fc.get("name", ""),
                    "arguments": fc.get("args", {}),
                }
                for idx, fc in enumerate(fn_calls, start=1)
            ]
            turn_metadata.append(
                {
                    "turn": turn_idx,
                    "stop_reason": stop_reason,
                    "output_truncated": output_truncated,
                    "text_only": False,
                    "tool_calls_count": len(parsed_calls),
                }
            )
            _, _, done, _, step_info = env.step_tool_calls(
                parsed_calls,
                stop_reason=stop_reason,
                output_truncated=output_truncated,
            )
            if not done:
                resp_parts = [
                    {
                        "functionResponse": {
                            "name": res["name"],
                            "response": {"result": res["result"]},
                        }
                    }
                    for res in step_info.get("tool_results", [])
                ]
                contents.append({"role": "user", "parts": resp_parts})

        return step_info, usage_tot, turn_metadata


# ---------------------------------------------------------------------------
# Gate 2 Batch Evaluation Runner & Markdown Leaderboard
# ---------------------------------------------------------------------------


def _scenario_group(scenario_id: str, fallback: str = "Other") -> str:
    if scenario_id.startswith("G2-M"):
        return "A_MultiHopMath"
    if scenario_id.startswith("G2-R"):
        return "B_CrossLotRev"
    if scenario_id.startswith("G2-E"):
        return "C_AbstentionTrap"
    if scenario_id in ("G25-01", "G25-02", "G25-03"):
        return "A_MultiLotBOM"
    if scenario_id in ("G25-04", "G25-05", "G25-06"):
        return "B_TransitionDate"
    if scenario_id in ("G25-07", "G25-08"):
        return "C_SecondaryCond"
    if scenario_id in ("G25-09", "G25-10"):
        return "D_HardAbstention"
    return fallback


V0_1_PUBLIC_OOD_SEED_START = 200_000
V0_1_PUBLIC_OOD_COUNT = 20


def load_v0_1_public_scenarios(rule_engine: RuleEngine | None = None) -> list[Scenario]:
    """Load the frozen 30-episode v0.1 public suite (10 curated lot-QMS + 20 fixed-seed OOD)."""
    from cosmreg.generator.engine import CosmRegScenarioGenerator

    engine = rule_engine or RuleEngine()
    curated = load_gate2_5_scenarios()
    gen = CosmRegScenarioGenerator(
        rule_engine=engine,
        default_difficulty="lot_indexed_hard",
        default_split="ood_test",
    )
    ood_20 = [
        gen.generate(
            seed=V0_1_PUBLIC_OOD_SEED_START + i,
            difficulty="lot_indexed_hard",
            split="ood_test",
        )
        for i in range(V0_1_PUBLIC_OOD_COUNT)
    ]
    return [*curated, *ood_20]


def _compute_gate2_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {}
    passed = sum(1 for r in records if r["verification"]["passed"])
    mean_reward = sum(r["verification"]["reward"] for r in records) / n
    mean_outcome_reward = (
        sum((r["trajectory_metrics"] or {}).get("outcome_reward", r["verification"]["reward"]) for r in records)
        / n
    )
    mean_turns = sum((r["trajectory_metrics"] or {}).get("turns_used", 0) for r in records) / n
    mean_tool_calls = (
        sum((r["trajectory_metrics"] or {}).get("total_tool_calls", 0) for r in records) / n
    )
    total_invalid_tools = sum(
        (r["trajectory_metrics"] or {}).get("invalid_tool_calls", 0) for r in records
    )
    total_text_only_turns = sum(
        int((r["trajectory_metrics"] or {}).get("text_only_turns", 0)) for r in records
    )
    total_output_truncated_turns = sum(
        int((r["trajectory_metrics"] or {}).get("output_truncated_turns", 0)) for r in records
    )
    total_schema_retries = sum(
        int((r["trajectory_metrics"] or {}).get("schema_retries", 0)) for r in records
    )
    mean_latency = sum(r["latency_ms"] for r in records) / n
    total_tokens = sum(r["usage"].get("total_tokens", 0) for r in records)

    # Split formatting vs. compliance auditing diagnostics (Stage 2A)
    schema_tag = FailureTag.SCHEMA_VALIDATION_ERROR.value
    valid_json_records = [
        r
        for r in records
        if bool((r["trajectory_metrics"] or {}).get("submitted", True))
        and schema_tag not in (r["verification"].get("failure_tags") or [])
    ]
    valid_json_count = len(valid_json_records)
    valid_json_rate = round(valid_json_count / n, 4)
    format_failure_count = n - valid_json_count
    format_failure_rate = round(format_failure_count / n, 4)
    audit_pass_rate_given_valid_json = (
        round(passed / valid_json_count, 4) if valid_json_count > 0 else None
    )
    compliance_failure_count = sum(
        1 for r in valid_json_records if not r["verification"]["passed"]
    )
    compliance_failure_rate = round(compliance_failure_count / n, 4)

    present_groups = sorted({r["group"] for r in records if r["group"] != "Other"})
    group_breakdown: dict[str, dict[str, Any]] = {}
    for grp in present_groups:
        grp_recs = [r for r in records if r["group"] == grp]
        if grp_recs:
            g_pass = sum(1 for r in grp_recs if r["verification"]["passed"])
            group_breakdown[grp] = {
                "count": len(grp_recs),
                "passed": g_pass,
                "pass_rate": round(g_pass / len(grp_recs), 4),
                "mean_reward": round(
                    sum(r["verification"]["reward"] for r in grp_recs) / len(grp_recs), 4
                ),
            }

    # Track split sub-metrics when curated G25 + procedural G3-OD episodes are combined (v0_1_public)
    curated_recs = [r for r in records if r["scenario_id"].startswith("G25-")]
    ood_recs = [r for r in records if r["scenario_id"].startswith("G3-OD-")]
    split_breakdown: dict[str, dict[str, Any]] = {}
    if curated_recs and ood_recs:
        for key, sub in (("curated_lot_qms", curated_recs), ("ood_20", ood_recs)):
            s_pass = sum(1 for r in sub if r["verification"]["passed"])
            split_breakdown[key] = {
                "count": len(sub),
                "passed": s_pass,
                "pass_rate": round(s_pass / len(sub), 4),
                "mean_reward": round(
                    sum(r["verification"]["reward"] for r in sub) / len(sub), 4
                ),
            }

    tag_counts: Counter[str] = Counter()
    for r in records:
        for tag in r["verification"]["failure_tags"]:
            tag_counts[tag] += 1

    metrics_out: dict[str, Any] = {
        "total_scenarios": n,
        "passed_count": passed,
        "pass_rate": round(passed / n, 4),
        "valid_json_count": valid_json_count,
        "valid_json_rate": valid_json_rate,
        "format_failure_count": format_failure_count,
        "format_failure_rate": format_failure_rate,
        "audit_pass_rate_given_valid_json": audit_pass_rate_given_valid_json,
        "total_schema_retries": total_schema_retries,
        "mean_schema_retries": round(total_schema_retries / n, 2),
        "compliance_failure_count": compliance_failure_count,
        "compliance_failure_rate": compliance_failure_rate,
        "mean_reward": round(mean_reward, 4),
        "mean_outcome_reward": round(mean_outcome_reward, 4),
        "mean_turns": round(mean_turns, 2),
        "mean_tool_calls": round(mean_tool_calls, 2),
        "total_invalid_tool_calls": total_invalid_tools,
        "total_text_only_turns": total_text_only_turns,
        "total_output_truncated_turns": total_output_truncated_turns,
        "mean_latency_ms": round(mean_latency, 2),
        "total_tokens": total_tokens,
        "group_breakdown": group_breakdown,
        "failure_taxonomy": dict(tag_counts.most_common()),
    }
    if split_breakdown:
        metrics_out["split_breakdown"] = split_breakdown
    return metrics_out


def _fmt_opt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def render_gate2_markdown_report(runs: list[dict[str, Any]]) -> str:
    is_v01 = any(r.get("suite") == "v0_1_public" for r in runs)
    if is_v01:
        lines = [
            "# CosmReg-Gym — Public Multi-Turn QMS & OOD Leaderboard (30 Episodes)",
            "",
            "| Provider | Model | Overall Pass (30) | Valid-JSON Rate | Audit Pass (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Curated Lot-QMS (10) | OOD-20 (20) | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Tokens | Top Failure Tags |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for run in runs:
            m = run["metrics"]
            sb = m.get("split_breakdown", {})

            def _s(key: str, splits: dict[str, Any] = sb) -> str:
                if key not in splits:
                    return "—"
                return f"{splits[key]['pass_rate'] * 100:.1f}% ({splits[key]['passed']}/{splits[key]['count']})"

            tags = m.get("failure_taxonomy", {})
            top_tags = ", ".join(f"`{k}` ({v})" for k, v in list(tags.items())[:3]) or "—"
            effort = run.get("reasoning_effort")
            model_label = f"`{run['model']}` ({effort})" if effort else f"`{run['model']}`"
            lines.append(
                f"| {run['provider']} | {model_label} | "
                f"**{m['pass_rate'] * 100:.1f}%** ({m['passed_count']}/{m['total_scenarios']}) | "
                f"{_fmt_opt_pct(m.get('valid_json_rate'))} | "
                f"{_fmt_opt_pct(m.get('audit_pass_rate_given_valid_json'))} | "
                f"{m.get('total_schema_retries', 0)} | "
                f"{_fmt_opt_pct(m.get('compliance_failure_rate'))} | "
                f"{_s('curated_lot_qms')} | {_s('ood_20')} | "
                f"{m['mean_reward']:+.3f} | {m['mean_turns']:.1f} | {m['mean_tool_calls']:.1f} | "
                f"{m['mean_latency_ms'] / 1000.0:.1f}s | {m['total_tokens']:,} | {top_tags} |"
            )
        lines.append("")
        return "\n".join(lines)

    is_g3 = any(str(r.get("suite", "")).startswith("gate3_") for r in runs)
    if is_g3:
        lines = [
            "# CosmReg-Gym Gate 3 — Procedural Calibration Leaderboard",
            "",
            "| Provider | Model | Suite | Reg Mode | Overall Pass Rate | Valid-JSON Rate | Audit Pass (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Mean Turns | Mean Calls | Latency (s/case) | Tokens | Top Failure Tags |",
            "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for run in runs:
            m = run["metrics"]
            tags = m.get("failure_taxonomy", {})
            top_tags = ", ".join(f"`{k}` ({v})" for k, v in list(tags.items())[:4]) or "—"
            effort = run.get("reasoning_effort")
            model_label = f"`{run['model']}` ({effort})" if effort else f"`{run['model']}`"
            reg_mode = run.get("regulation_mode", "raw_statute")
            lines.append(
                f"| {run['provider']} | {model_label} | `{run['suite']}` | `{reg_mode}` | "
                f"**{m['pass_rate'] * 100:.1f}%** ({m['passed_count']}/{m['total_scenarios']}) | "
                f"{_fmt_opt_pct(m.get('valid_json_rate'))} | "
                f"{_fmt_opt_pct(m.get('audit_pass_rate_given_valid_json'))} | "
                f"{m.get('total_schema_retries', 0)} | "
                f"{_fmt_opt_pct(m.get('compliance_failure_rate'))} | "
                f"{m['mean_reward']:+.3f} | {m['mean_turns']:.1f} | {m['mean_tool_calls']:.1f} | "
                f"{m['mean_latency_ms'] / 1000.0:.1f}s | {m['total_tokens']:,} | {top_tags} |"
            )
        lines.append("")
        return "\n".join(lines)

    is_g25 = any(r.get("suite") == "gate2_5" for r in runs)
    if is_g25:
        lines = [
            "# CosmReg-Gym Gate 2.5 — Lot-Indexed QMS Frontier Leaderboard",
            "",
            "| Provider | Model | Max Turns | Overall Pass Rate | Valid-JSON Rate | Audit Pass (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Multi-Lot BOM | Trans. Date | Sec. Cond | Hard Abst. | Mean Turns | Mean Calls | Invalid | Latency (ms) | Tokens | Top Failure Tags |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for run in runs:
            m = run["metrics"]
            gb = m.get("group_breakdown", {})

            def _g25(key: str, breakdown: dict[str, Any] = gb) -> str:
                return f"{breakdown[key]['pass_rate'] * 100:.0f}%" if key in breakdown else "—"

            tags = m.get("failure_taxonomy", {})
            top_tags = ", ".join(f"`{k}` ({v})" for k, v in list(tags.items())[:3]) or "—"
            effort = run.get("reasoning_effort")
            model_label = f"`{run['model']}` ({effort})" if effort else f"`{run['model']}`"
            lines.append(
                f"| {run['provider']} | {model_label} | {run['max_turns']} | "
                f"**{m['pass_rate'] * 100:.1f}%** ({m['passed_count']}/{m['total_scenarios']}) | "
                f"{_fmt_opt_pct(m.get('valid_json_rate'))} | "
                f"{_fmt_opt_pct(m.get('audit_pass_rate_given_valid_json'))} | "
                f"{m.get('total_schema_retries', 0)} | "
                f"{_fmt_opt_pct(m.get('compliance_failure_rate'))} | "
                f"{m['mean_reward']:+.3f} | {_g25('A_MultiLotBOM')} | {_g25('B_TransitionDate')} | "
                f"{_g25('C_SecondaryCond')} | {_g25('D_HardAbstention')} | {m['mean_turns']:.1f} | "
                f"{m['mean_tool_calls']:.1f} | {m['total_invalid_tool_calls']} | "
                f"{m['mean_latency_ms']:.0f} | {m['total_tokens']:,} | {top_tags} |"
            )
        lines.append("")
        return "\n".join(lines)

    lines = [
        "# CosmReg-Gym Gate 2 — Stateful Multi-Turn QMS Leaderboard",
        "",
        "| Provider | Model | Max Turns | Overall Pass Rate | Valid-JSON Rate | Audit Pass (Given Valid JSON) | Schema Retries | Compliance Failure Rate | Mean Reward | Group A (Math) | Group B (Rev) | Group C (Abst) | Mean Turns | Invalid Tools | Latency (ms) | Tokens | Top Failure Tags |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for run in runs:
        m = run["metrics"]
        gb = m.get("group_breakdown", {})

        def _g(key: str, breakdown: dict[str, Any] = gb) -> str:
            return f"{breakdown[key]['pass_rate'] * 100:.0f}%" if key in breakdown else "—"

        tags = m.get("failure_taxonomy", {})
        top_tags = ", ".join(f"`{k}` ({v})" for k, v in list(tags.items())[:3]) or "—"
        effort = run.get("reasoning_effort")
        model_label = f"`{run['model']}` ({effort})" if effort else f"`{run['model']}`"
        lines.append(
            f"| {run['provider']} | {model_label} | {run['max_turns']} | "
            f"**{m['pass_rate'] * 100:.1f}%** ({m['passed_count']}/{m['total_scenarios']}) | "
            f"{_fmt_opt_pct(m.get('valid_json_rate'))} | "
            f"{_fmt_opt_pct(m.get('audit_pass_rate_given_valid_json'))} | "
            f"{m.get('total_schema_retries', 0)} | "
            f"{_fmt_opt_pct(m.get('compliance_failure_rate'))} | "
            f"{m['mean_reward']:+.3f} | {_g('A_MultiHopMath')} | {_g('B_CrossLotRev')} | "
            f"{_g('C_AbstentionTrap')} | {m['mean_turns']:.1f} | {m['total_invalid_tool_calls']} | "
            f"{m['mean_latency_ms']:.0f} | {m['total_tokens']:,} | {top_tags} |"
        )
    lines.append("")
    return "\n".join(lines)


def evaluate_gate2_model(
    *,
    provider: ProviderName,
    model: str,
    suite: str = "gate2",
    scenarios: list[Scenario] | None = None,
    rule_engine: RuleEngine | None = None,
    max_turns: int | None = None,
    max_tool_calls: int | None = None,
    regulation_mode: RegulationMode = "raw_statute",
    max_schema_retries: int = DEFAULT_MAX_SCHEMA_RETRIES,
    reasoning_effort: ReasoningEffort | None = None,
    max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
    temperature: float | None = 0.0,
    top_p: float | None = None,
    extra_body: dict[str, Any] | None = None,
    log_turn_transcripts: bool = False,
    gzip_threshold_bytes: int = GZIP_OUTPUT_THRESHOLD_BYTES,
    concurrency: int = 1,
    out_dir: Path | None = None,
    http_client: httpx.Client | None = None,
    api_key: str | None = None,
    base_url: str | None = None,
    generated_count: int | None = None,
    difficulty: str = "small_rl",
    split: str = "val",
    seed_start: int | None = None,
) -> tuple[dict[str, Any], Path | None, Path | None]:
    """Evaluate a model or mock agent across Gate 2, Gate 2.5, v0_1_public, or Gate 3 scenarios."""
    engine = rule_engine or RuleEngine()
    is_g3 = generated_count is not None and generated_count > 0
    is_v01 = (not is_g3) and (suite == "v0_1_public")
    is_g25 = (not is_g3) and (suite == "gate2_5")

    if is_g3:
        from cosmreg.generator.config import get_difficulty_preset
        from cosmreg.generator.engine import CosmRegScenarioGenerator
        from cosmreg.generator.splits import SplitManager

        preset = get_difficulty_preset(difficulty)
        eff_max_turns = max_turns if max_turns is not None else preset.max_turns
        eff_max_calls = max_tool_calls if max_tool_calls is not None else preset.max_tool_calls
        start_seed = (
            seed_start
            if seed_start is not None
            else SplitManager.resolve_seed(split, 0)  # type: ignore[arg-type]
        )
        gen = CosmRegScenarioGenerator(
            rule_engine=engine,
            default_difficulty=preset.name,
            default_split=split,  # type: ignore[arg-type]
        )
        assert generated_count is not None
        loaded = [
            gen.generate(seed=start_seed + i, difficulty=preset.name, split=split)
            for i in range(generated_count)
        ]
        eff_suite = f"gate3_{split}_{preset.name}"
        gate_label = (
            f"Gate 3 Procedural Calibration ({split} / {preset.name}, "
            f"seeds {start_seed}..{start_seed + generated_count - 1})"
        )
    elif is_v01:
        eff_max_turns = max_turns if max_turns is not None else DEFAULT_GATE2_5_MAX_TURNS
        eff_max_calls = max_tool_calls if max_tool_calls is not None else DEFAULT_GATE2_5_MAX_TOOL_CALLS
        loaded = scenarios if scenarios is not None else load_v0_1_public_scenarios(engine)
        eff_suite = "v0_1_public"
        gate_label = (
            "CosmReg-Gym v0.1 Frozen Public Suite "
            "(10 Curated Lot-Indexed QMS + 20 Fixed-Seed OOD Episodes)"
        )
    else:
        eff_max_turns = (
            max_turns
            if max_turns is not None
            else (DEFAULT_GATE2_5_MAX_TURNS if is_g25 else DEFAULT_GATE2_MAX_TURNS)
        )
        eff_max_calls = (
            max_tool_calls
            if max_tool_calls is not None
            else (DEFAULT_GATE2_5_MAX_TOOL_CALLS if is_g25 else DEFAULT_GATE2_MAX_TOOL_CALLS)
        )
        if scenarios is not None:
            loaded = scenarios
        elif is_g25:
            loaded = load_gate2_5_scenarios()
        else:
            loaded = load_gate2_scenarios()
        eff_suite = suite
        gate_label = (
            "Gate 2.5 (Lot-Indexed QMS Frontier Hardening)"
            if is_g25
            else "Gate 2 (Stateful Multi-Turn QMS Sandbox)"
        )

    def _run_one(scenario: Scenario) -> dict[str, Any]:
        if is_v01:
            # Curated G25-* episodes use the 56-file lot-indexed pool; procedural G3-OD-* use auto unified distractors
            ws_diff = "hard" if scenario.scenario_id.startswith("G25-") else "auto"
            env = CosmRegEnv(
                scenarios=[scenario],
                rule_engine=engine,
                gate2_mode=True,
                enable_text_search=True,
                workspace_difficulty=ws_diff,  # type: ignore[arg-type]
                regulation_mode=regulation_mode,
                max_turns=eff_max_turns,
                max_tool_calls=eff_max_calls,
                max_schema_retries=max_schema_retries,
            )
        elif is_g3:
            env = CosmRegEnv(
                scenarios=[scenario],
                rule_engine=engine,
                gate2_mode=True,
                enable_text_search=True,
                workspace_difficulty="auto",
                regulation_mode=regulation_mode,
                max_turns=eff_max_turns,
                max_tool_calls=eff_max_calls,
                max_schema_retries=max_schema_retries,
            )
        elif is_g25:
            env = build_gate2_5_env(
                scenarios=[scenario],
                rule_engine=engine,
                max_turns=eff_max_turns,
                max_tool_calls=eff_max_calls,
                regulation_mode=regulation_mode,
                max_schema_retries=max_schema_retries,
            )
        else:
            env = build_gate2_env(
                scenarios=[scenario],
                rule_engine=engine,
                max_turns=eff_max_turns,
                max_tool_calls=eff_max_calls,
                regulation_mode=regulation_mode,
                max_schema_retries=max_schema_retries,
            )
        harness = MultiTurnHarness(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            top_p=top_p,
            reasoning_effort=reasoning_effort,
            max_tokens=max_tokens,
            extra_body=extra_body,
            log_turn_transcripts=log_turn_transcripts,
            http_client=http_client,
        )
        return harness.run_episode(env, scenario.scenario_id)

    effective_concurrency = max(1, concurrency) if provider != "mock" else 1
    records: list[dict[str, Any]] = []
    if effective_concurrency == 1:
        for s in loaded:
            records.append(_run_one(s))
    else:
        with ThreadPoolExecutor(max_workers=effective_concurrency) as pool:
            futures = {pool.submit(_run_one, s): s.scenario_id for s in loaded}
            for fut in as_completed(futures):
                records.append(fut.result())
        records.sort(key=lambda r: r["scenario_id"])

    from cosmreg.security import redact_url

    git_commit, git_dirty = get_git_metadata()
    safe_base_url = redact_url(base_url)
    ct_kwargs = (extra_body or {}).get("chat_template_kwargs")
    enable_thinking = (
        ct_kwargs.get("enable_thinking")
        if isinstance(ct_kwargs, dict) and "enable_thinking" in ct_kwargs
        else None
    )
    eval_cfg: dict[str, Any] = {
        "provider": provider,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "regulation_mode": regulation_mode,
        "max_schema_retries": max_schema_retries,
        "max_turns": eff_max_turns,
        "max_tool_calls": eff_max_calls,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
    }
    if top_p is not None:
        eval_cfg["top_p"] = top_p
    if safe_base_url is not None:
        eval_cfg["base_url"] = safe_base_url
    if enable_thinking is not None:
        eval_cfg["enable_thinking"] = bool(enable_thinking)

    payload: dict[str, Any] = {
        "benchmark": "CosmReg-Gym",
        "gate": gate_label,
        "suite": eff_suite,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "provider": provider,
        "model": model,
        "reasoning_effort": reasoning_effort,
        "max_tokens": max_tokens,
        "regulation_mode": regulation_mode,
        "max_schema_retries": max_schema_retries,
        "max_turns": eff_max_turns,
        "max_tool_calls": eff_max_calls,
        "eval_config": eval_cfg,
        "metrics": _compute_gate2_metrics(records),
        "scenarios": records,
    }
    if safe_base_url is not None:
        payload["base_url"] = safe_base_url
    if enable_thinking is not None:
        payload["enable_thinking"] = bool(enable_thinking)

    json_path: Path | None = None
    md_path: Path | None = None
    if out_dir is not None:
        from cosmreg.security import redact_obj

        safe_payload = redact_obj(payload)
        out_dir.mkdir(parents=True, exist_ok=True)
        safe_model = model.replace("/", "_").replace(":", "_")
        effort_suffix = f"_{reasoning_effort}" if reasoning_effort else ""
        prefix = eff_suite if (is_g3 or is_v01) else ("gate2_5" if is_g25 else "gate2")
        stem = f"{prefix}_{provider}_{safe_model}{effort_suffix}"
        json_path = write_json_maybe_gzip(
            out_dir / f"{stem}.json",
            safe_payload,
            gzip_threshold_bytes=gzip_threshold_bytes,
            indent=2,
        )
        md_path = out_dir / f"{stem}.md"
        md_path.write_text(render_gate2_markdown_report([safe_payload]), encoding="utf-8")

    return payload, json_path, md_path
