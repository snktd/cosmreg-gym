"""Tests for Gemini tool-schema normalization, multi-turn provider loops, and Gate 2 CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from cosmreg.cli import main as cli_main
from cosmreg.env import build_gate2_env
from cosmreg.harness import MultiTurnHarness, _build_oracle_audit, normalize_schema_for_gemini
from cosmreg.scenarios import load_gate2_scenarios

_FORBIDDEN_GEMINI_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "$defs",
        "$ref",
        "definitions",
        "additionalProperties",
        "propertyNames",
        "title",
        "default",
        "anyOf",
        "oneOf",
        "const",
        "minLength",
        "maxLength",
    }
)


def _assert_no_forbidden_keys(obj: Any, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in _FORBIDDEN_GEMINI_SCHEMA_KEYS, (
                f"Forbidden Gemini schema key {k!r} found at {path}"
            )
            _assert_no_forbidden_keys(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            _assert_no_forbidden_keys(item, f"{path}[{idx}]")


def test_gemini_schema_normalizer_flattens_all_gate2_tool_schemas() -> None:
    scenarios = load_gate2_scenarios()
    env = build_gate2_env(scenarios=[scenarios[0]])
    env.reset(scenario_id=scenarios[0].scenario_id)

    tool_defs = env.get_tool_definitions()
    assert len(tool_defs) == 5

    normalized_by_name: dict[str, dict[str, Any]] = {}
    for td in tool_defs:
        norm = normalize_schema_for_gemini(td["parameters"])
        _assert_no_forbidden_keys(norm, td["name"])
        normalized_by_name[td["name"]] = norm

    # Verify flattened submit_audit ComplianceAuditOutput was fully inlined & market_verdicts expanded
    audit_props = normalized_by_name["submit_audit"]["properties"]
    assert "audit" not in audit_props
    assert "scenario_id" not in audit_props
    assert "EU" in audit_props["market_verdicts"]["properties"]
    assert "US" in audit_props["market_verdicts"]["properties"]
    assert audit_props["market_verdicts"]["properties"]["EU"]["enum"] == [
        "COMPLIANT",
        "NON_COMPLIANT",
        "INSUFFICIENT_EVIDENCE",
    ]
    viol_items = audit_props["violations"]["items"]["properties"]
    assert viol_items["calculated_value"]["nullable"] is True
    assert viol_items["reported_unit"]["nullable"] is True


def test_openai_multi_turn_parallel_tool_calls_with_mock_transport() -> None:
    g2_m02 = next(s for s in load_gate2_scenarios() if s.scenario_id == "G2-M02")
    env = build_gate2_env(scenarios=[g2_m02])
    oracle_json = _build_oracle_audit(g2_m02, env.rule_engine).model_dump(
        mode="json", exclude={"scenario_id"}
    )

    captured_requests: list[tuple[str, dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append((str(request.url), body))
        if len(captured_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "resp_turn_1",
                    "output": [
                        {
                            "type": "function_call",
                            "id": "fc_a",
                            "call_id": "call_a",
                            "name": "list_qms_documents",
                            "arguments": json.dumps({"sku": "SKU-TON-208"}),
                        },
                        {
                            "type": "function_call",
                            "id": "fc_b",
                            "call_id": "call_b",
                            "name": "lookup_regulation",
                            "arguments": json.dumps(
                                {"jurisdiction": "EU", "query": "phenoxyethanol"}
                            ),
                        },
                    ],
                    "usage": {"input_tokens": 200, "output_tokens": 50, "total_tokens": 250},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "resp_turn_2",
                "output": [
                    {
                        "type": "function_call",
                        "id": "fc_sub",
                        "call_id": "call_sub",
                        "name": "submit_audit",
                        "arguments": json.dumps(oracle_json),
                    }
                ],
                "usage": {"input_tokens": 300, "output_tokens": 80, "total_tokens": 380},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    harness = MultiTurnHarness(
        "openai", "gpt-6.2-sol", api_key="test-key", http_client=client, sleep_fn=lambda _: None
    )
    record = harness.run_episode(env, "G2-M02")
    assert record["verification"]["passed"] is True
    assert record["verification"]["reward"] == 1.0
    assert record["trajectory_metrics"]["turns_used"] == 2
    assert record["trajectory_metrics"]["total_tool_calls"] == 3
    assert record["usage"]["total_tokens"] == 630
    assert captured_requests[0][0].endswith("/responses")
    assert "temperature" not in captured_requests[0][1]
    submit_tool = next(
        t for t in captured_requests[0][1]["tools"] if t["name"] == "submit_audit"
    )
    assert "$defs" in submit_tool["parameters"]
    assert captured_requests[1][1]["previous_response_id"] == "resp_turn_1"
    fn_outputs = [
        m for m in captured_requests[1][1]["input"] if m.get("type") == "function_call_output"
    ]
    assert len(fn_outputs) == 2


def test_anthropic_multi_turn_preserves_thinking_blocks_and_omits_temperature() -> None:
    g2_m02 = next(s for s in load_gate2_scenarios() if s.scenario_id == "G2-M02")
    env = build_gate2_env(scenarios=[g2_m02])
    oracle_json = _build_oracle_audit(g2_m02, env.rule_engine).model_dump(
        mode="json", exclude={"scenario_id"}
    )

    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        if len(captured_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "Inspecting QMS files.", "signature": "sig_1"},
                        {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "list_qms_documents",
                            "input": {"sku": "SKU-TON-208"},
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_2",
                            "name": "read_document",
                            "input": {"doc_id": "G2-M02-F1"},
                        },
                    ],
                    "usage": {"input_tokens": 180, "output_tokens": 60},
                },
            )
        return httpx.Response(
            200,
            json={
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_3",
                        "name": "submit_audit",
                        "input": oracle_json,
                    }
                ],
                "usage": {"input_tokens": 260, "output_tokens": 90},
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    harness = MultiTurnHarness(
        "anthropic",
        "claude-opus-5-5",
        api_key="test-key",
        reasoning_effort="medium",
        http_client=client,
        sleep_fn=lambda _: None,
    )
    record = harness.run_episode(env, "G2-M02")
    assert record["verification"]["passed"] is True
    assert record["verification"]["reward"] == 1.0
    assert "temperature" not in captured_requests[0]
    assert captured_requests[0]["thinking"] == {"type": "adaptive"}
    # Turn 2 must preserve the Turn 1 thinking block verbatim
    turn1_assistant = captured_requests[1]["messages"][1]
    assert turn1_assistant["role"] == "assistant"
    assert turn1_assistant["content"][0]["type"] == "thinking"
    assert turn1_assistant["content"][0]["signature"] == "sig_1"


def test_gemini_multi_turn_preserves_thought_signature_and_clean_declarations() -> None:
    g2_m02 = next(s for s in load_gate2_scenarios() if s.scenario_id == "G2-M02")
    env = build_gate2_env(scenarios=[g2_m02])
    oracle_json = _build_oracle_audit(g2_m02, env.rule_engine).model_dump(
        mode="json", exclude={"scenario_id"}
    )

    captured_requests: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "test-key"
        assert "key" not in request.url.params
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        if len(captured_requests) == 1:
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {
                            "content": {
                                "role": "model",
                                "parts": [
                                    {
                                        "functionCall": {
                                            "name": "list_qms_documents",
                                            "args": {"sku": "SKU-TON-208"},
                                        },
                                        "thoughtSignature": "gem_sig_abc",
                                    }
                                ],
                            }
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 150,
                        "candidatesTokenCount": 40,
                        "totalTokenCount": 190,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "submit_audit",
                                        "args": oracle_json,
                                    }
                                }
                            ],
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 240,
                    "candidatesTokenCount": 80,
                    "totalTokenCount": 320,
                },
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    harness = MultiTurnHarness(
        "gemini",
        "gemini-4-neon",
        api_key="test-key",
        reasoning_effort="high",
        http_client=client,
        sleep_fn=lambda _: None,
    )
    record = harness.run_episode(env, "G2-M02")
    assert record["verification"]["passed"] is True
    assert record["verification"]["reward"] == 1.0
    assert "responseMimeType" not in captured_requests[0].get("generationConfig", {})
    _assert_no_forbidden_keys(captured_requests[0]["tools"], "gemini_tools")
    # Turn 2 must preserve thoughtSignature verbatim on model parts
    model_parts = captured_requests[1]["contents"][1]["parts"]
    assert model_parts[0]["thoughtSignature"] == "gem_sig_abc"


def test_gate2_cli_verify_and_eval_baselines_smoke(tmp_path: Path) -> None:
    assert cli_main(["verify-dataset"]) == 0
    assert (
        cli_main(
            [
                "eval-gate2",
                "--all-baselines",
                "--max-turns",
                "18",
                "--out-dir",
                str(tmp_path),
            ]
        )
        == 0
    )
    assert (tmp_path / "gate2_baselines_leaderboard.md").is_file()
    assert (tmp_path / "gate2_baselines_leaderboard.json").is_file()
    assert (tmp_path / "gate2_mock_oracle_tool_agent.json").is_file()
