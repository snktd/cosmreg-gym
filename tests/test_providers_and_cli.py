"""Tests for LLMProviderClient retries/observability and end-to-end CLI smoke workflows."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from cosmreg.cli import main
from cosmreg.eval_runner import evaluate_model
from cosmreg.providers import LLMProviderClient, ProviderError


def test_openai_provider_retries_on_429_and_503_with_backoff() -> None:
    calls = {"count": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if calls["count"] == 1:
            return httpx.Response(429, text="rate limited")
        if calls["count"] == 2:
            return httpx.Response(503, text="service unavailable")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"ok": true}'}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40, "total_tokens": 160},
            },
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as http_client:
        client = LLMProviderClient(
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            max_retries=3,
            base_delay_seconds=0.5,
            http_client=http_client,
            sleep_fn=sleeps.append,
        )
        resp = client.generate(system_prompt="sys", user_prompt="usr")

    assert resp.raw_text == '{"ok": true}'
    assert resp.attempts == 3
    assert sleeps == [0.5, 1.0]
    assert resp.usage == {"input_tokens": 120, "output_tokens": 40, "total_tokens": 160}


def test_anthropic_and_gemini_providers_parse_responses() -> None:
    def anthropic_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-api-key"] == "anth-key"
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": '{"scenario_id":"T1-01"}'}],
                "usage": {"input_tokens": 50, "output_tokens": 25},
            },
        )

    with httpx.Client(transport=httpx.MockTransport(anthropic_handler)) as hc:
        c = LLMProviderClient(
            provider="anthropic",
            model="claude-3-5-sonnet-latest",
            api_key="anth-key",
            http_client=hc,
        )
        r = c.generate(system_prompt="s", user_prompt="u")
        assert r.raw_text == '{"scenario_id":"T1-01"}'
        assert r.usage["total_tokens"] == 75

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["x-goog-api-key"] == "gem-key"
        assert "key" not in request.url.params
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"scenario_id":"T1-02"}'}]}}],
                "usageMetadata": {
                    "promptTokenCount": 80,
                    "candidatesTokenCount": 30,
                    "totalTokenCount": 110,
                },
            },
        )

    with httpx.Client(transport=httpx.MockTransport(gemini_handler)) as hc:
        c = LLMProviderClient(
            provider="gemini",
            model="gemini-2.5-flash",
            api_key="gem-key",
            http_client=hc,
        )
        r = c.generate(system_prompt="s", user_prompt="u")
        assert r.raw_text == '{"scenario_id":"T1-02"}'
        assert r.usage["total_tokens"] == 110


def test_non_retryable_401_fails_immediately() -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(401, text="bad api key")

    with httpx.Client(transport=httpx.MockTransport(handler)) as hc:
        client = LLMProviderClient(
            provider="openai",
            model="gpt-4o-mini",
            api_key="bad",
            max_retries=3,
            http_client=hc,
            sleep_fn=lambda _: None,
        )
        with pytest.raises(ProviderError, match="non-retryable HTTP 401"):
            client.generate(system_prompt="s", user_prompt="u")
    assert calls["count"] == 1


def test_eval_runner_logs_raw_responses_and_writes_reports(tmp_path: Path) -> None:
    _payload, json_path, md_path = evaluate_model(
        provider="mock",
        model="regex_only",
        tier=1,
        open_book=False,
        out_dir=tmp_path,
    )
    assert json_path is not None and json_path.is_file()
    assert md_path is not None and md_path.is_file()

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["metrics"]["total_scenarios"] == 10
    assert len(saved["results"]) == 10
    for rec in saved["results"]:
        assert isinstance(rec["raw_response"], str) and len(rec["raw_response"]) > 10
        assert rec["parsed_output"] is not None
        assert "verification" in rec
        assert "latency_ms" in rec

    md_text = md_path.read_text(encoding="utf-8")
    assert "CosmReg-Gym (Gate 1) Evaluation Leaderboard" in md_text
    assert "Failure Taxonomy Breakdown" in md_text


def test_cli_smoke_end_to_end(tmp_path: Path) -> None:
    assert main(["audit-rules", "--check"]) == 0
    assert main(["verify-dataset"]) == 0
    assert main(["eval", "--provider", "mock", "--model", "oracle", "--out-dir", str(tmp_path)]) == 0
    assert main(["eval", "--all-baselines", "--out-dir", str(tmp_path)]) == 0
    assert (tmp_path / "baselines_leaderboard.md").is_file()
    assert (tmp_path / "baselines_leaderboard.json").is_file()
