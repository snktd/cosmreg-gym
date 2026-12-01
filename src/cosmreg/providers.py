"""Lightweight httpx-based provider clients with retry/backoff, reasoning controls, and mock baselines."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

from cosmreg.baselines import run_baseline
from cosmreg.rules.engine import RuleEngine
from cosmreg.schemas import Scenario
from cosmreg.security import redact_secrets

ProviderName = Literal["mock", "openai", "anthropic", "gemini"]
ReasoningEffort = Literal["low", "medium", "high"]

RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 500, 502, 503, 504})


@dataclass
class ProviderResponse:
    raw_text: str
    latency_ms: float
    attempts: int = 1
    usage: dict[str, int] = field(default_factory=dict)
    raw_api_payload: dict[str, Any] | None = None


class ProviderError(RuntimeError):
    """Raised when an LLM API provider fails after exhausting retries."""


def _is_openai_reasoning_family(model: str) -> bool:
    m = model.lower()
    return m.startswith(("o1", "o3", "o4", "gpt-5", "gpt-6"))


def _is_anthropic_temperature_deprecated(model: str) -> bool:
    m = model.lower()
    return any(tok in m for tok in ("-5", "-4-7", "-4-8"))


DEFAULT_MAX_OUTPUT_TOKENS: int = 16384


class LLMProviderClient:
    """Provider-agnostic structured generation client using lightweight httpx."""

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
        reasoning_effort: ReasoningEffort | None = None,
        max_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        rule_engine: RuleEngine | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.base_delay_seconds = base_delay_seconds
        self.temperature = temperature
        self.reasoning_effort = reasoning_effort
        self.max_tokens = max(1, int(max_tokens))
        self._external_client = http_client
        self._sleep = sleep_fn
        self._rule_engine = rule_engine

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        scenario: Scenario | None = None,
    ) -> ProviderResponse:
        start = time.perf_counter()
        if self.provider == "mock":
            if scenario is None:
                raise ValueError("Mock provider requires scenario object")
            output = run_baseline(self.model, scenario, self._rule_engine)
            raw_json = output.model_dump_json()
            elapsed = (time.perf_counter() - start) * 1000.0
            return ProviderResponse(
                raw_text=raw_json,
                latency_ms=round(elapsed, 3),
                attempts=1,
                usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                raw_api_payload={"mock_baseline": self.model},
            )

        if self.provider == "openai":
            return self._call_openai(system_prompt, user_prompt)
        if self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_prompt)
        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt)
        raise ValueError(f"Unsupported provider: {self.provider!r}")

    def _post_with_retries(
        self,
        url: str,
        *,
        headers: dict[str, str],
        json_body: dict[str, Any],
        params: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], int, float]:
        client = self._external_client or httpx.Client(timeout=self.timeout_seconds)
        owns_client = self._external_client is None
        start = time.perf_counter()
        last_error: str = "Unknown HTTP failure"

        try:
            for attempt in range(1, self.max_retries + 2):
                try:
                    resp = client.post(url, headers=headers, json=json_body, params=params)
                except (httpx.TimeoutException, httpx.TransportError) as exc:
                    last_error = redact_secrets(f"{type(exc).__name__}: {exc}")
                    if attempt <= self.max_retries:
                        self._sleep(self.base_delay_seconds * (2 ** (attempt - 1)))
                        continue
                    raise ProviderError(
                        redact_secrets(
                            f"{self.provider} request failed after {attempt} attempts: {last_error}"
                        )
                    ) from None

                if resp.status_code in RETRYABLE_STATUS_CODES:
                    last_error = redact_secrets(f"HTTP {resp.status_code}: {resp.text[:300]}")
                    if attempt <= self.max_retries:
                        retry_after = resp.headers.get("retry-after")
                        delay = (
                            float(retry_after)
                            if retry_after and retry_after.replace(".", "", 1).isdigit()
                            else self.base_delay_seconds * (2 ** (attempt - 1))
                        )
                        self._sleep(delay)
                        continue
                    raise ProviderError(
                        redact_secrets(
                            f"{self.provider} returned {resp.status_code} after {attempt} attempts: {last_error}"
                        )
                    )

                if resp.status_code >= 400:
                    raise ProviderError(
                        redact_secrets(
                            f"{self.provider} returned non-retryable HTTP {resp.status_code}: {resp.text[:400]}"
                        )
                    )

                elapsed = (time.perf_counter() - start) * 1000.0
                return resp.json(), attempt, round(elapsed, 3)
        finally:
            if owns_client:
                client.close()

        raise ProviderError(f"{self.provider} failed unexpectedly: {last_error}")

    def _call_openai(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        key = self.api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ProviderError("OPENAI_API_KEY environment variable is required for provider='openai'")
        base = (
            self.base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1"
        ).rstrip("/")
        url = f"{base}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "max_completion_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self.reasoning_effort is not None:
            payload["reasoning_effort"] = self.reasoning_effort
        elif self.temperature is not None and not _is_openai_reasoning_family(self.model):
            payload["temperature"] = self.temperature

        data, attempts, latency_ms = self._post_with_retries(
            url,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json_body=payload,
        )
        text = data["choices"][0]["message"]["content"]
        usage_raw = data.get("usage") or {}
        usage = {
            "input_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "output_tokens": int(usage_raw.get("completion_tokens", 0)),
            "total_tokens": int(usage_raw.get("total_tokens", 0)),
        }
        return ProviderResponse(
            raw_text=text,
            latency_ms=latency_ms,
            attempts=attempts,
            usage=usage,
            raw_api_payload=data,
        )

    def _call_anthropic(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        key = self.api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise ProviderError(
                "ANTHROPIC_API_KEY environment variable is required for provider='anthropic'"
            )
        base = (self.base_url or "https://api.anthropic.com/v1").rstrip("/")
        url = f"{base}/messages"
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if self.reasoning_effort is not None:
            payload["thinking"] = {"type": "adaptive"}
            payload["output_config"] = {"effort": self.reasoning_effort}
        elif self.temperature is not None and not _is_anthropic_temperature_deprecated(self.model):
            payload["temperature"] = self.temperature

        data, attempts, latency_ms = self._post_with_retries(
            url,
            headers={
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json_body=payload,
        )
        blocks = data.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        usage_raw = data.get("usage") or {}
        in_tok = int(usage_raw.get("input_tokens", 0))
        out_tok = int(usage_raw.get("output_tokens", 0))
        return ProviderResponse(
            raw_text=text,
            latency_ms=latency_ms,
            attempts=attempts,
            usage={"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok},
            raw_api_payload=data,
        )

    def _call_gemini(self, system_prompt: str, user_prompt: str) -> ProviderResponse:
        key = self.api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise ProviderError("GEMINI_API_KEY environment variable is required for provider='gemini'")
        base = (
            self.base_url or "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        url = f"{base}/models/{self.model}:generateContent"
        gen_config: dict[str, Any] = {
            "responseMimeType": "application/json",
            "maxOutputTokens": self.max_tokens,
        }
        if self.reasoning_effort is not None:
            gen_config["thinkingConfig"] = {"thinkingLevel": self.reasoning_effort.upper()}
        elif self.temperature is not None:
            gen_config["temperature"] = self.temperature

        payload: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_config,
        }
        data, attempts, latency_ms = self._post_with_retries(
            url,
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
            json_body=payload,
        )
        candidates = data.get("candidates") or []
        parts = candidates[0]["content"]["parts"] if candidates else []
        text = "".join(
            p.get("text", "") for p in parts if not p.get("thought", False) and "text" in p
        )
        usage_raw = data.get("usageMetadata") or {}
        in_tok = int(usage_raw.get("promptTokenCount", 0))
        out_tok = int(usage_raw.get("candidatesTokenCount", 0))
        tot_tok = int(usage_raw.get("totalTokenCount", in_tok + out_tok))
        return ProviderResponse(
            raw_text=text,
            latency_ms=latency_ms,
            attempts=attempts,
            usage={"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok},
            raw_api_payload=data,
        )
