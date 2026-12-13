"""Deterministic secret redaction helpers for HTTP exceptions, logs, and serialized outputs."""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_REDACTED = "[REDACTED]"

_SENSITIVE_QUERY_KEYS: frozenset[str] = frozenset(
    {
        "key",
        "api_key",
        "apikey",
        "api-key",
        "token",
        "access_token",
        "auth",
        "secret",
        "password",
        "passwd",
    }
)

_SENSITIVE_HEADER_KEYS: frozenset[str] = frozenset(
    {
        "authorization",
        "x-api-key",
        "x-goog-api-key",
        "api-key",
        "api_key",
        "apikey",
        "proxy-authorization",
    }
)

# Compiled patterns covering OpenAI, Anthropic, Gemini, GitHub, Prime Intellect, Bearer & query keys
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Query-string API keys (?key=... or &key=...)
    (re.compile(r"([?&]key=)([^&\s'\"<>]+)", re.IGNORECASE), rf"\1{_REDACTED}"),
    # Authorization: Bearer <token>
    (re.compile(r"(Authorization\s*[:=]\s*Bearer\s+)([^\s'\",;]+)", re.IGNORECASE), rf"\1{_REDACTED}"),
    (re.compile(r"\b(Bearer\s+)([A-Za-z0-9._\-]{12,})"), rf"\1{_REDACTED}"),
    # Header-style inline dumps (x-api-key: <val>, x-goog-api-key: <val>)
    (
        re.compile(r"((?:x-api-key|x-goog-api-key)\s*[:=]\s*['\"]?)([^\s'\",;}]+)", re.IGNORECASE),
        rf"\1{_REDACTED}",
    ),
    # Provider key prefixes (OpenAI sk-/sk-proj-, Anthropic sk-ant-, Gemini AIza, GitHub, Prime)
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_\-]{16,}\b"), _REDACTED),
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b"), _REDACTED),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), _REDACTED),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), _REDACTED),
    (re.compile(r"\bpit_[A-Za-z0-9_\-]{16,}\b"), _REDACTED),
)


def redact_secrets(text: str) -> str:
    """Scrub API keys, bearer tokens, and auth query parameters from any string."""
    if not text:
        return text
    cleaned = text
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def redact_url(url: str | None) -> str | None:
    """Strip embedded userinfo credentials and sensitive query parameters from a URL."""
    if not url:
        return url
    parts = urlsplit(url.strip())
    netloc = parts.netloc
    if "@" in netloc:
        _, hostport = netloc.rsplit("@", 1)
        netloc = f"{_REDACTED}@{hostport}"
    query = parts.query
    if query:
        pairs = parse_qsl(query, keep_blank_values=True)
        redacted_pairs = [
            (k, _REDACTED if k.strip().lower() in _SENSITIVE_QUERY_KEYS else redact_secrets(v))
            for k, v in pairs
        ]
        query = urlencode(redacted_pairs)
    rebuilt = urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))
    return redact_secrets(rebuilt)


def redact_obj(obj: Any) -> Any:
    """Recursively strip sensitive header keys and redact secret substrings from JSON-like data."""
    if isinstance(obj, str):
        return redact_secrets(obj)
    if isinstance(obj, dict):
        sanitized: dict[Any, Any] = {}
        for k, v in obj.items():
            if isinstance(k, str) and k.strip().lower() in _SENSITIVE_HEADER_KEYS:
                sanitized[k] = _REDACTED
            else:
                sanitized[k] = redact_obj(v)
        return sanitized
    if isinstance(obj, list):
        return [redact_obj(item) for item in obj]
    if isinstance(obj, tuple):
        return tuple(redact_obj(item) for item in obj)
    return obj
