"""Providers: deterministic mock plus a minimal OpenAI-compatible HTTP client."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Mapping, Protocol

from .models import Case, Completion


class Provider(Protocol):
    name: str
    model: str

    def complete(self, case: Case) -> Completion: ...


@dataclass
class MockProvider:
    """Deterministic provider keyed by case id, then by input text, then default."""

    responses: Mapping[str, str]
    model: str = "mock-model"
    latency_ms: float = 1.0
    input_tokens_per_case: int = 10
    output_tokens_per_100_chars: int = 1
    name: str = "mock"

    def complete(self, case: Case) -> Completion:
        if case.id in self.responses:
            text = self.responses[case.id]
        elif case.input in self.responses:
            text = self.responses[case.input]
        elif "*" in self.responses:
            text = self.responses["*"]
        else:
            text = ""
        return Completion(
            text=text,
            latency_ms=self.latency_ms,
            input_tokens=self.input_tokens_per_case,
            output_tokens=max(1, len(text) // 100 * self.output_tokens_per_100_chars),
        )


@dataclass
class OpenAICompatibleProvider:
    """Minimal Chat Completions HTTP provider (stdlib only)."""

    base_url: str
    model: str
    api_key: str | None = None
    timeout_s: float = 30.0
    name: str = "openai-compatible"

    def complete(self, case: Case) -> Completion:
        url = self.base_url.rstrip("/") + "/chat/completions"
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": case.input}],
                "temperature": 0,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"provider HTTP {exc.code}: {detail}") from exc
        except Exception as exc:
            raise RuntimeError(f"provider request failed: {exc}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        try:
            text = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"unexpected provider response shape: {payload!r}") from exc
        usage: dict[str, Any] = payload.get("usage") or {}
        return Completion(
            text=str(text),
            latency_ms=latency_ms,
            input_tokens=int(usage.get("prompt_tokens", max(1, len(case.input) // 4))),
            output_tokens=int(usage.get("completion_tokens", max(1, len(str(text)) // 4))),
        )
