"""Data models for llm-eval-gate."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Case:
    """One golden evaluation case."""

    id: str
    input: str
    expected: Any = None
    scorer: str = "exact"
    scorer_config: dict[str, Any] = field(default_factory=dict)
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Completion:
    """Provider completion plus metering data."""

    text: str
    latency_ms: float
    input_tokens: int
    output_tokens: int


@dataclass(frozen=True)
class ScoreResult:
    """Outcome of one scorer."""

    passed: bool
    score: float
    detail: str


@dataclass
class CaseResult:
    """Evaluation outcome for a single case."""

    id: str
    input: str
    output: str
    expected: Any
    scorer: str
    passed: bool
    score: float
    detail: str
    latency_ms: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    tags: tuple[str, ...] = ()
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "input": self.input,
            "output": self.output,
            "expected": self.expected,
            "scorer": self.scorer,
            "passed": self.passed,
            "score": self.score,
            "detail": self.detail,
            "latency_ms": round(self.latency_ms, 3),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 8),
            "tags": list(self.tags),
            "error": self.error,
        }
