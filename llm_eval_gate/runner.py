"""Suite evaluation and release-gate comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from .models import Case, CaseResult
from .providers import Provider
from .scorers import SCORERS, score_output


@dataclass(frozen=True)
class ModelPrice:
    input_per_million: float = 0.0
    output_per_million: float = 0.0

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (
            input_tokens / 1_000_000.0 * self.input_per_million
            + output_tokens / 1_000_000.0 * self.output_per_million
        )


@dataclass(frozen=True)
class GateThresholds:
    min_pass_rate: float = 1.0
    max_cost_usd: float | None = None
    max_avg_latency_ms: float | None = None
    max_regression_drop: float = 0.0


@dataclass(frozen=True)
class GateCheck:
    name: str
    passed: bool
    value: Any
    threshold: Any
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "value": self.value,
            "threshold": self.threshold,
            "detail": self.detail,
        }


def load_cases(path: str | Path) -> list[Case]:
    cases: list[Case] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: expected a JSON object")
            if "id" not in row or "input" not in row:
                raise ValueError(f"{path}:{line_no}: id and input are required")
            case_id = str(row["id"])
            if case_id in seen:
                raise ValueError(f"{path}:{line_no}: duplicate case id {case_id!r}")
            seen.add(case_id)
            scorer = str(row.get("scorer", "exact"))
            if scorer not in SCORERS:
                raise ValueError(f"{path}:{line_no}: unknown scorer {scorer!r}")
            tags = row.get("tags") or []
            if not isinstance(tags, list):
                raise ValueError(f"{path}:{line_no}: tags must be a list")
            cases.append(
                Case(
                    id=case_id,
                    input=str(row["input"]),
                    expected=row.get("expected"),
                    scorer=scorer,
                    scorer_config=dict(row.get("scorer_config") or {}),
                    tags=tuple(str(tag) for tag in tags),
                    metadata=dict(row.get("metadata") or {}),
                )
            )
    if not cases:
        raise ValueError(f"{path}: suite contains no cases")
    return cases


def load_prices(path: str | Path | None) -> dict[str, ModelPrice]:
    if path is None:
        return {}
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("price file must be a JSON object keyed by model")
    prices: dict[str, ModelPrice] = {}
    for model, value in data.items():
        if not isinstance(value, dict):
            raise ValueError(f"price for {model!r} must be an object")
        prices[model] = ModelPrice(
            input_per_million=float(value.get("input_per_million", 0.0)),
            output_per_million=float(value.get("output_per_million", 0.0)),
        )
    return prices


def load_gates(path: str | Path | None) -> GateThresholds:
    if path is None:
        return GateThresholds()
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("gates file must be a JSON object")
    return GateThresholds(
        min_pass_rate=float(data.get("min_pass_rate", 1.0)),
        max_cost_usd=None if data.get("max_cost_usd") is None else float(data["max_cost_usd"]),
        max_avg_latency_ms=None
        if data.get("max_avg_latency_ms") is None
        else float(data["max_avg_latency_ms"]),
        max_regression_drop=float(data.get("max_regression_drop", 0.0)),
    )


def _price_for(model: str, prices: dict[str, ModelPrice]) -> ModelPrice:
    return prices.get(model, prices.get("*", ModelPrice()))


def evaluate_case(case: Case, provider: Provider, prices: dict[str, ModelPrice]) -> CaseResult:
    price = _price_for(provider.model, prices)
    try:
        completion = provider.complete(case)
        error: str | None = None
    except Exception as exc:  # provider failures are a failed case, not a crash
        return CaseResult(
            id=case.id,
            input=case.input,
            output="",
            expected=case.expected,
            scorer=case.scorer,
            passed=False,
            score=0.0,
            detail=f"provider error: {exc}",
            latency_ms=0.0,
            input_tokens=0,
            output_tokens=0,
            cost_usd=0.0,
            tags=case.tags,
            error=str(exc),
        )
    scored = score_output(case.scorer, completion.text, case.expected, case.scorer_config)
    return CaseResult(
        id=case.id,
        input=case.input,
        output=completion.text,
        expected=case.expected,
        scorer=case.scorer,
        passed=scored.passed,
        score=scored.score,
        detail=scored.detail,
        latency_ms=completion.latency_ms,
        input_tokens=completion.input_tokens,
        output_tokens=completion.output_tokens,
        cost_usd=price.cost(completion.input_tokens, completion.output_tokens),
        tags=case.tags,
        error=error,
    )


def run_suite(cases: Iterable[Case], provider: Provider, prices: dict[str, ModelPrice]) -> list[CaseResult]:
    return [evaluate_case(case, provider, prices) for case in cases]


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    total = len(results)
    passed = sum(1 for item in results if item.passed)
    total_cost = sum(item.cost_usd for item in results)
    avg_latency = sum(item.latency_ms for item in results) / total if total else 0.0
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / total if total else 0.0,
        "avg_latency_ms": round(avg_latency, 3),
        "total_cost_usd": round(total_cost, 8),
        "input_tokens": sum(item.input_tokens for item in results),
        "output_tokens": sum(item.output_tokens for item in results),
    }


def evaluate_gates(
    summary: dict[str, Any],
    results: list[CaseResult],
    thresholds: GateThresholds,
    baseline: dict[str, Any] | None,
) -> tuple[list[GateCheck], list[str]]:
    checks: list[GateCheck] = []
    pass_rate = float(summary["pass_rate"])
    checks.append(
        GateCheck(
            name="min_pass_rate",
            passed=pass_rate >= thresholds.min_pass_rate,
            value=round(pass_rate, 6),
            threshold=thresholds.min_pass_rate,
            detail=f"pass_rate {pass_rate:.4f} vs minimum {thresholds.min_pass_rate:.4f}",
        )
    )
    if thresholds.max_cost_usd is not None:
        cost = float(summary["total_cost_usd"])
        checks.append(
            GateCheck(
                name="max_cost_usd",
                passed=cost <= thresholds.max_cost_usd,
                value=cost,
                threshold=thresholds.max_cost_usd,
                detail=f"total cost ${cost:.6f} vs budget ${thresholds.max_cost_usd:.6f}",
            )
        )
    if thresholds.max_avg_latency_ms is not None:
        latency = float(summary["avg_latency_ms"])
        checks.append(
            GateCheck(
                name="max_avg_latency_ms",
                passed=latency <= thresholds.max_avg_latency_ms,
                value=latency,
                threshold=thresholds.max_avg_latency_ms,
                detail=f"avg latency {latency:.2f} ms vs budget {thresholds.max_avg_latency_ms:.2f} ms",
            )
        )
    regressions: list[str] = []
    if baseline is not None:
        prior = {
            str(row["id"]): bool(row.get("passed"))
            for row in baseline.get("results", [])
            if isinstance(row, dict) and "id" in row
        }
        regressions = [
            item.id for item in results if prior.get(item.id) is True and item.passed is False
        ]
        baseline_rate = float((baseline.get("summary") or {}).get("pass_rate", 0.0))
        drop = max(0.0, baseline_rate - pass_rate)
        checks.append(
            GateCheck(
                name="max_regression_drop",
                passed=drop <= thresholds.max_regression_drop,
                value=round(drop, 6),
                threshold=thresholds.max_regression_drop,
                detail=(
                    f"pass_rate drop {drop:.4f} vs allowed {thresholds.max_regression_drop:.4f}; "
                    f"new failures={regressions}"
                ),
            )
        )
    return checks, regressions


def build_report(
    *,
    provider_name: str,
    model: str,
    results: list[CaseResult],
    checks: list[GateCheck],
    regressions: list[str],
    baseline_used: bool,
) -> dict[str, Any]:
    summary = summarize(results)
    return {
        "schema_version": 1,
        "provider": provider_name,
        "model": model,
        "summary": summary,
        "gates": {
            "passed": all(check.passed for check in checks),
            "checks": [check.to_dict() for check in checks],
            "regressions": regressions,
            "baseline_used": baseline_used,
        },
        "results": [item.to_dict() for item in results],
    }
