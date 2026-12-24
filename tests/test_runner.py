from __future__ import annotations

import json
from pathlib import Path

import pytest

from llm_eval_gate.models import Case
from llm_eval_gate.providers import MockProvider
from llm_eval_gate.runner import (
    GateThresholds,
    ModelPrice,
    build_report,
    evaluate_gates,
    load_cases,
    load_gates,
    run_suite,
    summarize,
)


def test_mock_provider_is_deterministic_and_metered() -> None:
    case = Case(id="a", input="hi", expected="ok")
    provider = MockProvider(responses={"a": "ok"}, model="m", latency_ms=2.5)
    first = provider.complete(case)
    second = provider.complete(case)
    assert first == second
    assert first.text == "ok"
    assert first.latency_ms == 2.5
    assert first.input_tokens == 10


def test_run_and_gates_pass() -> None:
    cases = [Case(id="a", input="hi", expected="ok"), Case(id="b", input="2+2", expected=4, scorer="numeric_close")]
    provider = MockProvider(responses={"a": "ok", "b": "4"}, model="pricey", latency_ms=5)
    prices = {"pricey": ModelPrice(input_per_million=100.0, output_per_million=200.0)}
    results = run_suite(cases, provider, prices)
    summary = summarize(results)
    assert summary["passed"] == 2
    assert summary["total_cost_usd"] > 0
    checks, regressions = evaluate_gates(
        summary,
        results,
        GateThresholds(min_pass_rate=1.0, max_cost_usd=0.01, max_avg_latency_ms=10.0),
        baseline=None,
    )
    assert all(check.passed for check in checks)
    assert regressions == []


def test_failed_case_fails_gate_and_provider_error_is_a_failed_case() -> None:
    class BrokenProvider:
        name = "broken"
        model = "broken"

        def complete(self, case: Case):
            raise RuntimeError("upstream down")

    cases = [Case(id="a", input="hi", expected="ok")]
    results = run_suite(cases, BrokenProvider(), {})
    assert results[0].passed is False
    assert results[0].error == "upstream down"
    summary = summarize(results)
    checks, _ = evaluate_gates(summary, results, GateThresholds(min_pass_rate=1.0), None)
    assert checks[0].passed is False


def test_baseline_regression_detects_new_failure() -> None:
    baseline = {
        "summary": {"pass_rate": 1.0},
        "results": [
            {"id": "a", "passed": True},
            {"id": "b", "passed": True},
        ],
    }
    results = run_suite(
        [Case(id="a", input="a", expected="ok"), Case(id="b", input="b", expected="ok")],
        MockProvider(responses={"a": "ok", "b": "regressed"}, model="m"),
        {},
    )
    summary = summarize(results)
    checks, regressions = evaluate_gates(summary, results, GateThresholds(min_pass_rate=0.5), baseline)
    regression_check = next(check for check in checks if check.name == "max_regression_drop")
    assert regression_check.passed is False
    assert regressions == ["b"]


def test_load_cases_rejects_duplicate_ids(tmp_path: Path) -> None:
    path = tmp_path / "suite.jsonl"
    path.write_text('{"id":"a","input":"x"}\n{"id":"a","input":"y"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(path)


def test_load_gates_and_build_report_are_json_serializable(tmp_path: Path) -> None:
    gates_path = tmp_path / "gates.json"
    gates_path.write_text(json.dumps({"min_pass_rate": 0.5, "max_cost_usd": 1.0}), encoding="utf-8")
    gates = load_gates(gates_path)
    assert gates.min_pass_rate == 0.5
    assert gates.max_cost_usd == 1.0

    provider = MockProvider(responses={"a": "ok"}, model="m")
    results = run_suite([Case(id="a", input="x", expected="ok")], provider, {})
    report = build_report(
        provider_name=provider.name,
        model=provider.model,
        results=results,
        checks=[],
        regressions=[],
        baseline_used=False,
    )
    json.dumps(report)
    assert report["summary"]["passed"] == 1
