"""Command line entry point for llm-eval-gate."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Sequence

from .models import Case
from .providers import MockProvider, OpenAICompatibleProvider, Provider
from .report import render_markdown
from .runner import (
    build_report,
    evaluate_gates,
    load_cases,
    load_gates,
    load_prices,
    run_suite,
)


def _load_json(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def _build_provider(args: argparse.Namespace) -> Provider:
    if args.provider == "mock":
        if not args.mock_responses:
            raise ValueError("--mock-responses is required with --provider mock")
        data = _load_json(args.mock_responses)
        responses = {str(key): str(value) for key, value in data.items()}
        return MockProvider(responses=responses, model=args.model or "mock-model")
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if not args.base_url:
        raise ValueError("--base-url is required for openai-compatible provider")
    return OpenAICompatibleProvider(
        base_url=args.base_url,
        model=args.model or "default",
        api_key=api_key,
        timeout_s=args.timeout_s,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-eval-gate",
        description="Run golden LLM evaluations and enforce pass-rate, cost, latency and regression gates.",
    )
    parser.add_argument("--suite", required=True, help="JSONL golden evaluation suite")
    parser.add_argument("--provider", choices=["mock", "openai-compatible"], default="mock")
    parser.add_argument("--model", default=None)
    parser.add_argument("--mock-responses", default=None, help="JSON map of case id/input -> output text")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="env var containing provider key")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    parser.add_argument("--prices", default=None, help="JSON price table per model")
    parser.add_argument("--gates", default=None, help="JSON gate thresholds")
    parser.add_argument("--baseline", default=None, help="previous JSON report for regression gating")
    parser.add_argument("--out", default=None, help="write JSON report path")
    parser.add_argument("--markdown", default=None, help="write Markdown report path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cases: list[Case] = load_cases(args.suite)
        provider = _build_provider(args)
        prices = load_prices(args.prices)
        thresholds = load_gates(args.gates)
        baseline = _load_json(args.baseline) if args.baseline else None
        results = run_suite(cases, provider, prices)
        summary = {
            "total": len(results),
            "passed": sum(1 for item in results if item.passed),
            "failed": sum(1 for item in results if not item.passed),
            "pass_rate": sum(1 for item in results if item.passed) / len(results) if results else 0.0,
            "avg_latency_ms": round(sum(item.latency_ms for item in results) / len(results), 3)
            if results
            else 0.0,
            "total_cost_usd": round(sum(item.cost_usd for item in results), 8),
            "input_tokens": sum(item.input_tokens for item in results),
            "output_tokens": sum(item.output_tokens for item in results),
        }
        checks, regressions = evaluate_gates(summary, results, thresholds, baseline)
        report = build_report(
            provider_name=provider.name,
            model=provider.model,
            results=results,
            checks=checks,
            regressions=regressions,
            baseline_used=baseline is not None,
        )
        serialized = json.dumps(report, indent=2, sort_keys=True)
        if args.out:
            Path(args.out).write_text(serialized + "\n", encoding="utf-8")
        if args.markdown:
            Path(args.markdown).write_text(render_markdown(report), encoding="utf-8")
        summary = report["summary"]
        print(
            f"{'PASS' if report['gates']['passed'] else 'FAIL'}: "
            f"{summary['passed']}/{summary['total']} passed, "
            f"pass_rate={summary['pass_rate']:.2%}, "
            f"cost_usd={summary['total_cost_usd']:.6f}, "
            f"avg_latency_ms={summary['avg_latency_ms']:.2f}"
        )
        for check in report["gates"]["checks"]:
            print(
                f"  [{'PASS' if check['passed'] else 'FAIL'}] {check['name']}: "
                f"{check['detail']}"
            )
        return 0 if report["gates"]["passed"] else 1
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
