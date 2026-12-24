"""Deterministic, dependency-free scorers for LLM outputs."""

from __future__ import annotations

import json
import math
import re
from typing import Any, Callable

from .models import ScoreResult


def _normalize(value: str, *, strip: bool, case_sensitive: bool) -> str:
    if strip:
        value = value.strip()
    if not case_sensitive:
        value = value.casefold()
    return value


def score_exact(output: str, expected: Any, config: dict[str, Any] | None = None) -> ScoreResult:
    config = config or {}
    strip = bool(config.get("strip", True))
    case_sensitive = bool(config.get("case_sensitive", True))
    expected_text = expected if isinstance(expected, str) else json.dumps(expected, sort_keys=True)
    actual = _normalize(output, strip=strip, case_sensitive=case_sensitive)
    want = _normalize(expected_text, strip=strip, case_sensitive=case_sensitive)
    ok = actual == want
    return ScoreResult(ok, 1.0 if ok else 0.0, "exact match" if ok else f"expected {want!r}, got {actual!r}")


def score_contains(output: str, expected: Any, config: dict[str, Any] | None = None) -> ScoreResult:
    config = config or {}
    case_sensitive = bool(config.get("case_sensitive", False))
    needles = expected if isinstance(expected, list) else [expected]
    haystack = output if case_sensitive else output.casefold()
    missing: list[str] = []
    for needle in needles:
        text = str(needle)
        if not case_sensitive:
            text = text.casefold()
        if text not in haystack:
            missing.append(str(needle))
    if missing:
        return ScoreResult(False, 0.0, f"missing substrings: {missing!r}")
    return ScoreResult(True, 1.0, f"all {len(needles)} substring(s) present")


def score_regex(output: str, expected: Any, config: dict[str, Any] | None = None) -> ScoreResult:
    config = config or {}
    pattern = str(config.get("pattern", expected))
    flags = 0
    if config.get("ignore_case"):
        flags |= re.IGNORECASE
    if config.get("multiline"):
        flags |= re.MULTILINE
    try:
        match = re.search(pattern, output, flags)
    except re.error as exc:
        return ScoreResult(False, 0.0, f"invalid regex: {exc}")
    if match is None:
        return ScoreResult(False, 0.0, f"pattern {pattern!r} did not match")
    return ScoreResult(True, 1.0, f"matched {match.group(0)!r}")


def _parse_json_candidate(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Allow fenced or prefixed output by trying the outermost object/array.
        starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
        if not starts:
            raise
        start = min(starts)
        ends = [i for i in (text.rfind("}"), text.rfind("]")) if i >= start]
        if not ends:
            raise
        return json.loads(text[start : max(ends) + 1])


def score_json_equals(output: str, expected: Any, config: dict[str, Any] | None = None) -> ScoreResult:
    try:
        actual = _parse_json_candidate(output)
    except json.JSONDecodeError as exc:
        return ScoreResult(False, 0.0, f"output is not valid JSON: {exc}")
    want = expected
    if isinstance(expected, str):
        try:
            want = json.loads(expected)
        except json.JSONDecodeError:
            want = expected
    ok = actual == want
    return ScoreResult(ok, 1.0 if ok else 0.0, "JSON equal" if ok else f"expected {want!r}, got {actual!r}")


def score_numeric_close(output: str, expected: Any, config: dict[str, Any] | None = None) -> ScoreResult:
    config = config or {}
    abs_tol = float(config.get("abs_tol", 0.0))
    rel_tol = float(config.get("rel_tol", 0.0))
    text = output.strip().replace(",", "")
    try:
        actual_value = float(text)
        wanted_value = float(expected)
    except (TypeError, ValueError) as exc:
        return ScoreResult(False, 0.0, f"numeric parse failed: {exc}")
    ok = math.isclose(actual_value, wanted_value, rel_tol=rel_tol, abs_tol=abs_tol)
    return ScoreResult(
        ok,
        1.0 if ok else 0.0,
        f"expected {wanted_value}, got {actual_value} (abs_tol={abs_tol}, rel_tol={rel_tol})",
    )


Scorer = Callable[[str, Any, dict[str, Any] | None], ScoreResult]

SCORERS: dict[str, Scorer] = {
    "exact": score_exact,
    "contains": score_contains,
    "regex": score_regex,
    "json_equals": score_json_equals,
    "numeric_close": score_numeric_close,
}


def score_output(
    scorer: str,
    output: str,
    expected: Any,
    config: dict[str, Any] | None = None,
) -> ScoreResult:
    """Run a named scorer. Unknown scorer names fail closed."""

    fn = SCORERS.get(scorer)
    if fn is None:
        return ScoreResult(False, 0.0, f"unknown scorer {scorer!r}; available={sorted(SCORERS)}")
    return fn(output, expected, config)
