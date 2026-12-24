from __future__ import annotations

from llm_eval_gate.scorers import score_output


def test_exact_is_case_insensitive_when_configured() -> None:
    result = score_output("exact", " hello, ada! ", "Hello, Ada!", {"case_sensitive": False})
    assert result.passed is True
    assert result.score == 1.0


def test_exact_fails_with_detail() -> None:
    result = score_output("exact", "nope", "expected")
    assert result.passed is False
    assert "expected" in result.detail


def test_contains_requires_every_substring() -> None:
    result = score_output("contains", "Refunds within 30 days.", ["30 days", "original payment method"])
    assert result.passed is False
    assert "original payment method" in result.detail


def test_contains_is_case_insensitive_by_default() -> None:
    result = score_output("contains", "REFUND WITHIN 30 DAYS", ["30 days"])
    assert result.passed is True


def test_regex_match_and_invalid_pattern() -> None:
    assert score_output("regex", "TCK-4821", None, {"pattern": r"^TCK-\d{4}$"}).passed is True
    bad = score_output("regex", "x", None, {"pattern": "("})
    assert bad.passed is False
    assert "invalid regex" in bad.detail


def test_json_equals_accepts_fenced_json() -> None:
    output = '```json\n{"label": "positive", "confidence": 0.99}\n```'
    result = score_output("json_equals", output, {"label": "positive", "confidence": 0.99})
    assert result.passed is True


def test_json_equals_reports_invalid_json() -> None:
    result = score_output("json_equals", "not json", {"x": 1})
    assert result.passed is False
    assert "not valid JSON" in result.detail


def test_numeric_close_respects_tolerance() -> None:
    assert score_output("numeric_close", "42.005", 42.0, {"abs_tol": 0.01}).passed is True
    assert score_output("numeric_close", "42.5", 42.0, {"abs_tol": 0.01}).passed is False


def test_unknown_scorer_fails_closed() -> None:
    result = score_output("does-not-exist", "anything", "anything")
    assert result.passed is False
    assert "unknown scorer" in result.detail
