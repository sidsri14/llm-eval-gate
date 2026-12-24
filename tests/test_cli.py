from __future__ import annotations

import json
from pathlib import Path

from llm_eval_gate.cli import main


def _write_inputs(tmp_path: Path, response_text: str) -> dict[str, str]:
    suite = tmp_path / "suite.jsonl"
    suite.write_text(json.dumps({"id": "a", "input": "say ok", "expected": "ok"}) + "\n", encoding="utf-8")
    responses = tmp_path / "responses.json"
    responses.write_text(json.dumps({"a": response_text}), encoding="utf-8")
    prices = tmp_path / "prices.json"
    prices.write_text(json.dumps({"m": {"input_per_million": 1, "output_per_million": 1}}), encoding="utf-8")
    gates = tmp_path / "gates.json"
    gates.write_text(json.dumps({"min_pass_rate": 1.0, "max_cost_usd": 0.01}), encoding="utf-8")
    return {"suite": str(suite), "responses": str(responses), "prices": str(prices), "gates": str(gates)}


def test_cli_passes_and_writes_reports(tmp_path: Path, capsys) -> None:
    inputs = _write_inputs(tmp_path, "ok")
    out = tmp_path / "report.json"
    md = tmp_path / "report.md"
    code = main(
        [
            "--suite", inputs["suite"],
            "--provider", "mock",
            "--model", "m",
            "--mock-responses", inputs["responses"],
            "--prices", inputs["prices"],
            "--gates", inputs["gates"],
            "--out", str(out),
            "--markdown", str(md),
        ]
    )
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8"))["gates"]["passed"] is True
    assert "# LLM Eval Gate — PASS" in md.read_text(encoding="utf-8")
    assert "PASS" in capsys.readouterr().out


def test_cli_fails_gate_on_wrong_output(tmp_path: Path) -> None:
    inputs = _write_inputs(tmp_path, "wrong")
    code = main(
        [
            "--suite", inputs["suite"],
            "--mock-responses", inputs["responses"],
            "--model", "m",
            "--gates", inputs["gates"],
        ]
    )
    assert code == 1


def test_cli_usage_error_returns_two(tmp_path: Path) -> None:
    suite = tmp_path / "suite.jsonl"
    suite.write_text(json.dumps({"id": "a", "input": "x"}) + "\n", encoding="utf-8")
    code = main(["--suite", str(suite), "--provider", "mock"])
    assert code == 2
