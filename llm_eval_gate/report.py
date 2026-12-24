"""JSON and Markdown report rendering."""

from __future__ import annotations

from typing import Any


def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    gates = report["gates"]
    status = "PASS" if gates["passed"] else "FAIL"
    lines = [
        f"# LLM Eval Gate — {status}",
        "",
        f"- Provider: `{report['provider']}`",
        f"- Model: `{report['model']}`",
        f"- Cases: {summary['passed']}/{summary['total']} passed (pass rate {summary['pass_rate']:.2%})",
        f"- Total cost: ${summary['total_cost_usd']:.6f}",
        f"- Average latency: {summary['avg_latency_ms']:.2f} ms",
        "",
        "## Gates",
        "",
        "| Gate | Result | Value | Threshold | Detail |",
        "| --- | --- | --- | --- | --- |",
    ]
    for check in gates["checks"]:
        result = "PASS" if check["passed"] else "FAIL"
        lines.append(
            "| {name} | {result} | {value} | {threshold} | {detail} |".format(
                name=check["name"],
                result=result,
                value=check["value"],
                threshold=check["threshold"],
                detail=str(check["detail"]).replace("|", "\\|"),
            )
        )
    if gates.get("regressions"):
        lines.extend(["", "## Regressions", ""])
        lines.extend(f"- `{case_id}`" for case_id in gates["regressions"])
    failures = [row for row in report["results"] if not row["passed"]]
    lines.extend(["", "## Failed cases", ""])
    if not failures:
        lines.append("None.")
    else:
        for row in failures:
            lines.extend(
                [
                    f"### `{row['id']}` ({row['scorer']})",
                    "",
                    f"- Detail: {row['detail']}",
                    f"- Output: `{str(row['output'])[:500]}`",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"
