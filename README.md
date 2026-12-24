# llm-eval-gate

A dependency-free Python CLI for **LLM prompt/model release gates**. It runs a golden JSONL suite, scores outputs, compares against a baseline report, and fails CI when pass rate, cost, latency, or regression thresholds are violated.

This is an independent prototype tested against deterministic mock providers and a local HTTP server. It is not deployed in production and has no live-provider test credentials.

## Why

Changing a prompt or model can silently break structured output, required phrases, numeric answers, or cost/latency budgets. `llm-eval-gate` makes those checks explicit and CI-friendly:

- golden cases in JSONL
- five deterministic scorers (`exact`, `contains`, `regex`, `json_equals`, `numeric_close`)
- per-run summary: pass rate, token totals, cost, average latency
- gates: minimum pass rate, max total cost, max average latency, and baseline regression drop
- JSON + Markdown reports, exit code `0` pass / `1` gate failure / `2` usage error
- mock provider for offline CI plus a minimal OpenAI-compatible `/chat/completions` provider (stdlib `urllib`, API key read from env and never logged)

## Quick start

Requires Python 3.11+.

```bash
python -m pytest -q
python -m llm_eval_gate \
  --suite examples/support_suite.jsonl \
  --provider mock --model mock-model \
  --mock-responses examples/mock_responses.json \
  --prices examples/prices.json \
  --gates examples/gates.json \
  --out report.json --markdown report.md
```

Output from the included example:

```text
PASS: 5/5 passed, pass_rate=100.00%, cost_usd=0.000032, avg_latency_ms=1.00
  [PASS] min_pass_rate: pass_rate 1.0000 vs minimum 1.0000
  [PASS] max_cost_usd: total cost $0.000032 vs budget $0.010000
  [PASS] max_avg_latency_ms: avg latency 1.00 ms vs budget 50.00 ms
```

Run a local check with **20 passed**:

```text
20 passed in 1.20s
```

## Suite format

One JSON object per line:

```json
{"id":"sentiment-json","input":"Classify sentiment: I love it.","expected":{"label":"positive","confidence":0.99},"scorer":"json_equals","tags":["structured"]}
```

Supported scorers:

| Scorer | Behavior |
| --- | --- |
| `exact` | exact string match after optional `strip` (default true) and `case_sensitive` (default true) |
| `contains` | every expected substring must appear (case-insensitive by default) |
| `regex` | `scorer_config.pattern` must search-match; supports `ignore_case` and `multiline` |
| `json_equals` | parses JSON output (including fenced JSON) and compares structurally |
| `numeric_close` | parses a number and compares with `abs_tol` / `rel_tol` |

Unknown scorer names fail closed.

## Gates

`examples/gates.json`:

```json
{
  "min_pass_rate": 1.0,
  "max_cost_usd": 0.01,
  "max_avg_latency_ms": 50.0,
  "max_regression_drop": 0.0
}
```

Pass a previous JSON report with `--baseline report.json`. The gate computes a pass-rate drop and lists any case that passed in the baseline and now fails. Any failed gate causes exit code `1`.

Prices are configuration, not facts. Supply your own table:

```json
{
  "my-model": {"input_per_million": 0.5, "output_per_million": 1.5}
}
```

## Provider usage

Mock provider:

```bash
python -m llm_eval_gate --suite suite.jsonl --provider mock \
  --mock-responses responses.json --model mock-model
```

OpenAI-compatible endpoint:

```bash
export OPENAI_API_KEY="..."
python -m llm_eval_gate --suite suite.jsonl \
  --provider openai-compatible --model my-model \
  --base-url https://api.example.com/v1 --api-key-env OPENAI_API_KEY
```

## CI

See `.github/workflows/ci.yml`: installs pytest, runs the test suite, executes the example gate, and uploads `report.json` / `report.md` as artifacts.

## Project layout

```text
llm_eval_gate/
  cli.py        argparse entry point + exit codes
  models.py     Case, Completion, ScoreResult, CaseResult
  providers.py  MockProvider + OpenAI-compatible HTTP provider
  scorers.py    deterministic scoring registry
  runner.py     suite loading, pricing, gate checks, baseline comparison
  report.py     JSON + Markdown report rendering
examples/       sample suite, mock responses, prices, gates
tests/          scorers, runner/gates, HTTP provider, CLI
```

## Limits

- Deterministic scorers are not semantic judges; use another evaluation layer for open-ended quality.
- Live provider calls are not exercised in tests to avoid network/credentials; a local HTTP server test covers request/response handling.
- Token counts in mock mode are synthetic; live mode reads `usage.prompt_tokens` / `usage.completion_tokens` when present.
- No persistence, dashboard, or multi-run trend database.
