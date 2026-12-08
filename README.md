# agent-eval-kit

Deterministic, dependency-free evaluation toolkit for LLM agents. Define test
cases, record agent traces (tool calls, outputs, timing), score them with
rule-based scorers, and get aggregate reports — no real LLM, no network, no
randomness. Pure Python 3.11+ standard library.

## Features

- **Cases**: `EvalCase` with id, prompt, expected value, scorer configuration,
  and tags; load from dicts, JSON strings, or JSON files.
- **Traces**: record tool calls (name, arguments, result), final output, and
  elapsed time with an injectable clock (`ManualClock`) so timing is fully
  deterministic in tests.
- **Rule-based scorers**: exact match, regex, JSON structure, tool-call
  sequence, and numeric tolerance. Every scorer returns a 0–1 score plus a
  human-readable reason; structural scorers give partial credit per check.
- **Reports**: threshold-based pass rate, per-scorer averages, per-tag
  statistics, and failure lists, as a dict, plain text, or Markdown.
- **Deterministic replay**: scoring is a pure function of (case, trace), so a
  recorded trace re-scores to identical results forever.
- **Any agent**: the runner accepts any callable `prompt -> (output, tool_calls)`
  (plain strings and dicts also work). Agent exceptions become failed cases,
  never crashes. A deterministic fake agent is built in for demos.

## Installation

```bash
pip install agent-eval-kit
```

From source:

```bash
git clone https://github.com/xx6708603-sys/agent-eval-kit.git
cd agent-eval-kit
pip install -e .
```

Or run without installing by putting `src/` on `PYTHONPATH`.

## Quick start

```python
from agent_eval_kit import Runner, load_cases_from_dicts, make_fake_agent

cases = load_cases_from_dicts([
    {"id": "capital", "prompt": "What is the capital of France?",
      "tags": ["geography"],
      "scorers": [{"type": "exact", "expected": "Paris"}]},
    {"id": "math", "prompt": "What is 2 + 2?", "tags": ["math"],
      "scorers": [{"type": "numeric_tolerance", "expected_value": 4, "tolerance": 0.01}]},
])

report = Runner(make_fake_agent(), threshold=1.0).run(cases)
print(report.to_text())
print(report.pass_rate)  # 1.0
```

Bring your own agent — anything callable works:

```python
def my_agent(prompt: str):
    return "Paris", [{"name": "lookup", "arguments": {"query": prompt}}]

report = Runner(my_agent).run(cases)
data = report.to_dict()       # machine-readable
markdown = report.to_markdown()  # for PRs / docs
```

Record and replay traces:

```python
from agent_eval_kit import replay_report

traces = [r.trace for r in report.results]   # traces are JSON-serializable
replayed = replay_report(cases, traces)      # identical scores, guaranteed
```

## Example output

Real output of `PYTHONPATH=src python3 examples/demo.py` (six cases against
the built-in fake agent, one intentionally impossible):

```text
Agent Eval Report
=================
Threshold: 1.00
Cases: 6  Passed: 5  Failed: 1
Pass rate: 83.3%
Mean score: 0.833

Scorer averages:
  exact: 0.500
  json_structure: 1.000
  numeric_tolerance: 1.000
  regex: 1.000
  tool_sequence: 1.000

By tag:
  geography: 1/2 passed (50.0%), mean 0.500
  json: 1/1 passed (100.0%), mean 1.000
  math: 1/1 passed (100.0%), mean 1.000
  tools: 1/1 passed (100.0%), mean 1.000
  weather: 1/1 passed (100.0%), mean 1.000

Cases:
  [PASS] capital: 1.000
      exact: 1.000 - output matches expected exactly
      tool_sequence: 1.000 - all 2 tool checks passed
  [PASS] arithmetic: 1.000
      numeric_tolerance: 1.000 - value 4.0 within tolerance 0.01 of 4
  [PASS] user-json: 1.000
      json_structure: 1.000 - all 5 JSON checks passed
  [PASS] weather: 1.000
      numeric_tolerance: 1.000 - value 21.4 within tolerance 0.5 of 21.5
  [PASS] refund-flow: 1.000
      regex: 1.000 - output matches /Refund issued/
      tool_sequence: 1.000 - all 2 tool checks passed
  [FAIL] impossible: 0.000
      exact: 0.000 - expected 'London', got 'Paris'

Failures: impossible

# Agent Eval Report

- Threshold: 1.00
- Cases: 6 (passed 5, failed 1)
- Pass rate: 83.3%
- Mean score: 0.833

## Scorer averages

| Scorer | Average |
| --- | --- |
| exact | 0.500 |
| json_structure | 1.000 |
| numeric_tolerance | 1.000 |
| regex | 1.000 |
| tool_sequence | 1.000 |

## By tag

| Tag | Passed | Total | Pass rate | Mean score |
| --- | --- | --- | --- | --- |
| geography | 1 | 2 | 50.0% | 0.500 |
| json | 1 | 1 | 100.0% | 1.000 |
| math | 1 | 1 | 100.0% | 1.000 |
| tools | 1 | 1 | 100.0% | 1.000 |
| weather | 1 | 1 | 100.0% | 1.000 |

## Cases

| Case | Result | Score | Details |
| --- | --- | --- | --- |
| capital | PASS | 1.000 | exact=1.000; tool_sequence=1.000 |
| arithmetic | PASS | 1.000 | numeric_tolerance=1.000 |
| user-json | PASS | 1.000 | json_structure=1.000 |
| weather | PASS | 1.000 | numeric_tolerance=1.000 |
| refund-flow | PASS | 1.000 | regex=1.000; tool_sequence=1.000 |
| impossible | FAIL | 0.000 | exact=0.000 |

## Failures

- `impossible`: exact: expected 'London', got 'Paris'

Replay pass rate matches live run: True (83.3%)
```

## Scorers

| Type | Config keys | Behavior |
| --- | --- | --- |
| `exact` | `expected`, `case_sensitive`, `strip` | 1.0 iff output equals expected (after optional strip/case folding) |
| `regex` | `pattern`, `flags` (`"i"`, `"m"`, `"s"`) | 1.0 iff the pattern searches successfully; invalid patterns score 0 with a reason |
| `json_structure` | `required_keys`, `types`, `subset` | Parses JSON output; partial credit per check (keys present, value types, recursive subset match) |
| `tool_sequence` | `expected_sequence`, `required_tools`, `forbidden_tools`, `param_subsets`, `strict` | Partial credit per check; sequence is an ordered subsequence unless `strict`; argument subsets match recursively |
| `numeric_tolerance` | `expected_value`, `tolerance`, `relative_tolerance`, `field` | Full credit within tolerance, linear decay to 0 at 10× tolerance; `field` extracts a dotted path from JSON output |

Scorer configuration lives on each case as plain dicts, so case suites are
just JSON:

```json
{"id": "refund", "prompt": "Refund order A-100", "tags": ["tools"],
  "scorers": [
    {"type": "tool_sequence", "expected_sequence": ["lookup_order", "issue_refund"],
      "param_subsets": {"issue_refund": {"order_id": "A-100"}}}]}
```

A case with no scorers defaults to exact match against its `expected` value.
A case passes when its mean scorer score reaches the runner threshold
(default `1.0`) and the agent did not raise.

## Design notes

- **Determinism first.** Scorers are pure functions; there is no randomness,
  no wall-clock dependence in scoring, and trace timing comes from an
  injectable clock. The same case + trace always yields the same scores,
  which makes replay and regression testing trivial.
- **Failures are data.** Empty outputs, invalid JSON, out-of-order tool
  calls, and agent exceptions all produce scored failures with reasons
  instead of raising, so one bad case never sinks a suite.
- **Partial credit where it helps.** JSON-structure and tool-sequence
  scorers report `passed/total` checks; numeric tolerance decays linearly
  outside the tolerance band. Exact and regex stay binary on purpose.
- **Zero dependencies.** Standard library only, so the kit runs anywhere
  Python 3.11+ runs, including locked-down CI.

## Running the tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

43 tests cover every scorer (including empty output, invalid JSON, sequence
disorder, and parameter mismatch), report aggregation and tag grouping,
threshold behavior, agent-exception handling, and replay consistency.

## License

MIT. See [LICENSE](LICENSE).
