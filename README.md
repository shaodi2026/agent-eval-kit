# agent-eval-kit

**A zero-dependency, offline evaluation harness for LLM agents: deterministic
rule-based scoring, statistical run comparison, regression gating, and
cost/latency accounting — pure Python 3.11+ standard library, no network, no
model API calls.**

You bring any callable agent (your provider wrapper, a recorded trace, or the
built-in fake agent). The kit scores it deterministically, tells you whether a
new version is actually better or just lucky, gates regressions in CI, and
accounts for tokens and latency. 132 tests, ~3,350 lines of source, zero
dependencies.

## Quick start

**Step 1 — get the code.** Clone the repo and run from source (no install
needed), or `pip install .` from the repo root:

```bash
git clone https://github.com/shaodi2026/agent-eval-kit
cd agent-eval-kit
PYTHONPATH=src python3 examples/demo.py
```

**Step 2 — define cases and score your agent.** Cases are plain dicts/JSON;
the agent is any callable `prompt -> output` (optionally returning tool calls):

```python
from agent_eval_kit import Runner, load_cases_from_dicts, make_fake_agent

cases = load_cases_from_dicts([
    {"id": "capital", "prompt": "What is the capital of France?",
     "scorers": [{"type": "exact", "expected": "Paris"}]},
    {"id": "math", "prompt": "What is 2 + 2?",
     "scorers": [{"type": "numeric_tolerance", "expected_value": 4, "tolerance": 0.01}]},
])

report = Runner(make_fake_agent()).run(cases)   # swap in your own callable here
print(f"pass rate {report.pass_rate:.0%}, mean score {report.mean_score:.3f}")
print(report.to_markdown())
```

**Step 3 — compare runs and gate regressions.** Keep a baseline report, run
the candidate, and let explicit thresholds decide pass/fail:

```python
from agent_eval_kit import RegressionConfig, Runner, check_regressions

def agent_v1(prompt): return "Paris" if "france" in prompt.lower() else "4"
def agent_v2(prompt): return "London" if "france" in prompt.lower() else "4"   # regression!

baseline = Runner(agent_v1).run(cases)
candidate = Runner(agent_v2).run(cases)
gate = check_regressions(baseline, candidate, RegressionConfig(max_pass_to_fail=0))
print(gate.to_text())
print("gate passed:", gate.passed)   # in CI: raise SystemExit(0 if gate.passed else 1)
```

(Swap in your own agent callables; a fuller end-to-end version with cost
accounting is in `examples/regression_gate.py`.)

## Features

| Area | What you get |
| --- | --- |
| Cases | `EvalCase` (id, prompt, expected, scorer config, tags, metadata); load from dicts, JSON, JSON files, or JSONL with per-row error reports |
| Traces | Tool calls, output, timing via injectable clock (`ManualClock` for deterministic tests); JSON serialization; deterministic replay |
| Scorers | Exact match, regex, JSON structure (keys/types/subset), tool-call sequence (order/required/forbidden/argument subsets), numeric tolerance — each returns a 0–1 score with a human-readable reason and partial credit where sensible |
| Scorer composition | `weighted`, `all_of` (min/product), `any_of`, `not`, `threshold` — nestable, usable from JSON case configs |
| Reports | Pass rate, per-scorer averages, per-tag stats, failure lists; dict / text / Markdown / self-contained HTML; file writers |
| Statistics | Mean/median/percentiles, Wilson intervals, seeded bootstrap CIs, paired bootstrap, exact sign test, Cohen's dz, pass@k and pass^k |
| Run comparison | Per-case deltas aligned by id, win/tie/loss, pass↔fail flips, bootstrap CI + effect size on the mean difference |
| Regression gate | Thresholds on pass-rate drop, mean-score drop, per-case drops, and pass→fail flips; optional "must be statistically significant" mode; human-readable failure reasons |
| Repeated runs | pass@k / pass^k per case, majority pass rate, always/never/flaky classification, flaky-case detection with flip counts |
| Cost & latency | Token usage attached to traces, caller-supplied pricing table (no baked-in provider prices), cost per case / per pass / per tag, latency percentiles |
| Dataset hygiene | Validation (duplicate ids/prompts, broken scorer configs), near-duplicate detection (token Jaccard), train/test leakage checks, deterministic stratified splits |
| Determinism | Scoring is a pure function of (case, trace); every randomized procedure takes an explicit seed |

## Demo

`PYTHONPATH=src python3 examples/demo.py` evaluates the built-in fake agent
on six cases (one intentionally impossible), prints text + Markdown reports,
and verifies that replaying the recorded traces reproduces the live pass
rate. Exact output:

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

A second demo, `examples/regression_gate.py`, shows the v1-vs-v2 comparison
and regression gate end to end, including cost accounting.

## Benchmarks

Measured on the build machine (Linux x86_64, Python 3.12.3, shared vCPU —
treat absolute numbers as indicative; re-run `benchmarks/bench.py` on your
own hardware). Best of 3 runs after one warmup, seeded synthetic data:

| Benchmark | Time | Throughput |
| --- | ---: | ---: |
| Score 10,000 cases (mixed scorers) | 2,009 ms | 4,977 cases/s |
| Run 1,000 cases end-to-end (fake agent) | 67 ms | 14,925 cases/s |
| Bootstrap mean CI, n=500, 1,000 resamples | 118 ms | 8,447 resamples/s |
| Paired bootstrap diff, n=500, 1,000 resamples | 296 ms | 3,374 resamples/s |
| Compare two 1,000-case reports (bootstrap 2,000) | 1,099 ms | 0.91 comparisons/s |
| Load 10,000 JSONL rows | 285 ms | 35,048 rows/s |
| Near-duplicate scan, 500 cases (O(n²)) | 314 ms | 396,915 pairs/s |
| Repeated-run analysis, 5 runs × 500 cases | 7 ms | 139 analyses/s |
| Render HTML report, 1,000 cases | 19 ms | 52 reports/s |
| Render Markdown report, 1,000 cases | 20 ms | 51 reports/s |

```bash
PYTHONPATH=src python3 benchmarks/bench.py
```

## How it works

### Scorers and composition

Every scorer is a pure function of (case, trace) returning a 0–1
`ScoreResult` with a reason string. Structural scorers award partial credit
per satisfied check, so a JSON answer missing one of three keys scores 2/3
with the failed checks named. Scorers compose declaratively in case configs:

```python
from agent_eval_kit import EvalCase, Step, ToolCall, Trace, score_trace

case = EvalCase.from_dict({
    "id": "refund", "prompt": "refund my order",
    "scorers": [{"type": "weighted", "weights": [2, 1], "scorers": [
        {"type": "tool_sequence", "expected_sequence": ["lookup_order", "issue_refund"]},
        {"type": "not", "scorer": {"type": "regex", "pattern": "error|failed"}},
    ]}],
})
trace = Trace(case_id="refund", final_output="Refund issued.")
trace.steps.append(Step(kind="tool_call", tool_call=ToolCall(name="lookup_order")))
trace.steps.append(Step(kind="tool_call", tool_call=ToolCall(name="issue_refund")))
print(score_trace(case, trace)[0].score)   # 1.0
```

### Statistical comparison

A pass-rate difference on 50 cases can be pure noise. `compare_reports`
aligns two reports by case id and reports per-case deltas, win/tie/loss
counts, pass↔fail flips, a paired-bootstrap confidence interval for the mean
score difference, an exact sign test, and Cohen's dz — all seeded and
reproducible. `check_regressions` turns that into a gate with thresholds you
control, including a `require_significant` mode where aggregate drops only
fail the gate when the bootstrap CI excludes zero.

### Repeated runs: pass@k, pass^k, flakiness

For stochastic agents, one run is an anecdote. `analyze_repeated` takes N
reports of the same dataset and computes per-case pass@k (probability at
least one of k attempts passes, unbiased combinatorial estimator), pass^k
(probability all k pass — the reliability view), majority pass rate, and
flaky classification. `detect_flaky` lists cases whose outcome flips across
runs, ranked by flakiness.

### Datasets: JSONL, validation, leakage

```python
from agent_eval_kit import load_cases_jsonl, validate_dataset

text = "\n".join([
    '{"id": "cap", "prompt": "capital of france", "scorers": [{"type": "exact", "expected": "Paris"}]}',
    '{"id": "bad-row", "prompt": ',
    '{"id": "sum", "prompt": "2 + 2", "scorers": [{"type": "numeric_tolerance", "expected_value": 4, "tolerance": 0.01}]}',
])
loaded = load_cases_jsonl(text)
print(f"loaded {len(loaded.cases)} cases, {len(loaded.errors)} bad rows")
for err in loaded.errors:
    print(f"  line {err.line}: {err.message}")
print("dataset ok:", validate_dataset(loaded.cases).ok)
```

JSONL loading never aborts on the first bad row: valid cases load, and every
broken row is reported with its line number. `validate_dataset` additionally
flags duplicate prompts, scorer configs that fail to build, and
near-duplicate prompts (token-set Jaccard similarity). `check_leakage`
verifies a test set does not leak into train (shared ids, exact prompt
overlap, near-duplicates), and `stratified_split` makes deterministic
tag-stratified train/test splits.

### Cost and latency accounting

The kit never calls a model API, so it cannot observe usage by itself —
usage is attached to traces explicitly and priced against a pricing table
you supply (no provider prices are baked in, because rates change and stale
prices make every figure quietly wrong):

```python
from agent_eval_kit import (
    ModelPricing, PricingTable, Runner, attach_usage,
    load_cases_from_dicts, make_fake_agent, summarize_costs,
)

report = Runner(make_fake_agent()).run(load_cases_from_dicts([
    {"id": "cap", "prompt": "What is the capital of France?",
     "scorers": [{"type": "exact", "expected": "Paris"}]},
    {"id": "sum", "prompt": "What is 2 + 2?",
     "scorers": [{"type": "numeric_tolerance", "expected_value": 4, "tolerance": 0.01}]},
]))
attach_usage(report, {"cap": {"prompt_tokens": 100, "completion_tokens": 10},
                      "sum": {"prompt_tokens": 100, "completion_tokens": 10}})
costs = summarize_costs(report, PricingTable(default=ModelPricing(1.0, 2.0)))
print(f"run cost: {costs.total_cost:.2f} {costs.currency}")
```

`summarize_costs` reports total spend, cost per case, cost per passing case,
per-tag cost, cases missing usage or pricing, and latency percentiles from
the trace clock.

### Reports and export

Reports render as dict, plain text, Markdown, or a single self-contained
HTML file (inline CSS, all agent output HTML-escaped — agent text is
untrusted). `write_report` / `write_comparison` pick the format from the
file suffix. Comparisons and regression gates have their own Markdown/HTML
renderers.

## FAQ

**Does it call an LLM or need an API key?** No. It is an offline harness:
your agent callable may wrap a provider SDK, but the kit itself makes no
network calls and needs no keys. The built-in fake agent and recorded-trace
replay make the whole pipeline testable offline.

**Why rule-based scorers instead of LLM-as-judge?** Determinism and cost.
Rule-based scores are reproducible forever (same trace, same score), free,
and explainable check-by-check. For open-ended quality judgments you can
still plug in your own scorer object — anything with `name` and
`score(case, trace)` works — but the kit ships no judge of its own.

**How do I evaluate a stochastic agent?** Run it N times and use
`analyze_repeated` for pass@k / pass^k / flakiness instead of trusting a
single pass rate. For before/after decisions, `check_regressions` with
`require_significant=True` avoids gating on noise.

**Can it run in CI?** Yes — that is the regression gate's job. It produces a
verdict with reasons; exit non-zero on `gate.passed == False`. The repo
ships a GitHub Actions workflow at `ci/tests.yml` (move it to
`.github/workflows/` to enable).

**How large can datasets get?** Scoring is linear and fast (see benchmarks).
Near-duplicate and leakage scans are O(n²) in case count, which is fine for
typical eval sets (hundreds to a few thousand cases) and documented as such.

**Where do token counts come from?** From you: `attach_usage` or
`trace.metadata["usage"]`, in OpenAI/Anthropic-style shapes. Cases without
usage are reported, not silently priced at zero.

## How this differs from heavyweight eval frameworks

Full eval platforms (hosted dashboards, dataset registries, provider
integrations, LLM judges, experiment tracking) solve a broader problem and
are the right tool when you need collaboration, hosted storage, or managed
judges. agent-eval-kit deliberately solves the narrower problem of
*trustworthy offline measurement*:

- **Zero dependencies, stdlib only** — it runs anywhere Python 3.11+ runs,
  including locked-down CI, and there is no dependency tree to audit.
- **Deterministic by construction** — injectable clocks, seeded bootstrap,
  pure scoring; a result can be reproduced byte-for-byte months later.
- **Statistics first** — CIs, sign tests, effect sizes, and pass@k are core,
  not add-ons, so "v2 is better" comes with evidence.
- **No service, no account, no telemetry** — reports are files you own.

The trade-off is equally explicit: no hosted UI, no built-in model
providers, no LLM judge, no dataset hosting. If you need those, use a
platform; if you need a small, auditable measurement layer you can vendor
into a repo, this is it.

## Development

```bash
PYTHONPATH=src python3 -m unittest discover -s tests   # 132 tests
PYTHONPATH=src python3 examples/demo.py
PYTHONPATH=src python3 examples/regression_gate.py
PYTHONPATH=src python3 benchmarks/bench.py
```

Tests include randomized reference checks: aggregate statistics against the
`statistics` module, bootstrap intervals against brute-force enumeration,
pass@k against subset enumeration, and ranking against naive sorts — all
with fixed seeds. CI workflow content lives at `ci/tests.yml` (Python
3.11/3.12, unittest).

## License

MIT. See `LICENSE`.
