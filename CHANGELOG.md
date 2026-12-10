# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-12-11

### Added

- Statistics module (`stats`): descriptive summaries and linear-interpolation
  percentiles, Wilson score intervals, seeded percentile-bootstrap CIs for a
  mean, paired bootstrap for two-run mean differences (CI + p-value), exact
  sign test (normal approximation above 500 pairs), Cohen's dz effect size,
  and unbiased pass@k / pass^k estimators.
- Scorer composition (`compose`): `WeightedScorer`, `AllOfScorer` (min or
  product), `AnyOfScorer`, `NegatedScorer`, and `ThresholdScorer`, all
  nestable and buildable from case JSON configs via the new scorer types
  `weighted`, `all_of`, `any_of`, `not`, and `threshold`.
- Run comparison and regression gating (`compare`): per-case deltas aligned
  by case id, win/tie/loss and pass↔fail flip counts, bootstrap CI + sign
  test + effect size on the mean difference, and `check_regressions` with
  configurable thresholds (pass-rate drop, mean-score drop, per-case drops,
  pass→fail flips, optional significance requirement) producing a CI-ready
  verdict with human-readable reasons.
- Repeated-run metrics (`metrics`): per-case pass@k/pass^k, majority pass
  rate, always/never/flaky classification, flaky-case detection with flip
  counts, score summaries, histograms, and deterministic case ranking.
- Cost and latency accounting (`cost`): `TokenUsage` parsing for common
  provider shapes, caller-supplied `PricingTable` (no baked-in prices),
  `attach_usage`, and `summarize_costs` (total spend, cost per case/pass/tag,
  latency percentiles, explicit missing-usage/unpriced reporting).
- Dataset hygiene (`dataset`): JSONL import with per-row error reports
  (line numbers, duplicate-id detection) and export; dataset validation
  (duplicate ids/prompts, unbuildable scorer configs, empty prompts);
  near-duplicate detection via token Jaccard similarity; train/test leakage
  checks; deterministic tag-stratified splits.
- Report export (`export`): self-contained HTML reports (inline CSS, agent
  output escaped), comparison/regression/repeated-run Markdown and HTML
  renderers, and `write_report` / `write_comparison` file writers.
- `benchmarks/bench.py` with seeded synthetic workloads and measured
  timings; `examples/regression_gate.py` demonstrating the full
  compare → gate → cost workflow; `llms.txt`; CI workflow at `ci/tests.yml`.
- 89 new tests (132 total), including randomized reference checks against
  the `statistics` module, brute-force bootstrap enumeration, pass@k subset
  enumeration, and naive-sort ranking references.

### Changed

- Version bumped to 2.0.0 (major: the public API surface grew from a
  scorer/runner toolkit to a full evaluation harness; all 0.1.0 APIs are
  unchanged and backward compatible).
- `build_scorer` now recognizes composite scorer types; its unknown-type
  error message lists them.

## [0.1.0] - 2026-12-08

### Added

- `EvalCase` definitions loadable from dicts, JSON strings, and JSON files,
  with tags, expected values, and per-case scorer configuration.
- Trace recording (`Trace`, `Step`, `ToolCall`, `TraceRecorder`) with an
  injectable clock (`ManualClock` / `SystemClock`) for deterministic timing,
  plus JSON serialization for recorded traces.
- Five deterministic rule-based scorers, each returning a 0–1 score with a
  human-readable reason: exact match, regex, JSON structure (required keys,
  value types, recursive subset), tool-call sequence (order, required,
  forbidden, argument subsets), and numeric tolerance (absolute/relative,
  JSON field extraction, linear partial credit).
- Aggregate reports with threshold-based pass rate, per-scorer averages,
  per-tag statistics, and failure lists, renderable as dict, plain text, or
  Markdown.
- `Runner` accepting any callable agent; agent exceptions are recorded as
  failed cases instead of crashing the run.
- Deterministic replay (`replay`, `replay_report`): re-scoring a recorded
  trace always reproduces the original scores.
- Built-in deterministic fake agent (`make_fake_agent`) and a runnable demo.
