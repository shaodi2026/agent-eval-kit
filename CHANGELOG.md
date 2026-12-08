# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
