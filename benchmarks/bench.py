"""Benchmarks for agent-eval-kit (stdlib only, seeded synthetic data).

Run:  PYTHONPATH=src python3 benchmarks/bench.py

Each benchmark reports wall-clock time from time.perf_counter (best of 3
runs after one warmup) and a derived throughput. Data is generated with a
fixed seed so runs are comparable across machines and versions.
"""
from __future__ import annotations

import json
import platform
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval_kit import (  # noqa: E402
    EvalCase,
    Runner,
    Trace,
    analyze_repeated,
    bootstrap_mean_ci,
    compare_reports,
    find_near_duplicates,
    load_cases_jsonl,
    make_fake_agent,
    paired_bootstrap_diff,
    report_to_html,
    score_trace,
)
from agent_eval_kit.report import CaseResult, EvalReport  # noqa: E402
from agent_eval_kit.scorers import ScoreResult  # noqa: E402

SEED = 20261211


def bench(label: str, fn, *, unit: str, count: float) -> tuple[str, float, float]:
    fn()  # warmup
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    rate = count / best if best > 0 else float("inf")
    rate_text = f"{rate:12,.0f}" if rate >= 10 else f"{rate:12.2f}"
    print(f"{label:<52} {best * 1000:9.1f} ms   {rate_text} {unit}")
    return label, best, rate


def synthetic_cases(n: int) -> list[EvalCase]:
    rng = random.Random(SEED)
    cases = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            scorers = [{"type": "exact", "expected": "Paris"}]
            prompt = "What is the capital of France?"
        elif kind == 1:
            scorers = [{"type": "numeric_tolerance", "expected_value": 4, "tolerance": 0.01}]
            prompt = "What is 2 + 2?"
        elif kind == 2:
            scorers = [{"type": "json_structure", "required_keys": ["name", "age"],
                        "types": {"age": "integer"}, "subset": {"name": "Ada"}}]
            prompt = "Return the user record as JSON"
        else:
            scorers = [{"type": "regex", "pattern": "Refund issued"},
                       {"type": "tool_sequence", "expected_sequence": ["lookup_order", "issue_refund"]}]
            prompt = "Please refund my order"
        cases.append(EvalCase.from_dict(
            {"id": f"case-{i}", "prompt": prompt, "tags": [f"t{rng.randint(0, 9)}"],
             "scorers": scorers}))
    return cases


def synthetic_report(n: int, rng: random.Random) -> EvalReport:
    results = []
    for i in range(n):
        case = EvalCase(id=f"case-{i}", prompt=f"prompt {i}")
        trace = Trace(case_id=case.id, final_output="x")
        results.append(CaseResult(case=case, trace=trace,
                                  scores=[ScoreResult("exact", rng.random(), "bench")]))
    return EvalReport(results=results)


def main() -> None:
    print(f"agent-eval-kit benchmarks (Python {platform.python_version()}, "
          f"{platform.system()} {platform.machine()}, seed {SEED})")
    print("-" * 96)

    cases_10k = synthetic_cases(10_000)
    agent = make_fake_agent()
    traces_10k = []
    runner = Runner(agent)
    for case in cases_10k[:200]:  # build real traces for a scoring sample pool
        traces_10k.append(runner.run_case(case).trace)

    def score_10k() -> None:
        for i, case in enumerate(cases_10k):
            score_trace(case, traces_10k[i % len(traces_10k)])

    bench("score 10,000 cases (mixed scorers)", score_10k, unit="cases/s", count=10_000)

    cases_1k = cases_10k[:1000]
    bench("run 1,000 cases end-to-end (fake agent)",
          lambda: Runner(agent).run(cases_1k), unit="cases/s", count=1000)

    rng = random.Random(SEED)
    scores_500 = [rng.random() for _ in range(500)]
    bench("bootstrap mean CI, n=500, 1,000 resamples",
          lambda: bootstrap_mean_ci(scores_500, resamples=1000, seed=SEED),
          unit="resamples/s", count=1000)

    shifted = [min(1.0, s + 0.05) for s in scores_500]
    bench("paired bootstrap diff, n=500, 1,000 resamples",
          lambda: paired_bootstrap_diff(shifted, scores_500, resamples=1000, seed=SEED),
          unit="resamples/s", count=1000)

    rng = random.Random(SEED)
    base = synthetic_report(1000, rng)
    cand = synthetic_report(1000, rng)
    bench("compare two 1,000-case reports (bootstrap 2,000)",
          lambda: compare_reports(base, cand, seed=SEED), unit="comparisons/s", count=1)

    jsonl_text = "\n".join(
        json.dumps({"id": f"row-{i}", "prompt": f"question number {i} about topic {i % 50}",
                    "tags": ["bench"], "scorers": [{"type": "exact", "expected": "yes"}]})
        for i in range(10_000)
    )
    bench("load 10,000 JSONL rows", lambda: load_cases_jsonl(jsonl_text),
          unit="rows/s", count=10_000)

    dedup_cases = load_cases_jsonl(jsonl_text).cases[:500]
    bench("near-duplicate scan, 500 cases (O(n^2))",
          lambda: find_near_duplicates(dedup_cases, threshold=0.9),
          unit="pairs/s", count=500 * 499 / 2)

    reports_5 = [synthetic_report(500, random.Random(SEED + i)) for i in range(5)]
    bench("analyze_repeated: 5 runs x 500 cases, pass@k k=1..3",
          lambda: analyze_repeated(reports_5, ks=(1, 2, 3)), unit="analyses/s", count=1)

    bench("render HTML report, 1,000 cases", lambda: report_to_html(base),
          unit="reports/s", count=1)
    bench("render Markdown report, 1,000 cases", lambda: base.to_markdown(),
          unit="reports/s", count=1)

    print("-" * 96)
    print("All data synthetic and seeded; timings are best-of-3 after one warmup.")


if __name__ == "__main__":
    main()
