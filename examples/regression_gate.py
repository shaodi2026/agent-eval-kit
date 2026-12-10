"""Demo: statistical run comparison + regression gate (CI-style).

Run:  PYTHONPATH=src python3 examples/regression_gate.py

A "v1" agent and a "v2" agent are evaluated on the same cases. v2 fixes
one case but breaks the refund flow, so the regression gate fails and
prints exactly why — the output a CI job would gate a merge on.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval_kit import (  # noqa: E402
    ModelPricing,
    PricingTable,
    RegressionConfig,
    Runner,
    attach_usage,
    check_regressions,
    load_cases_from_dicts,
    summarize_costs,
)

CASES = load_cases_from_dicts([
    {"id": "capital", "prompt": "What is the capital of France?", "tags": ["geo"],
     "scorers": [{"type": "exact", "expected": "Paris"}]},
    {"id": "arithmetic", "prompt": "What is 2 + 2?", "tags": ["math"],
     "scorers": [{"type": "numeric_tolerance", "expected_value": 4, "tolerance": 0.01}]},
    {"id": "refund", "prompt": "Please refund my order", "tags": ["tools"],
     "scorers": [{"type": "tool_sequence",
                  "expected_sequence": ["lookup_order", "issue_refund"]}]},
    {"id": "weather", "prompt": "What is the temperature in Hangzhou?", "tags": ["weather"],
     "scorers": [{"type": "numeric_tolerance", "expected_value": 21.5, "tolerance": 0.5}]},
])


def agent_v1(prompt: str):
    text = prompt.lower()
    if "capital" in text:
        return "Paris", []
    if "2 + 2" in text:
        return "4", []
    if "refund" in text:
        return "Refund issued.", [{"name": "lookup_order"}, {"name": "issue_refund"}]
    if "temperature" in text:
        return "19.0", []  # stale weather cache: outside tolerance
    return "?", []


def agent_v2(prompt: str):
    text = prompt.lower()
    if "capital" in text:
        return "Paris", []
    if "2 + 2" in text:
        return "4", []
    if "refund" in text:
        return "Refund issued.", [{"name": "issue_refund"}]  # skipped the lookup step
    if "temperature" in text:
        return "21.4", []  # weather fixed
    return "?", []


def main() -> None:
    baseline = Runner(agent_v1).run(CASES)
    candidate = Runner(agent_v2).run(CASES)
    print(f"Baseline pass rate:  {baseline.pass_rate:.1%}  mean {baseline.mean_score:.3f}")
    print(f"Candidate pass rate: {candidate.pass_rate:.1%}  mean {candidate.mean_score:.3f}")
    print()

    gate = check_regressions(
        baseline, candidate,
        RegressionConfig(max_pass_rate_drop=0.0, case_drop_threshold=0.2, max_pass_to_fail=0),
        bootstrap_resamples=2000, seed=7,
    )
    print(gate.to_text())
    print()

    attach_usage(candidate, {
        case.id: {"usage": {"prompt_tokens": 120, "completion_tokens": 40}, "model": "demo-model"}
        for case in CASES
    })
    pricing = PricingTable({"demo-model": ModelPricing(input_per_1k=1.0, output_per_1k=2.0)})
    costs = summarize_costs(candidate, pricing)
    print(f"Candidate cost: {costs.total_cost:.4f} {costs.currency} "
          f"({costs.cost_per_pass:.4f} per passing case)")
    latency = costs.latency_summary()
    print(f"Latency p50 {latency['p50']:.4f}s, p95 {latency['p95']:.4f}s (deterministic clock)")
    print()
    print(f"CI gate verdict: {gate.verdict.upper()} "
          f"(a CI job would exit {'0' if gate.passed else '1'} here)")


if __name__ == "__main__":
    main()
