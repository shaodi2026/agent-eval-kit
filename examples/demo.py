"""Demo: evaluate the built-in fake agent and print text + Markdown reports."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval_kit import Runner, load_cases_from_dicts, make_fake_agent, replay_report  # noqa: E402

CASES = load_cases_from_dicts([
    {
        "id": "capital",
        "prompt": "What is the capital of France?",
        "tags": ["geography"],
        "scorers": [
            {"type": "exact", "expected": "Paris"},
            {"type": "tool_sequence", "required_tools": ["lookup"], "forbidden_tools": ["delete"]},
        ],
    },
    {
        "id": "arithmetic",
        "prompt": "What is 2 + 2?",
        "tags": ["math"],
        "scorers": [{"type": "numeric_tolerance", "expected_value": 4, "tolerance": 0.01}],
    },
    {
        "id": "user-json",
        "prompt": "Return the user record as JSON",
        "tags": ["json"],
        "scorers": [
            {"type": "json_structure", "required_keys": ["name", "age"],
             "types": {"age": "integer", "name": "string"}, "subset": {"name": "Ada"}},
        ],
    },
    {
        "id": "weather",
        "prompt": "What is the temperature in Hangzhou?",
        "tags": ["weather"],
        "scorers": [{"type": "numeric_tolerance", "expected_value": 21.5, "tolerance": 0.5}],
    },
    {
        "id": "refund-flow",
        "prompt": "Please refund my order",
        "tags": ["tools"],
        "scorers": [
            {"type": "regex", "pattern": "Refund issued"},
            {"type": "tool_sequence", "expected_sequence": ["lookup_order", "issue_refund"],
             "param_subsets": {"issue_refund": {"order_id": "A-100"}}},
        ],
    },
    {
        "id": "impossible",
        "prompt": "What is the capital of France?",
        "tags": ["geography"],
        "scorers": [{"type": "exact", "expected": "London"}],
    },
])


def main() -> None:
    report = Runner(make_fake_agent(), threshold=1.0).run(CASES)
    print(report.to_text())
    print()
    print(report.to_markdown())
    print()
    replayed = replay_report(CASES, [r.trace for r in report.results], threshold=1.0)
    match = replayed.to_dict()["pass_rate"] == report.to_dict()["pass_rate"]
    print(f"Replay pass rate matches live run: {match} ({replayed.pass_rate:.1%})")


if __name__ == "__main__":
    main()
