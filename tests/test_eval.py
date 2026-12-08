"""Tests for agent-eval-kit (unittest, stdlib only)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_eval_kit import (  # noqa: E402
    EvalCase,
    ExactMatchScorer,
    JsonStructureScorer,
    ManualClock,
    NumericToleranceScorer,
    RegexScorer,
    Runner,
    ToolCall,
    ToolCallSequenceScorer,
    Trace,
    TraceRecorder,
    build_scorer,
    load_cases_from_dicts,
    load_cases_from_json,
    make_fake_agent,
    replay,
    replay_report,
    score_trace,
)


def make_trace(output="", calls=None, error=None, case_id="c1"):
    trace = Trace(case_id=case_id, final_output=output, error=error)
    for call in calls or []:
        from agent_eval_kit import Step

        trace.steps.append(Step(kind="tool_call", tool_call=ToolCall.from_any(call)))
    return trace


def make_case(**kwargs):
    kwargs.setdefault("id", "c1")
    kwargs.setdefault("prompt", "q")
    return EvalCase(**kwargs)


class CaseLoadingTests(unittest.TestCase):
    def test_from_dict_with_input_alias(self):
        case = EvalCase.from_dict({"id": "a", "input": "hello", "expected": "hi", "tags": ["t"]})
        self.assertEqual(case.prompt, "hello")
        self.assertEqual(case.tags, ("t",))

    def test_missing_id_rejected(self):
        with self.assertRaises(ValueError):
            EvalCase.from_dict({"prompt": "x"})

    def test_missing_prompt_rejected(self):
        with self.assertRaises(ValueError):
            EvalCase.from_dict({"id": "a"})

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            load_cases_from_dicts([{"id": "a", "prompt": "1"}, {"id": "a", "prompt": "2"}])

    def test_load_from_json_list_and_wrapped(self):
        text = json.dumps([{"id": "a", "prompt": "p"}])
        self.assertEqual(len(load_cases_from_json(text)), 1)
        wrapped = json.dumps({"cases": [{"id": "b", "prompt": "p"}]})
        self.assertEqual(load_cases_from_json(wrapped)[0].id, "b")

    def test_round_trip_dict(self):
        case = EvalCase.from_dict({"id": "a", "prompt": "p", "scorers": [{"type": "exact"}], "tags": ["x"]})
        again = EvalCase.from_dict(case.to_dict())
        self.assertEqual(again.id, "a")
        self.assertEqual(again.scorers[0]["type"], "exact")


class TraceTests(unittest.TestCase):
    def test_manual_clock_determinism(self):
        def build():
            rec = TraceRecorder("c1", prompt="q", clock=ManualClock(step=0.5))
            rec.record_tool_call({"name": "t", "arguments": {"a": 1}})
            rec.record_output("done")
            return rec.finish()

        first, second = build(), build()
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertEqual(first.tool_calls[0].name, "t")
        self.assertGreater(first.elapsed_seconds, 0)

    def test_trace_json_round_trip(self):
        trace = make_trace("out", calls=[{"name": "t", "arguments": {"x": 2}, "result": 3}])
        restored = Trace.from_json(trace.to_json())
        self.assertEqual(restored.final_output, "out")
        self.assertEqual(restored.tool_calls[0].arguments["x"], 2)


class ExactScorerTests(unittest.TestCase):
    def test_exact_match_and_mismatch(self):
        scorer = ExactMatchScorer(expected="Paris")
        self.assertEqual(scorer.score(make_case(), make_trace("Paris")).score, 1.0)
        self.assertEqual(scorer.score(make_case(), make_trace("London")).score, 0.0)

    def test_empty_output_scores_zero_with_reason(self):
        result = ExactMatchScorer(expected="x").score(make_case(), make_trace(""))
        self.assertEqual(result.score, 0.0)
        self.assertIn("empty", result.reason)

    def test_case_insensitive_and_strip(self):
        scorer = ExactMatchScorer(expected="yes", case_sensitive=False)
        self.assertEqual(scorer.score(make_case(), make_trace("  YES ")).score, 1.0)

    def test_falls_back_to_case_expected(self):
        case = make_case(expected="42")
        self.assertEqual(ExactMatchScorer().score(case, make_trace("42")).score, 1.0)


class RegexScorerTests(unittest.TestCase):
    def test_regex_match(self):
        scorer = RegexScorer(pattern=r"order\s+#\d+")
        self.assertEqual(scorer.score(make_case(), make_trace("order #123 shipped")).score, 1.0)
        self.assertEqual(scorer.score(make_case(), make_trace("no order here")).score, 0.0)

    def test_invalid_regex_scores_zero_not_crash(self):
        result = RegexScorer(pattern="(").score(make_case(), make_trace("x"))
        self.assertEqual(result.score, 0.0)
        self.assertIn("invalid", result.reason)


class JsonScorerTests(unittest.TestCase):
    def test_valid_structure_full_credit(self):
        scorer = JsonStructureScorer(required_keys=["name", "age"], types={"age": "integer"}, subset={"name": "Ada"})
        result = scorer.score(make_case(), make_trace(json.dumps({"name": "Ada", "age": 36})))
        self.assertEqual(result.score, 1.0)

    def test_invalid_json_scores_zero(self):
        result = JsonStructureScorer(required_keys=["a"]).score(make_case(), make_trace("not json"))
        self.assertEqual(result.score, 0.0)
        self.assertIn("not valid JSON", result.reason)

    def test_empty_output_scores_zero(self):
        self.assertEqual(JsonStructureScorer().score(make_case(), make_trace("")).score, 0.0)

    def test_partial_credit_for_missing_key_and_wrong_type(self):
        scorer = JsonStructureScorer(required_keys=["name", "age"], types={"age": "integer"})
        result = scorer.score(make_case(), make_trace(json.dumps({"name": "Ada", "age": "old"})))
        self.assertAlmostEqual(result.score, 2 / 3)

    def test_nested_subset_match(self):
        scorer = JsonStructureScorer(subset={"user": {"id": 7}})
        ok = scorer.score(make_case(), make_trace(json.dumps({"user": {"id": 7, "x": 1}})))
        bad = scorer.score(make_case(), make_trace(json.dumps({"user": {"id": 8}})))
        self.assertEqual(ok.score, 1.0)
        self.assertEqual(bad.score, 0.0)

    def test_non_object_json_with_key_checks_scores_zero(self):
        result = JsonStructureScorer(required_keys=["a"]).score(make_case(), make_trace("[1,2]"))
        self.assertEqual(result.score, 0.0)


class ToolSequenceScorerTests(unittest.TestCase):
    def calls(self, *names):
        return [{"name": n, "arguments": {}} for n in names]

    def test_ordered_subsequence_passes(self):
        scorer = ToolCallSequenceScorer(expected_sequence=["lookup", "refund"])
        trace = make_trace("ok", calls=self.calls("lookup", "notify", "refund"))
        self.assertEqual(scorer.score(make_case(), trace).score, 1.0)

    def test_out_of_order_fails(self):
        scorer = ToolCallSequenceScorer(expected_sequence=["lookup", "refund"])
        trace = make_trace("ok", calls=self.calls("refund", "lookup"))
        self.assertEqual(scorer.score(make_case(), trace).score, 0.0)

    def test_strict_sequence(self):
        scorer = ToolCallSequenceScorer(expected_sequence=["a", "b"], strict=True)
        self.assertEqual(scorer.score(make_case(), make_trace("", self.calls("a", "b"))).score, 1.0)
        self.assertEqual(scorer.score(make_case(), make_trace("", self.calls("a", "x", "b"))).score, 0.0)

    def test_required_and_forbidden(self):
        scorer = ToolCallSequenceScorer(required_tools=["search"], forbidden_tools=["delete"])
        good = make_trace("", self.calls("search"))
        bad = make_trace("", self.calls("delete"))
        self.assertEqual(scorer.score(make_case(), good).score, 1.0)
        self.assertEqual(scorer.score(make_case(), bad).score, 0.0)

    def test_param_subset_match_and_mismatch(self):
        scorer = ToolCallSequenceScorer(param_subsets={"refund": {"order_id": "A-1"}})
        good = make_trace("", [{"name": "refund", "arguments": {"order_id": "A-1", "amount": 5}}])
        bad = make_trace("", [{"name": "refund", "arguments": {"order_id": "B-2"}}])
        missing = make_trace("", [])
        self.assertEqual(scorer.score(make_case(), good).score, 1.0)
        self.assertEqual(scorer.score(make_case(), bad).score, 0.0)
        self.assertEqual(scorer.score(make_case(), missing).score, 0.0)


class NumericScorerTests(unittest.TestCase):
    def test_within_tolerance(self):
        scorer = NumericToleranceScorer(expected_value=21.5, tolerance=0.5)
        self.assertEqual(scorer.score(make_case(), make_trace("21.4")).score, 1.0)

    def test_outside_tolerance_partial_then_zero(self):
        scorer = NumericToleranceScorer(expected_value=100.0, tolerance=1.0)
        near = scorer.score(make_case(), make_trace("103")).score
        far = scorer.score(make_case(), make_trace("200")).score
        self.assertGreater(near, 0.0)
        self.assertLess(near, 1.0)
        self.assertEqual(far, 0.0)

    def test_relative_tolerance(self):
        scorer = NumericToleranceScorer(expected_value=200.0, tolerance=0.0, relative_tolerance=0.05)
        self.assertEqual(scorer.score(make_case(), make_trace("205")).score, 1.0)

    def test_json_field_extraction(self):
        scorer = NumericToleranceScorer(expected_value=3.0, tolerance=0.1, field="result.value")
        trace = make_trace(json.dumps({"result": {"value": 3.05}}))
        self.assertEqual(scorer.score(make_case(), trace).score, 1.0)

    def test_no_number_scores_zero(self):
        scorer = NumericToleranceScorer(expected_value=1.0)
        self.assertEqual(scorer.score(make_case(), make_trace("no digits here")).score, 0.0)
        self.assertEqual(scorer.score(make_case(), make_trace("")).score, 0.0)


class ScorerFactoryTests(unittest.TestCase):
    def test_build_each_type(self):
        for cfg in (
            {"type": "exact", "expected": "x"},
            {"type": "regex", "pattern": "x"},
            {"type": "json_structure", "required_keys": ["a"]},
            {"type": "tool_sequence", "required_tools": ["t"]},
            {"type": "numeric_tolerance", "expected_value": 1.0},
        ):
            self.assertIsNotNone(build_scorer(cfg))

    def test_unknown_type_rejected(self):
        with self.assertRaises(ValueError):
            build_scorer({"type": "llm_judge"})

    def test_invalid_kwargs_rejected(self):
        with self.assertRaises(ValueError):
            build_scorer({"type": "exact", "bogus": 1})


class RunnerAndReportTests(unittest.TestCase):
    def demo_cases(self):
        return load_cases_from_dicts([
            {"id": "cap", "prompt": "What is the capital of France?", "tags": ["geo"],
             "scorers": [{"type": "exact", "expected": "Paris"}]},
            {"id": "math", "prompt": "What is 2 + 2?", "tags": ["math"],
             "scorers": [{"type": "numeric_tolerance", "expected_value": 4, "tolerance": 0.01}]},
            {"id": "wrong", "prompt": "What is the capital of France?", "tags": ["geo"],
             "scorers": [{"type": "exact", "expected": "London"}]},
        ])

    def test_runner_aggregates_pass_rate_and_tags(self):
        report = Runner(make_fake_agent()).run(self.demo_cases())
        self.assertEqual(report.total, 3)
        self.assertEqual(report.passed_count, 2)
        self.assertAlmostEqual(report.pass_rate, 2 / 3)
        self.assertEqual(report.by_tag()["geo"]["passed"], 1)
        self.assertEqual(report.by_tag()["math"]["pass_rate"], 1.0)
        self.assertEqual([r.case.id for r in report.failures], ["wrong"])
        self.assertIn("exact", report.scorer_averages())

    def test_report_dict_text_markdown(self):
        report = Runner(make_fake_agent()).run(self.demo_cases())
        data = report.to_dict()
        self.assertEqual(data["total"], 3)
        self.assertEqual(data["failures"], ["wrong"])
        self.assertIn("Pass rate:", report.to_text())
        self.assertIn("# Agent Eval Report", report.to_markdown())
        self.assertIn("| cap | PASS |", report.to_markdown())

    def test_threshold判定(self):
        cases = load_cases_from_dicts([
            {"id": "p", "prompt": "x", "scorers": [
                {"type": "json_structure", "required_keys": ["a", "b"]}]},
        ])
        agent = lambda prompt: (json.dumps({"a": 1}), [])  # noqa: E731
        strict = Runner(agent, threshold=1.0).run(cases)
        lenient = Runner(agent, threshold=0.5).run(cases)
        self.assertFalse(strict.results[0].passed)
        self.assertTrue(lenient.results[0].passed)

    def test_agent_exception_becomes_failure_not_crash(self):
        def boom(prompt):
            raise RuntimeError("agent exploded")

        report = Runner(boom).run(self.demo_cases()[:1])
        self.assertEqual(report.passed_count, 0)
        self.assertIn("agent exploded", report.results[0].trace.error)
        self.assertEqual(report.results[0].scores[0].score, 0.0)

    def test_plain_string_agent_accepted(self):
        report = Runner(lambda prompt: "Paris").run(self.demo_cases()[:1])
        self.assertTrue(report.results[0].passed)

    def test_empty_report(self):
        report = Runner(make_fake_agent()).run([])
        self.assertEqual(report.pass_rate, 0.0)
        self.assertIn("Cases: 0", report.to_text())


class ReplayTests(unittest.TestCase):
    def test_replay_consistency_same_trace_same_scores(self):
        case = EvalCase.from_dict({
            "id": "r", "prompt": "refund please",
            "scorers": [
                {"type": "regex", "pattern": "Refund"},
                {"type": "tool_sequence", "expected_sequence": ["lookup_order", "issue_refund"],
                 "param_subsets": {"issue_refund": {"order_id": "A-100"}}},
            ],
        })
        trace = make_trace("Refund issued.", calls=[
            {"name": "lookup_order", "arguments": {"order_id": "A-100"}},
            {"name": "issue_refund", "arguments": {"order_id": "A-100", "amount": 25}},
        ], case_id="r")
        first = replay(case, trace)
        second = replay(case, Trace.from_json(trace.to_json()))
        self.assertEqual([s.to_dict() for s in first.scores], [s.to_dict() for s in second.scores])
        self.assertTrue(first.passed)

    def test_score_trace_is_pure(self):
        case = make_case(expected="x")
        trace = make_trace("x")
        self.assertEqual([s.to_dict() for s in score_trace(case, trace)],
                         [s.to_dict() for s in score_trace(case, trace)])

    def test_replay_report_matches_live_run(self):
        cases = RunnerAndReportTests().demo_cases()
        live = Runner(make_fake_agent()).run(cases)
        replayed = replay_report(cases, [r.trace for r in live.results])
        self.assertEqual(live.to_dict()["pass_rate"], replayed.to_dict()["pass_rate"])
        self.assertEqual([r.overall_score for r in live.results],
                         [r.overall_score for r in replayed.results])

    def test_replay_missing_trace_fails_case(self):
        case = make_case(expected="x")
        report = replay_report([case], [])
        self.assertFalse(report.results[0].passed)


if __name__ == "__main__":
    unittest.main()
