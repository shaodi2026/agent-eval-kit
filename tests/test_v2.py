"""v2.0.0 tests: statistics, composition, metrics, comparison, cost,
dataset hygiene, and export. Includes randomized tests that check the
implementation against independent naive references (statistics module,
brute-force enumeration, hand-computed formulas)."""
import itertools
import json
import math
import random
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import agent_eval_kit  # noqa: E402
from agent_eval_kit import (  # noqa: E402
    AllOfScorer,
    AnyOfScorer,
    EvalCase,
    ExactMatchScorer,
    ModelPricing,
    NegatedScorer,
    NumericToleranceScorer,
    PricingTable,
    RegexScorer,
    RegressionConfig,
    Runner,
    ThresholdScorer,
    TokenUsage,
    Trace,
    WeightedScorer,
    analyze_repeated,
    attach_usage,
    bootstrap_mean_ci,
    build_scorer,
    check_leakage,
    check_regressions,
    cohens_dz,
    compare_reports,
    comparison_to_html,
    comparison_to_markdown,
    detect_flaky,
    dump_cases_jsonl,
    find_near_duplicates,
    histogram,
    jaccard_similarity,
    load_cases_jsonl,
    normalize_prompt,
    paired_bootstrap_diff,
    pass_all_k,
    pass_at_k,
    percentile,
    rank_cases,
    regression_to_markdown,
    repeated_to_markdown,
    report_to_html,
    score_summary,
    score_trace,
    sign_test,
    stratified_split,
    summarize,
    summarize_costs,
    validate_dataset,
    wilson_interval,
    write_comparison,
    write_report,
)
from agent_eval_kit.report import CaseResult, EvalReport  # noqa: E402
from agent_eval_kit.scorers import ScoreResult  # noqa: E402
from agent_eval_kit.stats import mean, median, stdev, variance  # noqa: E402


def make_trace(output="", case_id="c1", error=None, elapsed=0.0):
    return Trace(case_id=case_id, final_output=output, error=error, elapsed_seconds=elapsed)


def make_case(**kwargs):
    kwargs.setdefault("id", "c1")
    kwargs.setdefault("prompt", "q")
    return EvalCase(**kwargs)


def make_result(case_id, score, *, threshold=1.0, tags=(), elapsed=0.0, output=""):
    case = EvalCase(id=case_id, prompt=f"prompt {case_id}", tags=tuple(tags))
    trace = Trace(case_id=case_id, final_output=output, elapsed_seconds=elapsed)
    return CaseResult(case=case, trace=trace,
                      scores=[ScoreResult("exact", score, "ref")], threshold=threshold)


def make_report(score_by_id, **kwargs):
    return EvalReport(results=[make_result(cid, s, **kwargs) for cid, s in score_by_id.items()])


class StatsReferenceTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(20261211)
        self.data = [rng.random() for _ in range(200)]

    def test_mean_matches_statistics_module(self):
        self.assertAlmostEqual(mean(self.data), statistics.mean(self.data), places=12)

    def test_stdev_and_variance_match_statistics_module(self):
        self.assertAlmostEqual(stdev(self.data), statistics.stdev(self.data), places=12)
        self.assertAlmostEqual(variance(self.data), statistics.variance(self.data), places=12)
        self.assertAlmostEqual(variance(self.data, ddof=0), statistics.pvariance(self.data), places=12)

    def test_median_matches_statistics_module(self):
        self.assertAlmostEqual(median(self.data), statistics.median(self.data), places=12)
        self.assertAlmostEqual(median(self.data[:51]), statistics.median(self.data[:51]), places=12)

    def test_percentile_endpoints(self):
        self.assertEqual(percentile(self.data, 0), min(self.data))
        self.assertEqual(percentile(self.data, 100), max(self.data))
        self.assertEqual(percentile([7.5], 63), 7.5)

    def test_percentile_matches_naive_reference(self):
        def naive(values, p):
            s = sorted(values)
            rank = p / 100.0 * (len(s) - 1)
            lo, hi = math.floor(rank), math.ceil(rank)
            if lo == hi:
                return s[int(rank)]
            return s[lo] + (s[hi] - s[lo]) * (rank - lo)

        rng = random.Random(7)
        for _ in range(30):
            vals = [rng.uniform(-5, 5) for _ in range(rng.randint(1, 40))]
            for p in (0, 5, 25, 50, 75, 90, 99, 100):
                self.assertAlmostEqual(percentile(vals, p), naive(vals, p), places=12)

    def test_percentile_monotonic(self):
        points = [percentile(self.data, p) for p in range(0, 101, 5)]
        self.assertEqual(points, sorted(points))

    def test_summarize_matches_statistics_module(self):
        summary = summarize(self.data)
        self.assertAlmostEqual(summary["mean"], statistics.mean(self.data), places=12)
        self.assertAlmostEqual(summary["stdev"], statistics.stdev(self.data), places=12)
        self.assertEqual(summary["n"], 200.0)
        self.assertEqual(summary["min"], min(self.data))
        self.assertEqual(summary["max"], max(self.data))

    def test_wilson_known_value(self):
        lo, hi = wilson_interval(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)

    def test_wilson_bounds_and_shrinkage(self):
        lo0, _ = wilson_interval(0, 20)
        _, hi_n = wilson_interval(20, 20)
        self.assertEqual(lo0, 0.0)
        self.assertEqual(hi_n, 1.0)
        small = wilson_interval(5, 10)
        large = wilson_interval(500, 1000)
        self.assertLess(large[1] - large[0], small[1] - small[0])
        for lo, hi in (small, large):
            self.assertTrue(0.0 <= lo <= hi <= 1.0)

    def test_bootstrap_deterministic_for_seed(self):
        first = bootstrap_mean_ci(self.data, resamples=500, seed=42)
        second = bootstrap_mean_ci(self.data, resamples=500, seed=42)
        self.assertEqual(first, second)
        other = bootstrap_mean_ci(self.data, resamples=500, seed=43)
        self.assertNotEqual((first.lower, first.upper), (other.lower, other.upper))

    def test_bootstrap_ci_contains_estimate_and_shrinks(self):
        rng = random.Random(3)
        small = [rng.random() for _ in range(12)]
        big = [rng.random() for _ in range(1200)]
        ci_small = bootstrap_mean_ci(small, resamples=1000, seed=1)
        ci_big = bootstrap_mean_ci(big, resamples=1000, seed=1)
        self.assertLessEqual(ci_small.lower, ci_small.estimate)
        self.assertLessEqual(ci_small.estimate, ci_small.upper)
        self.assertLess(ci_big.upper - ci_big.lower, ci_small.upper - ci_small.lower)

    def test_bootstrap_matches_brute_force_enumeration(self):
        values = [0.0, 0.0, 1.0, 1.0]
        enumerated = [sum(combo) / 4 for combo in itertools.product(values, repeat=4)]
        exact_lo, exact_hi = percentile(enumerated, 2.5), percentile(enumerated, 97.5)
        sampled = bootstrap_mean_ci(values, resamples=20000, seed=5)
        self.assertEqual(sampled.estimate, 0.5)
        self.assertAlmostEqual(sampled.lower, exact_lo, places=9)
        self.assertAlmostEqual(sampled.upper, exact_hi, places=9)

    def test_paired_bootstrap_identical_inputs(self):
        result = paired_bootstrap_diff(self.data, self.data, resamples=200, seed=0)
        self.assertEqual(result.mean_diff, 0.0)
        self.assertEqual((result.lower, result.upper), (0.0, 0.0))
        self.assertEqual(result.p_value, 1.0)

    def test_paired_bootstrap_constant_shift(self):
        base = [0.3, 0.5, 0.7, 0.2, 0.9]
        shifted = [x + 0.2 for x in base]
        result = paired_bootstrap_diff(shifted, base, resamples=200, seed=0)
        self.assertAlmostEqual(result.mean_diff, 0.2, places=12)
        self.assertAlmostEqual(result.lower, 0.2, places=12)
        self.assertAlmostEqual(result.upper, 0.2, places=12)
        self.assertEqual(result.p_value, 0.0)

    def test_sign_test_exact_value(self):
        result = sign_test([1.0] * 9 + [-1.0])
        self.assertAlmostEqual(result.p_value, 22 / 1024, places=12)
        self.assertEqual((result.n_positive, result.n_negative, result.n_ties), (9, 1, 0))

    def test_sign_test_matches_brute_force(self):
        rng = random.Random(11)
        for _ in range(20):
            diffs = [rng.choice([-1.0, 0.0, 1.0]) for _ in range(rng.randint(1, 30))]
            n_pos = sum(1 for d in diffs if d > 0)
            n_neg = sum(1 for d in diffs if d < 0)
            n = n_pos + n_neg
            if n == 0:
                expected = 1.0
            else:
                k = min(n_pos, n_neg)
                expected = min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
            self.assertAlmostEqual(sign_test(diffs).p_value, expected, places=12)

    def test_sign_test_all_ties(self):
        result = sign_test([0.0, 0.0, 0.0])
        self.assertEqual(result.p_value, 1.0)
        self.assertEqual(result.n_ties, 3)

    def test_cohens_dz_hand_computed(self):
        self.assertAlmostEqual(cohens_dz([1.0, 2.0, 3.0]), 2.0, places=12)
        self.assertEqual(cohens_dz([0.0, 0.0]), 0.0)
        self.assertEqual(cohens_dz([0.5, 0.5]), math.inf)
        self.assertEqual(cohens_dz([-0.5, -0.5]), -math.inf)

    def test_pass_at_k_brute_force(self):
        for n, c, k in [(6, 2, 3), (5, 5, 2), (8, 1, 4), (4, 0, 2), (7, 3, 7)]:
            samples = [1] * c + [0] * (n - c)
            subsets = list(itertools.combinations(samples, k))
            expected_at = sum(1 for s in subsets if any(s)) / len(subsets)
            expected_all = sum(1 for s in subsets if all(s)) / len(subsets)
            self.assertAlmostEqual(pass_at_k(n, c, k), expected_at, places=12)
            self.assertAlmostEqual(pass_all_k(n, c, k), expected_all, places=12)

    def test_pass_at_k_edges_and_validation(self):
        self.assertEqual(pass_at_k(5, 0, 1), 0.0)
        self.assertEqual(pass_at_k(5, 1, 5), 1.0)
        self.assertEqual(pass_all_k(5, 5, 5), 1.0)
        self.assertEqual(pass_all_k(5, 2, 3), 0.0)
        with self.assertRaises(ValueError):
            pass_at_k(5, 2, 6)
        with self.assertRaises(ValueError):
            pass_at_k(5, 6, 1)

    def test_stats_validation_errors(self):
        with self.assertRaises(ValueError):
            mean([])
        with self.assertRaises(ValueError):
            mean([1.0, float("nan")])
        with self.assertRaises(ValueError):
            percentile([1.0], 101)
        with self.assertRaises(ValueError):
            wilson_interval(11, 10)
        with self.assertRaises(ValueError):
            bootstrap_mean_ci([1.0, 2.0], resamples=5)
        with self.assertRaises(ValueError):
            paired_bootstrap_diff([1.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            variance([1.0], ddof=1)


class ComposeTests(unittest.TestCase):
    def test_weighted_hand_computed(self):
        scorer = WeightedScorer(
            [ExactMatchScorer(expected="yes"), RegexScorer(pattern="nope")], weights=[2, 1]
        )
        result = scorer.score(make_case(), make_trace("yes"))
        self.assertAlmostEqual(result.score, 2 / 3, places=12)

    def test_weighted_equal_default_and_dict_configs(self):
        scorer = WeightedScorer([{"type": "exact", "expected": "a"},
                                 {"type": "exact", "expected": "b"}])
        self.assertAlmostEqual(scorer.score(make_case(), make_trace("a")).score, 0.5)

    def test_weighted_validation(self):
        with self.assertRaises(ValueError):
            WeightedScorer([ExactMatchScorer()], weights=[1, 2])
        with self.assertRaises(ValueError):
            WeightedScorer([ExactMatchScorer()], weights=[-1])
        with self.assertRaises(ValueError):
            WeightedScorer([ExactMatchScorer()], weights=[0])
        with self.assertRaises(ValueError):
            WeightedScorer([])

    def test_all_of_min_and_product(self):
        subs = [NumericToleranceScorer(expected_value=100.0, tolerance=10.0),
                NumericToleranceScorer(expected_value=100.0, tolerance=1.0)]
        trace = make_trace("103")  # scores: 1.0 and 0.7 by the linear decay rule
        self.assertAlmostEqual(AllOfScorer(subs, mode="min").score(make_case(), trace).score, 0.7)
        self.assertAlmostEqual(AllOfScorer(subs, mode="product").score(make_case(), trace).score, 0.7)
        with self.assertRaises(ValueError):
            AllOfScorer(subs, mode="sum")

    def test_any_of_takes_max(self):
        scorer = AnyOfScorer([ExactMatchScorer(expected="a"), ExactMatchScorer(expected="b")])
        self.assertEqual(scorer.score(make_case(), make_trace("b")).score, 1.0)
        self.assertEqual(scorer.score(make_case(), make_trace("c")).score, 0.0)

    def test_negated_scorer(self):
        scorer = NegatedScorer(RegexScorer(pattern=r"error|failed"))
        self.assertEqual(scorer.score(make_case(), make_trace("all good")).score, 1.0)
        self.assertEqual(scorer.score(make_case(), make_trace("error occurred")).score, 0.0)

    def test_threshold_binarizes_at_boundary(self):
        inner = NumericToleranceScorer(expected_value=100.0, tolerance=1.0)
        scorer = ThresholdScorer(inner, threshold=0.7)
        self.assertEqual(scorer.score(make_case(), make_trace("103")).score, 1.0)  # inner 0.7
        self.assertEqual(scorer.score(make_case(), make_trace("105")).score, 0.0)  # inner 0.5
        with self.assertRaises(ValueError):
            ThresholdScorer(inner, threshold=1.5)

    def test_build_scorer_composite_from_config(self):
        scorer = build_scorer({
            "type": "weighted", "weights": [3, 1],
            "scorers": [{"type": "exact", "expected": "x"},
                        {"type": "not", "scorer": {"type": "regex", "pattern": "bad"}}],
        })
        self.assertEqual(scorer.score(make_case(), make_trace("x")).score, 1.0)
        self.assertAlmostEqual(scorer.score(make_case(), make_trace("bad")).score, 0.0)

    def test_composite_config_errors(self):
        with self.assertRaises(ValueError):
            build_scorer({"type": "weighted"})
        with self.assertRaises(ValueError):
            build_scorer({"type": "not"})
        with self.assertRaises(ValueError):
            build_scorer({"type": "threshold", "scorer": {"type": "exact"}, "threshold": 2})

    def test_composite_in_case_config_end_to_end(self):
        cases = [EvalCase.from_dict({
            "id": "c", "prompt": "say yes",
            "scorers": [{"type": "all_of", "scorers": [
                {"type": "exact", "expected": "yes"},
                {"type": "not", "scorer": {"type": "regex", "pattern": "no"}},
            ]}],
        })]
        report = Runner(lambda prompt: "yes").run(cases)
        self.assertTrue(report.results[0].passed)
        self.assertEqual(report.results[0].scores[0].name, "all_of")

    def test_composite_agent_error_scores_zero(self):
        case = EvalCase.from_dict({
            "id": "c", "prompt": "p",
            "scorers": [{"type": "any_of", "scorers": [{"type": "exact", "expected": "x"}]}],
        })
        scores = score_trace(case, make_trace("", error="boom"))
        self.assertEqual(scores[0].score, 0.0)
        self.assertEqual(scores[0].name, "any_of")
        self.assertIn("boom", scores[0].reason)

    def test_custom_name_preserved(self):
        scorer = WeightedScorer([ExactMatchScorer(expected="x")], name="quality")
        self.assertEqual(scorer.score(make_case(), make_trace("x")).name, "quality")
        built = build_scorer({"type": "any_of", "name": "either",
                              "scorers": [{"type": "exact", "expected": "x"}]})
        self.assertEqual(built.name, "either")


class MetricsTests(unittest.TestCase):
    def test_score_summary_matches_statistics(self):
        rng = random.Random(99)
        scores = {f"c{i}": rng.random() for i in range(50)}
        summary = score_summary(make_report(scores))
        values = list(scores.values())
        self.assertAlmostEqual(summary["mean"], statistics.mean(values), places=12)
        self.assertAlmostEqual(summary["median"], statistics.median(values), places=12)
        self.assertAlmostEqual(summary["stdev"], statistics.stdev(values), places=12)

    def test_score_summary_empty_report(self):
        summary = score_summary(EvalReport(results=[]))
        self.assertEqual(summary["n"], 0.0)
        self.assertEqual(summary["mean"], 0.0)

    def test_histogram_counts_and_boundaries(self):
        buckets = histogram([0.0, 0.05, 0.5, 0.99, 1.0], buckets=10)
        self.assertEqual(sum(b["count"] for b in buckets), 5)
        self.assertEqual(buckets[0]["count"], 2)
        self.assertEqual(buckets[5]["count"], 1)
        self.assertEqual(buckets[9]["count"], 2)  # 0.99 and 1.0 share the last bucket
        with self.assertRaises(ValueError):
            histogram([1.2])
        with self.assertRaises(ValueError):
            histogram([0.5], buckets=0)

    def test_rank_cases_matches_naive_sort(self):
        rng = random.Random(5)
        scores = {f"c{i}": rng.choice([0.0, 0.5, 1.0]) for i in range(30)}
        ranked = rank_cases(make_report(scores))
        naive = sorted(scores.items(), key=lambda kv: (kv[1], kv[0]))
        self.assertEqual([(r["case_id"], r["score"]) for r in ranked], naive)

    def test_rank_cases_best_first(self):
        ranked = rank_cases(make_report({"a": 0.2, "b": 0.9, "c": 0.5}), worst_first=False)
        self.assertEqual([r["case_id"] for r in ranked], ["b", "c", "a"])

    def repeated_reports(self):
        # case "stable" always passes, "never" always fails, "flaky" passes 2/4
        runs = []
        flaky_scores = [1.0, 0.0, 1.0, 0.0]
        for i in range(4):
            runs.append(make_report({"stable": 1.0, "never": 0.0, "flaky": flaky_scores[i]}))
        return runs

    def test_analyze_repeated_counts(self):
        report = analyze_repeated(self.repeated_reports(), ks=(1, 2))
        self.assertEqual(report.always_pass, 1)
        self.assertEqual(report.never_pass, 1)
        self.assertEqual([c.case_id for c in report.flaky_cases], ["flaky"])
        self.assertAlmostEqual(report.majority_pass_rate, 1 / 3)
        flaky = next(c for c in report.cases if c.case_id == "flaky")
        self.assertEqual(flaky.pass_fraction, 0.5)
        self.assertAlmostEqual(flaky.mean_score, 0.5)
        self.assertAlmostEqual(flaky.stdev_score, statistics.stdev([1, 0, 1, 0]))

    def test_analyze_repeated_pass_at_k_brute_force(self):
        report = analyze_repeated(self.repeated_reports(), ks=(1, 2, 3))
        flaky = next(c for c in report.cases if c.case_id == "flaky")
        samples = [1, 1, 0, 0]
        for k in (1, 2, 3):
            subsets = list(itertools.combinations(samples, k))
            self.assertAlmostEqual(flaky.pass_at_k[k],
                                   sum(1 for s in subsets if any(s)) / len(subsets))
            self.assertAlmostEqual(flaky.pass_all_k[k],
                                   sum(1 for s in subsets if all(s)) / len(subsets))
        self.assertAlmostEqual(report.mean_pass_at_k(1), (1.0 + 0.0 + 0.5) / 3)

    def test_analyze_repeated_mismatched_cases_raises(self):
        runs = [make_report({"a": 1.0}), make_report({"a": 1.0, "b": 0.0})]
        with self.assertRaises(ValueError) as ctx:
            analyze_repeated(runs)
        self.assertIn("b", str(ctx.exception))

    def test_analyze_repeated_k_validation(self):
        with self.assertRaises(ValueError):
            analyze_repeated(self.repeated_reports(), ks=(5,))
        with self.assertRaises(ValueError):
            analyze_repeated([])

    def test_detect_flaky(self):
        flaky = detect_flaky(self.repeated_reports())
        self.assertEqual(len(flaky), 1)
        entry = flaky[0]
        self.assertEqual(entry.case_id, "flaky")
        self.assertEqual(entry.flakiness, 1.0)
        self.assertEqual(entry.flips, 3)
        self.assertEqual(entry.passes, 2)

    def test_detect_flaky_min_runs_and_validation(self):
        runs = self.repeated_reports()
        runs.append(make_report({"stable": 1.0, "never": 0.0, "flaky": 1.0, "rare": 1.0}))
        runs.append(make_report({"stable": 1.0, "never": 0.0, "flaky": 0.0, "rare": 0.0}))
        ids = [f.case_id for f in detect_flaky(runs, min_runs=3)]
        self.assertEqual(ids, ["flaky"])  # rare appears in only 2 runs
        with self.assertRaises(ValueError):
            detect_flaky(runs[:1])


class CompareTests(unittest.TestCase):
    def test_compare_basic_counts(self):
        base = make_report({"a": 1.0, "b": 0.5, "c": 0.0, "d": 0.8})
        cand = make_report({"a": 1.0, "b": 0.9, "c": 0.4, "d": 0.2})
        comp = compare_reports(base, cand, bootstrap_resamples=200)
        self.assertEqual(len(comp.improved), 2)
        self.assertEqual(len(comp.regressed), 1)
        self.assertEqual(len(comp.unchanged), 1)
        self.assertAlmostEqual(comp.mean_delta, (0.0 + 0.4 + 0.4 - 0.6) / 4)
        self.assertEqual([d.case_id for d in comp.pass_to_fail], ["d"] if False else [])
        # threshold=1.0: only "a" passes in both
        self.assertEqual(comp.baseline_pass_rate, 0.25)
        self.assertEqual(comp.candidate_pass_rate, 0.25)

    def test_compare_pass_flips(self):
        base = make_report({"a": 1.0, "b": 0.0})
        cand = make_report({"a": 0.0, "b": 1.0})
        comp = compare_reports(base, cand, bootstrap_resamples=100)
        self.assertEqual([d.case_id for d in comp.pass_to_fail], ["a"])
        self.assertEqual([d.case_id for d in comp.fail_to_pass], ["b"])

    def test_compare_unshared_cases(self):
        base = make_report({"a": 1.0, "gone": 0.0})
        cand = make_report({"a": 1.0, "new": 1.0})
        comp = compare_reports(base, cand, bootstrap_resamples=100)
        self.assertEqual(comp.baseline_only, ["gone"])
        self.assertEqual(comp.candidate_only, ["new"])
        self.assertEqual(comp.compared_cases, 1)
        self.assertIsNone(comp.bootstrap)  # fewer than 2 shared cases
        self.assertEqual(comp.baseline_pass_rate, 1.0)  # shared-only denominator

    def test_compare_no_shared_raises(self):
        with self.assertRaises(ValueError):
            compare_reports(make_report({"a": 1.0}), make_report({"b": 1.0}))

    def test_compare_mean_delta_random_reference(self):
        rng = random.Random(21)
        base_scores = {f"c{i}": rng.random() for i in range(40)}
        cand_scores = {cid: min(1.0, max(0.0, s + rng.uniform(-0.3, 0.3)))
                       for cid, s in base_scores.items()}
        comp = compare_reports(make_report(base_scores), make_report(cand_scores),
                               bootstrap_resamples=200)
        naive = statistics.mean(cand_scores[c] - base_scores[c] for c in base_scores)
        self.assertAlmostEqual(comp.mean_delta, naive, places=12)
        naive_improved = sum(1 for c in base_scores if cand_scores[c] > base_scores[c])
        self.assertEqual(len(comp.improved), naive_improved)

    def test_worst_regressions_ordering(self):
        base = make_report({"a": 1.0, "b": 1.0, "c": 1.0, "d": 0.5})
        cand = make_report({"a": 0.9, "b": 0.1, "c": 0.5, "d": 1.0})
        comp = compare_reports(base, cand, bootstrap_resamples=100)
        self.assertEqual([d.case_id for d in comp.worst_regressions()], ["b", "c", "a"])
        self.assertEqual([d.case_id for d in comp.best_improvements()], ["d"])
        self.assertEqual(len(comp.worst_regressions(limit=2)), 2)

    def test_regression_gate_identical_passes(self):
        report = make_report({"a": 1.0, "b": 0.5})
        gate = check_regressions(report, report, bootstrap_resamples=100)
        self.assertTrue(gate.passed)
        self.assertEqual(gate.verdict, "pass")
        self.assertEqual(gate.reasons, [])

    def test_regression_gate_pass_rate_drop(self):
        base = make_report({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0})
        cand = make_report({"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0})
        gate = check_regressions(base, cand, bootstrap_resamples=100)
        self.assertFalse(gate.passed)
        self.assertTrue(any("pass rate dropped" in r for r in gate.reasons))
        self.assertTrue(any("pass->fail" in r for r in gate.reasons))

    def test_regression_gate_case_drop_isolated(self):
        base_scores = {f"c{i}": 0.9 for i in range(10)}
        cand_scores = dict(base_scores, c3=0.4)  # single 0.5 drop, nobody passes either way
        config = RegressionConfig(max_pass_rate_drop=1.0, max_mean_score_drop=1.0,
                                  case_drop_threshold=0.2, max_pass_to_fail=None)
        gate = check_regressions(make_report(base_scores), make_report(cand_scores),
                                 config, bootstrap_resamples=100)
        self.assertFalse(gate.passed)
        self.assertEqual([d.case_id for d in gate.case_regressions], ["c3"])
        self.assertEqual(len(gate.reasons), 1)

    def test_regression_gate_allowances(self):
        base = make_report({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0})
        cand = make_report({"a": 1.0, "b": 1.0, "c": 1.0, "d": 0.0})
        config = RegressionConfig(max_pass_rate_drop=0.25, max_mean_score_drop=0.25,
                                  case_drop_threshold=0.2, max_case_regressions=1,
                                  max_pass_to_fail=1)
        gate = check_regressions(base, cand, config, bootstrap_resamples=100)
        self.assertTrue(gate.passed)

    def test_regression_gate_require_significant(self):
        base_scores = {f"c{i}": 0.5 for i in range(20)}
        cand_scores = {f"c{i}": (0.6 if i % 2 == 0 else 0.38) for i in range(20)}
        strict = RegressionConfig(case_drop_threshold=1.0, max_pass_to_fail=None)
        lenient = RegressionConfig(case_drop_threshold=1.0, max_pass_to_fail=None,
                                   require_significant=True)
        base, cand = make_report(base_scores), make_report(cand_scores)
        self.assertFalse(check_regressions(base, cand, strict, bootstrap_resamples=1000).passed)
        self.assertTrue(check_regressions(base, cand, lenient, bootstrap_resamples=1000).passed)

    def test_regression_config_validation(self):
        with self.assertRaises(ValueError):
            RegressionConfig(max_pass_rate_drop=1.5)
        with self.assertRaises(ValueError):
            RegressionConfig(max_case_regressions=-1)
        with self.assertRaises(ValueError):
            RegressionConfig(max_pass_to_fail=-2)

    def test_regression_report_text_and_dict(self):
        base = make_report({"a": 1.0, "b": 1.0})
        cand = make_report({"a": 0.0, "b": 1.0})
        gate = check_regressions(base, cand, bootstrap_resamples=100)
        text = gate.to_text()
        self.assertIn("Regression gate: FAIL", text)
        self.assertIn("a: 1.000 -> 0.000", text)
        data = gate.to_dict()
        self.assertEqual(data["verdict"], "fail")
        self.assertEqual(data["comparison"]["pass_to_fail"], ["a"])


class CostTests(unittest.TestCase):
    def test_token_usage_aliases(self):
        usage = TokenUsage.from_any({"input_tokens": 10, "output_tokens": 5})
        self.assertEqual((usage.prompt_tokens, usage.completion_tokens, usage.total_tokens), (10, 5, 15))
        usage2 = TokenUsage.from_any({"prompt_tokens": 3, "completion_tokens": 2})
        self.assertEqual(usage2.total_tokens, 5)
        self.assertEqual((usage + usage2).total_tokens, 20)

    def test_token_usage_validation(self):
        with self.assertRaises(ValueError):
            TokenUsage(prompt_tokens=-1)
        with self.assertRaises(ValueError):
            TokenUsage(prompt_tokens=True)
        with self.assertRaises(ValueError):
            TokenUsage.from_any("lots")

    def test_model_pricing_hand_computed(self):
        pricing = ModelPricing(input_per_1k=2.0, output_per_1k=6.0)
        self.assertAlmostEqual(pricing.cost(TokenUsage(500, 100)), 1.0 + 0.6)
        with self.assertRaises(ValueError):
            ModelPricing(input_per_1k=-1.0, output_per_1k=0.0)

    def test_pricing_table_from_dict_and_default(self):
        table = PricingTable.from_dict({
            "model-a": {"input_per_1k": 1.0, "output_per_1k": 2.0},
            "default": {"input_per_1k": 5.0, "output_per_1k": 5.0, "currency": "EUR"},
        })
        self.assertAlmostEqual(table.cost(TokenUsage(1000, 0), "model-a"), 1.0)
        self.assertAlmostEqual(table.cost(TokenUsage(1000, 0), "unknown"), 5.0)
        self.assertEqual(table.pricing_for("unknown").currency, "EUR")
        with self.assertRaises(ValueError):
            PricingTable.from_dict({"m": {"input_per_1k": 1.0}})

    def priced_report(self):
        report = EvalReport(results=[
            make_result("a", 1.0, tags=["x"], elapsed=0.10),
            make_result("b", 0.0, tags=["x", "y"], elapsed=0.30),
            make_result("c", 1.0, tags=["y"], elapsed=0.20),
        ])
        attach_usage(report, {
            "a": {"usage": {"prompt_tokens": 1000, "completion_tokens": 500}, "model": "m1"},
            "b": {"prompt_tokens": 2000, "completion_tokens": 0},
        })
        table = PricingTable({"m1": ModelPricing(2.0, 4.0)}, default=ModelPricing(1.0, 1.0))
        return report, table

    def test_summarize_costs_hand_computed(self):
        report, table = self.priced_report()
        summary = summarize_costs(report, table)
        # a: 1000/1000*2 + 500/1000*4 = 4.0 ; b: 2000/1000*1 = 2.0 ; c: no usage
        self.assertAlmostEqual(summary.total_cost, 6.0)
        self.assertEqual(summary.missing_usage, ["c"])
        self.assertEqual(summary.unpriced, [])
        self.assertAlmostEqual(summary.cost_per_case, 3.0)
        self.assertAlmostEqual(summary.cost_per_pass, 3.0)  # 6.0 / 2 passes
        self.assertEqual(summary.total_usage.total_tokens, 3500)

    def test_cost_by_tag(self):
        report, table = self.priced_report()
        summary = summarize_costs(report, table)
        by_tag = summary.cost_by_tag(report)
        self.assertAlmostEqual(by_tag["x"], 6.0)
        self.assertAlmostEqual(by_tag["y"], 2.0)

    def test_latency_percentiles_reference(self):
        report, table = self.priced_report()
        summary = summarize_costs(report, table)
        lat = summary.latency_summary()
        self.assertAlmostEqual(lat["mean"], 0.2)
        self.assertAlmostEqual(lat["p50"], 0.2)
        self.assertAlmostEqual(lat["max"], 0.3)
        # p95 of [0.1, 0.2, 0.3]: rank=1.9 -> 0.2 + 0.9*0.1
        self.assertAlmostEqual(lat["p95"], 0.29)

    def test_unpriced_and_strict(self):
        report = make_report({"a": 1.0})
        attach_usage(report, {"a": {"usage": {"prompt_tokens": 10}, "model": "ghost"}})
        summary = summarize_costs(report, PricingTable())
        self.assertEqual(summary.unpriced, ["a"])
        self.assertIsNone(summary.cost_per_case)
        with self.assertRaises(ValueError):
            summarize_costs(report, PricingTable(), strict=True)

    def test_attach_usage_unknown_id_raises(self):
        with self.assertRaises(ValueError):
            attach_usage(make_report({"a": 1.0}), {"nope": {"prompt_tokens": 1}})

    def test_cost_per_pass_none_without_passes(self):
        report = make_report({"a": 0.0})
        attach_usage(report, {"a": {"prompt_tokens": 1000}})
        summary = summarize_costs(report, PricingTable(default=ModelPricing(1.0, 1.0)))
        self.assertIsNone(summary.cost_per_pass)
        self.assertAlmostEqual(summary.cost_per_case, 1.0)


class DatasetTests(unittest.TestCase):
    def test_jsonl_bad_rows_collected(self):
        text = "\n".join([
            '{"id": "a", "prompt": "one"}',
            "not json at all",
            '{"prompt": "missing id"}',
            '["array row"]',
            "",
            '{"id": "b", "prompt": "two"}',
            '{"id": "a", "prompt": "duplicate id"}',
        ])
        result = load_cases_jsonl(text)
        self.assertEqual([c.id for c in result.cases], ["a", "b"])
        self.assertEqual([e.line for e in result.errors], [2, 3, 4, 7])
        self.assertFalse(result.ok)
        self.assertIn("duplicate", result.errors[-1].message)

    def test_jsonl_round_trip(self):
        cases = [
            EvalCase.from_dict({"id": "a", "prompt": "p1", "tags": ["t"],
                                "scorers": [{"type": "exact", "expected": "x"}]}),
            EvalCase.from_dict({"id": "b", "prompt": "p2", "expected": 42}),
        ]
        again = load_cases_jsonl(dump_cases_jsonl(cases))
        self.assertTrue(again.ok)
        self.assertEqual([c.to_dict() for c in again.cases], [c.to_dict() for c in cases])

    def test_validate_dataset_issues(self):
        cases = [
            EvalCase(id="a", prompt="What is 2+2?", scorers=({"type": "exact", "expected": "4"},)),
            EvalCase(id="b", prompt="what is 2+2", scorers=({"type": "exact", "expected": "4"},)),
            EvalCase(id="c", prompt="other", scorers=({"type": "bogus"},)),
            EvalCase(id="d", prompt="  "),
        ]
        report = validate_dataset(cases)
        codes = {(i.severity, i.code) for i in report.issues}
        self.assertIn(("error", "duplicate_prompt"), codes)
        self.assertIn(("error", "invalid_scorer"), codes)
        self.assertIn(("warning", "empty_prompt"), codes)
        self.assertIn(("warning", "no_scorers"), codes)
        self.assertIn(("warning", "no_expected"), codes)
        self.assertFalse(report.ok)
        self.assertEqual(report.total_cases, 4)

    def test_validate_dataset_clean(self):
        cases = [EvalCase(id="a", prompt="unique prompt one",
                          scorers=({"type": "exact", "expected": "x"},), tags=("t",))]
        report = validate_dataset(cases)
        self.assertTrue(report.ok)
        self.assertEqual(report.tag_counts, {"t": 1})

    def test_near_duplicates(self):
        cases = [
            EvalCase(id="a", prompt="how do i reset my password please"),
            EvalCase(id="b", prompt="how do i reset my password"),
            EvalCase(id="c", prompt="completely different topic about cooking rice"),
        ]
        pairs = find_near_duplicates(cases, threshold=0.8)
        self.assertEqual([(p.case_a, p.case_b) for p in pairs], [("a", "b")])
        self.assertAlmostEqual(pairs[0].similarity, 6 / 7)
        self.assertEqual(find_near_duplicates(cases, threshold=0.95), [])
        with self.assertRaises(ValueError):
            find_near_duplicates(cases, threshold=0.0)

    def test_jaccard_matches_naive_reference(self):
        rng = random.Random(4)
        vocab = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        for _ in range(30):
            a = " ".join(rng.choices(vocab, k=rng.randint(0, 6)))
            b = " ".join(rng.choices(vocab, k=rng.randint(0, 6)))
            ta, tb = set(a.split()), set(b.split())
            expected = 1.0 if not ta and not tb else (
                0.0 if not ta or not tb else len(ta & tb) / len(ta | tb))
            self.assertAlmostEqual(jaccard_similarity(a, b), expected, places=12)

    def test_normalize_prompt(self):
        self.assertEqual(normalize_prompt("  Hello   WORLD. "), "hello world")
        self.assertEqual(normalize_prompt(""), "")

    def test_leakage_detection(self):
        train = [EvalCase(id="t1", prompt="how do i reset my password please"),
                 EvalCase(id="shared", prompt="train only prompt")]
        test = [EvalCase(id="e1", prompt="How do I reset my password please?"),
                EvalCase(id="e2", prompt="how do i reset my password"),
                EvalCase(id="shared", prompt="unrelated words here")]
        report = check_leakage(train, test, threshold=0.8)
        self.assertTrue(report.has_leakage)
        self.assertEqual(report.shared_ids, ["shared"])
        self.assertEqual(report.exact_prompt_overlaps,
                         [{"train_case": "t1", "test_case": "e1"}])
        self.assertEqual([(p.case_a, p.case_b) for p in report.near_overlaps], [("t1", "e2")])

    def test_leakage_clean(self):
        train = [EvalCase(id="t1", prompt="alpha beta gamma")]
        test = [EvalCase(id="e1", prompt="delta epsilon zeta")]
        self.assertFalse(check_leakage(train, test).has_leakage)

    def test_stratified_split_deterministic_and_complete(self):
        cases = [EvalCase(id=f"c{i}", prompt=f"p{i}", tags=(f"tag{i % 3}",)) for i in range(30)]
        train1, test1 = stratified_split(cases, test_ratio=0.2, seed=7)
        train2, test2 = stratified_split(cases, test_ratio=0.2, seed=7)
        self.assertEqual([c.id for c in test1], [c.id for c in test2])
        self.assertEqual(len(test1), 6)  # 2 per tag group of 10
        self.assertEqual(len(train1) + len(test1), 30)
        self.assertTrue({c.id for c in train1}.isdisjoint({c.id for c in test1}))
        for tag in ("tag0", "tag1", "tag2"):
            self.assertEqual(sum(1 for c in test1 if c.tags == (tag,)), 2)

    def test_stratified_split_validation(self):
        with self.assertRaises(ValueError):
            stratified_split([EvalCase(id="a", prompt="p")], test_ratio=1.0)
        with self.assertRaises(ValueError):
            stratified_split([], test_ratio=0.2)


class ExportTests(unittest.TestCase):
    def test_html_escapes_agent_output(self):
        report = EvalReport(results=[make_result("a", 0.0, output="<script>alert(1)</script>")])
        page = report_to_html(report)
        self.assertNotIn("<script>alert(1)</script>", page)
        self.assertIn("&lt;script&gt;", page)
        self.assertIn("<code>a</code>", page)

    def test_html_deterministic_and_complete(self):
        report = make_report({"a": 1.0, "b": 0.0})
        first, second = report_to_html(report), report_to_html(report)
        self.assertEqual(first, second)
        self.assertIn("Scorer averages", first)
        self.assertIn("Failures", first)
        self.assertTrue(first.startswith("<!DOCTYPE html>"))

    def test_comparison_markdown_and_html(self):
        comp = compare_reports(make_report({"a": 1.0, "b": 0.2}),
                               make_report({"a": 0.5, "b": 0.9}),
                               bootstrap_resamples=100)
        md = comparison_to_markdown(comp)
        self.assertIn("# Run Comparison", md)
        self.assertIn("Paired bootstrap", md)
        self.assertIn("| a | 1.000 | 0.500 | -0.500 |", md)
        page = comparison_to_html(comp)
        self.assertIn("Case deltas", page)
        self.assertIn("regressed", page)

    def test_regression_and_repeated_markdown(self):
        gate = check_regressions(make_report({"a": 1.0}), make_report({"a": 0.0}),
                                 bootstrap_resamples=100)
        self.assertTrue(regression_to_markdown(gate).startswith("# Regression Gate: FAIL"))
        repeated = analyze_repeated([make_report({"a": 1.0}), make_report({"a": 0.0})], ks=(1,))
        md = repeated_to_markdown(repeated)
        self.assertIn("Mean pass@1: 0.500", md)
        self.assertIn("flaky 1", md)

    def test_write_report_formats(self):
        report = make_report({"a": 1.0})
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            written = write_report(report, base / "r.json")
            self.assertEqual(json.loads(written.read_text())["total"], 1)
            self.assertIn("# Agent Eval Report", write_report(report, base / "r.md").read_text())
            self.assertIn("<html", write_report(report, base / "r.html").read_text())
            self.assertIn("Agent Eval Report", write_report(report, base / "r.txt").read_text())
            with self.assertRaises(ValueError):
                write_report(report, base / "r.xml")
            with self.assertRaises(ValueError):
                write_report(report, base / "r.json", fmt="yaml")

    def test_write_comparison_formats(self):
        comp = compare_reports(make_report({"a": 1.0}), make_report({"a": 0.5}),
                               bootstrap_resamples=100)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            data = json.loads(write_comparison(comp, base / "c.json").read_text())
            self.assertEqual(data["compared_cases"], 1)
            self.assertIn("Run Comparison", write_comparison(comp, base / "c.md").read_text())
            with self.assertRaises(ValueError):
                write_comparison(comp, base / "c.txt")


class IntegrationTests(unittest.TestCase):
    def test_version_and_exports(self):
        self.assertEqual(agent_eval_kit.__version__, "2.0.0")
        for name in agent_eval_kit.__all__:
            self.assertTrue(hasattr(agent_eval_kit, name), f"missing export {name}")

    def test_numeric_scorer_random_reference(self):
        rng = random.Random(123)
        for _ in range(50):
            expected = rng.uniform(0, 1000)
            tol = rng.uniform(0.01, 5)
            actual = expected + rng.uniform(-30, 30)
            scorer = NumericToleranceScorer(expected_value=expected, tolerance=tol)
            got = scorer.score(make_case(), make_trace(repr(actual))).score
            diff = abs(actual - expected)
            want = 1.0 if diff <= tol else max(0.0, 1.0 - diff / (tol * 10.0))
            self.assertAlmostEqual(got, want, places=9)

    def test_report_aggregates_random_reference(self):
        rng = random.Random(77)
        scores = {f"c{i}": rng.random() for i in range(60)}
        report = make_report(scores, threshold=0.6)
        naive_pass = sum(1 for s in scores.values() if s >= 0.6) / len(scores)
        self.assertAlmostEqual(report.pass_rate, naive_pass, places=12)
        self.assertAlmostEqual(report.mean_score, statistics.mean(scores.values()), places=12)

    def test_end_to_end_pipeline(self):
        text = "\n".join(json.dumps(row) for row in [
            {"id": "cap", "prompt": "capital of france", "tags": ["geo"],
             "scorers": [{"type": "weighted", "scorers": [
                 {"type": "exact", "expected": "Paris"},
                 {"type": "not", "scorer": {"type": "regex", "pattern": "London"}}]}]},
            {"id": "sum", "prompt": "2 + 2", "tags": ["math"],
             "scorers": [{"type": "numeric_tolerance", "expected_value": 4, "tolerance": 0.01}]},
            {"id": "broken", "prompt": "name the capital city of france", "tags": ["geo"],
             "scorers": [{"type": "exact", "expected": "London"}]},
        ])
        loaded = load_cases_jsonl(text)
        self.assertTrue(loaded.ok)
        self.assertTrue(validate_dataset(loaded.cases).ok)

        def good_agent(prompt):
            return "Paris" if "france" in prompt else "4"

        def bad_agent(prompt):
            return "London" if "france" in prompt else "5"

        baseline = Runner(good_agent).run(loaded.cases)
        candidate = Runner(bad_agent).run(loaded.cases)
        gate = check_regressions(baseline, candidate, bootstrap_resamples=200)
        self.assertFalse(gate.passed)
        self.assertEqual({d.case_id for d in gate.case_regressions}, {"cap", "sum"})

        attach_usage(candidate, {cid: {"prompt_tokens": 100, "completion_tokens": 10}
                                 for cid in ("cap", "sum", "broken")})
        summary = summarize_costs(candidate, PricingTable(default=ModelPricing(1.0, 2.0)))
        self.assertAlmostEqual(summary.total_cost, 3 * (0.1 + 0.02))

        page = report_to_html(candidate)
        self.assertIn("cap", page)
        repeated = analyze_repeated([baseline, candidate], ks=(1,))
        self.assertEqual(repeated.total_cases, 3)

    def test_replay_with_composites_deterministic(self):
        from agent_eval_kit import replay

        case = EvalCase.from_dict({
            "id": "c", "prompt": "p",
            "scorers": [{"type": "weighted", "weights": [1, 2], "scorers": [
                {"type": "exact", "expected": "yes"},
                {"type": "threshold", "threshold": 0.5,
                 "scorer": {"type": "regex", "pattern": "ye"}}]}],
        })
        trace = make_trace("yes", case_id="c")
        first, second = replay(case, trace), replay(case, Trace.from_json(trace.to_json()))
        self.assertEqual([s.to_dict() for s in first.scores],
                         [s.to_dict() for s in second.scores])
        self.assertTrue(first.passed)


if __name__ == "__main__":
    unittest.main()
