"""Aggregate metrics over reports and repeated runs.

Covers three questions a single pass rate cannot answer:

- How are case scores distributed? (:func:`score_summary`, :func:`histogram`,
  :func:`rank_cases`)
- How reliable is the agent across repeated runs of the same dataset?
  (:func:`analyze_repeated` — pass@k, pass^k, majority pass rate)
- Which cases flip between pass and fail across runs? (:func:`detect_flaky`)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from . import stats
from .report import EvalReport

__all__ = [
    "CaseConsistency",
    "FlakyCase",
    "RepeatedRunReport",
    "analyze_repeated",
    "detect_flaky",
    "histogram",
    "rank_cases",
    "score_summary",
]


def score_summary(report: EvalReport) -> dict[str, float]:
    """Descriptive statistics over per-case overall scores.

    Returns zeros for an empty report instead of raising, mirroring
    ``EvalReport.mean_score`` behaviour.
    """
    scores = [r.overall_score for r in report.results]
    if not scores:
        return {
            "n": 0.0, "mean": 0.0, "median": 0.0, "stdev": 0.0, "min": 0.0,
            "max": 0.0, "p25": 0.0, "p75": 0.0, "p90": 0.0, "p95": 0.0,
        }
    return stats.summarize(scores)


def histogram(values: Sequence[float], *, buckets: int = 10) -> list[dict[str, Any]]:
    """Equal-width histogram over [0, 1]; the last bucket includes 1.0.

    Values outside [0, 1] raise ``ValueError`` — scores in this kit are
    always in that range, so an out-of-range value signals a caller bug.
    """
    if buckets < 1:
        raise ValueError(f"buckets must be >= 1, got {buckets}")
    counts = [0] * buckets
    for raw in values:
        v = float(raw)
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"histogram values must be in [0, 1], got {v}")
        idx = min(int(v * buckets), buckets - 1)
        counts[idx] += 1
    return [
        {"lower": i / buckets, "upper": (i + 1) / buckets, "count": counts[i]}
        for i in range(buckets)
    ]


def rank_cases(report: EvalReport, *, worst_first: bool = True) -> list[dict[str, Any]]:
    """Cases ranked by overall score; ties broken by case id (deterministic)."""
    rows = [
        {"case_id": r.case.id, "score": r.overall_score, "passed": r.passed}
        for r in report.results
    ]
    if worst_first:
        rows.sort(key=lambda row: (row["score"], row["case_id"]))
    else:
        rows.sort(key=lambda row: (-row["score"], row["case_id"]))
    return rows


@dataclass(frozen=True)
class CaseConsistency:
    case_id: str
    runs: int
    passes: int
    pass_fraction: float
    mean_score: float
    stdev_score: float
    flaky: bool
    pass_at_k: dict[int, float] = field(default_factory=dict)
    pass_all_k: dict[int, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "runs": self.runs,
            "passes": self.passes,
            "pass_fraction": round(self.pass_fraction, 6),
            "mean_score": round(self.mean_score, 6),
            "stdev_score": round(self.stdev_score, 6),
            "flaky": self.flaky,
            "pass_at_k": {str(k): round(v, 6) for k, v in sorted(self.pass_at_k.items())},
            "pass_all_k": {str(k): round(v, 6) for k, v in sorted(self.pass_all_k.items())},
        }


@dataclass
class RepeatedRunReport:
    cases: list[CaseConsistency]
    runs: int
    ks: tuple[int, ...]

    @property
    def total_cases(self) -> int:
        return len(self.cases)

    @property
    def always_pass(self) -> int:
        return sum(1 for c in self.cases if c.passes == c.runs)

    @property
    def never_pass(self) -> int:
        return sum(1 for c in self.cases if c.passes == 0)

    @property
    def flaky_cases(self) -> list[CaseConsistency]:
        return [c for c in self.cases if c.flaky]

    @property
    def majority_pass_rate(self) -> float:
        """Fraction of cases passing in a strict majority of runs."""
        if not self.cases:
            return 0.0
        return sum(1 for c in self.cases if c.pass_fraction > 0.5) / len(self.cases)

    def mean_pass_at_k(self, k: int) -> float:
        if not self.cases:
            return 0.0
        return sum(c.pass_at_k[k] for c in self.cases) / len(self.cases)

    def mean_pass_all_k(self, k: int) -> float:
        if not self.cases:
            return 0.0
        return sum(c.pass_all_k[k] for c in self.cases) / len(self.cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "runs": self.runs,
            "total_cases": self.total_cases,
            "always_pass": self.always_pass,
            "never_pass": self.never_pass,
            "flaky": len(self.flaky_cases),
            "majority_pass_rate": round(self.majority_pass_rate, 6),
            "mean_pass_at_k": {str(k): round(self.mean_pass_at_k(k), 6) for k in self.ks},
            "mean_pass_all_k": {str(k): round(self.mean_pass_all_k(k), 6) for k in self.ks},
            "cases": [c.to_dict() for c in self.cases],
        }


def _case_ids(report: EvalReport) -> list[str]:
    return [r.case.id for r in report.results]


def analyze_repeated(reports: Sequence[EvalReport], *, ks: Sequence[int] = (1,)) -> RepeatedRunReport:
    """Consistency analysis over repeated runs of the same dataset.

    All reports must cover exactly the same case ids (order may differ);
    a mismatch raises ``ValueError`` naming the differing ids, because
    silently intersecting would hide dataset drift between runs.
    """
    reports = list(reports)
    if not reports:
        raise ValueError("analyze_repeated needs at least one report")
    ks_tuple = tuple(sorted({int(k) for k in ks}))
    if not ks_tuple or ks_tuple[0] < 1:
        raise ValueError(f"ks must contain positive integers, got {list(ks)}")
    n_runs = len(reports)
    for k in ks_tuple:
        if k > n_runs:
            raise ValueError(f"k={k} exceeds number of runs ({n_runs})")

    reference = set(_case_ids(reports[0]))
    for i, report in enumerate(reports[1:], start=1):
        ids = set(_case_ids(report))
        if ids != reference:
            missing = sorted(reference - ids)
            extra = sorted(ids - reference)
            raise ValueError(
                f"report {i} case ids differ from report 0: missing={missing}, extra={extra}"
            )

    scores_by_case: dict[str, list[float]] = {cid: [] for cid in reference}
    passes_by_case: dict[str, list[bool]] = {cid: [] for cid in reference}
    for report in reports:
        for result in report.results:
            scores_by_case[result.case.id].append(result.overall_score)
            passes_by_case[result.case.id].append(result.passed)

    cases: list[CaseConsistency] = []
    for cid in sorted(reference):
        scores = scores_by_case[cid]
        passes = sum(1 for p in passes_by_case[cid] if p)
        cases.append(
            CaseConsistency(
                case_id=cid,
                runs=n_runs,
                passes=passes,
                pass_fraction=passes / n_runs,
                mean_score=stats.mean(scores),
                stdev_score=stats.stdev(scores) if n_runs > 1 else 0.0,
                flaky=0 < passes < n_runs,
                pass_at_k={k: stats.pass_at_k(n_runs, passes, k) for k in ks_tuple},
                pass_all_k={k: stats.pass_all_k(n_runs, passes, k) for k in ks_tuple},
            )
        )
    return RepeatedRunReport(cases=cases, runs=n_runs, ks=ks_tuple)


@dataclass(frozen=True)
class FlakyCase:
    case_id: str
    runs: int
    passes: int
    pass_fraction: float
    flakiness: float  # 0 = stable, 1 = passes exactly half the time
    flips: int  # pass/fail transitions between consecutive runs

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "runs": self.runs,
            "passes": self.passes,
            "pass_fraction": round(self.pass_fraction, 6),
            "flakiness": round(self.flakiness, 6),
            "flips": self.flips,
        }


def detect_flaky(reports: Sequence[EvalReport], *, min_runs: int = 2) -> list[FlakyCase]:
    """Cases whose pass/fail outcome is not stable across runs.

    Lenient counterpart of :func:`analyze_repeated`: reports may cover
    different case sets; a case is considered when it appears in at least
    ``min_runs`` reports. Results are sorted by flakiness (descending),
    then case id. Flakiness is ``1 - |2*pass_fraction - 1|``.
    """
    reports = list(reports)
    if len(reports) < 2:
        raise ValueError("detect_flaky needs at least two reports")
    if min_runs < 2:
        raise ValueError(f"min_runs must be >= 2, got {min_runs}")

    outcomes: dict[str, list[bool]] = {}
    for report in reports:
        for result in report.results:
            outcomes.setdefault(result.case.id, []).append(result.passed)

    flaky: list[FlakyCase] = []
    for cid, seq in outcomes.items():
        runs = len(seq)
        if runs < min_runs:
            continue
        passes = sum(1 for p in seq if p)
        if passes == 0 or passes == runs:
            continue
        flips = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        fraction = passes / runs
        flaky.append(
            FlakyCase(
                case_id=cid,
                runs=runs,
                passes=passes,
                pass_fraction=fraction,
                flakiness=1.0 - abs(2.0 * fraction - 1.0),
                flips=flips,
            )
        )
    flaky.sort(key=lambda f: (-f.flakiness, f.case_id))
    return flaky
