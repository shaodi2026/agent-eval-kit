"""Two-run comparison and regression gating.

``compare_reports`` aligns a baseline and a candidate report by case id and
answers "did the candidate get better or worse, and is the difference real?"
with per-case deltas, win/tie/loss counts, a paired bootstrap CI on the
mean score difference, a sign test, and Cohen's dz effect size.

``check_regressions`` turns a comparison into a CI-style gate: explicit
thresholds decide pass/fail, and every failure comes with a human-readable
reason. Cases present in only one report are reported separately instead of
being silently dropped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from . import stats
from .report import EvalReport

__all__ = [
    "CaseDelta",
    "RegressionConfig",
    "RegressionReport",
    "RunComparison",
    "check_regressions",
    "compare_reports",
]

_EPS = 1e-12


@dataclass(frozen=True)
class CaseDelta:
    case_id: str
    baseline_score: float
    candidate_score: float
    delta: float  # candidate - baseline
    baseline_passed: bool
    candidate_passed: bool

    @property
    def outcome(self) -> str:
        if self.delta > _EPS:
            return "improved"
        if self.delta < -_EPS:
            return "regressed"
        return "unchanged"

    @property
    def pass_flip(self) -> str | None:
        if self.baseline_passed and not self.candidate_passed:
            return "pass_to_fail"
        if not self.baseline_passed and self.candidate_passed:
            return "fail_to_pass"
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "baseline_score": round(self.baseline_score, 6),
            "candidate_score": round(self.candidate_score, 6),
            "delta": round(self.delta, 6),
            "baseline_passed": self.baseline_passed,
            "candidate_passed": self.candidate_passed,
            "outcome": self.outcome,
            "pass_flip": self.pass_flip,
        }


@dataclass
class RunComparison:
    deltas: list[CaseDelta]
    baseline_only: list[str]
    candidate_only: list[str]
    baseline_pass_rate: float
    candidate_pass_rate: float
    mean_delta: float
    bootstrap: stats.PairedBootstrapResult | None
    sign: stats.SignTestResult
    effect_size: float

    @property
    def compared_cases(self) -> int:
        return len(self.deltas)

    @property
    def pass_rate_delta(self) -> float:
        return self.candidate_pass_rate - self.baseline_pass_rate

    @property
    def improved(self) -> list[CaseDelta]:
        return [d for d in self.deltas if d.outcome == "improved"]

    @property
    def regressed(self) -> list[CaseDelta]:
        return [d for d in self.deltas if d.outcome == "regressed"]

    @property
    def unchanged(self) -> list[CaseDelta]:
        return [d for d in self.deltas if d.outcome == "unchanged"]

    @property
    def pass_to_fail(self) -> list[CaseDelta]:
        return [d for d in self.deltas if d.pass_flip == "pass_to_fail"]

    @property
    def fail_to_pass(self) -> list[CaseDelta]:
        return [d for d in self.deltas if d.pass_flip == "fail_to_pass"]

    def worst_regressions(self, limit: int = 10) -> list[CaseDelta]:
        """Regressed cases sorted by delta ascending (worst first)."""
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        return sorted(self.regressed, key=lambda d: (d.delta, d.case_id))[:limit]

    def best_improvements(self, limit: int = 10) -> list[CaseDelta]:
        """Improved cases sorted by delta descending (best first)."""
        if limit < 0:
            raise ValueError(f"limit must be >= 0, got {limit}")
        return sorted(self.improved, key=lambda d: (-d.delta, d.case_id))[:limit]

    def to_dict(self) -> dict[str, Any]:
        effect: Any = round(self.effect_size, 6) if math.isfinite(self.effect_size) else (
            "inf" if self.effect_size > 0 else "-inf"
        )
        return {
            "compared_cases": self.compared_cases,
            "baseline_only": list(self.baseline_only),
            "candidate_only": list(self.candidate_only),
            "baseline_pass_rate": round(self.baseline_pass_rate, 6),
            "candidate_pass_rate": round(self.candidate_pass_rate, 6),
            "pass_rate_delta": round(self.pass_rate_delta, 6),
            "mean_delta": round(self.mean_delta, 6),
            "improved": len(self.improved),
            "regressed": len(self.regressed),
            "unchanged": len(self.unchanged),
            "pass_to_fail": [d.case_id for d in self.pass_to_fail],
            "fail_to_pass": [d.case_id for d in self.fail_to_pass],
            "bootstrap": self.bootstrap.to_dict() if self.bootstrap else None,
            "sign_test": self.sign.to_dict(),
            "effect_size_dz": effect,
            "deltas": [d.to_dict() for d in self.deltas],
        }


def compare_reports(
    baseline: EvalReport,
    candidate: EvalReport,
    *,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> RunComparison:
    """Compare two reports case-by-case (aligned on case id).

    Pass rates are computed over the compared (shared) cases only, so a
    dataset change between runs cannot masquerade as a quality change;
    unshared ids are listed in ``baseline_only`` / ``candidate_only``.
    The bootstrap CI is skipped (``None``) when fewer than 2 cases are shared.
    """
    base_by_id = {r.case.id: r for r in baseline.results}
    cand_by_id = {r.case.id: r for r in candidate.results}
    shared = sorted(set(base_by_id) & set(cand_by_id))
    if not shared:
        raise ValueError("reports share no case ids; nothing to compare")

    deltas = [
        CaseDelta(
            case_id=cid,
            baseline_score=base_by_id[cid].overall_score,
            candidate_score=cand_by_id[cid].overall_score,
            delta=cand_by_id[cid].overall_score - base_by_id[cid].overall_score,
            baseline_passed=base_by_id[cid].passed,
            candidate_passed=cand_by_id[cid].passed,
        )
        for cid in shared
    ]
    base_pass_rate = sum(1 for d in deltas if d.baseline_passed) / len(deltas)
    cand_pass_rate = sum(1 for d in deltas if d.candidate_passed) / len(deltas)
    diffs = [d.delta for d in deltas]

    bootstrap = None
    if len(deltas) >= 2:
        bootstrap = stats.paired_bootstrap_diff(
            [d.candidate_score for d in deltas],
            [d.baseline_score for d in deltas],
            confidence=confidence,
            resamples=bootstrap_resamples,
            seed=seed,
        )
    effect = stats.cohens_dz(diffs) if len(diffs) >= 2 else 0.0

    return RunComparison(
        deltas=deltas,
        baseline_only=sorted(set(base_by_id) - set(cand_by_id)),
        candidate_only=sorted(set(cand_by_id) - set(base_by_id)),
        baseline_pass_rate=base_pass_rate,
        candidate_pass_rate=cand_pass_rate,
        mean_delta=sum(diffs) / len(diffs),
        bootstrap=bootstrap,
        sign=stats.sign_test(diffs),
        effect_size=effect,
    )


@dataclass(frozen=True)
class RegressionConfig:
    """Thresholds for the regression gate. All drops are candidate-baseline.

    - ``max_pass_rate_drop``: allowed pass-rate decrease (0.02 = 2 points).
    - ``max_mean_score_drop``: allowed mean-score decrease.
    - ``case_drop_threshold``: a single case dropping by more than this
      counts as a case regression.
    - ``max_case_regressions``: how many case regressions are tolerated.
    - ``max_pass_to_fail``: tolerated pass→fail flips (``None`` = unlimited,
      still reported).
    - ``require_significant``: when true, aggregate drops only fail the
      gate if the paired bootstrap CI excludes zero on the negative side.
    """

    max_pass_rate_drop: float = 0.0
    max_mean_score_drop: float = 0.0
    case_drop_threshold: float = 0.2
    max_case_regressions: int = 0
    max_pass_to_fail: int | None = 0
    require_significant: bool = False

    def __post_init__(self) -> None:
        for name in ("max_pass_rate_drop", "max_mean_score_drop", "case_drop_threshold"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        if self.max_case_regressions < 0:
            raise ValueError("max_case_regressions must be >= 0")
        if self.max_pass_to_fail is not None and self.max_pass_to_fail < 0:
            raise ValueError("max_pass_to_fail must be >= 0 or None")


@dataclass
class RegressionReport:
    comparison: RunComparison
    config: RegressionConfig
    case_regressions: list[CaseDelta]
    reasons: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.reasons

    @property
    def verdict(self) -> str:
        return "pass" if self.passed else "fail"

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "passed": self.passed,
            "reasons": list(self.reasons),
            "case_regressions": [d.to_dict() for d in self.case_regressions],
            "comparison": self.comparison.to_dict(),
        }

    def to_text(self) -> str:
        comp = self.comparison
        lines = [
            f"Regression gate: {self.verdict.upper()}",
            f"Compared cases: {comp.compared_cases} "
            f"(improved {len(comp.improved)}, regressed {len(comp.regressed)}, "
            f"unchanged {len(comp.unchanged)})",
            f"Pass rate: {comp.baseline_pass_rate:.1%} -> {comp.candidate_pass_rate:.1%} "
            f"({comp.pass_rate_delta:+.1%})",
            f"Mean score delta: {comp.mean_delta:+.4f}",
        ]
        if comp.bootstrap is not None:
            b = comp.bootstrap
            lines.append(
                f"Paired bootstrap {b.confidence:.0%} CI for mean delta: "
                f"[{b.lower:+.4f}, {b.upper:+.4f}] (p={b.p_value:.3f})"
            )
        if self.reasons:
            lines.append("Reasons:")
            lines.extend(f"  - {reason}" for reason in self.reasons)
        if self.case_regressions:
            lines.append("Case regressions:")
            for d in self.case_regressions:
                lines.append(
                    f"  - {d.case_id}: {d.baseline_score:.3f} -> {d.candidate_score:.3f} "
                    f"({d.delta:+.3f})"
                )
        return "\n".join(lines)


def check_regressions(
    baseline: EvalReport,
    candidate: EvalReport,
    config: RegressionConfig | None = None,
    *,
    bootstrap_resamples: int = 2000,
    seed: int = 0,
) -> RegressionReport:
    """Run the regression gate between a baseline and a candidate report."""
    cfg = config if config is not None else RegressionConfig()
    comp = compare_reports(
        baseline, candidate, bootstrap_resamples=bootstrap_resamples, seed=seed
    )

    case_regressions = sorted(
        (d for d in comp.deltas if d.delta < -cfg.case_drop_threshold),
        key=lambda d: (d.delta, d.case_id),
    )

    reasons: list[str] = []
    significant_drop = (
        comp.bootstrap is not None and comp.bootstrap.upper < 0.0
    )
    aggregate_blocked = (not cfg.require_significant) or significant_drop

    if comp.pass_rate_delta < -cfg.max_pass_rate_drop and aggregate_blocked:
        reasons.append(
            f"pass rate dropped {abs(comp.pass_rate_delta):.1%} "
            f"({comp.baseline_pass_rate:.1%} -> {comp.candidate_pass_rate:.1%}), "
            f"allowed drop {cfg.max_pass_rate_drop:.1%}"
        )
    if comp.mean_delta < -cfg.max_mean_score_drop and aggregate_blocked:
        reasons.append(
            f"mean score dropped {abs(comp.mean_delta):.4f}, "
            f"allowed drop {cfg.max_mean_score_drop:.4f}"
        )
    if len(case_regressions) > cfg.max_case_regressions:
        ids = ", ".join(d.case_id for d in case_regressions)
        reasons.append(
            f"{len(case_regressions)} case(s) dropped by more than "
            f"{cfg.case_drop_threshold:.2f} (allowed {cfg.max_case_regressions}): {ids}"
        )
    if cfg.max_pass_to_fail is not None and len(comp.pass_to_fail) > cfg.max_pass_to_fail:
        ids = ", ".join(d.case_id for d in comp.pass_to_fail)
        reasons.append(
            f"{len(comp.pass_to_fail)} case(s) flipped pass->fail "
            f"(allowed {cfg.max_pass_to_fail}): {ids}"
        )

    return RegressionReport(
        comparison=comp, config=cfg, case_regressions=case_regressions, reasons=reasons
    )
