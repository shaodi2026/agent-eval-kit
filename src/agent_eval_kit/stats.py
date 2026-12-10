"""Descriptive and inferential statistics for evaluation results.

Everything here is pure-stdlib and deterministic: bootstrap procedures take
an explicit ``seed`` and use a private ``random.Random`` instance, so the
same inputs always produce the same intervals.

Conventions
-----------
- ``percentile`` uses linear interpolation between closest ranks (the same
  definition as NumPy's default ``linear`` method): for ``n`` sorted values
  the rank is ``p / 100 * (n - 1)``.
- ``variance``/``stdev`` default to the sample estimator (``ddof=1``).
- Bootstrap confidence intervals use the percentile method.
- The sign test is exact (binomial) for ``n <= 500`` non-tied pairs and
  uses a continuity-corrected normal approximation above that.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import NormalDist
from typing import Sequence

__all__ = [
    "BootstrapResult",
    "PairedBootstrapResult",
    "SignTestResult",
    "bootstrap_mean_ci",
    "cohens_dz",
    "mean",
    "median",
    "paired_bootstrap_diff",
    "pass_all_k",
    "pass_at_k",
    "percentile",
    "sign_test",
    "stdev",
    "summarize",
    "variance",
    "wilson_interval",
]


def _checked(values: Sequence[float], name: str = "values") -> list[float]:
    vals = [float(v) for v in values]
    if not vals:
        raise ValueError(f"{name} must not be empty")
    for v in vals:
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"{name} must contain only finite numbers, got {v!r}")
    return vals


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean."""
    vals = _checked(values)
    return sum(vals) / len(vals)


def variance(values: Sequence[float], *, ddof: int = 1) -> float:
    """Variance with ``ddof`` delta degrees of freedom (1 = sample)."""
    vals = _checked(values)
    if ddof < 0:
        raise ValueError("ddof must be >= 0")
    if len(vals) - ddof <= 0:
        raise ValueError(f"need more than ddof={ddof} values, got {len(vals)}")
    m = sum(vals) / len(vals)
    return sum((v - m) ** 2 for v in vals) / (len(vals) - ddof)


def stdev(values: Sequence[float], *, ddof: int = 1) -> float:
    """Standard deviation with ``ddof`` delta degrees of freedom."""
    return math.sqrt(variance(values, ddof=ddof))


def percentile(values: Sequence[float], p: float) -> float:
    """The ``p``-th percentile (0..100) with linear interpolation."""
    vals = sorted(_checked(values))
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"p must be in [0, 100], got {p}")
    if len(vals) == 1:
        return vals[0]
    rank = (p / 100.0) * (len(vals) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return vals[int(rank)]
    frac = rank - lo
    return vals[lo] * (1.0 - frac) + vals[hi] * frac


def median(values: Sequence[float]) -> float:
    """Median (50th percentile, linear interpolation)."""
    return percentile(values, 50.0)


def summarize(values: Sequence[float]) -> dict[str, float]:
    """One-shot descriptive summary: n/mean/median/stdev/min/max/quartiles."""
    vals = _checked(values)
    return {
        "n": float(len(vals)),
        "mean": mean(vals),
        "median": median(vals),
        "stdev": stdev(vals) if len(vals) > 1 else 0.0,
        "min": min(vals),
        "max": max(vals),
        "p25": percentile(vals, 25.0),
        "p75": percentile(vals, 75.0),
        "p90": percentile(vals, 90.0),
        "p95": percentile(vals, 95.0),
    }


def _z_for(confidence: float) -> float:
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    return NormalDist().inv_cdf(0.5 + confidence / 2.0)


def wilson_interval(successes: int, n: int, *, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation for pass rates because it stays
    inside [0, 1] and behaves well for small ``n`` and extreme proportions.
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, n], got {successes} of {n}")
    z = _z_for(confidence)
    phat = successes / n
    denom = 1.0 + z * z / n
    centre = (phat + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n))
    return (max(0.0, centre - half), min(1.0, centre + half))


@dataclass(frozen=True)
class BootstrapResult:
    estimate: float
    lower: float
    upper: float
    confidence: float
    resamples: int
    seed: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "estimate": self.estimate,
            "lower": self.lower,
            "upper": self.upper,
            "confidence": self.confidence,
            "resamples": self.resamples,
            "seed": self.seed,
        }


def _check_bootstrap_args(confidence: float, resamples: int) -> None:
    _z_for(confidence)  # validates range
    if resamples < 10:
        raise ValueError(f"resamples must be >= 10, got {resamples}")


def bootstrap_mean_ci(
    values: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> BootstrapResult:
    """Percentile bootstrap CI for the mean. Deterministic for a given seed."""
    vals = _checked(values)
    _check_bootstrap_args(confidence, resamples)
    rng = random.Random(seed)
    n = len(vals)
    choices = rng.choices
    means = [sum(choices(vals, k=n)) / n for _ in range(resamples)]
    alpha = 1.0 - confidence
    lower = percentile(means, 100.0 * alpha / 2.0)
    upper = percentile(means, 100.0 * (1.0 - alpha / 2.0))
    return BootstrapResult(
        estimate=sum(vals) / n,
        lower=lower,
        upper=upper,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
    )


@dataclass(frozen=True)
class PairedBootstrapResult:
    mean_diff: float
    lower: float
    upper: float
    p_value: float
    confidence: float
    resamples: int
    seed: int
    n_pairs: int

    def to_dict(self) -> dict[str, float | int]:
        return {
            "mean_diff": self.mean_diff,
            "lower": self.lower,
            "upper": self.upper,
            "p_value": self.p_value,
            "confidence": self.confidence,
            "resamples": self.resamples,
            "seed": self.seed,
            "n_pairs": self.n_pairs,
        }


def paired_bootstrap_diff(
    a: Sequence[float],
    b: Sequence[float],
    *,
    confidence: float = 0.95,
    resamples: int = 2000,
    seed: int = 0,
) -> PairedBootstrapResult:
    """Bootstrap CI and two-sided p-value for the paired mean difference a-b.

    Pairs are resampled together (index resampling), which preserves the
    per-case pairing between two runs of the same dataset. The p-value is
    twice the smaller tail fraction of resampled differences crossing zero,
    capped at 1.
    """
    va = _checked(a, "a")
    vb = _checked(b, "b")
    if len(va) != len(vb):
        raise ValueError(f"paired samples must have equal length, got {len(va)} and {len(vb)}")
    _check_bootstrap_args(confidence, resamples)
    diffs = [x - y for x, y in zip(va, vb)]
    n = len(diffs)
    rng = random.Random(seed)
    choices = rng.choices
    boot = [sum(choices(diffs, k=n)) / n for _ in range(resamples)]
    alpha = 1.0 - confidence
    lower = percentile(boot, 100.0 * alpha / 2.0)
    upper = percentile(boot, 100.0 * (1.0 - alpha / 2.0))
    frac_le = sum(1 for d in boot if d <= 0.0) / resamples
    frac_ge = sum(1 for d in boot if d >= 0.0) / resamples
    p_value = min(1.0, 2.0 * min(frac_le, frac_ge))
    return PairedBootstrapResult(
        mean_diff=sum(diffs) / n,
        lower=lower,
        upper=upper,
        p_value=p_value,
        confidence=confidence,
        resamples=resamples,
        seed=seed,
        n_pairs=n,
    )


def _binomial_cdf(k: int, n: int) -> float:
    """P(X <= k) for X ~ Binomial(n, 0.5), exact for n <= 500."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if n <= 500:
        total = sum(math.comb(n, i) for i in range(k + 1))
        return total / (2 ** n)
    # Continuity-corrected normal approximation for large n.
    mu = n / 2.0
    sigma = math.sqrt(n) / 2.0
    return NormalDist(mu, sigma).cdf(k + 0.5)


@dataclass(frozen=True)
class SignTestResult:
    n_positive: int
    n_negative: int
    n_ties: int
    p_value: float

    @property
    def n_pairs(self) -> int:
        return self.n_positive + self.n_negative

    def to_dict(self) -> dict[str, float | int]:
        return {
            "n_positive": self.n_positive,
            "n_negative": self.n_negative,
            "n_ties": self.n_ties,
            "p_value": self.p_value,
        }


def sign_test(diffs: Sequence[float]) -> SignTestResult:
    """Two-sided sign test on paired differences (ties excluded).

    Tests whether positive and negative differences are equally likely.
    With no non-tied pairs the p-value is 1.0 (no evidence either way).
    """
    vals = [float(d) for d in diffs]
    for v in vals:
        if math.isnan(v) or math.isinf(v):
            raise ValueError(f"diffs must contain only finite numbers, got {v!r}")
    n_pos = sum(1 for d in vals if d > 0)
    n_neg = sum(1 for d in vals if d < 0)
    n_ties = len(vals) - n_pos - n_neg
    n = n_pos + n_neg
    if n == 0:
        return SignTestResult(0, 0, n_ties, 1.0)
    k = min(n_pos, n_neg)
    p_value = min(1.0, 2.0 * _binomial_cdf(k, n))
    return SignTestResult(n_pos, n_neg, n_ties, p_value)


def cohens_dz(diffs: Sequence[float]) -> float:
    """Paired effect size: mean(diff) / sample-stdev(diff).

    Returns 0.0 when all differences are zero, and a signed infinity when
    the differences are a nonzero constant (zero variance).
    """
    vals = _checked(diffs, "diffs")
    if len(vals) < 2:
        raise ValueError("cohens_dz needs at least 2 differences")
    m = sum(vals) / len(vals)
    sd = stdev(vals)
    if sd == 0.0:
        return 0.0 if m == 0.0 else math.copysign(math.inf, m)
    return m / sd


def _check_passk_args(n: int, c: int, k: int) -> None:
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if not 0 <= c <= n:
        raise ValueError(f"c must be in [0, n], got {c} of {n}")
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, n], got k={k}, n={n}")


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimate: probability at least one of k samples passes.

    ``n`` samples were drawn, ``c`` of them passed. Uses the combinatorial
    estimator ``1 - C(n-c, k) / C(n, k)`` (Chen et al., 2021), which equals
    the fraction of k-subsets of the n samples containing a passing sample.
    """
    _check_passk_args(n, c, k)
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_all_k(n: int, c: int, k: int) -> float:
    """pass^k estimate: probability all k sampled attempts pass.

    The reliability counterpart of pass@k: ``C(c, k) / C(n, k)``.
    """
    _check_passk_args(n, c, k)
    if c < k:
        return 0.0
    return math.comb(c, k) / math.comb(n, k)
