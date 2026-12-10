"""Scorer composition: combine scorers with weighted / AND / OR / NOT logic.

Composite scorers are ordinary scorers — they expose ``name`` and
``score(case, trace)`` — so they nest arbitrarily and work anywhere a plain
scorer does, including inside case JSON configs::

    {"type": "weighted", "weights": [2, 1], "scorers": [
        {"type": "exact", "expected": "yes"},
        {"type": "regex", "pattern": "yes"}]}

Constructors accept scorer objects or config dicts interchangeably.
"""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .cases import EvalCase
from .scorers import ScoreResult, build_scorer
from .trace import Trace

__all__ = [
    "COMPOSITE_TYPES",
    "AllOfScorer",
    "AnyOfScorer",
    "NegatedScorer",
    "ThresholdScorer",
    "WeightedScorer",
    "build_composite",
]

COMPOSITE_TYPES = ("weighted", "all_of", "any_of", "not", "threshold")


def _ensure_scorer(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return build_scorer(obj)
    if hasattr(obj, "score") and hasattr(obj, "name"):
        return obj
    raise ValueError(f"expected a scorer or scorer config dict, got {type(obj).__name__}")


def _ensure_scorers(items: Sequence[Any], what: str) -> list[Any]:
    scorers = [_ensure_scorer(item) for item in items]
    if not scorers:
        raise ValueError(f"{what} needs at least one sub-scorer")
    return scorers


def _describe(results: Sequence[ScoreResult]) -> str:
    return ", ".join(f"{r.name}={r.score:.3f}" for r in results)


class WeightedScorer:
    """Weighted average of sub-scorer scores (weights need not sum to 1)."""

    def __init__(
        self,
        scorers: Sequence[Any],
        weights: Sequence[float] | None = None,
        *,
        name: str = "weighted",
    ) -> None:
        self.scorers = _ensure_scorers(scorers, "WeightedScorer")
        if weights is None:
            weights = [1.0] * len(self.scorers)
        weights = [float(w) for w in weights]
        if len(weights) != len(self.scorers):
            raise ValueError(
                f"weights length {len(weights)} != scorers length {len(self.scorers)}"
            )
        if any(w < 0 for w in weights):
            raise ValueError("weights must be non-negative")
        if sum(weights) <= 0:
            raise ValueError("weights must sum to a positive value")
        self.weights = weights
        self.name = name

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        results = [s.score(case, trace) for s in self.scorers]
        total_weight = sum(self.weights)
        value = sum(w * r.score for w, r in zip(self.weights, results)) / total_weight
        return ScoreResult(self.name, value, f"weighted mean of [{_describe(results)}]")


class AllOfScorer:
    """AND composition. ``mode="min"`` scores the weakest link;
    ``mode="product"`` multiplies sub-scores (joint-probability style)."""

    def __init__(self, scorers: Sequence[Any], *, mode: str = "min", name: str = "all_of") -> None:
        if mode not in ("min", "product"):
            raise ValueError(f"mode must be 'min' or 'product', got {mode!r}")
        self.scorers = _ensure_scorers(scorers, "AllOfScorer")
        self.mode = mode
        self.name = name

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        results = [s.score(case, trace) for s in self.scorers]
        if self.mode == "min":
            value = min(r.score for r in results)
        else:
            value = 1.0
            for r in results:
                value *= r.score
        return ScoreResult(self.name, value, f"all_of[{self.mode}] of [{_describe(results)}]")


class AnyOfScorer:
    """OR composition: the best sub-scorer score wins."""

    def __init__(self, scorers: Sequence[Any], *, name: str = "any_of") -> None:
        self.scorers = _ensure_scorers(scorers, "AnyOfScorer")
        self.name = name

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        results = [s.score(case, trace) for s in self.scorers]
        value = max(r.score for r in results)
        return ScoreResult(self.name, value, f"any_of of [{_describe(results)}]")


class NegatedScorer:
    """NOT composition: ``1 - inner score``.

    Turns a presence check into an absence check, e.g. negating a regex
    scorer asserts the output must *not* contain a forbidden phrase.
    """

    def __init__(self, scorer: Any, *, name: str = "not") -> None:
        self.scorer = _ensure_scorer(scorer)
        self.name = name

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        inner = self.scorer.score(case, trace)
        return ScoreResult(
            self.name, 1.0 - inner.score, f"not({inner.name}={inner.score:.3f}: {inner.reason})"
        )


class ThresholdScorer:
    """Binarize a sub-scorer: 1.0 when the inner score reaches ``threshold``."""

    def __init__(self, scorer: Any, threshold: float = 0.5, *, name: str = "threshold") -> None:
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"threshold must be in [0, 1], got {threshold}")
        self.scorer = _ensure_scorer(scorer)
        self.threshold = float(threshold)
        self.name = name

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        inner = self.scorer.score(case, trace)
        value = 1.0 if inner.score >= self.threshold else 0.0
        return ScoreResult(
            self.name,
            value,
            f"{inner.name}={inner.score:.3f} {'≥' if value else '<'} threshold {self.threshold:.3f}",
        )


def build_composite(config: Mapping[str, Any]) -> Any:
    """Build a composite scorer from a config dict (called by build_scorer)."""
    type_name = str(config.get("type", "")).strip()
    name = str(config["name"]) if "name" in config else None
    try:
        if type_name == "weighted":
            if "scorers" not in config:
                raise ValueError("weighted scorer config needs 'scorers'")
            return WeightedScorer(
                config["scorers"],
                config.get("weights"),
                **({"name": name} if name else {}),
            )
        if type_name == "all_of":
            if "scorers" not in config:
                raise ValueError("all_of scorer config needs 'scorers'")
            return AllOfScorer(
                config["scorers"],
                mode=str(config.get("mode", "min")),
                **({"name": name} if name else {}),
            )
        if type_name == "any_of":
            if "scorers" not in config:
                raise ValueError("any_of scorer config needs 'scorers'")
            return AnyOfScorer(config["scorers"], **({"name": name} if name else {}))
        if type_name == "not":
            if "scorer" not in config:
                raise ValueError("not scorer config needs 'scorer'")
            return NegatedScorer(config["scorer"], **({"name": name} if name else {}))
        if type_name == "threshold":
            if "scorer" not in config:
                raise ValueError("threshold scorer config needs 'scorer'")
            return ThresholdScorer(
                config["scorer"],
                float(config.get("threshold", 0.5)),
                **({"name": name} if name else {}),
            )
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid config for scorer {type_name!r}: {exc}") from exc
    raise ValueError(f"unknown composite scorer type: {type_name!r} (known: {list(COMPOSITE_TYPES)})")
