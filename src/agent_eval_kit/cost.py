"""Cost and latency accounting for evaluation runs.

The kit never calls a model API, so it cannot observe token usage by
itself. Usage is attached to traces explicitly — either by the caller
setting ``trace.metadata["usage"]`` or via :func:`attach_usage` — and this
module prices it against a caller-supplied :class:`PricingTable`. No
provider prices are baked in: rates change, and inventing them would make
every cost figure quietly wrong.

Latency comes from ``trace.elapsed_seconds`` (recorded by the trace clock),
so deterministic runs with ``ManualClock`` produce deterministic latencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from . import stats
from .report import EvalReport
from .trace import Trace

__all__ = [
    "CaseCost",
    "CostSummary",
    "ModelPricing",
    "PricingTable",
    "TokenUsage",
    "attach_usage",
    "extract_usage",
    "summarize_costs",
]


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    def __post_init__(self) -> None:
        for name in ("prompt_tokens", "completion_tokens"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @classmethod
    def from_any(cls, data: Any) -> "TokenUsage":
        """Parse usage from common shapes (OpenAI/Anthropic-style keys)."""
        if isinstance(data, TokenUsage):
            return data
        if not isinstance(data, Mapping):
            raise ValueError(f"usage must be a mapping or TokenUsage, got {type(data).__name__}")

        def pick(*keys: str) -> int:
            for key in keys:
                if key in data and data[key] is not None:
                    return int(data[key])
            return 0

        return cls(
            prompt_tokens=pick("prompt_tokens", "input_tokens", "prompt", "input"),
            completion_tokens=pick("completion_tokens", "output_tokens", "completion", "output"),
        )

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        if not isinstance(other, TokenUsage):
            return NotImplemented
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True)
class ModelPricing:
    """Price per 1,000 tokens. ``currency`` is a label, never converted."""

    input_per_1k: float
    output_per_1k: float
    currency: str = "USD"

    def __post_init__(self) -> None:
        for name in ("input_per_1k", "output_per_1k"):
            value = float(getattr(self, name))
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")
            object.__setattr__(self, name, value)

    def cost(self, usage: TokenUsage) -> float:
        return (
            usage.prompt_tokens / 1000.0 * self.input_per_1k
            + usage.completion_tokens / 1000.0 * self.output_per_1k
        )


class PricingTable:
    """Model name -> pricing, with an optional fallback for unknown models."""

    def __init__(
        self,
        prices: Mapping[str, ModelPricing] | None = None,
        *,
        default: ModelPricing | None = None,
    ) -> None:
        self._prices: dict[str, ModelPricing] = dict(prices or {})
        self.default = default

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PricingTable":
        """Build from ``{"model": {"input_per_1k": .., "output_per_1k": ..}}``.

        A top-level ``"default"`` key sets the fallback pricing.
        """
        prices: dict[str, ModelPricing] = {}
        default: ModelPricing | None = None
        for model, raw in data.items():
            if not isinstance(raw, Mapping):
                raise ValueError(f"pricing for {model!r} must be a mapping")
            try:
                pricing = ModelPricing(
                    input_per_1k=float(raw["input_per_1k"]),
                    output_per_1k=float(raw["output_per_1k"]),
                    currency=str(raw.get("currency", "USD")),
                )
            except KeyError as exc:
                raise ValueError(f"pricing for {model!r} is missing key {exc}") from exc
            if model == "default":
                default = pricing
            else:
                prices[str(model)] = pricing
        return cls(prices, default=default)

    def pricing_for(self, model: str | None) -> ModelPricing | None:
        if model is not None and model in self._prices:
            return self._prices[model]
        return self.default

    def cost(self, usage: TokenUsage, model: str | None, *, strict: bool = False) -> float | None:
        pricing = self.pricing_for(model)
        if pricing is None:
            if strict:
                raise ValueError(f"no pricing configured for model {model!r}")
            return None
        return pricing.cost(usage)

    @property
    def models(self) -> list[str]:
        return sorted(self._prices)


def extract_usage(trace: Trace) -> TokenUsage | None:
    """Read token usage from ``trace.metadata`` (``usage``/``token_usage``)."""
    for key in ("usage", "token_usage", "tokens"):
        if key in trace.metadata and trace.metadata[key] is not None:
            return TokenUsage.from_any(trace.metadata[key])
    return None


def extract_model(trace: Trace, default: str | None = None) -> str | None:
    model = trace.metadata.get("model")
    return str(model) if model is not None else default


def attach_usage(report: EvalReport, usage_by_case: Mapping[str, Any]) -> int:
    """Attach usage (and optional model) to traces by case id.

    Values may be ``TokenUsage``, a usage mapping, or
    ``{"usage": {...}, "model": "..."}``. Returns how many traces were
    updated; unknown case ids raise ``ValueError`` so typos cannot
    silently drop cost data.
    """
    known = {r.case.id for r in report.results}
    unknown = sorted(set(usage_by_case) - known)
    if unknown:
        raise ValueError(f"usage provided for unknown case ids: {unknown}")
    updated = 0
    for result in report.results:
        if result.case.id not in usage_by_case:
            continue
        raw = usage_by_case[result.case.id]
        if isinstance(raw, Mapping) and "usage" in raw:
            usage = TokenUsage.from_any(raw["usage"])
            if raw.get("model") is not None:
                result.trace.metadata["model"] = str(raw["model"])
        else:
            usage = TokenUsage.from_any(raw)
        result.trace.metadata["usage"] = usage.to_dict()
        updated += 1
    return updated


@dataclass(frozen=True)
class CaseCost:
    case_id: str
    passed: bool
    usage: TokenUsage | None
    model: str | None
    cost: float | None  # None when usage or pricing is missing
    latency_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "passed": self.passed,
            "usage": self.usage.to_dict() if self.usage else None,
            "model": self.model,
            "cost": round(self.cost, 6) if self.cost is not None else None,
            "latency_seconds": round(self.latency_seconds, 6),
        }


@dataclass
class CostSummary:
    cases: list[CaseCost]
    currency: str = "USD"
    missing_usage: list[str] = field(default_factory=list)
    unpriced: list[str] = field(default_factory=list)

    @property
    def total_cost(self) -> float:
        return sum(c.cost for c in self.cases if c.cost is not None)

    @property
    def total_usage(self) -> TokenUsage:
        total = TokenUsage()
        for case in self.cases:
            if case.usage is not None:
                total = total + case.usage
        return total

    @property
    def priced_cases(self) -> int:
        return sum(1 for c in self.cases if c.cost is not None)

    @property
    def cost_per_case(self) -> float | None:
        if not self.priced_cases:
            return None
        return self.total_cost / self.priced_cases

    @property
    def cost_per_pass(self) -> float | None:
        """Total spend divided by passing cases (all spend counts)."""
        passes = sum(1 for c in self.cases if c.passed)
        if passes == 0 or not self.priced_cases:
            return None
        return self.total_cost / passes

    def latency_summary(self) -> dict[str, float]:
        latencies = [c.latency_seconds for c in self.cases]
        if not latencies:
            return {"n": 0.0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
        return {
            "n": float(len(latencies)),
            "mean": stats.mean(latencies),
            "p50": stats.percentile(latencies, 50.0),
            "p95": stats.percentile(latencies, 95.0),
            "p99": stats.percentile(latencies, 99.0),
            "max": max(latencies),
        }

    def cost_by_tag(self, report: EvalReport) -> dict[str, float]:
        tags_by_case = {r.case.id: (r.case.tags or ("(untagged)",)) for r in report.results}
        totals: dict[str, float] = {}
        for case in self.cases:
            if case.cost is None:
                continue
            for tag in tags_by_case.get(case.case_id, ("(untagged)",)):
                totals[tag] = totals.get(tag, 0.0) + case.cost
        return dict(sorted(totals.items()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "currency": self.currency,
            "total_cost": round(self.total_cost, 6),
            "total_usage": self.total_usage.to_dict(),
            "priced_cases": self.priced_cases,
            "cost_per_case": round(self.cost_per_case, 6) if self.cost_per_case is not None else None,
            "cost_per_pass": round(self.cost_per_pass, 6) if self.cost_per_pass is not None else None,
            "latency": {k: round(v, 6) for k, v in self.latency_summary().items()},
            "missing_usage": list(self.missing_usage),
            "unpriced": list(self.unpriced),
            "cases": [c.to_dict() for c in self.cases],
        }


def summarize_costs(
    report: EvalReport,
    pricing: PricingTable,
    *,
    default_model: str | None = None,
    strict: bool = False,
) -> CostSummary:
    """Price every case in a report.

    Cases without usage land in ``missing_usage``; cases whose model has no
    pricing land in ``unpriced`` (or raise when ``strict``). Latency is
    always available from the trace clock.
    """
    cases: list[CaseCost] = []
    missing_usage: list[str] = []
    unpriced: list[str] = []
    currency = "USD"
    for result in report.results:
        usage = extract_usage(result.trace)
        model = extract_model(result.trace, default_model)
        cost: float | None = None
        if usage is None:
            missing_usage.append(result.case.id)
        else:
            priced = pricing.pricing_for(model)
            if priced is None:
                if strict:
                    raise ValueError(f"no pricing configured for model {model!r}")
                unpriced.append(result.case.id)
            else:
                currency = priced.currency
                cost = priced.cost(usage)
        cases.append(
            CaseCost(
                case_id=result.case.id,
                passed=result.passed,
                usage=usage,
                model=model,
                cost=cost,
                latency_seconds=float(result.trace.elapsed_seconds),
            )
        )
    return CostSummary(
        cases=cases, currency=currency, missing_usage=missing_usage, unpriced=unpriced
    )
