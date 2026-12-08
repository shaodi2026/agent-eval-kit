"""Aggregate evaluation reports (dict, text, Markdown)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .cases import EvalCase
from .scorers import ScoreResult
from .trace import Trace


@dataclass
class CaseResult:
    case: EvalCase
    trace: Trace
    scores: list[ScoreResult]
    threshold: float = 1.0

    @property
    def overall_score(self) -> float:
        if not self.scores:
            return 0.0
        return sum(s.score for s in self.scores) / len(self.scores)

    @property
    def passed(self) -> bool:
        return self.trace.error is None and self.overall_score >= self.threshold

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case.id,
            "tags": list(self.case.tags),
            "passed": self.passed,
            "overall_score": round(self.overall_score, 6),
            "threshold": self.threshold,
            "scores": [s.to_dict() for s in self.scores],
            "final_output": self.trace.final_output,
            "tool_calls": [c.to_dict() for c in self.trace.tool_calls],
            "elapsed_seconds": self.trace.elapsed_seconds,
            "error": self.trace.error,
        }


@dataclass
class EvalReport:
    results: list[CaseResult] = field(default_factory=list)
    threshold: float = 1.0

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed_count / self.total if self.total else 0.0

    @property
    def mean_score(self) -> float:
        if not self.results:
            return 0.0
        return sum(r.overall_score for r in self.results) / self.total

    def scorer_averages(self) -> dict[str, float]:
        totals: dict[str, list[float]] = {}
        for result in self.results:
            for score in result.scores:
                totals.setdefault(score.name, []).append(score.score)
        return {name: sum(v) / len(v) for name, v in sorted(totals.items())}

    def by_tag(self) -> dict[str, dict[str, Any]]:
        groups: dict[str, list[CaseResult]] = {}
        for result in self.results:
            for tag in result.case.tags or ("(untagged)",):
                groups.setdefault(tag, []).append(result)
        return {
            tag: {
                "total": len(items),
                "passed": sum(1 for r in items if r.passed),
                "pass_rate": (sum(1 for r in items if r.passed) / len(items)) if items else 0.0,
                "mean_score": (sum(r.overall_score for r in items) / len(items)) if items else 0.0,
            }
            for tag, items in sorted(groups.items())
        }

    @property
    def failures(self) -> list[CaseResult]:
        return [r for r in self.results if not r.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "threshold": self.threshold,
            "total": self.total,
            "passed": self.passed_count,
            "failed": self.total - self.passed_count,
            "pass_rate": round(self.pass_rate, 6),
            "mean_score": round(self.mean_score, 6),
            "scorer_averages": {k: round(v, 6) for k, v in self.scorer_averages().items()},
            "by_tag": {
                tag: {**stats, "pass_rate": round(stats["pass_rate"], 6), "mean_score": round(stats["mean_score"], 6)}
                for tag, stats in self.by_tag().items()
            },
            "failures": [r.case.id for r in self.failures],
            "cases": [r.to_dict() for r in self.results],
        }

    def to_text(self) -> str:
        lines = [
            "Agent Eval Report",
            "=================",
            f"Threshold: {self.threshold:.2f}",
            f"Cases: {self.total}  Passed: {self.passed_count}  Failed: {self.total - self.passed_count}",
            f"Pass rate: {self.pass_rate:.1%}",
            f"Mean score: {self.mean_score:.3f}",
            "",
            "Scorer averages:",
        ]
        averages = self.scorer_averages()
        if averages:
            for name, avg in averages.items():
                lines.append(f"  {name}: {avg:.3f}")
        else:
            lines.append("  (none)")
        lines.append("")
        lines.append("By tag:")
        tags = self.by_tag()
        if tags:
            for tag, stats in tags.items():
                lines.append(f"  {tag}: {stats['passed']}/{stats['total']} passed ({stats['pass_rate']:.1%}), mean {stats['mean_score']:.3f}")
        else:
            lines.append("  (none)")
        lines.append("")
        lines.append("Cases:")
        for result in self.results:
            mark = "PASS" if result.passed else "FAIL"
            lines.append(f"  [{mark}] {result.case.id}: {result.overall_score:.3f}")
            for score in result.scores:
                lines.append(f"      {score.name}: {score.score:.3f} - {score.reason}")
            if result.trace.error:
                lines.append(f"      error: {result.trace.error}")
        if self.failures:
            lines.append("")
            lines.append("Failures: " + ", ".join(r.case.id for r in self.failures))
        return "\n".join(lines)

    def to_markdown(self) -> str:
        lines = [
            "# Agent Eval Report",
            "",
            f"- Threshold: {self.threshold:.2f}",
            f"- Cases: {self.total} (passed {self.passed_count}, failed {self.total - self.passed_count})",
            f"- Pass rate: {self.pass_rate:.1%}",
            f"- Mean score: {self.mean_score:.3f}",
            "",
            "## Scorer averages",
            "",
            "| Scorer | Average |",
            "| --- | --- |",
        ]
        for name, avg in self.scorer_averages().items():
            lines.append(f"| {name} | {avg:.3f} |")
        lines += ["", "## By tag", "", "| Tag | Passed | Total | Pass rate | Mean score |", "| --- | --- | --- | --- | --- |"]
        for tag, stats in self.by_tag().items():
            lines.append(f"| {tag} | {stats['passed']} | {stats['total']} | {stats['pass_rate']:.1%} | {stats['mean_score']:.3f} |")
        lines += ["", "## Cases", "", "| Case | Result | Score | Details |", "| --- | --- | --- | --- |"]
        for result in self.results:
            mark = "PASS" if result.passed else "FAIL"
            details = "; ".join(f"{s.name}={s.score:.3f}" for s in result.scores)
            if result.trace.error:
                details += f"; error: {result.trace.error}"
            lines.append(f"| {result.case.id} | {mark} | {result.overall_score:.3f} | {details} |")
        if self.failures:
            lines += ["", "## Failures", ""]
            for result in self.failures:
                reasons = "; ".join(f"{s.name}: {s.reason}" for s in result.scores if s.score < 1.0)
                lines.append(f"- `{result.case.id}`: {reasons or result.trace.error or 'below threshold'}")
        return "\n".join(lines)
