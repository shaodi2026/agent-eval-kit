"""Report export: self-contained HTML, comparison Markdown, file writers.

HTML output is a single self-contained document (inline CSS, no external
assets) with every dynamic string escaped via ``html.escape`` — agent
outputs are untrusted text and must never break out of the markup.
Rendering is deterministic: same report in, byte-identical HTML out.
"""
from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

from .compare import RegressionReport, RunComparison
from .metrics import RepeatedRunReport, score_summary
from .report import EvalReport

__all__ = [
    "comparison_to_html",
    "comparison_to_markdown",
    "regression_to_markdown",
    "repeated_to_markdown",
    "report_to_html",
    "write_comparison",
    "write_report",
]

_CSS = (
    "body{font-family:-apple-system,'Segoe UI',Helvetica,Arial,sans-serif;"
    "margin:2rem auto;max-width:960px;padding:0 1rem;color:#1a1a1a;background:#fff}"
    "h1{font-size:1.5rem}h2{font-size:1.15rem;margin-top:2rem}"
    "table{border-collapse:collapse;width:100%;margin:.5rem 0}"
    "th,td{border:1px solid #ddd;padding:.4rem .6rem;text-align:left;font-size:.9rem}"
    "th{background:#f5f5f5}.pass{color:#0a7d2c;font-weight:600}"
    ".fail{color:#c0392b;font-weight:600}.meta{color:#555}"
    "code{background:#f0f0f0;padding:.1rem .3rem;border-radius:3px}"
    ".verdict-pass{background:#e6f4ea;border:1px solid #0a7d2c;padding:.8rem;border-radius:6px}"
    ".verdict-fail{background:#fdecea;border:1px solid #c0392b;padding:.8rem;border-radius:6px}"
)


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _page(title: str, body: str) -> str:
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f"<title>{_esc(title)}</title>\n<style>{_CSS}</style>\n</head>\n<body>\n"
        f"{body}\n</body>\n</html>\n"
    )


def _table(headers: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    body_rows = []
    for row in rows:
        cells = "".join(f"<td>{cell}</td>" for cell in row)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def report_to_html(report: EvalReport, *, title: str = "Agent Eval Report") -> str:
    """Render an EvalReport as a self-contained HTML document."""
    summary = score_summary(report)
    parts: list[str] = [f"<h1>{_esc(title)}</h1>"]
    parts.append(
        f'<p class="meta">Threshold {_esc(f"{report.threshold:.2f}")} · '
        f"{report.total} cases · {report.passed_count} passed · "
        f"pass rate {_esc(f'{report.pass_rate:.1%}')} · "
        f"mean score {_esc(f'{report.mean_score:.3f}')} · "
        f"median {_esc(f'{summary['median']:.3f}')} · "
        f"p95 {_esc(f'{summary['p95']:.3f}')}</p>"
    )

    parts.append("<h2>Scorer averages</h2>")
    parts.append(
        _table(
            ["Scorer", "Average"],
            [[_esc(name), _esc(f"{avg:.3f}")] for name, avg in report.scorer_averages().items()],
        )
    )

    parts.append("<h2>By tag</h2>")
    parts.append(
        _table(
            ["Tag", "Passed", "Total", "Pass rate", "Mean score"],
            [
                [
                    _esc(tag),
                    _esc(stats["passed"]),
                    _esc(stats["total"]),
                    _esc(f"{stats['pass_rate']:.1%}"),
                    _esc(f"{stats['mean_score']:.3f}"),
                ]
                for tag, stats in report.by_tag().items()
            ],
        )
    )

    parts.append("<h2>Cases</h2>")
    case_rows: list[list[str]] = []
    for result in report.results:
        mark = '<span class="pass">PASS</span>' if result.passed else '<span class="fail">FAIL</span>'
        details = "; ".join(f"{s.name}={s.score:.3f} ({s.reason})" for s in result.scores)
        if result.trace.error:
            details += f"; error: {result.trace.error}"
        case_rows.append(
            [
                f"<code>{_esc(result.case.id)}</code>",
                mark,
                _esc(f"{result.overall_score:.3f}"),
                _esc(", ".join(result.case.tags)),
                _esc(details),
                _esc(result.trace.final_output),
            ]
        )
    parts.append(_table(["Case", "Result", "Score", "Tags", "Details", "Output"], case_rows))

    if report.failures:
        parts.append("<h2>Failures</h2><ul>")
        for result in report.failures:
            reasons = "; ".join(f"{s.name}: {s.reason}" for s in result.scores if s.score < 1.0)
            parts.append(
                f"<li><code>{_esc(result.case.id)}</code>: "
                f"{_esc(reasons or result.trace.error or 'below threshold')}</li>"
            )
        parts.append("</ul>")

    return _page(title, "\n".join(parts))


def comparison_to_markdown(comp: RunComparison) -> str:
    """Render a two-run comparison as Markdown."""
    lines = [
        "# Run Comparison",
        "",
        f"- Compared cases: {comp.compared_cases}",
        f"- Pass rate: {comp.baseline_pass_rate:.1%} -> {comp.candidate_pass_rate:.1%} "
        f"({comp.pass_rate_delta:+.1%})",
        f"- Mean score delta: {comp.mean_delta:+.4f}",
        f"- Improved / regressed / unchanged: {len(comp.improved)} / "
        f"{len(comp.regressed)} / {len(comp.unchanged)}",
        f"- Pass->fail flips: {len(comp.pass_to_fail)}; fail->pass flips: {len(comp.fail_to_pass)}",
        f"- Sign test: {comp.sign.n_positive} up, {comp.sign.n_negative} down, "
        f"{comp.sign.n_ties} tied (p={comp.sign.p_value:.3f})",
    ]
    if comp.bootstrap is not None:
        b = comp.bootstrap
        lines.append(
            f"- Paired bootstrap {b.confidence:.0%} CI for mean delta: "
            f"[{b.lower:+.4f}, {b.upper:+.4f}] (p={b.p_value:.3f}, "
            f"{b.resamples} resamples, seed {b.seed})"
        )
    if comp.baseline_only:
        lines.append(f"- Baseline-only cases: {', '.join(comp.baseline_only)}")
    if comp.candidate_only:
        lines.append(f"- Candidate-only cases: {', '.join(comp.candidate_only)}")

    worst = comp.worst_regressions()
    if worst:
        lines += ["", "## Worst regressions", "", "| Case | Baseline | Candidate | Delta |", "| --- | --- | --- | --- |"]
        for d in worst:
            lines.append(f"| {d.case_id} | {d.baseline_score:.3f} | {d.candidate_score:.3f} | {d.delta:+.3f} |")
    best = comp.best_improvements()
    if best:
        lines += ["", "## Best improvements", "", "| Case | Baseline | Candidate | Delta |", "| --- | --- | --- | --- |"]
        for d in best:
            lines.append(f"| {d.case_id} | {d.baseline_score:.3f} | {d.candidate_score:.3f} | {d.delta:+.3f} |")
    return "\n".join(lines)


def comparison_to_html(comp: RunComparison, *, title: str = "Run Comparison") -> str:
    """Render a two-run comparison as a self-contained HTML document."""
    parts: list[str] = [f"<h1>{_esc(title)}</h1>"]
    parts.append(
        f'<p class="meta">{comp.compared_cases} compared cases · pass rate '
        f"{_esc(f'{comp.baseline_pass_rate:.1%}')} → {_esc(f'{comp.candidate_pass_rate:.1%}')} "
        f"({_esc(f'{comp.pass_rate_delta:+.1%}')}) · mean delta {_esc(f'{comp.mean_delta:+.4f}')}</p>"
    )
    if comp.bootstrap is not None:
        b = comp.bootstrap
        parts.append(
            f'<p class="meta">Paired bootstrap {_esc(f"{b.confidence:.0%}")} CI: '
            f"[{_esc(f'{b.lower:+.4f}')}, {_esc(f'{b.upper:+.4f}')}] · "
            f"p={_esc(f'{b.p_value:.3f}')} · sign test p={_esc(f'{comp.sign.p_value:.3f}')}</p>"
        )
    parts.append("<h2>Case deltas</h2>")
    rows: list[list[str]] = []
    for d in sorted(comp.deltas, key=lambda x: (x.delta, x.case_id)):
        cls = "pass" if d.outcome == "improved" else ("fail" if d.outcome == "regressed" else "")
        outcome = f'<span class="{cls}">{_esc(d.outcome)}</span>' if cls else _esc(d.outcome)
        rows.append(
            [
                f"<code>{_esc(d.case_id)}</code>",
                _esc(f"{d.baseline_score:.3f}"),
                _esc(f"{d.candidate_score:.3f}"),
                _esc(f"{d.delta:+.3f}"),
                outcome,
                _esc(d.pass_flip or ""),
            ]
        )
    parts.append(_table(["Case", "Baseline", "Candidate", "Delta", "Outcome", "Flip"], rows))
    return _page(title, "\n".join(parts))


def regression_to_markdown(report: RegressionReport) -> str:
    """Render a regression gate result as Markdown (verdict first)."""
    lines = [f"# Regression Gate: {report.verdict.upper()}", ""]
    if report.reasons:
        lines.append("## Reasons")
        lines.append("")
        lines.extend(f"- {reason}" for reason in report.reasons)
        lines.append("")
    lines.append(comparison_to_markdown(report.comparison))
    return "\n".join(lines)


def repeated_to_markdown(report: RepeatedRunReport) -> str:
    """Render a repeated-run consistency report as Markdown."""
    lines = [
        "# Repeated-Run Consistency",
        "",
        f"- Runs: {report.runs}",
        f"- Cases: {report.total_cases} (always pass {report.always_pass}, "
        f"never pass {report.never_pass}, flaky {len(report.flaky_cases)})",
        f"- Majority pass rate: {report.majority_pass_rate:.1%}",
    ]
    for k in report.ks:
        lines.append(f"- Mean pass@{k}: {report.mean_pass_at_k(k):.3f}")
        lines.append(f"- Mean pass^{k}: {report.mean_pass_all_k(k):.3f}")
    lines += ["", "## Cases", "", "| Case | Passes | Pass fraction | Mean score | Flaky |", "| --- | --- | --- | --- | --- |"]
    for case in report.cases:
        lines.append(
            f"| {case.case_id} | {case.passes}/{case.runs} | {case.pass_fraction:.2f} | "
            f"{case.mean_score:.3f} | {'yes' if case.flaky else 'no'} |"
        )
    return "\n".join(lines)


_FORMATS = ("json", "md", "markdown", "html", "txt", "text")


def _infer_format(path: Path, fmt: str | None) -> str:
    if fmt is not None:
        normalized = fmt.lower().lstrip(".")
        if normalized not in _FORMATS:
            raise ValueError(f"unknown format {fmt!r} (known: {list(_FORMATS)})")
        return normalized
    suffix = path.suffix.lower().lstrip(".")
    if suffix not in _FORMATS:
        raise ValueError(
            f"cannot infer format from suffix {path.suffix!r}; pass fmt explicitly"
        )
    return suffix


def write_report(report: EvalReport, path: str | Path, *, fmt: str | None = None) -> Path:
    """Write a report to disk as json/md/html/txt (format from suffix)."""
    target = Path(path)
    resolved = _infer_format(target, fmt)
    if resolved == "json":
        content = json.dumps(report.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    elif resolved in ("md", "markdown"):
        content = report.to_markdown() + "\n"
    elif resolved == "html":
        content = report_to_html(report)
    else:
        content = report.to_text() + "\n"
    target.write_text(content, encoding="utf-8")
    return target


def write_comparison(comp: RunComparison, path: str | Path, *, fmt: str | None = None) -> Path:
    """Write a comparison to disk as json/md/html."""
    target = Path(path)
    resolved = _infer_format(target, fmt)
    if resolved == "json":
        content = json.dumps(comp.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    elif resolved in ("md", "markdown"):
        content = comparison_to_markdown(comp) + "\n"
    elif resolved == "html":
        content = comparison_to_html(comp)
    else:
        raise ValueError(f"comparison export does not support format {resolved!r}")
    target.write_text(content, encoding="utf-8")
    return target
