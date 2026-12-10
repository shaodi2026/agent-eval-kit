"""Dataset hygiene: JSONL import/export, validation, dedup, leakage, splits.

JSONL loading never aborts on the first bad row: every problem is collected
into a :class:`RowError` with its 1-based line number so a 10,000-row file
with three broken rows still yields 9,997 usable cases plus a precise
report of what to fix.

Near-duplicate detection uses token-set Jaccard similarity over normalized
prompts. It is O(n^2) in the number of cases — appropriate for evaluation
sets (hundreds to a few thousand cases), and documented as such.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .cases import EvalCase
from .scorers import build_scorer

__all__ = [
    "DatasetIssue",
    "DatasetReport",
    "JsonlLoadResult",
    "LeakageReport",
    "NearDuplicate",
    "RowError",
    "check_leakage",
    "dump_cases_jsonl",
    "find_near_duplicates",
    "jaccard_similarity",
    "load_cases_jsonl",
    "load_cases_jsonl_file",
    "normalize_prompt",
    "stratified_split",
    "tokenize",
    "validate_dataset",
    "write_cases_jsonl",
]

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff]")


def normalize_prompt(text: str) -> str:
    """Lowercase, collapse whitespace, strip surrounding punctuation/space."""
    collapsed = re.sub(r"\s+", " ", str(text).lower()).strip()
    return collapsed.strip(" \t\r\n.!?;:,\"'")


def tokenize(text: str) -> set[str]:
    """Word tokens for similarity: latin/digit words and single CJK chars."""
    return set(_TOKEN_RE.findall(str(text).lower()))


def jaccard_similarity(a: str, b: str) -> float:
    """Jaccard similarity of the token sets of two texts (0..1)."""
    ta, tb = tokenize(a), tokenize(b)
    if not ta and not tb:
        return 1.0
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass(frozen=True)
class RowError:
    line: int  # 1-based
    message: str
    raw: str  # truncated raw line for context

    def to_dict(self) -> dict[str, Any]:
        return {"line": self.line, "message": self.message, "raw": self.raw}


@dataclass
class JsonlLoadResult:
    cases: list[EvalCase]
    errors: list[RowError]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "loaded": len(self.cases),
            "errors": [e.to_dict() for e in self.errors],
        }


def load_cases_jsonl(text: str) -> JsonlLoadResult:
    """Parse JSONL cases, collecting per-row errors instead of aborting.

    Blank lines are skipped. A row is an error when it is not valid JSON,
    not a JSON object, fails case validation, or repeats an earlier id.
    """
    cases: list[EvalCase] = []
    errors: list[RowError] = []
    seen_ids: dict[str, int] = {}
    for lineno, raw_line in enumerate(str(text).splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        excerpt = line[:120]
        try:
            data = json.loads(line)
        except (json.JSONDecodeError, ValueError) as exc:
            errors.append(RowError(lineno, f"invalid JSON: {exc}", excerpt))
            continue
        if not isinstance(data, dict):
            errors.append(RowError(lineno, f"row must be a JSON object, got {type(data).__name__}", excerpt))
            continue
        try:
            case = EvalCase.from_dict(data)
        except ValueError as exc:
            errors.append(RowError(lineno, str(exc), excerpt))
            continue
        if case.id in seen_ids:
            errors.append(
                RowError(lineno, f"duplicate case id {case.id!r} (first seen on line {seen_ids[case.id]})", excerpt)
            )
            continue
        seen_ids[case.id] = lineno
        cases.append(case)
    return JsonlLoadResult(cases=cases, errors=errors)


def load_cases_jsonl_file(path: str | Path) -> JsonlLoadResult:
    return load_cases_jsonl(Path(path).read_text(encoding="utf-8"))


def dump_cases_jsonl(cases: Iterable[EvalCase]) -> str:
    """Serialize cases as JSONL (one JSON object per line, trailing newline)."""
    lines = [json.dumps(case.to_dict(), ensure_ascii=False, sort_keys=True) for case in cases]
    return "\n".join(lines) + ("\n" if lines else "")


def write_cases_jsonl(cases: Iterable[EvalCase], path: str | Path) -> None:
    Path(path).write_text(dump_cases_jsonl(cases), encoding="utf-8")


@dataclass(frozen=True)
class NearDuplicate:
    case_a: str
    case_b: str
    similarity: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_a": self.case_a,
            "case_b": self.case_b,
            "similarity": round(self.similarity, 6),
        }


def _check_threshold(threshold: float) -> None:
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"threshold must be in (0, 1], got {threshold}")


def find_near_duplicates(
    cases: Sequence[EvalCase], *, threshold: float = 0.9
) -> list[NearDuplicate]:
    """All case pairs whose normalized-prompt token similarity >= threshold.

    Exact normalized duplicates score 1.0 and are included. Sorted by
    similarity descending, then case ids. O(n^2); see module docstring.
    """
    _check_threshold(threshold)
    token_sets = [tokenize(case.prompt) for case in cases]
    normalized = [normalize_prompt(case.prompt) for case in cases]
    pairs: list[NearDuplicate] = []
    for i in range(len(cases)):
        for j in range(i + 1, len(cases)):
            if normalized[i] == normalized[j] and normalized[i]:
                similarity = 1.0
            else:
                ta, tb = token_sets[i], token_sets[j]
                if not ta or not tb:
                    continue
                similarity = len(ta & tb) / len(ta | tb)
            if similarity >= threshold:
                pairs.append(NearDuplicate(cases[i].id, cases[j].id, similarity))
    pairs.sort(key=lambda p: (-p.similarity, p.case_a, p.case_b))
    return pairs


@dataclass(frozen=True)
class DatasetIssue:
    severity: str  # "error" | "warning"
    code: str
    message: str
    case_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "case_id": self.case_id,
        }


@dataclass
class DatasetReport:
    total_cases: int
    issues: list[DatasetIssue]
    near_duplicates: list[NearDuplicate]
    tag_counts: dict[str, int]
    prompt_length: dict[str, float]

    @property
    def errors(self) -> list[DatasetIssue]:
        return [i for i in self.issues if i.severity == "error"]

    @property
    def warnings(self) -> list[DatasetIssue]:
        return [i for i in self.issues if i.severity == "warning"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_cases": self.total_cases,
            "ok": self.ok,
            "errors": [i.to_dict() for i in self.errors],
            "warnings": [i.to_dict() for i in self.warnings],
            "near_duplicates": [p.to_dict() for p in self.near_duplicates],
            "tag_counts": dict(sorted(self.tag_counts.items())),
            "prompt_length": {k: round(v, 3) for k, v in self.prompt_length.items()},
        }


def validate_dataset(
    cases: Sequence[EvalCase], *, near_dup_threshold: float = 0.9
) -> DatasetReport:
    """Validate a dataset before spending runs on it.

    Errors: duplicate ids, duplicate normalized prompts, scorer configs
    that fail to build. Warnings: empty/whitespace prompts, cases with no
    scorer config (they silently default to exact match), cases with no
    expected value and no scorer expectation, near-duplicate pairs.
    """
    _check_threshold(near_dup_threshold)
    issues: list[DatasetIssue] = []

    seen_ids: set[str] = set()
    for case in cases:
        if case.id in seen_ids:
            issues.append(DatasetIssue("error", "duplicate_id", f"duplicate case id {case.id!r}", case.id))
        seen_ids.add(case.id)

    by_prompt: dict[str, list[str]] = {}
    for case in cases:
        normalized = normalize_prompt(case.prompt)
        if normalized:
            by_prompt.setdefault(normalized, []).append(case.id)
    for normalized, ids in sorted(by_prompt.items()):
        if len(ids) > 1:
            issues.append(
                DatasetIssue(
                    "error",
                    "duplicate_prompt",
                    f"cases {ids} share the same normalized prompt: {normalized[:60]!r}",
                    ids[0],
                )
            )

    for case in cases:
        if not case.prompt.strip():
            issues.append(DatasetIssue("warning", "empty_prompt", "prompt is empty or whitespace", case.id))
        if not case.scorers:
            issues.append(
                DatasetIssue(
                    "warning",
                    "no_scorers",
                    "no scorer config; runner will default to exact match on 'expected'",
                    case.id,
                )
            )
            if case.expected is None:
                issues.append(
                    DatasetIssue(
                        "warning",
                        "no_expected",
                        "no scorers and no expected value; case can never pass meaningfully",
                        case.id,
                    )
                )
        for cfg in case.scorers:
            try:
                build_scorer(cfg)
            except ValueError as exc:
                issues.append(
                    DatasetIssue("error", "invalid_scorer", f"scorer config fails to build: {exc}", case.id)
                )

    near_dups = find_near_duplicates(cases, threshold=near_dup_threshold)
    exact_pairs = {
        tuple(sorted(ids[:2])) for ids in by_prompt.values() if len(ids) > 1
    }
    for pair in near_dups:
        if (pair.case_a, pair.case_b) in exact_pairs or (pair.case_b, pair.case_a) in exact_pairs:
            continue  # already reported as duplicate_prompt error
        issues.append(
            DatasetIssue(
                "warning",
                "near_duplicate",
                f"prompts of {pair.case_a!r} and {pair.case_b!r} are "
                f"{pair.similarity:.2f} similar (threshold {near_dup_threshold})",
                pair.case_a,
            )
        )

    tag_counts: dict[str, int] = {}
    for case in cases:
        for tag in case.tags or ("(untagged)",):
            tag_counts[tag] = tag_counts.get(tag, 0) + 1

    lengths = [float(len(case.prompt)) for case in cases]
    if lengths:
        prompt_length = {
            "min": min(lengths),
            "max": max(lengths),
            "mean": sum(lengths) / len(lengths),
        }
    else:
        prompt_length = {"min": 0.0, "max": 0.0, "mean": 0.0}

    return DatasetReport(
        total_cases=len(cases),
        issues=issues,
        near_duplicates=near_dups,
        tag_counts=tag_counts,
        prompt_length=prompt_length,
    )


@dataclass
class LeakageReport:
    exact_prompt_overlaps: list[dict[str, str]] = field(default_factory=list)
    near_overlaps: list[NearDuplicate] = field(default_factory=list)
    shared_ids: list[str] = field(default_factory=list)

    @property
    def has_leakage(self) -> bool:
        return bool(self.exact_prompt_overlaps or self.near_overlaps or self.shared_ids)

    def to_dict(self) -> dict[str, Any]:
        return {
            "has_leakage": self.has_leakage,
            "exact_prompt_overlaps": list(self.exact_prompt_overlaps),
            "near_overlaps": [p.to_dict() for p in self.near_overlaps],
            "shared_ids": list(self.shared_ids),
        }


def check_leakage(
    train: Sequence[EvalCase],
    test: Sequence[EvalCase],
    *,
    threshold: float = 0.9,
) -> LeakageReport:
    """Check whether test cases leak into train (ids, exact and near prompts).

    ``case_a`` in near overlaps is the train case, ``case_b`` the test case.
    """
    _check_threshold(threshold)
    train_ids = {c.id for c in train}
    test_ids = {c.id for c in test}
    shared_ids = sorted(train_ids & test_ids)

    test_by_prompt: dict[str, list[str]] = {}
    for case in test:
        normalized = normalize_prompt(case.prompt)
        if normalized:
            test_by_prompt.setdefault(normalized, []).append(case.id)

    exact: list[dict[str, str]] = []
    exact_pairs: set[tuple[str, str]] = set()
    for case in train:
        normalized = normalize_prompt(case.prompt)
        for test_id in test_by_prompt.get(normalized, []):
            exact.append({"train_case": case.id, "test_case": test_id})
            exact_pairs.add((case.id, test_id))

    near: list[NearDuplicate] = []
    test_tokens = [(c.id, tokenize(c.prompt)) for c in test]
    for case in train:
        ta = tokenize(case.prompt)
        if not ta:
            continue
        for test_id, tb in test_tokens:
            if (case.id, test_id) in exact_pairs or not tb:
                continue
            similarity = len(ta & tb) / len(ta | tb)
            if similarity >= threshold:
                near.append(NearDuplicate(case.id, test_id, similarity))
    near.sort(key=lambda p: (-p.similarity, p.case_a, p.case_b))

    return LeakageReport(
        exact_prompt_overlaps=exact, near_overlaps=near, shared_ids=shared_ids
    )


def stratified_split(
    cases: Sequence[EvalCase],
    *,
    test_ratio: float = 0.2,
    seed: int = 0,
) -> tuple[list[EvalCase], list[EvalCase]]:
    """Deterministic train/test split stratified by each case's first tag.

    Within every tag group (untagged cases form their own group), cases are
    shuffled with ``random.Random(seed)`` and ``round(test_ratio * n)`` go
    to test. Both splits preserve the original dataset order. The same
    seed and input always produce the same split.
    """
    if not 0.0 < test_ratio < 1.0:
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")
    if not cases:
        raise ValueError("cannot split an empty dataset")

    groups: dict[str, list[int]] = {}
    for index, case in enumerate(cases):
        key = case.tags[0] if case.tags else "(untagged)"
        groups.setdefault(key, []).append(index)

    rng = random.Random(seed)
    test_indices: set[int] = set()
    for key in sorted(groups):
        indices = list(groups[key])
        rng.shuffle(indices)
        take = int(round(test_ratio * len(indices)))
        take = max(0, min(len(indices), take))
        test_indices.update(indices[:take])

    train = [case for i, case in enumerate(cases) if i not in test_indices]
    test = [case for i, case in enumerate(cases) if i in test_indices]
    return train, test
