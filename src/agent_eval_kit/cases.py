"""Eval case definitions and loading."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass(frozen=True)
class EvalCase:
    """One evaluation case.

    Attributes:
        id: Unique case identifier.
        prompt: Input given to the agent (alias: ``input`` in dict form).
        expected: Expected output or reference value (used by scorers that
            do not carry their own expectation).
        scorers: Tuple of scorer configuration dicts, e.g.
            ``{"type": "exact", "expected": "yes"}``.
        tags: Labels used for grouped reporting.
        metadata: Free-form extra data, preserved verbatim.
    """

    id: str
    prompt: str
    expected: Any = None
    scorers: tuple[Mapping[str, Any], ...] = ()
    tags: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("EvalCase.id must be a non-empty string")
        if not isinstance(self.prompt, str):
            raise ValueError("EvalCase.prompt must be a string")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EvalCase":
        if not isinstance(data, Mapping):
            raise ValueError("case data must be a mapping")
        case_id = data.get("id")
        prompt = data.get("prompt", data.get("input"))
        if case_id is None:
            raise ValueError("case is missing required field 'id'")
        if prompt is None:
            raise ValueError(f"case {case_id!r} is missing 'prompt'/'input'")
        scorers_raw = data.get("scorers", [])
        if isinstance(scorers_raw, Mapping):
            scorers_raw = [scorers_raw]
        scorers = tuple(dict(s) for s in scorers_raw)
        tags_raw = data.get("tags", [])
        if isinstance(tags_raw, str):
            tags_raw = [tags_raw]
        tags = tuple(str(t) for t in tags_raw)
        return cls(
            id=str(case_id),
            prompt=str(prompt),
            expected=data.get("expected"),
            scorers=scorers,
            tags=tags,
            metadata=dict(data.get("metadata", {})),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "expected": self.expected,
            "scorers": [dict(s) for s in self.scorers],
            "tags": list(self.tags),
            "metadata": dict(self.metadata),
        }


def load_cases_from_dicts(items: Sequence[Mapping[str, Any]]) -> list[EvalCase]:
    """Load cases from a list of dicts, rejecting duplicate ids."""
    cases = [EvalCase.from_dict(item) for item in items]
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"duplicate case id: {case.id!r}")
        seen.add(case.id)
    return cases


def load_cases_from_json(text: str) -> list[EvalCase]:
    """Load cases from a JSON string (a list, or ``{"cases": [...]}``)."""
    data = json.loads(text)
    if isinstance(data, Mapping):
        data = data.get("cases", [])
    if not isinstance(data, list):
        raise ValueError("JSON cases must be a list or an object with 'cases'")
    return load_cases_from_dicts(data)


def load_cases_from_file(path: str | Path) -> list[EvalCase]:
    """Load cases from a JSON file on disk."""
    return load_cases_from_json(Path(path).read_text(encoding="utf-8"))
