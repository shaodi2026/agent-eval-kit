"""Deterministic rule-based scorers. Every scorer is a pure function."""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping

from .cases import EvalCase
from .trace import Trace


@dataclass(frozen=True)
class ScoreResult:
    name: str
    score: float  # 0.0 .. 1.0
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "score", min(1.0, max(0.0, float(self.score))))

    @property
    def passed(self) -> bool:
        return self.score >= 1.0

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "score": self.score, "reason": self.reason}


def _output_text(trace: Trace) -> str:
    return trace.final_output or ""


def _is_subset(expected: Any, actual: Any) -> tuple[bool, str]:
    """Recursive subset match: dicts subset by key, lists element-wise subset."""
    if isinstance(expected, Mapping):
        if not isinstance(actual, Mapping):
            return False, f"expected object, got {type(actual).__name__}"
        for key, exp_val in expected.items():
            if key not in actual:
                return False, f"missing key {key!r}"
            ok, why = _is_subset(exp_val, actual[key])
            if not ok:
                return False, f"key {key!r}: {why}"
        return True, "subset matched"
    if isinstance(expected, list):
        if not isinstance(actual, list):
            return False, f"expected array, got {type(actual).__name__}"
        if len(expected) > len(actual):
            return False, "expected array longer than actual"
        for i, exp_val in enumerate(expected):
            ok, why = _is_subset(exp_val, actual[i])
            if not ok:
                return False, f"index {i}: {why}"
        return True, "subset matched"
    if expected != actual:
        return False, f"expected {expected!r}, got {actual!r}"
    return True, "value matched"


_TYPE_CHECKS: dict[str, Any] = {
    "string": lambda v: isinstance(v, str),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "object": lambda v: isinstance(v, Mapping),
    "array": lambda v: isinstance(v, list),
    "null": lambda v: v is None,
}


class ExactMatchScorer:
    name = "exact"

    def __init__(self, expected: Any = None, *, case_sensitive: bool = True, strip: bool = True) -> None:
        self.expected = expected
        self.case_sensitive = case_sensitive
        self.strip = strip

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        expected = self.expected if self.expected is not None else case.expected
        if expected is None:
            return ScoreResult(self.name, 0.0, "no expected value configured")
        actual = _output_text(trace)
        exp_text = expected if isinstance(expected, str) else json.dumps(expected, ensure_ascii=False, sort_keys=True)
        a, e = actual, exp_text
        if self.strip:
            a, e = a.strip(), e.strip()
        if not self.case_sensitive:
            a, e = a.lower(), e.lower()
        if a == e:
            return ScoreResult(self.name, 1.0, "output matches expected exactly")
        if not a:
            return ScoreResult(self.name, 0.0, "output is empty")
        return ScoreResult(self.name, 0.0, f"expected {e!r}, got {a!r}")


class RegexScorer:
    name = "regex"

    def __init__(self, pattern: str = "", *, flags: int = 0) -> None:
        self.pattern = pattern
        self.flags = flags

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        pattern = self.pattern or (case.expected if isinstance(case.expected, str) else "")
        if not pattern:
            return ScoreResult(self.name, 0.0, "no regex pattern configured")
        try:
            compiled = re.compile(pattern, self.flags)
        except re.error as exc:
            return ScoreResult(self.name, 0.0, f"invalid regex pattern: {exc}")
        actual = _output_text(trace)
        if compiled.search(actual):
            return ScoreResult(self.name, 1.0, f"output matches /{pattern}/")
        return ScoreResult(self.name, 0.0, f"output does not match /{pattern}/")


class JsonStructureScorer:
    """Validate JSON output: required keys, value types, subset match.

    Partial credit: score = satisfied checks / total checks.
    """

    name = "json_structure"

    def __init__(
        self,
        required_keys: Any = None,
        types: Mapping[str, str] | None = None,
        subset: Any = None,
    ) -> None:
        self.required_keys = list(required_keys or [])
        self.types = dict(types or {})
        self.subset = subset

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        actual_text = _output_text(trace).strip()
        if not actual_text:
            return ScoreResult(self.name, 0.0, "output is empty; expected JSON")
        try:
            parsed = json.loads(actual_text)
        except (json.JSONDecodeError, ValueError) as exc:
            return ScoreResult(self.name, 0.0, f"output is not valid JSON: {exc}")
        subset = self.subset if self.subset is not None else (
            case.expected if isinstance(case.expected, (Mapping, list)) else None
        )
        checks: list[tuple[bool, str]] = []
        if self.required_keys or self.types:
            if not isinstance(parsed, Mapping):
                return ScoreResult(self.name, 0.0, "JSON output is not an object")
            for key in self.required_keys:
                checks.append((key in parsed, f"required key {key!r} present"))
            for key, type_name in sorted(self.types.items()):
                check = _TYPE_CHECKS.get(str(type_name).lower())
                if check is None:
                    checks.append((False, f"unknown type name {type_name!r} for key {key!r}"))
                elif key not in parsed:
                    checks.append((False, f"key {key!r} missing for type check"))
                else:
                    checks.append((bool(check(parsed[key])), f"key {key!r} has type {type_name}"))
        if subset is not None:
            ok, why = _is_subset(subset, parsed)
            checks.append((ok, f"subset: {why}"))
        if not checks:
            return ScoreResult(self.name, 1.0, "valid JSON (no structural checks configured)")
        passed = sum(1 for ok, _ in checks if ok)
        failed = [why for ok, why in checks if not ok]
        score = passed / len(checks)
        if score == 1.0:
            return ScoreResult(self.name, 1.0, f"all {len(checks)} JSON checks passed")
        return ScoreResult(self.name, score, f"{passed}/{len(checks)} JSON checks passed; failed: {'; '.join(failed)}")


class ToolCallSequenceScorer:
    """Validate tool usage: order, required, forbidden, argument subsets.

    Partial credit: score = satisfied checks / total checks.
    ``expected_sequence`` must appear as an ordered subsequence unless
    ``strict`` is set, in which case it must equal the full sequence.
    """

    name = "tool_sequence"

    def __init__(
        self,
        expected_sequence: Any = None,
        required_tools: Any = None,
        forbidden_tools: Any = None,
        param_subsets: Mapping[str, Any] | None = None,
        strict: bool = False,
    ) -> None:
        self.expected_sequence = list(expected_sequence or [])
        self.required_tools = list(required_tools or [])
        self.forbidden_tools = list(forbidden_tools or [])
        self.param_subsets = dict(param_subsets or {})
        self.strict = bool(strict)

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        calls = trace.tool_calls
        names = [c.name for c in calls]
        checks: list[tuple[bool, str]] = []
        if self.expected_sequence:
            if self.strict:
                checks.append((names == self.expected_sequence,
                               f"strict sequence {self.expected_sequence} (got {names})"))
            else:
                it = iter(names)
                in_order = all(any(n == want for n in it) for want in self.expected_sequence)
                checks.append((in_order, f"sequence {self.expected_sequence} in order (got {names})"))
        for tool in self.required_tools:
            checks.append((tool in names, f"required tool {tool!r} called"))
        for tool in self.forbidden_tools:
            checks.append((tool not in names, f"forbidden tool {tool!r} not called"))
        for tool, subset in sorted(self.param_subsets.items()):
            matching = [c for c in calls if c.name == tool]
            if not matching:
                checks.append((False, f"tool {tool!r} never called for parameter check"))
            else:
                ok = any(_is_subset(subset, dict(c.arguments))[0] for c in matching)
                checks.append((ok, f"tool {tool!r} arguments contain subset {subset!r}"))
        if not checks:
            return ScoreResult(self.name, 1.0, "no tool checks configured")
        passed = sum(1 for ok, _ in checks if ok)
        failed = [why for ok, why in checks if not ok]
        score = passed / len(checks)
        if score == 1.0:
            return ScoreResult(self.name, 1.0, f"all {len(checks)} tool checks passed")
        return ScoreResult(self.name, score, f"{passed}/{len(checks)} tool checks passed; failed: {'; '.join(failed)}")


class NumericToleranceScorer:
    """Score a numeric output against an expected value with tolerance.

    Full credit inside tolerance; outside, credit decays linearly to zero
    at ten times the effective tolerance.
    """

    name = "numeric_tolerance"

    def __init__(
        self,
        expected_value: float | None = None,
        tolerance: float = 1e-9,
        relative_tolerance: float = 0.0,
        field: str | None = None,
    ) -> None:
        self.expected_value = expected_value
        self.tolerance = abs(float(tolerance))
        self.relative_tolerance = abs(float(relative_tolerance))
        self.field = field

    def _extract(self, trace: Trace) -> float | None:
        text = _output_text(trace).strip()
        if not text:
            return None
        if self.field:
            try:
                parsed = json.loads(text)
            except (json.JSONDecodeError, ValueError):
                return None
            value: Any = parsed
            for part in self.field.split("."):
                if not isinstance(value, Mapping) or part not in value:
                    return None
                value = value[part]
            try:
                return float(value)  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return None
        try:
            return float(text)
        except ValueError:
            match = re.search(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", text)
            return float(match.group(0)) if match else None

    def score(self, case: EvalCase, trace: Trace) -> ScoreResult:
        expected = self.expected_value
        if expected is None and isinstance(case.expected, (int, float)) and not isinstance(case.expected, bool):
            expected = float(case.expected)
        if expected is None:
            return ScoreResult(self.name, 0.0, "no expected numeric value configured")
        actual = self._extract(trace)
        if actual is None:
            return ScoreResult(self.name, 0.0, "no numeric value found in output")
        if math.isnan(actual) or math.isinf(actual):
            return ScoreResult(self.name, 0.0, "numeric value is not finite")
        effective = self.tolerance + self.relative_tolerance * abs(float(expected))
        diff = abs(actual - float(expected))
        if diff <= effective:
            return ScoreResult(self.name, 1.0, f"value {actual} within tolerance {effective} of {expected}")
        if effective <= 0:
            return ScoreResult(self.name, 0.0, f"value {actual} != expected {expected}")
        score = max(0.0, 1.0 - diff / (effective * 10.0))
        return ScoreResult(self.name, score, f"value {actual} differs from {expected} by {diff} (tolerance {effective})")


SCORER_TYPES: dict[str, type] = {
    "exact": ExactMatchScorer,
    "regex": RegexScorer,
    "json_structure": JsonStructureScorer,
    "tool_sequence": ToolCallSequenceScorer,
    "numeric_tolerance": NumericToleranceScorer,
}


def build_scorer(config: Mapping[str, Any]) -> Any:
    """Build a scorer instance from a config dict with a ``type`` key.

    Composite types (``weighted``, ``all_of``, ``any_of``, ``not``,
    ``threshold``) delegate to :mod:`agent_eval_kit.compose`.
    """
    if not isinstance(config, Mapping):
        raise ValueError("scorer config must be a mapping")
    type_name = str(config.get("type", "")).strip()
    if type_name in ("weighted", "all_of", "any_of", "not", "threshold"):
        from .compose import build_composite

        return build_composite(config)
    cls = SCORER_TYPES.get(type_name)
    if cls is None:
        raise ValueError(
            f"unknown scorer type: {type_name!r} "
            f"(known: {sorted(SCORER_TYPES)} + composites "
            f"['all_of', 'any_of', 'not', 'threshold', 'weighted'])"
        )
    kwargs = {k: v for k, v in config.items() if k != "type"}
    if cls is RegexScorer and isinstance(kwargs.get("flags"), str):
        flag_map = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}
        kwargs["flags"] = sum(flag_map.get(ch, 0) for ch in str(kwargs["flags"]).lower())
    try:
        return cls(**kwargs)
    except TypeError as exc:
        raise ValueError(f"invalid config for scorer {type_name!r}: {exc}") from exc


def build_scorers(case: EvalCase) -> list[Any]:
    """Build all scorers for a case; default to exact match when none given."""
    if not case.scorers:
        return [ExactMatchScorer()]
    return [build_scorer(cfg) for cfg in case.scorers]


def score_trace(case: EvalCase, trace: Trace, scorers: list[Any] | None = None) -> list[ScoreResult]:
    """Pure scoring: same case + trace always yields identical results."""
    active = scorers if scorers is not None else build_scorers(case)
    if trace.error:
        return [ScoreResult(s.name, 0.0, f"agent error: {trace.error}") for s in active]
    return [s.score(case, trace) for s in active]
