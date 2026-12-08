"""Trace recording with an injectable clock for determinism."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol


class Clock(Protocol):
    def now(self) -> float: ...


class SystemClock:
    """Wall-clock based clock (monotonic)."""

    def now(self) -> float:
        return time.monotonic()


class ManualClock:
    """Deterministic clock advanced explicitly by the caller."""

    def __init__(self, start: float = 0.0, step: float = 0.0) -> None:
        self._now = float(start)
        self._step = float(step)

    def now(self) -> float:
        value = self._now
        self._now += self._step
        return value

    def advance(self, seconds: float) -> None:
        self._now += float(seconds)


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)
    result: Any = None

    @classmethod
    def from_any(cls, item: Any) -> "ToolCall":
        if isinstance(item, ToolCall):
            return item
        if isinstance(item, Mapping):
            args = item.get("arguments", item.get("params", item.get("args", {})))
            if not isinstance(args, Mapping):
                args = {"value": args}
            return cls(
                name=str(item.get("name", item.get("tool", ""))),
                arguments=dict(args),
                result=item.get("result"),
            )
        return cls(name=str(item))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "arguments": dict(self.arguments), "result": self.result}


@dataclass(frozen=True)
class Step:
    kind: str  # "tool_call" | "output" | "error"
    tool_call: ToolCall | None = None
    text: str = ""
    at_seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "tool_call": self.tool_call.to_dict() if self.tool_call else None,
            "text": self.text,
            "at_seconds": self.at_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Step":
        raw = data.get("tool_call")
        return cls(
            kind=str(data.get("kind", "")),
            tool_call=ToolCall.from_any(raw) if raw else None,
            text=str(data.get("text", "")),
            at_seconds=float(data.get("at_seconds", 0.0)),
        )


@dataclass
class Trace:
    """A recorded agent run for one case."""

    case_id: str
    prompt: str = ""
    steps: list[Step] = field(default_factory=list)
    final_output: str = ""
    elapsed_seconds: float = 0.0
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def tool_calls(self) -> list[ToolCall]:
        return [s.tool_call for s in self.steps if s.tool_call is not None]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "prompt": self.prompt,
            "steps": [s.to_dict() for s in self.steps],
            "final_output": self.final_output,
            "elapsed_seconds": self.elapsed_seconds,
            "error": self.error,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Trace":
        return cls(
            case_id=str(data.get("case_id", "")),
            prompt=str(data.get("prompt", "")),
            steps=[Step.from_dict(s) for s in data.get("steps", [])],
            final_output=str(data.get("final_output", "")),
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
            error=data.get("error"),
            metadata=dict(data.get("metadata", {})),
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> "Trace":
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Trace":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))


class TraceRecorder:
    """Builds a Trace, stamping steps from an injectable clock."""

    def __init__(self, case_id: str, prompt: str = "", clock: Clock | None = None) -> None:
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._start = self._clock.now()
        self._trace = Trace(case_id=case_id, prompt=prompt)

    def _offset(self) -> float:
        return self._clock.now() - self._start

    def record_tool_call(self, call: Any) -> None:
        tc = ToolCall.from_any(call)
        self._trace.steps.append(Step(kind="tool_call", tool_call=tc, at_seconds=self._offset()))

    def record_output(self, text: str) -> None:
        self._trace.final_output = str(text)
        self._trace.steps.append(Step(kind="output", text=str(text), at_seconds=self._offset()))

    def record_error(self, message: str) -> None:
        self._trace.error = str(message)
        self._trace.steps.append(Step(kind="error", text=str(message), at_seconds=self._offset()))

    def finish(self) -> Trace:
        self._trace.elapsed_seconds = self._offset()
        return self._trace
