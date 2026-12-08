"""Runner: execute an agent callable over cases; deterministic replay."""
from __future__ import annotations

import json
from typing import Any, Callable, Iterable, Mapping

from .cases import EvalCase
from .report import CaseResult, EvalReport
from .scorers import build_scorers, score_trace
from .trace import Clock, ManualClock, ToolCall, Trace, TraceRecorder

# Agent contract: prompt -> (output_text, tool_calls) | output_text | dict
Agent = Callable[[str], Any]


def _normalize_agent_result(raw: Any) -> tuple[str, list[ToolCall]]:
    if isinstance(raw, tuple) and len(raw) == 2:
        output, calls = raw
        return str(output), [ToolCall.from_any(c) for c in (calls or [])]
    if isinstance(raw, Mapping):
        output = raw.get("output", raw.get("final_output", raw.get("text", "")))
        calls = raw.get("tool_calls", raw.get("tools", []))
        return str(output), [ToolCall.from_any(c) for c in (calls or [])]
    if raw is None:
        return "", []
    return str(raw), []


class Runner:
    """Runs an agent over cases. Agent exceptions become failed cases."""

    def __init__(
        self,
        agent: Agent,
        *,
        threshold: float = 1.0,
        clock: Clock | None = None,
    ) -> None:
        if not callable(agent):
            raise ValueError("agent must be callable")
        self.agent = agent
        self.threshold = float(threshold)
        self.clock = clock

    def _new_clock(self) -> Clock:
        return self.clock if self.clock is not None else ManualClock(step=0.001)

    def run_case(self, case: EvalCase) -> CaseResult:
        recorder = TraceRecorder(case.id, prompt=case.prompt, clock=self._new_clock())
        try:
            raw = self.agent(case.prompt)
            output, calls = _normalize_agent_result(raw)
            for call in calls:
                recorder.record_tool_call(call)
            recorder.record_output(output)
        except Exception as exc:  # agent failure is data, not a crash
            recorder.record_error(f"{type(exc).__name__}: {exc}")
        trace = recorder.finish()
        scores = score_trace(case, trace)
        return CaseResult(case=case, trace=trace, scores=scores, threshold=self.threshold)

    def run(self, cases: Iterable[EvalCase]) -> EvalReport:
        results = [self.run_case(case) for case in cases]
        return EvalReport(results=results, threshold=self.threshold)


def replay(case: EvalCase, trace: Trace, *, threshold: float = 1.0) -> CaseResult:
    """Re-score a recorded trace. Pure: identical inputs, identical result."""
    scores = score_trace(case, trace, scorers=build_scorers(case))
    return CaseResult(case=case, trace=trace, scores=scores, threshold=threshold)


def replay_report(cases: Iterable[EvalCase], traces: Iterable[Trace], *, threshold: float = 1.0) -> EvalReport:
    """Replay recorded traces against cases (matched by case id)."""
    trace_by_id = {t.case_id: t for t in traces}
    results: list[CaseResult] = []
    for case in cases:
        trace = trace_by_id.get(case.id)
        if trace is None:
            trace = Trace(case_id=case.id, prompt=case.prompt, error="no recorded trace for replay")
        results.append(replay(case, trace, threshold=threshold))
    return EvalReport(results=results, threshold=threshold)


def make_fake_agent() -> Agent:
    """A small deterministic demo agent (no LLM, no randomness)."""

    def agent(prompt: str) -> tuple[str, list[dict[str, Any]]]:
        text = prompt.lower()
        if "capital of france" in text:
            return "Paris", [{"name": "lookup", "arguments": {"query": "capital of France"}, "result": "Paris"}]
        if "2 + 2" in text or "2+2" in text:
            return "4", [{"name": "calculator", "arguments": {"expression": "2+2"}, "result": 4}]
        if "json" in text and "user" in text:
            payload = {"name": "Ada", "age": 36, "admin": False}
            return json.dumps(payload), [{"name": "fetch_user", "arguments": {"id": 7}, "result": payload}]
        if "temperature" in text:
            return "21.4", [{"name": "weather", "arguments": {"city": "Hangzhou"}, "result": 21.4}]
        if "refund" in text:
            return "Refund issued.", [
                {"name": "lookup_order", "arguments": {"order_id": "A-100"}},
                {"name": "issue_refund", "arguments": {"order_id": "A-100", "amount": 25}},
            ]
        return f"I don't know: {prompt}", []

    return agent
