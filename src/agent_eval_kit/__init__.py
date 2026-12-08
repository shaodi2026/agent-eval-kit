"""agent-eval-kit: deterministic, dependency-free LLM agent evaluation."""
from .cases import EvalCase, load_cases_from_dicts, load_cases_from_file, load_cases_from_json
from .report import CaseResult, EvalReport
from .runner import Runner, make_fake_agent, replay, replay_report
from .scorers import (
    ExactMatchScorer,
    JsonStructureScorer,
    NumericToleranceScorer,
    RegexScorer,
    ScoreResult,
    ToolCallSequenceScorer,
    build_scorer,
    build_scorers,
    score_trace,
)
from .trace import Clock, ManualClock, Step, SystemClock, ToolCall, Trace, TraceRecorder

__version__ = "0.1.0"

__all__ = [
    "CaseResult",
    "Clock",
    "EvalCase",
    "EvalReport",
    "ExactMatchScorer",
    "JsonStructureScorer",
    "ManualClock",
    "NumericToleranceScorer",
    "RegexScorer",
    "Runner",
    "ScoreResult",
    "Step",
    "SystemClock",
    "ToolCall",
    "ToolCallSequenceScorer",
    "Trace",
    "TraceRecorder",
    "__version__",
    "build_scorer",
    "build_scorers",
    "load_cases_from_dicts",
    "load_cases_from_file",
    "load_cases_from_json",
    "make_fake_agent",
    "replay",
    "replay_report",
    "score_trace",
]
