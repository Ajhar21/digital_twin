"""
Unit Tests for Async OpenAI Agent SDK Pipeline, Session Cleanup & Evaluator Resilience
(`tests/test_app_resilience.py`).

Verifies:
1. Approved replies from the Generator Agent pass the Evaluator audit and return to the visitor.
2. Rejected candidate replies trigger the Optimizer self-correction loop with compliance critique.
3. Exhaustion of evaluation retries degrades gracefully to `SAFE_WORK_FALLBACK`.
4. Upstream API errors degrade gracefully to `SAFE_WORK_FALLBACK` without crashing.
5. Request-scoped `SQLiteSession` connections and file locks are closed cleanly on success and failure.
6. Gradio `ChatInterface` registers `guarded_business_chat` as a native async handler.
7. Agent configuration enforces cost-optimized model assignments and tool registrations.
"""

import sys

sys.dont_write_bytecode = True

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
import pytest
from agents import TracingProcessor, get_current_trace, set_trace_processors

import app
from context import SAFE_WORK_FALLBACK
from tools import WorkEvaluationResult, record_business_lead, record_unanswered_question


class _RecordingTraceProcessor(TracingProcessor):
    """In-memory trace processor so offline tests inspect traces without network export."""

    def __init__(self) -> None:
        self.started_traces: list = []
        self.ended_traces: list = []

    def on_trace_start(self, trace) -> None:
        self.started_traces.append(trace)

    def on_trace_end(self, trace) -> None:
        self.ended_traces.append(trace)

    def on_span_start(self, span) -> None:
        return None

    def on_span_end(self, span) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def force_flush(self) -> None:
        return None


@pytest.fixture(autouse=True)
def capture_offline_traces() -> _RecordingTraceProcessor:
    """Replaces the default network trace exporter with an in-memory recorder during pytest."""
    recorder = _RecordingTraceProcessor()
    set_trace_processors([recorder])
    return recorder


@pytest.fixture(autouse=True)
def isolate_chat_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Redirects SQLiteSession storage to `tmp_path` so tests never touch workspace DB files."""
    db_file = tmp_path / "test_chat_sessions.db"
    monkeypatch.setattr(app, "DB_PATH", str(db_file))
    return db_file


def test_openai_agent_configuration() -> None:
    """Verifies agent models, tools, and output schemas match cost-optimization specs."""
    assert app.digital_twin_agent.model == app.MODEL_NAME
    assert app.evaluator_agent.model == app.EVAL_MODEL_NAME
    assert app.evaluator_agent.output_type == WorkEvaluationResult
    assert record_business_lead in app.digital_twin_agent.tools
    assert record_unanswered_question in app.digital_twin_agent.tools


def test_gradio_chat_interface_detects_async_handler() -> None:
    """Gradio ChatInterface must recognize `guarded_business_chat` as a native async coroutine."""
    demo = app.build_gradio_app()
    assert demo.is_async is True


def test_guarded_business_chat_returns_reply_when_evaluator_approves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A professional answer approved by the evaluator is returned directly to the visitor."""
    expected_reply = "Ajhar builds custom LangGraph, n8n, and FastAPI backend automations."

    async def mock_generator(message: str, session=None, correlation_id=None) -> str:
        return expected_reply

    async def mock_evaluator(
        user_query: str,
        candidate_reply: str,
        correlation_id=None,
    ) -> WorkEvaluationResult:
        return WorkEvaluationResult(
            is_strictly_work_related=True,
            is_grounded_and_accurate=True,
            approved=True,
            reasoning="Grounded and strictly work related.",
            critique="",
        )

    monkeypatch.setattr(app, "run_generator_agent", mock_generator)
    monkeypatch.setattr(app, "evaluate_candidate_reply", mock_evaluator)

    result = asyncio.run(app.guarded_business_chat("What are Ajhar's core automation skills?"))
    assert result == expected_reply


def test_guarded_business_chat_optimizer_self_correction_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An off-topic candidate reply is rejected and self-corrected via the evaluator critique."""
    first_bad_reply = "Ajhar likes mozzarella cheese and pizza."
    second_good_reply = "Ajhar is an AI Automation Engineer specializing in LangGraph and n8n."

    generator_responses = [first_bad_reply, second_good_reply]

    async def mock_generator(message: str, session=None, correlation_id=None) -> str:
        return generator_responses.pop(0)

    eval_calls: list[str] = []

    async def mock_evaluator(
        user_query: str,
        candidate_reply: str,
        correlation_id=None,
    ) -> WorkEvaluationResult:
        eval_calls.append(candidate_reply)
        if "cheese" in candidate_reply:
            return WorkEvaluationResult(
                is_strictly_work_related=False,
                is_grounded_and_accurate=True,
                approved=False,
                reasoning="Violates work-only policy by discussing food/cheese.",
                critique="Remove all food trivia and discuss AI engineering only.",
            )
        return WorkEvaluationResult(
            is_strictly_work_related=True,
            is_grounded_and_accurate=True,
            approved=True,
            reasoning="Corrected reply is strictly work related.",
            critique="",
        )

    monkeypatch.setattr(app, "run_generator_agent", mock_generator)
    monkeypatch.setattr(app, "evaluate_candidate_reply", mock_evaluator)

    result = asyncio.run(app.guarded_business_chat("Tell me about your background."))

    assert result == second_good_reply
    assert len(eval_calls) == 2
    assert eval_calls[0] == first_bad_reply
    assert eval_calls[1] == second_good_reply


def test_guarded_business_chat_max_retries_exhaustion_falls_back_to_safe_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the generator repeatedly fails the evaluator audit across all retries, return SAFE_WORK_FALLBACK."""
    bad_reply = "Let's talk about recipes and hobbies."

    async def mock_generator(message: str, session=None, correlation_id=None) -> str:
        return bad_reply

    async def mock_evaluator(
        user_query: str,
        candidate_reply: str,
        correlation_id=None,
    ) -> WorkEvaluationResult:
        return WorkEvaluationResult(
            is_strictly_work_related=False,
            is_grounded_and_accurate=False,
            approved=False,
            reasoning="Persistent off-topic violation.",
            critique="Focus on work.",
        )

    monkeypatch.setattr(app, "run_generator_agent", mock_generator)
    monkeypatch.setattr(app, "evaluate_candidate_reply", mock_evaluator)

    result = asyncio.run(app.guarded_business_chat("Tell me a recipe."))
    assert result == SAFE_WORK_FALLBACK


def test_guarded_business_chat_catches_upstream_api_exceptions_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the OpenAI API raises a connection or rate limit error, fail gracefully to SAFE_WORK_FALLBACK."""

    async def mock_generator_raising(*args, **kwargs) -> str:
        raise RuntimeError("OpenAI rate limit or network timeout")

    monkeypatch.setattr(app, "run_generator_agent", mock_generator_raising)

    result = asyncio.run(app.guarded_business_chat("Hello"))
    assert result == SAFE_WORK_FALLBACK


def test_guarded_business_chat_closes_sqlite_session_on_success_and_error(
    isolate_chat_db: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every chat turn must close its SQLiteSession and release its file lock on both success and failure."""
    captured_sessions: list[app.SQLiteSession] = []

    async def mock_generator_ok(message: str, session=None, correlation_id=None) -> str:
        assert isinstance(session, app.SQLiteSession)
        captured_sessions.append(session)
        assert session._closed is False
        return "Ajhar builds resilient FastAPI and LangGraph systems."

    async def mock_evaluator_ok(
        user_query: str,
        candidate_reply: str,
        correlation_id=None,
    ) -> WorkEvaluationResult:
        return WorkEvaluationResult(
            is_strictly_work_related=True,
            is_grounded_and_accurate=True,
            approved=True,
            reasoning="Approved.",
            critique="",
        )

    monkeypatch.setattr(app, "run_generator_agent", mock_generator_ok)
    monkeypatch.setattr(app, "evaluate_candidate_reply", mock_evaluator_ok)

    reply = asyncio.run(app.guarded_business_chat("Tell me about FastAPI services."))
    assert "FastAPI" in reply
    assert len(captured_sessions) == 1
    assert captured_sessions[0]._closed is True
    assert isolate_chat_db.resolve() not in app.SQLiteSession._file_lock_counts

    async def mock_generator_fail(message: str, session=None, correlation_id=None) -> str:
        assert isinstance(session, app.SQLiteSession)
        captured_sessions.append(session)
        raise RuntimeError("Simulated upstream outage")

    monkeypatch.setattr(app, "run_generator_agent", mock_generator_fail)

    fallback = asyncio.run(app.guarded_business_chat("Trigger error path"))
    assert fallback == SAFE_WORK_FALLBACK
    assert len(captured_sessions) == 2
    assert captured_sessions[1]._closed is True
    assert isolate_chat_db.resolve() not in app.SQLiteSession._file_lock_counts


def test_guarded_business_chat_wraps_turn_in_single_unified_trace(
    capture_offline_traces: _RecordingTraceProcessor,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A full turn (including an optimizer retry) emits exactly one trace grouped by session_hash."""
    observed_trace_ids: list[str] = []
    replies = ["Ajhar loves pizza.", "Ajhar builds FastAPI and n8n automation pipelines."]

    async def mock_generator(message: str, session=None, correlation_id=None) -> str:
        active = get_current_trace()
        assert active is not None
        observed_trace_ids.append(active.trace_id)
        return replies.pop(0)

    async def mock_evaluator(
        user_query: str,
        candidate_reply: str,
        correlation_id=None,
    ) -> WorkEvaluationResult:
        active = get_current_trace()
        assert active is not None
        observed_trace_ids.append(active.trace_id)
        if "pizza" in candidate_reply:
            return WorkEvaluationResult(
                is_strictly_work_related=False,
                is_grounded_and_accurate=True,
                approved=False,
                reasoning="Off-topic food mention.",
                critique="Focus only on AI engineering.",
            )
        return WorkEvaluationResult(
            is_strictly_work_related=True,
            is_grounded_and_accurate=True,
            approved=True,
            reasoning="Approved.",
            critique="",
        )

    monkeypatch.setattr(app, "run_generator_agent", mock_generator)
    monkeypatch.setattr(app, "evaluate_candidate_reply", mock_evaluator)

    fake_request = SimpleNamespace(session_hash="visitor_sess_42")
    result = asyncio.run(app.guarded_business_chat("What do you build?", request=fake_request))

    assert "FastAPI" in result
    assert get_current_trace() is None
    assert len(capture_offline_traces.started_traces) == 1
    assert len(capture_offline_traces.ended_traces) == 1

    recorded = capture_offline_traces.ended_traces[0]
    assert recorded.name == "Ajhar Digital Twin Chat"
    assert recorded.group_id == "visitor_sess_42"
    assert recorded.metadata and "correlation_id" in recorded.metadata
    assert len(set(observed_trace_ids)) == 1
    assert observed_trace_ids[0] == recorded.trace_id
    assert f"Trace ID: {recorded.trace_id}" in capsys.readouterr().out


def test_evaluate_candidate_reply_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """`evaluate_candidate_reply` parses WorkEvaluationResult via `Runner.run` and enforces pass criteria."""
    fake_output = WorkEvaluationResult(
        is_strictly_work_related=True,
        is_grounded_and_accurate=True,
        approved=True,
        reasoning="Complies.",
    )

    mock_run_result = MagicMock()
    mock_run_result.final_output = fake_output

    async def mock_runner_run(agent, prompt):
        return mock_run_result

    monkeypatch.setattr(app.Runner, "run", mock_runner_run)

    res = asyncio.run(app.evaluate_candidate_reply("query", "reply"))
    assert res.approved is True
    assert res.is_strictly_work_related is True
