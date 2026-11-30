"""
Unit Tests for OpenAI Agent SDK Pipeline & Evaluator Resilience (`tests/test_app_resilience.py`).

Verifies:
1. Approved replies from the Generator Agent pass the Evaluator audit and return to the visitor.
2. Rejected candidate replies trigger the Optimizer self-correction loop with compliance critique.
3. Exhaustion of evaluation retries degrades gracefully to `SAFE_WORK_FALLBACK`.
4. Upstream API errors degrade gracefully to `SAFE_WORK_FALLBACK` without crashing.
5. Agent configuration enforces cost-optimized model assignments and tool registrations.
"""

import sys

sys.dont_write_bytecode = True

from unittest.mock import MagicMock
import pytest

import app
from context import SAFE_WORK_FALLBACK
from tools import WorkEvaluationResult, record_business_lead, record_unanswered_question


def test_openai_agent_configuration() -> None:
    """Verifies agent models, tools, and output schemas match cost-optimization specs."""
    assert app.digital_twin_agent.model == app.MODEL_NAME
    assert app.evaluator_agent.model == app.EVAL_MODEL_NAME
    assert app.evaluator_agent.output_type == WorkEvaluationResult
    assert record_business_lead in app.digital_twin_agent.tools
    assert record_unanswered_question in app.digital_twin_agent.tools


def test_guarded_business_chat_returns_reply_when_evaluator_approves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A professional answer approved by the evaluator is returned directly to the visitor."""
    expected_reply = "Ajhar builds custom LangGraph, n8n, and FastAPI backend automations."

    monkeypatch.setattr(
        app,
        "run_generator_agent",
        lambda message, session=None, correlation_id=None: expected_reply,
    )
    monkeypatch.setattr(
        app,
        "evaluate_candidate_reply",
        lambda user_query, candidate_reply, correlation_id=None: WorkEvaluationResult(
            is_strictly_work_related=True,
            is_grounded_and_accurate=True,
            approved=True,
            reasoning="Grounded and strictly work related.",
            critique="",
        ),
    )

    result = app.guarded_business_chat("What are Ajhar's core automation skills?")
    assert result == expected_reply


def test_guarded_business_chat_optimizer_self_correction_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An off-topic candidate reply is rejected and self-corrected via the evaluator critique."""
    first_bad_reply = "Ajhar likes mozzarella cheese and pizza."
    second_good_reply = "Ajhar is an AI Automation Engineer specializing in LangGraph and n8n."

    generator_responses = [first_bad_reply, second_good_reply]

    def mock_generator(message: str, session=None, correlation_id=None) -> str:
        return generator_responses.pop(0)

    eval_calls: list[str] = []

    def mock_evaluator(user_query: str, candidate_reply: str, correlation_id=None) -> WorkEvaluationResult:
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

    result = app.guarded_business_chat("Tell me about your background.")

    assert result == second_good_reply
    assert len(eval_calls) == 2
    assert eval_calls[0] == first_bad_reply
    assert eval_calls[1] == second_good_reply


def test_guarded_business_chat_max_retries_exhaustion_falls_back_to_safe_work(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the generator repeatedly fails the evaluator audit across all retries, return SAFE_WORK_FALLBACK."""
    bad_reply = "Let's talk about recipes and hobbies."

    monkeypatch.setattr(
        app,
        "run_generator_agent",
        lambda message, session=None, correlation_id=None: bad_reply,
    )
    monkeypatch.setattr(
        app,
        "evaluate_candidate_reply",
        lambda user_query, candidate_reply, correlation_id=None: WorkEvaluationResult(
            is_strictly_work_related=False,
            is_grounded_and_accurate=False,
            approved=False,
            reasoning="Persistent off-topic violation.",
            critique="Focus on work.",
        ),
    )

    result = app.guarded_business_chat("Tell me a recipe.")
    assert result == SAFE_WORK_FALLBACK


def test_guarded_business_chat_catches_upstream_api_exceptions_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the OpenAI API raises a connection or rate limit error, fail gracefully to SAFE_WORK_FALLBACK."""

    def mock_generator_raising(*args, **kwargs) -> str:
        raise RuntimeError("OpenAI rate limit or network timeout")

    monkeypatch.setattr(app, "run_generator_agent", mock_generator_raising)

    result = app.guarded_business_chat("Hello")
    assert result == SAFE_WORK_FALLBACK


def test_evaluate_candidate_reply_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    """`evaluate_candidate_reply` parses WorkEvaluationResult and enforces pass criteria."""
    fake_output = WorkEvaluationResult(
        is_strictly_work_related=True,
        is_grounded_and_accurate=True,
        approved=True,
        reasoning="Complies.",
    )

    mock_run_result = MagicMock()
    mock_run_result.final_output = fake_output

    monkeypatch.setattr(app.Runner, "run_sync", lambda agent, prompt: mock_run_result)

    res = app.evaluate_candidate_reply("query", "reply")
    assert res.approved is True
    assert res.is_strictly_work_related is True
