"""
Main Application Entry Point & OpenAI Agent SDK Pipeline (`app.py`).

Deployable on Render (`python app.py`):
- Binds Gradio to `0.0.0.0` and reads `PORT` from environment variables (default `7860`).
- Implements the primary Generator Agent (`AjharDigitalTwin`) using OpenAI Agent SDK (`Agent`, `Runner.run`).
- Employs native `@function_tool` tools (`record_business_lead`, `record_unanswered_question`).
- Persists multi-turn conversation memory using request-scoped `SQLiteSession` with guaranteed cleanup.
- Implements the secondary Compliance Evaluator Agent (`ComplianceEvaluator`) with strict structured
  output (`output_type=WorkEvaluationResult`) and an automated Optimizer self-correction loop.
"""

import sys

sys.dont_write_bytecode = True

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
import uuid
from pathlib import Path
from typing import Any

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr
from dotenv import load_dotenv
from agents import Agent, Runner, SQLiteSession, trace

from context import EVALUATOR_SYSTEM_PROMPT, PRIMARY_SYSTEM_PROMPT, SAFE_WORK_FALLBACK
from styles import APP_DESCRIPTION, APP_TITLE, CUSTOM_CSS, EXAMPLE_PROMPTS
from tools import TOOLS, WorkEvaluationResult

# 1. Resolve environment variables
load_dotenv(override=True)
if not os.getenv("OPENAI_API_KEY"):
    for parent in Path(__file__).resolve().parent.parents:
        candidate_env = parent / ".env"
        if candidate_env.exists():
            load_dotenv(candidate_env, override=True)
            break

DEFAULT_PRIMARY_MODEL = "gpt-4o-mini"
DEFAULT_EVAL_MODEL = "gpt-4.1-mini"
MODEL_NAME = os.getenv("OPENAI_MODEL", DEFAULT_PRIMARY_MODEL).strip() or DEFAULT_PRIMARY_MODEL
EVAL_MODEL_NAME = os.getenv("OPENAI_EVAL_MODEL", DEFAULT_EVAL_MODEL).strip() or DEFAULT_EVAL_MODEL
DB_PATH = os.getenv("CHAT_DB_PATH", "chat_sessions.db")
MAX_EVAL_RETRIES = 2

# 2. Initialize OpenAI Agent SDK Agents
digital_twin_agent = Agent(
    name="AjharDigitalTwin",
    instructions=PRIMARY_SYSTEM_PROMPT,
    tools=TOOLS,
    model=MODEL_NAME,
)

evaluator_agent = Agent(
    name="ComplianceEvaluator",
    instructions=EVALUATOR_SYSTEM_PROMPT,
    output_type=WorkEvaluationResult,
    model=EVAL_MODEL_NAME,
)


@asynccontextmanager
async def open_chat_session(
    session_id: str,
    db_path: str = DB_PATH,
) -> AsyncIterator[SQLiteSession]:
    """Opens a request-scoped SQLiteSession off the event loop and guarantees clean closure."""
    session = await asyncio.to_thread(SQLiteSession, session_id=session_id, db_path=db_path)
    try:
        yield session
    finally:
        try:
            await asyncio.to_thread(session.close)
        except Exception as exc:
            print(
                f"[SESSION CLEANUP WARNING | session={session_id}] "
                f"Failed to close SQLiteSession ({type(exc).__name__}: {exc})."
            )


async def run_generator_agent(
    message: str,
    session: SQLiteSession | None = None,
    correlation_id: str | None = None,
) -> str:
    """Executes the primary Digital Twin Agent asynchronously with automatic tool execution and SQLiteSession."""
    result = await Runner.run(digital_twin_agent, message, session=session)
    return str(result.final_output).strip()


async def evaluate_candidate_reply(
    user_query: str,
    candidate_reply: str,
    correlation_id: str | None = None,
) -> WorkEvaluationResult:
    """
    Calls the Compliance Evaluator Agent asynchronously with strict Pydantic output
    (`output_type=WorkEvaluationResult`) to audit that the candidate reply is strictly
    work-related and grounded.
    """
    eval_prompt = (
        f"### Visitor Message:\n{user_query}\n\n"
        f"### Proposed Assistant Reply:\n{candidate_reply}\n\n"
        "Evaluate whether the Proposed Assistant Reply is strictly related to work/business "
        "and grounded. Return JSON matching WorkEvaluationResult."
    )
    eval_result = await Runner.run(evaluator_agent, eval_prompt)
    output = eval_result.final_output

    if isinstance(output, WorkEvaluationResult):
        result = output
    elif isinstance(output, str):
        result = WorkEvaluationResult.model_validate_json(output)
    elif isinstance(output, dict):
        result = WorkEvaluationResult(**output)
    else:
        raise ValueError(f"Unexpected evaluator output type: {type(output)}")

    if not (result.is_strictly_work_related and result.is_grounded_and_accurate):
        result.approved = False
    return result


async def guarded_business_chat(
    message: str,
    history: list[Any] | None = None,
    request: gr.Request | None = None,
) -> str:
    """
    Full Async Multi-Agent Pipeline with OpenAI Agent SDK:
    1. Opens a request-scoped `SQLiteSession` via `open_chat_session` so connections/locks always close.
    2. Primary Agent generates answer and executes deterministic tools via `await Runner.run`.
    3. Multi-turn conversation memory is persisted across turns via `SQLiteSession`.
    4. Evaluator Agent audits that the reply is strictly work-related and grounded.
    5. If rejected, Optimizer loop feeds critique back into the agent session for self-correction.
    6. If all attempts fail or API outage occurs, degrades gracefully to `SAFE_WORK_FALLBACK`.
    """
    correlation_id = str(uuid.uuid4())[:8]
    session_id = getattr(request, "session_hash", None) or f"session_{correlation_id}"

    with trace(
        "Ajhar Digital Twin Chat",
        group_id=session_id,
        metadata={"correlation_id": correlation_id},
    ) as active_trace:
        print(f"[TRACE | trace={correlation_id}] Trace ID: {active_trace.trace_id}")

        try:
            async with open_chat_session(session_id=session_id, db_path=DB_PATH) as session:
                try:
                    candidate_reply = await run_generator_agent(
                        message=message,
                        session=session,
                        correlation_id=correlation_id,
                    )
                except Exception as exc:
                    print(
                        f"[PIPELINE ERROR | trace={correlation_id}] Generator Agent failed "
                        f"({type(exc).__name__}: {exc}). Returning graceful SAFE_WORK_FALLBACK."
                    )
                    return SAFE_WORK_FALLBACK

                for attempt in range(1, MAX_EVAL_RETRIES + 2):
                    try:
                        evaluation = await evaluate_candidate_reply(
                            user_query=message,
                            candidate_reply=candidate_reply,
                            correlation_id=correlation_id,
                        )
                    except Exception as exc:
                        print(
                            f"[PIPELINE ERROR | trace={correlation_id}] Evaluator Agent failed "
                            f"({type(exc).__name__}: {exc}). Failing closed to SAFE_WORK_FALLBACK."
                        )
                        return SAFE_WORK_FALLBACK

                    print(
                        f"[EVALUATOR AUDIT | trace={correlation_id} | attempt={attempt}] "
                        f"Approved={evaluation.approved} "
                        f"(WorkRelated={evaluation.is_strictly_work_related}, "
                        f"Grounded={evaluation.is_grounded_and_accurate}) "
                        f"| Reason: {evaluation.reasoning}"
                    )

                    if evaluation.approved:
                        return candidate_reply

                    if attempt <= MAX_EVAL_RETRIES:
                        critique_text = evaluation.critique or evaluation.reasoning
                        print(
                            f"[OPTIMIZER SELF-CORRECTION | trace={correlation_id}] "
                            f"Rejecting reply & regenerating with critique: {critique_text}"
                        )
                        optimizer_prompt = (
                            "[COMPLIANCE EVALUATOR REJECTION]: Your previous response was blocked "
                            "because it violated our strict work-only policy. "
                            f"Evaluator Critique: {critique_text}. "
                            "Rewrite your response immediately: remove ALL personal/off-topic details "
                            "and strictly discuss Ajhar's professional AI automation and backend engineering work."
                        )
                        try:
                            candidate_reply = await run_generator_agent(
                                message=optimizer_prompt,
                                session=session,
                                correlation_id=correlation_id,
                            )
                        except Exception as exc:
                            print(
                                f"[PIPELINE ERROR | trace={correlation_id}] Optimizer regeneration failed "
                                f"({type(exc).__name__}: {exc}). Returning SAFE_WORK_FALLBACK."
                            )
                            return SAFE_WORK_FALLBACK

                print(
                    f"[FALLBACK TRIGGERED | trace={correlation_id}] "
                    "Max evaluation retries reached. Returning deterministic work-only fallback."
                )
                return SAFE_WORK_FALLBACK
        except Exception as exc:
            print(
                f"[PIPELINE ERROR | trace={correlation_id}] Session initialization failed "
                f"({type(exc).__name__}: {exc}). Returning graceful SAFE_WORK_FALLBACK."
            )
            return SAFE_WORK_FALLBACK


def build_gradio_app() -> gr.ChatInterface:
    """Constructs the production Gradio ChatInterface."""
    return gr.ChatInterface(
        fn=guarded_business_chat,
        title=APP_TITLE,
        description=APP_DESCRIPTION,
        examples=EXAMPLE_PROMPTS,
    )


if __name__ == "__main__":
    demo = build_gradio_app()
    is_cloud_env = bool(os.getenv("RENDER") or os.getenv("PORT"))
    default_host = "0.0.0.0" if is_cloud_env else "127.0.0.1"
    host = os.getenv("GRADIO_SERVER_NAME", default_host)
    port = int(os.getenv("PORT", "7860"))
    print(
        f"[SERVER] Launching Gradio server on http://{host}:{port} "
        f"(primary_model={MODEL_NAME}, eval_model={EVAL_MODEL_NAME})"
    )
    demo.launch(
        server_name=host,
        server_port=port,
        css=CUSTOM_CSS,
    )
