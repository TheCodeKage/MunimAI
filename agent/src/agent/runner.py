"""Ergonomic runner facade for invoking and resuming the graph from FastAPI."""

from __future__ import annotations

import logging
import time
from datetime import datetime
from typing import Any
from uuid import uuid4

from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command
from pydantic import BaseModel

from agent.schemas import (
    ConfirmationDecision,
    ConfirmationRequest,
    ExtractedEntities,
    FuzzyMatchResult,
    Intent,
    SensitivityLevel,
    SessionStatus,
    ToolExecutionResult,
)

logger = logging.getLogger(__name__)


class TurnResponse(BaseModel):
    """Structured response returned to the host API after starting or resuming a turn."""

    thread_id: str
    status: SessionStatus
    response_text: str
    discard_session: bool = False
    confirmation: ConfirmationRequest | None = None
    intent: Intent | None = None
    sensitivity: SensitivityLevel | None = None
    tool_result: ToolExecutionResult | None = None
    entities: ExtractedEntities | None = None
    fuzzy_match: FuzzyMatchResult | None = None
    validation_error: str | None = None


class AgentRunner:
    """Thin stateful facade over a compiled MunimAI graph for HTTP/WhatsApp handlers.

    Hides LangGraph's ``__interrupt__`` and ``Command(resume=...)`` plumbing so
    FastAPI routes simply call :meth:`start_turn` and :meth:`resume_turn`.
    """

    def __init__(self, graph: CompiledStateGraph) -> None:
        self._graph = graph

    @property
    def graph(self) -> CompiledStateGraph:
        """Access the underlying compiled LangGraph instance."""
        return self._graph

    def start_turn(
        self,
        *,
        transcript: str,
        stt_confidence: float,
        thread_id: str | None = None,
        reference_datetime: datetime | None = None,
        session_id: str | None = None,
    ) -> TurnResponse:
        """Start a new voice/text turn and return either a final or suspended response."""
        resolved_thread_id = thread_id or str(uuid4())
        resolved_session_id = session_id or resolved_thread_id
        logger.info(
            "start_turn [thread=%s session=%s stt_confidence=%.2f]",
            resolved_thread_id,
            resolved_session_id,
            stt_confidence,
        )

        started = time.perf_counter()
        raw_output = self._graph.invoke(
            {
                "transcript": transcript,
                "stt_confidence": stt_confidence,
                "reference_datetime": reference_datetime,
                "session_id": resolved_session_id,
            },
            config={"configurable": {"thread_id": resolved_thread_id}},
        )
        response = _to_turn_response(resolved_thread_id, raw_output)
        logger.info(
            "start_turn finished [thread=%s status=%s intent=%s discard_session=%s elapsed_ms=%.1f]",
            resolved_thread_id,
            response.status.value,
            response.intent.value if response.intent else None,
            response.discard_session,
            (time.perf_counter() - started) * 1000,
        )
        return response

    def resume_turn(
        self,
        *,
        thread_id: str,
        decision: bool | ConfirmationDecision | dict[str, Any],
    ) -> TurnResponse:
        """Resume a suspended confirmation turn on ``thread_id``."""
        logger.info("resume_turn [thread=%s]", thread_id)
        resume_payload: Any = (
            decision.model_dump(mode="json")
            if isinstance(decision, ConfirmationDecision)
            else decision
        )

        started = time.perf_counter()
        raw_output = self._graph.invoke(
            Command(resume=resume_payload),
            config={"configurable": {"thread_id": thread_id}},
        )
        response = _to_turn_response(thread_id, raw_output)
        logger.info(
            "resume_turn finished [thread=%s status=%s intent=%s elapsed_ms=%.1f]",
            thread_id,
            response.status.value,
            response.intent.value if response.intent else None,
            (time.perf_counter() - started) * 1000,
        )
        return response


def _to_turn_response(thread_id: str, raw_output: dict[str, Any]) -> TurnResponse:
    interrupts = raw_output.get("__interrupt__")
    if interrupts:
        first_interrupt = interrupts[0]
        payload = getattr(first_interrupt, "value", first_interrupt)
        confirmation = ConfirmationRequest.model_validate(payload)
        return TurnResponse(
            thread_id=thread_id,
            status=SessionStatus.NEEDS_CONFIRMATION,
            response_text=confirmation.prompt,
            discard_session=False,
            confirmation=confirmation,
            intent=confirmation.intent,
            sensitivity=confirmation.sensitivity,
            tool_result=None,
            entities=raw_output.get("entities") or confirmation.entities,
            fuzzy_match=raw_output.get("fuzzy_match"),
            validation_error=raw_output.get("validation_error"),
        )

    return TurnResponse(
        thread_id=thread_id,
        status=raw_output.get("status", SessionStatus.COMPLETED),
        response_text=raw_output.get("response_text", ""),
        discard_session=bool(raw_output.get("discard_session", False)),
        confirmation=None,
        intent=raw_output.get("intent"),
        sensitivity=raw_output.get("sensitivity"),
        tool_result=raw_output.get("tool_result"),
        entities=raw_output.get("entities"),
        fuzzy_match=raw_output.get("fuzzy_match"),
        validation_error=raw_output.get("validation_error"),
    )
