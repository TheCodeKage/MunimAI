"""LangGraph state schema for the MunimAI agent."""

from __future__ import annotations

from datetime import datetime
from typing import TypedDict

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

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

AGENT_ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("agent.schemas", "Intent"),
    ("agent.schemas", "SensitivityLevel"),
    ("agent.schemas", "SessionStatus"),
    ("agent.schemas", "ExtractedEntities"),
    ("agent.schemas", "ExtractionResult"),
    ("agent.schemas", "UserMatch"),
    ("agent.schemas", "FuzzyMatchResult"),
    ("agent.schemas", "ConfirmationRequest"),
    ("agent.schemas", "ConfirmationDecision"),
    ("agent.schemas", "ToolExecutionResult"),
)


def create_checkpoint_serializer() -> JsonPlusSerializer:
    """Create a LangGraph checkpoint serializer allowlisting ``agent.schemas`` models.

    Pass this serializer to production checkpointers (e.g. ``SqliteSaver`` or
    ``PostgresSaver``) so msgpack deserialization works cleanly under strict mode.
    """
    return JsonPlusSerializer(allowed_msgpack_modules=AGENT_ALLOWED_MSGPACK_MODULES)


class AgentState(TypedDict, total=False):
    """Shared state flowing across all nodes of the MunimAI LangGraph workflow.

    Input fields (provided by the caller when starting a turn):
        transcript: Roman-script English or Hinglish text from STT.
        stt_confidence: Normalized STT confidence score in ``[0.0, 1.0]``.
        reference_datetime: Optional anchor timestamp for resolving relative dates
            such as "kal", "yesterday", or "last week". Defaults to current UTC time.
        session_id: Optional session identifier propagated from the host app.

    Intermediate fields (populated progressively by graph nodes):
        is_illegible: Whether deterministic confidence check rejected the input.
        illegibility_reason: Reason why the transcript was marked illegible.
        intent: Classified :class:`Intent`.
        entities: Extracted :class:`ExtractedEntities`.
        extraction_confidence: Confidence reported by the extractor.
        extraction_notes: Optional notes from extraction.
        fuzzy_match: Result of resolving ``entities.user_query``.
        sensitivity: Computed :class:`SensitivityLevel`.
        needs_confirmation: Whether the confirmation policy requires user approval.
        confirmation_reasons: Deterministic reasons why confirmation was triggered.
        confirmation_request: Structured payload handed to ``interrupt()``.
        confirmation_decision: Parsed approval/rejection from the resumed turn.
        validation_error: Set when required entities/users are missing or invalid.
        tool_result: Result returned by the injected domain tool.

    Output fields (consumed by the host application):
        status: Terminal or suspended :class:`SessionStatus`.
        discard_session: True when the caller should discard the session (illegible input).
        response_text: Final user-facing message explaining what was done or requested.
    """

    # --- Input ---
    transcript: str
    stt_confidence: float
    reference_datetime: datetime | None
    session_id: str | None

    # --- Confidence gate ---
    is_illegible: bool
    illegibility_reason: str | None

    # --- NLU & entity resolution ---
    intent: Intent
    entities: ExtractedEntities
    extraction_confidence: float
    extraction_notes: str | None
    fuzzy_match: FuzzyMatchResult | None

    # --- Risk & confirmation ---
    sensitivity: SensitivityLevel
    needs_confirmation: bool
    confirmation_reasons: list[str]
    confirmation_request: ConfirmationRequest | None
    confirmation_decision: ConfirmationDecision | None
    validation_error: str | None

    # --- Execution & reporting ---
    tool_result: ToolExecutionResult | None
    status: SessionStatus
    discard_session: bool
    response_text: str
