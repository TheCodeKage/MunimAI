"""Domain schemas, enums, and structured payloads for the MunimAI agent."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class Intent(StrEnum):
    """Supported user intents in the MunimAI agent."""

    FETCH_BALANCE = "fetch_balance"
    FETCH_RECORDS = "fetch_records"
    ADD_LOAN = "add_loan"
    REMOVE_LOAN = "remove_loan"
    FUZZY_MATCH = "fuzzy_match"
    REMIND_USER = "remind_user"
    UNKNOWN = "unknown"


class SensitivityLevel(StrEnum):
    """Risk sensitivity classification determining confirmation behavior.

    - ``LOW``: Proceed even on low STT confidence or uncertain fuzzy match.
    - ``MEDIUM``: Confirm if STT confidence is not high OR fuzzy match is uncertain.
    - ``HIGH``: Always confirm, even on high STT confidence.
    """

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class SessionStatus(StrEnum):
    """Lifecycle status returned to the host application (e.g., FastAPI)."""

    RUNNING = "running"
    COMPLETED = "completed"
    RERECORD = "rerecord"
    NEEDS_CONFIRMATION = "needs_confirmation"
    CANCELLED = "cancelled"
    ERROR = "error"


class ExtractedEntities(BaseModel):
    """Entities extracted from a user's English or Romanized Hinglish utterance."""

    user_query: str | None = Field(
        default=None,
        description="Raw spoken/transcribed user name or identifier before fuzzy resolution.",
    )
    target_all: bool = Field(
        default=False,
        description=(
            "True when the user asks to operate across all users "
            "(e.g. 'all balances', 'sabko remind karo')."
        ),
    )
    amount: float | None = Field(
        default=None,
        description="Positive monetary amount for add_loan or remove_loan.",
    )
    reason: str | None = Field(
        default=None,
        description="Optional note/reason for adding or removing a loan.",
    )
    occurred_at: datetime | None = Field(
        default=None,
        description="Optional timestamp when a loan was added or repaid/removed.",
    )
    start_datetime: datetime | None = Field(
        default=None,
        description="Inclusive start of the datetime window for fetch_records.",
    )
    end_datetime: datetime | None = Field(
        default=None,
        description="Inclusive end of the datetime window for fetch_records.",
    )
    min_overdue_days: int | None = Field(
        default=None,
        ge=0,
        description="Optional minimum overdue duration in days for remind_user.",
    )

    @field_validator("user_query", "reason", mode="before")
    @classmethod
    def _strip_blank_strings(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("amount")
    @classmethod
    def _validate_positive_amount(cls, value: float | None) -> float | None:
        if value is not None and value <= 0:
            raise ValueError("amount must be greater than 0")
        return value


class ExtractionResult(BaseModel):
    """Structured output returned by an intent/entity extractor."""

    intent: Intent = Field(description="Classified intent from the 6 supported actions or unknown.")
    entities: ExtractedEntities = Field(
        default_factory=ExtractedEntities,
        description="Extracted slots relevant to the intent.",
    )
    extraction_confidence: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Extractor's self-estimated confidence in the parsed intent/entities.",
    )
    notes: str | None = Field(
        default=None,
        description="Optional diagnostic notes from extraction (e.g., ambiguities noticed).",
    )


class UserMatch(BaseModel):
    """A single candidate returned by the injected fuzzy-match tool."""

    user_id: str = Field(description="Canonical unique identifier for the user.")
    display_name: str = Field(description="Canonical name shown to the operator.")
    similarity: float = Field(
        ge=0.0,
        le=1.0,
        description="Normalized similarity score in [0.0, 1.0] where 1.0 is an exact match.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Optional extra info from the host app (e.g., phone number, nickname).",
    )


class FuzzyMatchResult(BaseModel):
    """Evaluated result of resolving a spoken ``user_query`` against the user directory."""

    query: str = Field(description="Original user_query string passed to fuzzy_match.")
    matches: list[UserMatch] = Field(
        default_factory=list,
        description="Candidates sorted from highest to lowest similarity.",
    )
    selected: UserMatch | None = Field(
        default=None,
        description="Top candidate selected for execution (if at least one match exists).",
    )
    is_uncertain: bool = Field(
        default=False,
        description=(
            "True when no match was found, the top match is below exact_match_threshold, "
            "or multiple candidates are within ambiguity_gap_threshold."
        ),
    )
    uncertainty_reason: str | None = Field(
        default=None,
        description="Machine-readable explanation when is_uncertain is True.",
    )


class ConfirmationRequest(BaseModel):
    """Structured payload emitted via LangGraph ``interrupt()`` when reconfirmation is required."""

    prompt: str = Field(description="Human-readable confirmation prompt for the user.")
    intent: Intent
    sensitivity: SensitivityLevel
    reasons: list[str] = Field(
        default_factory=list,
        description="Why confirmation was triggered (e.g., high_sensitivity_intent).",
    )
    resolved_user: UserMatch | None = None
    candidates: list[UserMatch] = Field(default_factory=list)
    entities: ExtractedEntities = Field(default_factory=ExtractedEntities)


class ConfirmationDecision(BaseModel):
    """User's response supplied when resuming an interrupted confirmation turn."""

    approved: bool = Field(description="True to proceed with tool execution, False to cancel.")
    selected_user_id: str | None = Field(
        default=None,
        description="Optional candidate user_id chosen by the user when resolving ambiguity.",
    )
    corrected_entities: dict[str, Any] | None = Field(
        default=None,
        description="Optional partial entity overrides provided during confirmation.",
    )


class ToolExecutionResult(BaseModel):
    """Normalized outcome of executing one of the injected domain tools."""

    intent: Intent
    success: bool
    data: Any = None
    error: str | None = None
