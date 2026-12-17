"""Orchestration, voice/text turn, confirmation, and health API schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from api.config import LanguagePreference, ResponseLanguage


class ConfirmationOptionDTO(BaseModel):
    id: str
    label: str
    cancels: bool = False
    submits: bool = False


class TurnOutcomeDTO(BaseModel):
    """Unified structured result returned by MunimOrchestrator and HTTP assistant routes."""

    thread_id: str
    status: Literal[
        "completed",
        "needs_confirmation",
        "awaiting_phone",
        "rerecord",
        "cancelled",
        "error",
    ]
    response_text: str
    language: ResponseLanguage
    discard_session: bool = False
    transcript: str | None = None
    stt_confidence: float | None = None
    intent: str | None = None
    sensitivity: str | None = None
    options: list[ConfirmationOptionDTO] = Field(default_factory=list)
    multi_select: bool = False
    proposed_new_user_name: str | None = None
    data: Any = None


class TextTurnRequest(BaseModel):
    transcript: str = Field(min_length=1)
    stt_confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    thread_id: str | None = None
    language_override: ResponseLanguage | None = None
    reference_datetime: datetime | None = None


class VoiceNotePathRequest(BaseModel):
    audio_path: str = Field(min_length=1)
    thread_id: str | None = None
    message_id: str | None = None
    reference_datetime: datetime | None = None


class ConfirmationSubmitRequest(BaseModel):
    approved: bool = True
    selected_option_id: str | None = None
    selected_option_ids: list[str] | None = None
    selected_user_id: str | None = None
    corrected_entities: dict[str, Any] | None = None
    phone_number: str | None = Field(
        default=None,
        description="Optional phone number supplied directly when choosing 'add_new_user' over HTTP.",
    )
    skip_phone: bool = Field(
        default=False,
        description="Set true when choosing 'add_new_user' over HTTP without a phone number.",
    )


class PhoneReplyRequest(BaseModel):
    text: str = Field(
        min_length=1,
        description="Phone number (e.g. '+919876543210'), 'skip', or 'cancel'.",
    )


class PendingSessionDTO(BaseModel):
    thread_id: str
    kind: Literal["agent_confirmation", "add_user_offer", "awaiting_phone", "command_confirmation"]
    language: ResponseLanguage
    intent: str | None = None
    proposed_name: str | None = None
    created_at: float


class LanguageSettingRequest(BaseModel):
    language: LanguagePreference | None = None
    reminder_language: LanguagePreference | None = None


class LanguageSettingResponse(BaseModel):
    language: LanguagePreference
    reminder_language: LanguagePreference
    message: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_name: str
    database_path: str
    user_count: int
    language_preference: LanguagePreference
    reminder_language_preference: LanguagePreference
    stt_provider: str
    whatsapp_enabled: bool
    whatsapp_connected: bool
    pending_sessions: int
