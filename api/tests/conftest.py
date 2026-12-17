"""Shared fixtures and deterministic fakes for ``api/tests``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pytest

from agent import ExtractedEntities, ExtractionResult, Intent
from stt import AudioPayload, Language, ProviderTranscript, TranscriptionOptions
from whatsapp import (
    ConfirmationResponse,
    ConfirmOption,
    PendingConfirmation,
    SentMessage,
    WhatsAppContact,
)

from api.config import AppSettings, DatabaseSettings, LanguagePreference, LoggingSettings
from api.database import LedgerDatabase


class FakeExtractor:
    """Deterministic ``IntentExtractor`` controlled by a mapping or callable."""

    def __init__(self, handler: Callable[[str, datetime], ExtractionResult]) -> None:
        self._handler = handler

    def extract(self, transcript: str, reference_datetime: datetime) -> ExtractionResult:
        return self._handler(transcript, reference_datetime)


class FakeSTTProvider:
    """Deterministic ``STTProvider`` returning scripted transcripts."""

    def __init__(
        self,
        *,
        text: str = "ramesh ke khate mein 500 udhaar add karo",
        confidence: float = 0.92,
        language: str | Language = Language.HINGLISH,
        error: Exception | None = None,
    ) -> None:
        self.text = text
        self.confidence = confidence
        self.language = language
        self.error = error
        self.calls: list[tuple[AudioPayload, TranscriptionOptions]] = []

    @property
    def name(self) -> str:
        return "fake-stt"

    def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        self.calls.append((audio, options))
        if self.error is not None:
            raise self.error
        return ProviderTranscript(
            text=self.text,
            confidence=self.confidence,
            language=self.language,
        )


@dataclass
class FakeWhatsAppClient:
    """In-memory stand-in for :class:`whatsapp.WhatsAppClient` recording outbound calls."""

    is_running: bool = True
    contacts: list[WhatsAppContact] = field(default_factory=list)
    sent_to_self: list[tuple[str, str | None]] = field(default_factory=list)
    sent_messages: list[tuple[str, str]] = field(default_factory=list)
    confirmations_sent: list[dict[str, Any]] = field(default_factory=list)
    fail_recipients: set[str] = field(default_factory=set)

    _voice_callbacks: list[Any] = field(default_factory=list)
    _confirm_callbacks: list[Any] = field(default_factory=list)
    _text_callbacks: list[Any] = field(default_factory=list)
    _error_callbacks: list[Any] = field(default_factory=list)

    def on_voice_note(self, cb: Any) -> Callable[[], None]:
        self._voice_callbacks.append(cb)
        return lambda: self._voice_callbacks.remove(cb) if cb in self._voice_callbacks else None

    def on_confirmation(self, cb: Any) -> Callable[[], None]:
        self._confirm_callbacks.append(cb)
        return lambda: self._confirm_callbacks.remove(cb) if cb in self._confirm_callbacks else None

    def on_text_message(self, cb: Any) -> Callable[[], None]:
        self._text_callbacks.append(cb)
        return lambda: self._text_callbacks.remove(cb) if cb in self._text_callbacks else None

    def on_error(self, cb: Any) -> Callable[[], None]:
        self._error_callbacks.append(cb)
        return lambda: self._error_callbacks.remove(cb) if cb in self._error_callbacks else None

    async def start(self) -> None:
        self.is_running = True

    async def stop(self) -> None:
        self.is_running = False

    async def send_to_self(
        self,
        text: str,
        *,
        quoted_message_id: str | None = None,
    ) -> SentMessage:
        self.sent_to_self.append((text, quoted_message_id))
        return SentMessage(chat_id="self@c.us", text=text, message_id=f"self_{len(self.sent_to_self)}")

    async def send_message(self, to: str, text: str, **_: Any) -> SentMessage:
        if to in self.fail_recipients:
            raise RuntimeError(f"Delivery failed to {to}")
        self.sent_messages.append((to, text))
        return SentMessage(chat_id=to, text=text, message_id=f"msg_{len(self.sent_messages)}")

    async def request_confirmation(
        self,
        prompt: str,
        options: list[ConfirmOption] | None = None,
        *,
        thread_id: str | None = None,
        quoted_message_id: str | None = None,
        multi_select: bool = False,
        **_: Any,
    ) -> PendingConfirmation:
        from whatsapp.confirmations import normalize_options

        opts = normalize_options(options)
        msg_id = f"true_self@c.us_POLL{len(self.confirmations_sent) + 1}"
        self.confirmations_sent.append(
            {
                "prompt": prompt,
                "options": opts,
                "thread_id": thread_id,
                "quoted_message_id": quoted_message_id,
                "message_id": msg_id,
                "multi_select": multi_select,
            }
        )
        return PendingConfirmation(
            confirmation_id=f"conf_{len(self.confirmations_sent)}",
            prompt=prompt,
            options=opts,
            chat_id="self@c.us",
            mode="poll",
            created_at=0.0,
            thread_id=thread_id,
            message_id=msg_id,
            multi_select=multi_select,
        )

    def cancel_confirmations_for_thread(self, thread_id: str) -> int:
        return sum(1 for item in self.confirmations_sent if item.get("thread_id") == thread_id)

    async def list_contacts(self) -> list[WhatsAppContact]:
        return list(self.contacts)

    async def search_contacts(self, query: str, *, limit: int = 5) -> list[WhatsAppContact]:
        cleaned = query.strip().casefold()
        matches = [
            c
            for c in self.contacts
            if cleaned in c.name.casefold()
            or (c.phone_number and cleaned in c.phone_number.casefold())
        ]
        return matches[:limit]


def make_test_settings(tmp_path: Any, *, whatsapp_enabled: bool = False) -> AppSettings:
    return AppSettings(
        name="MunimAI-Test",
        currency="INR",
        currency_symbol="₹",
        language=LanguagePreference.AUTO,
        whatsapp_enabled=whatsapp_enabled,
        config_dir=tmp_path,
        settings_config_path=tmp_path / "settings.toml",
        agent_config_path=tmp_path / "agent.toml",
        stt_config_path=tmp_path / "stt.toml",
        whatsapp_config_path=tmp_path / "WhatsApp.toml",
        database=DatabaseSettings(
            path=tmp_path / "test_ledger.db",
            checkpoint_path=None,  # InMemorySaver for fast isolated tests
            fuzzy_min_similarity=0.45,
            fuzzy_max_candidates=5,
        ),
        logging=LoggingSettings(level="WARNING", log_file=None),
    )


def default_rule_extractor(transcript: str, _ref: datetime) -> ExtractionResult:
    """Simple keyword-based extractor for deterministic integration tests."""
    lower = transcript.lower()
    if "remind all" in lower or "sabko remind" in lower:
        return ExtractionResult(
            intent=Intent.REMIND_USER,
            entities=ExtractedEntities(target_all=True),
        )
    if "remind" in lower:
        name = transcript.split()[-1].strip("?.!")
        return ExtractionResult(
            intent=Intent.REMIND_USER,
            entities=ExtractedEntities(user_query=name),
        )
    if "all balance" in lower or "sabka balance" in lower:
        return ExtractionResult(
            intent=Intent.FETCH_BALANCE,
            entities=ExtractedEntities(target_all=True),
        )
    if "balance" in lower or "kitne paise" in lower:
        name = transcript.split()[0].strip("'s?.!,")
        return ExtractionResult(
            intent=Intent.FETCH_BALANCE,
            entities=ExtractedEntities(user_query=name),
        )
    if "records" in lower or "hisaab" in lower:
        name = transcript.split()[0].strip("'s?.!,")
        return ExtractionResult(
            intent=Intent.FETCH_RECORDS,
            entities=ExtractedEntities(user_query=name),
        )
    if "paid" in lower or "jama" in lower or "remove" in lower:
        parts = transcript.split()
        amount = next((float(tok) for tok in parts if tok.replace(".", "", 1).isdigit()), 200.0)
        name = parts[0].strip("'s?.!,")
        return ExtractionResult(
            intent=Intent.REMOVE_LOAN,
            entities=ExtractedEntities(user_query=name, amount=amount),
        )
    if "add" in lower or "udhaar" in lower or "loan" in lower:
        parts = transcript.split()
        amount = next((float(tok) for tok in parts if tok.replace(".", "", 1).isdigit()), 500.0)
        name = parts[0].strip("'s?.!,")
        return ExtractionResult(
            intent=Intent.ADD_LOAN,
            entities=ExtractedEntities(user_query=name, amount=amount, reason="groceries"),
        )
    return ExtractionResult(intent=Intent.UNKNOWN, entities=ExtractedEntities())


@pytest.fixture
def ledger_db() -> LedgerDatabase:
    db = LedgerDatabase(":memory:")
    yield db
    db.close()
