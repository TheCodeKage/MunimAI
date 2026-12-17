"""Data models for WhatsApp voice notes, confirmations, and outbound messages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ConfirmationMode = Literal["poll", "text"]
ConfirmationSource = Literal["poll", "text"]


@dataclass(frozen=True)
class StoredVoiceNote:
    """Metadata describing a WhatsApp voice note saved to local storage."""

    audio_path: Path
    filename: str
    mimetype: str
    size_bytes: int
    sha256: str
    message_id: str
    chat_id: str
    sender_id: str
    message_type: str
    timestamp: float | None = None
    duration_seconds: float | None = None
    session: str = "munim-ai"
    relative_audio_path: str | None = None

    def to_payload(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary."""
        return {
            "audio_path": str(self.audio_path.resolve()),
            "relative_audio_path": self.relative_audio_path,
            "filename": self.filename,
            "mimetype": self.mimetype,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "message_id": self.message_id,
            "chat_id": self.chat_id,
            "sender_id": self.sender_id,
            "message_type": self.message_type,
            "timestamp": self.timestamp,
            "duration_seconds": self.duration_seconds,
            "session": self.session,
        }


@dataclass(frozen=True)
class ConfirmOption:
    """One selectable option presented to the user in a self-chat confirmation."""

    id: str
    label: str
    cancels: bool = False
    submits: bool = False

    def __post_init__(self) -> None:
        if not self.id or not self.id.strip():
            raise ValueError("ConfirmOption.id must be non-empty")
        if not self.label or not self.label.strip():
            raise ValueError("ConfirmOption.label must be non-empty")
        if self.cancels and self.submits:
            raise ValueError("ConfirmOption cannot set both cancels=True and submits=True")
        object.__setattr__(self, "id", self.id.strip())
        object.__setattr__(self, "label", self.label.strip())


@dataclass(frozen=True)
class PendingConfirmation:
    """Represents a confirmation prompt sent to self-chat awaiting a user response."""

    confirmation_id: str
    prompt: str
    options: tuple[ConfirmOption, ...]
    chat_id: str
    mode: ConfirmationMode
    created_at: float
    thread_id: str | None = None
    message_id: str | None = None
    expires_at: float | None = None
    multi_select: bool = False


@dataclass(frozen=True)
class ConfirmationResponse:
    """Deterministic confirmation decision returned when the user responds in self-chat."""

    confirmation_id: str
    approved: bool
    selected_option_id: str
    selected_label: str
    selected_index: int
    source: ConfirmationSource
    responded_at: float
    thread_id: str | None = None
    raw_message_id: str | None = None
    selected_option_ids: tuple[str, ...] = ()
    selected_labels: tuple[str, ...] = ()
    selected_indices: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.selected_option_ids and self.selected_option_id:
            object.__setattr__(self, "selected_option_ids", (self.selected_option_id,))
        if not self.selected_labels and self.selected_label:
            object.__setattr__(self, "selected_labels", (self.selected_label,))
        if not self.selected_indices and self.selected_index >= 0:
            object.__setattr__(self, "selected_indices", (self.selected_index,))

    def to_payload(self) -> dict[str, Any]:
        """Serialize into a JSON-compatible dictionary."""
        return {
            "confirmation_id": self.confirmation_id,
            "thread_id": self.thread_id,
            "approved": self.approved,
            "selected_option_id": self.selected_option_id,
            "selected_label": self.selected_label,
            "selected_index": self.selected_index,
            "selected_option_ids": list(self.selected_option_ids),
            "selected_labels": list(self.selected_labels),
            "selected_indices": list(self.selected_indices),
            "source": self.source,
            "raw_message_id": self.raw_message_id,
            "responded_at": self.responded_at,
        }


@dataclass(frozen=True)
class SentMessage:
    """Receipt returned after sending a WhatsApp message to self or another contact."""

    chat_id: str
    text: str
    message_id: str | None = None
    quoted_message_id: str | None = None
    raw: Any = None


@dataclass(frozen=True)
class WebhookDeliveryResult:
    """Result returned after notifying an optional webhook URL."""

    url: str
    status_code: int
    attempts: int
    response_body: str = ""


@dataclass(frozen=True)
class SelfTextMessage:
    """Incoming text message sent by the user in self-chat (not consumed by a confirmation)."""

    text: str
    chat_id: str
    message_id: str | None = None
    sender_id: str | None = None
    timestamp: float | None = None
    quoted_message_id: str | None = None


@dataclass(frozen=True)
class WhatsAppContact:
    """Normalized WhatsApp contact entry returned by ``WhatsAppClient.list_contacts``."""

    contact_id: str
    name: str
    phone_number: str | None = None
    pushname: str | None = None
    is_my_contact: bool = False


@dataclass(frozen=True)
class ProcessedVoiceNote:
    """Combined outcome of saving a self voice note and posting to an optional webhook."""

    voice_note: StoredVoiceNote
    delivery: WebhookDeliveryResult
