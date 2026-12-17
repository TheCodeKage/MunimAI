"""MunimAI editable WhatsApp library built on ``WPP_Whatsapp``."""

from __future__ import annotations

import logging

from whatsapp.client import (
    ConfirmationCallback,
    ErrorCallback,
    TextMessageCallback,
    VoiceNoteCallback,
    WhatsAppClient,
    normalize_recipient,
)
from whatsapp.config import (
    DEFAULT_AUDIO_DIR,
    DEFAULT_CONFIG_PATH,
    DEFAULT_TOKEN_DIR,
    DEFAULT_WEBHOOK_URL,
    WhatsAppConfig,
)
from whatsapp.confirmations import (
    ConfirmationManager,
    default_yes_no_options,
    format_text_confirmation,
    parse_poll_response,
    parse_text_reply,
)
from whatsapp.exceptions import (
    ConfirmationError,
    ConfirmationTimeoutError,
    MediaDownloadError,
    MessageSendError,
    WebhookDeliveryError,
    WhatsAppConfigError,
    WhatsAppError,
    WhatsAppListenerError,
    WhatsAppNotConnectedError,
)
from whatsapp.filters import (
    extract_message_id,
    extract_quoted_message_id,
    extract_self_ids,
    is_self_message,
    is_self_voice_note,
    is_voice_note,
    normalize_jid,
)
from whatsapp.listener import WhatsAppVoiceNoteListener
from whatsapp.models import (
    ConfirmationMode,
    ConfirmationResponse,
    ConfirmationSource,
    ConfirmOption,
    PendingConfirmation,
    ProcessedVoiceNote,
    SelfTextMessage,
    SentMessage,
    StoredVoiceNote,
    WebhookDeliveryResult,
    WhatsAppContact,
)
from whatsapp.storage import (
    VoiceNoteStorage,
    build_audio_filename,
    decode_base64_media,
    extension_for_mimetype,
)
from whatsapp.webhook import WebhookNotifier

logging.getLogger("whatsapp").addHandler(logging.NullHandler())

__all__ = [
    "DEFAULT_AUDIO_DIR",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_TOKEN_DIR",
    "DEFAULT_WEBHOOK_URL",
    "ConfirmOption",
    "ConfirmationCallback",
    "ConfirmationError",
    "ConfirmationManager",
    "ConfirmationMode",
    "ConfirmationResponse",
    "ConfirmationSource",
    "ConfirmationTimeoutError",
    "ErrorCallback",
    "MediaDownloadError",
    "MessageSendError",
    "PendingConfirmation",
    "ProcessedVoiceNote",
    "SelfTextMessage",
    "SentMessage",
    "StoredVoiceNote",
    "TextMessageCallback",
    "VoiceNoteCallback",
    "VoiceNoteStorage",
    "WebhookDeliveryError",
    "WebhookDeliveryResult",
    "WebhookNotifier",
    "WhatsAppClient",
    "WhatsAppConfig",
    "WhatsAppConfigError",
    "WhatsAppContact",
    "WhatsAppError",
    "WhatsAppListenerError",
    "WhatsAppNotConnectedError",
    "WhatsAppVoiceNoteListener",
    "build_audio_filename",
    "decode_base64_media",
    "default_yes_no_options",
    "extension_for_mimetype",
    "extract_message_id",
    "extract_quoted_message_id",
    "extract_self_ids",
    "format_text_confirmation",
    "is_self_message",
    "is_self_voice_note",
    "is_voice_note",
    "normalize_jid",
    "normalize_recipient",
    "parse_poll_response",
    "parse_text_reply",
]
