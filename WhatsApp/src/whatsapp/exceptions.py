"""Custom exceptions for the MunimAI WhatsApp library."""

from __future__ import annotations


class WhatsAppError(Exception):
    """Base exception for all MunimAI WhatsApp library errors."""


# Backwards-compatible alias
WhatsAppListenerError = WhatsAppError


class WhatsAppConfigError(WhatsAppError):
    """Raised when configuration is invalid or incomplete."""


class WhatsAppNotConnectedError(WhatsAppError):
    """Raised when an operation requires an active connected WhatsApp session."""


class MediaDownloadError(WhatsAppError):
    """Raised when a WhatsApp voice note cannot be downloaded or saved."""


class MessageSendError(WhatsAppError):
    """Raised when sending a WhatsApp message or poll fails."""


class ConfirmationError(WhatsAppError):
    """Base exception for confirmation workflow failures."""


class ConfirmationTimeoutError(ConfirmationError):
    """Raised when a pending confirmation expires without a user response."""


class WebhookDeliveryError(WhatsAppError):
    """Raised when notifying an optional webhook URL fails."""

    def __init__(
        self,
        message: str,
        *,
        url: str,
        status_code: int | None = None,
        attempts: int = 0,
    ) -> None:
        super().__init__(message)
        self.url = url
        self.status_code = status_code
        self.attempts = attempts
