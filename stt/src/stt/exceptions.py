"""Typed exception hierarchy for the STT library."""

from __future__ import annotations


class STTError(Exception):
    """Base exception for all Speech-to-Text errors."""


class ConfigurationError(STTError):
    """Raised when STT configuration is invalid or cannot be loaded."""


class AudioPreprocessingError(STTError):
    """Raised when audio input cannot be read, validated, or preprocessed."""


class UnsupportedAudioFormatError(AudioPreprocessingError):
    """Raised when audio format is unknown or unsupported for the requested operation."""


class ProviderError(STTError):
    """Raised when an STT provider fails during transcription.

    Attributes:
        provider_name: Optional identifier of the provider that failed.
        cause: Optional underlying exception raised by the provider SDK/client.
    """

    def __init__(
        self,
        message: str,
        *,
        provider_name: str | None = None,
        cause: Exception | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.cause = cause
        prefix = f"[{provider_name}] " if provider_name else ""
        super().__init__(f"{prefix}{message}")


class ProviderNotConfiguredError(ProviderError):
    """Raised when transcription is attempted without a configured STT provider."""


class PostprocessingError(STTError):
    """Raised when transcript post-processing or Romanization fails."""
