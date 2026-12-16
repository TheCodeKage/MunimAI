"""Core data models and enums for the STT library."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, BinaryIO


class Language(StrEnum):
    """Supported spoken/detected language categories for Hindi, English, and Hinglish."""

    AUTO = "auto"
    ENGLISH = "en"
    HINDI = "hi"
    HINGLISH = "hi-en"
    UNKNOWN = "unknown"

    @classmethod
    def from_code(cls, value: Language | str | None) -> Language:
        """Normalize a BCP-47 tag or human-readable language string to a ``Language``.

        Args:
            value: Language enum, BCP-47 code (e.g. ``"en-IN"``, ``"hi-Latn"``),
                or common label (e.g. ``"hinglish"``, ``"hindi"``).

        Returns:
            Normalized ``Language`` enum value.
        """
        if value is None:
            return cls.UNKNOWN
        if isinstance(value, cls):
            return value

        normalized = value.strip().lower().replace("_", "-")
        if not normalized:
            return cls.UNKNOWN

        if normalized in {"auto", "detect", "multilingual"}:
            return cls.AUTO
        if normalized in {"hi-en", "en-hi", "hinglish", "hi-latn", "hi-latn-in"}:
            return cls.HINGLISH
        if normalized in {"en", "eng", "english"} or normalized.startswith("en-"):
            return cls.ENGLISH
        if normalized in {"hi", "hin", "hindi"} or normalized.startswith("hi-"):
            return cls.HINDI
        return cls.UNKNOWN


class OutputStyle(StrEnum):
    """Script/language style of the returned Roman-script transcript."""

    PURE_ENGLISH = "pure_english"
    HINGLISH = "hinglish"


class ConfidenceSource(StrEnum):
    """Indicates how the final confidence score on ``TranscriptionResult`` was derived."""

    PROVIDER = "provider"
    SEGMENTS = "segments"
    WORDS = "words"
    LOGPROB = "logprob"
    DEFAULT = "default"
    EMPTY = "empty"


class AudioFormat(StrEnum):
    """Recognized audio container / encoding formats."""

    WAV = "wav"
    PCM = "pcm"
    OGG = "ogg"
    OPUS = "opus"
    MP3 = "mp3"
    M4A = "m4a"
    FLAC = "flac"
    WEBM = "webm"
    UNKNOWN = "unknown"

    @property
    def mime_type(self) -> str:
        """Return the canonical MIME type for this audio format."""
        return _FORMAT_TO_MIME[self]

    @classmethod
    def from_extension(cls, extension: str) -> AudioFormat:
        """Resolve an ``AudioFormat`` from a file extension (with or without leading dot)."""
        ext = extension.strip().lower().lstrip(".")
        mapping = {
            "wav": cls.WAV,
            "wave": cls.WAV,
            "pcm": cls.PCM,
            "raw": cls.PCM,
            "ogg": cls.OGG,
            "oga": cls.OGG,
            "opus": cls.OPUS,
            "mp3": cls.MP3,
            "m4a": cls.M4A,
            "mp4": cls.M4A,
            "aac": cls.M4A,
            "flac": cls.FLAC,
            "webm": cls.WEBM,
        }
        return mapping.get(ext, cls.UNKNOWN)

    @classmethod
    def from_mime_type(cls, mime_type: str) -> AudioFormat:
        """Resolve an ``AudioFormat`` from a MIME type string."""
        cleaned = mime_type.split(";", maxsplit=1)[0].strip().lower()
        mapping = {
            "audio/wav": cls.WAV,
            "audio/x-wav": cls.WAV,
            "audio/wave": cls.WAV,
            "audio/vnd.wave": cls.WAV,
            "audio/pcm": cls.PCM,
            "audio/l16": cls.PCM,
            "audio/ogg": cls.OGG,
            "application/ogg": cls.OGG,
            "audio/opus": cls.OPUS,
            "audio/mpeg": cls.MP3,
            "audio/mp3": cls.MP3,
            "audio/mp4": cls.M4A,
            "audio/m4a": cls.M4A,
            "audio/x-m4a": cls.M4A,
            "audio/aac": cls.M4A,
            "audio/flac": cls.FLAC,
            "audio/x-flac": cls.FLAC,
            "audio/webm": cls.WEBM,
        }
        return mapping.get(cleaned, cls.UNKNOWN)


_FORMAT_TO_MIME: dict[AudioFormat, str] = {
    AudioFormat.WAV: "audio/wav",
    AudioFormat.PCM: "audio/pcm",
    AudioFormat.OGG: "audio/ogg",
    AudioFormat.OPUS: "audio/opus",
    AudioFormat.MP3: "audio/mpeg",
    AudioFormat.M4A: "audio/mp4",
    AudioFormat.FLAC: "audio/flac",
    AudioFormat.WEBM: "audio/webm",
    AudioFormat.UNKNOWN: "application/octet-stream",
}


def validate_confidence(value: float, *, field_name: str = "confidence") -> float:
    """Validate that a confidence score is finite and within ``[0.0, 1.0]``.

    Args:
        value: Confidence value to validate.
        field_name: Field name used in error messages.

    Returns:
        Validated float value.

    Raises:
        ValueError: If ``value`` is NaN, infinite, or outside ``[0.0, 1.0]``.
    """
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(
            f"{field_name} must be a numeric value, got {type(value).__name__}"
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if not 0.0 <= numeric <= 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0, got {numeric}")
    return numeric


@dataclass(frozen=True, slots=True)
class AudioPayload:
    """Normalized container holding audio bytes and metadata passed to providers.

    Attributes:
        data: Raw audio bytes (container or PCM frames).
        audio_format: Detected or declared ``AudioFormat``.
        sample_rate: Sample rate in Hz when known (e.g. ``16000``).
        channels: Number of audio channels when known (``1`` for mono, ``2`` for stereo).
        sample_width: Bytes per sample for PCM/WAV audio (e.g. ``2`` for 16-bit PCM).
        duration_seconds: Audio duration in seconds when known.
        filename: Optional original filename hint (helpful for multipart uploads).
        mime_type: Optional explicit MIME type override; defaults to format's MIME type.
        metadata: Arbitrary metadata attached during loading or preprocessing.
    """

    data: bytes
    audio_format: AudioFormat = AudioFormat.UNKNOWN
    sample_rate: int | None = None
    channels: int | None = None
    sample_width: int | None = None
    duration_seconds: float | None = None
    filename: str | None = None
    mime_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.data, (bytes, bytearray)):
            raise TypeError(
                f"AudioPayload.data must be bytes, got {type(self.data).__name__}"
            )
        if isinstance(self.data, bytearray):
            object.__setattr__(self, "data", bytes(self.data))
        if self.sample_rate is not None and self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {self.sample_rate}")
        if self.channels is not None and self.channels <= 0:
            raise ValueError(f"channels must be positive, got {self.channels}")
        if self.sample_width is not None and self.sample_width not in (1, 2, 3, 4):
            raise ValueError(
                f"sample_width must be 1, 2, 3, or 4 bytes, got {self.sample_width}"
            )
        if self.duration_seconds is not None and self.duration_seconds < 0:
            raise ValueError(
                f"duration_seconds must be non-negative, got {self.duration_seconds}"
            )

    @property
    def size_bytes(self) -> int:
        """Return size of the audio payload in bytes."""
        return len(self.data)

    @property
    def resolved_mime_type(self) -> str:
        """Return explicit ``mime_type`` if set, otherwise infer from ``audio_format``."""
        return self.mime_type or self.audio_format.mime_type


AudioInput = AudioPayload | bytes | bytearray | Path | str | BinaryIO


@dataclass(frozen=True, slots=True)
class WordTiming:
    """Word-level timing and confidence returned by a provider."""

    word: str
    start_seconds: float | None = None
    end_seconds: float | None = None
    confidence: float | None = None

    def __post_init__(self) -> None:
        if self.confidence is not None:
            object.__setattr__(
                self,
                "confidence",
                validate_confidence(
                    self.confidence, field_name="WordTiming.confidence"
                ),
            )


@dataclass(frozen=True, slots=True)
class TranscriptSegment:
    """Segment-level transcript with optional timestamps, words, and confidence."""

    text: str
    start_seconds: float | None = None
    end_seconds: float | None = None
    confidence: float | None = None
    avg_logprob: float | None = None
    words: tuple[WordTiming, ...] = ()

    def __post_init__(self) -> None:
        if self.confidence is not None:
            object.__setattr__(
                self,
                "confidence",
                validate_confidence(
                    self.confidence, field_name="TranscriptSegment.confidence"
                ),
            )

    @property
    def duration_seconds(self) -> float | None:
        """Return segment duration when both start and end timestamps are available."""
        if self.start_seconds is None or self.end_seconds is None:
            return None
        return max(0.0, self.end_seconds - self.start_seconds)


@dataclass(frozen=True, slots=True)
class TranscriptionOptions:
    """Per-request transcription preferences forwarded to the provider and pipeline.

    Attributes:
        language_hint: Expected spoken language (defaults to ``Language.AUTO`` for
            automatic Hindi/English/Hinglish handling).
        prefer_roman_output: Hint instructing providers that support script selection
            to return Roman script directly when available.
        prompt: Optional domain vocabulary / context prompt (e.g., accounting terms,
            customer names) for providers that support prompting.
        include_timestamps: Request segment/word timestamps if the provider supports them.
        min_confidence: Minimum confidence threshold used to evaluate ``is_confident``.
            When ``None``, the engine's configured threshold is used.
        extra: Provider-specific keyword arguments or flags.
    """

    language_hint: Language = Language.AUTO
    prefer_roman_output: bool = True
    prompt: str | None = None
    include_timestamps: bool = False
    min_confidence: float | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.language_hint, Language):
            object.__setattr__(
                self, "language_hint", Language.from_code(self.language_hint)
            )
        if self.min_confidence is not None:
            object.__setattr__(
                self,
                "min_confidence",
                validate_confidence(self.min_confidence, field_name="min_confidence"),
            )


@dataclass(frozen=True, slots=True)
class ProviderTranscript:
    """Raw transcription payload returned by an ``STTProvider`` implementation.

    Providers return this lightweight, vendor-neutral structure; the ``STTEngine``
    then performs Romanization, script normalization, language classification,
    and confidence calibration to build the final ``TranscriptionResult``.
    """

    text: str
    confidence: float | None = None
    language: Language | str | None = None
    segments: tuple[TranscriptSegment, ...] = ()
    avg_logprob: float | None = None
    duration_seconds: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.confidence is not None:
            object.__setattr__(
                self,
                "confidence",
                validate_confidence(
                    self.confidence, field_name="ProviderTranscript.confidence"
                ),
            )
        if not isinstance(self.segments, tuple):
            object.__setattr__(self, "segments", tuple(self.segments))


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    """Final Roman-script transcription result produced by ``STTEngine``.

    Attributes:
        text: Cleaned Roman-script transcript (pure English or Romanized Hinglish).
        confidence: Calibrated confidence score in ``[0.0, 1.0]``.
        detected_language: Detected spoken language (``ENGLISH``, ``HINDI``, ``HINGLISH``,
            or ``UNKNOWN``).
        output_style: ``OutputStyle.PURE_ENGLISH`` or ``OutputStyle.HINGLISH``.
        raw_text: Unmodified transcript returned by the underlying STT provider.
        was_romanized: ``True`` if non-Latin (e.g. Devanagari) text was transliterated.
        confidence_source: How ``confidence`` was derived.
        min_confidence: Threshold used for ``is_confident``.
        provider_name: Name of the provider that produced the transcript.
        duration_seconds: Audio duration in seconds when known.
        segments: Romanized segment-level transcripts when available.
        metadata: Combined provider and pipeline metadata.
    """

    text: str
    confidence: float
    detected_language: Language
    output_style: OutputStyle
    raw_text: str
    was_romanized: bool = False
    confidence_source: ConfidenceSource = ConfidenceSource.PROVIDER
    min_confidence: float = 0.6
    provider_name: str = "unknown"
    duration_seconds: float | None = None
    segments: tuple[TranscriptSegment, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "confidence",
            validate_confidence(
                self.confidence, field_name="TranscriptionResult.confidence"
            ),
        )
        object.__setattr__(
            self,
            "min_confidence",
            validate_confidence(self.min_confidence, field_name="min_confidence"),
        )

    @property
    def is_empty(self) -> bool:
        """Return ``True`` if the final transcript contains no text."""
        return not self.text.strip()

    @property
    def is_confident(self) -> bool:
        """Return ``True`` if the transcript is non-empty and meets ``min_confidence``."""
        return not self.is_empty and self.confidence >= self.min_confidence
