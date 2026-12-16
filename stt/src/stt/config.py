"""Configuration dataclasses and TOML loader for the STT library."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stt.exceptions import ConfigurationError
from stt.models import Language, validate_confidence


@dataclass(frozen=True, slots=True)
class PreprocessingConfig:
    """Audio preprocessing settings.

    Attributes:
        target_sample_rate: Target sample rate in Hz for uncompressed WAV/PCM audio.
            Set to ``None`` to preserve original sample rate.
        convert_to_mono: Downmix multi-channel WAV/PCM audio to mono.
        normalize_audio: Normalize peak amplitude of WAV/PCM audio.
        target_peak: Target peak amplitude ratio in ``(0.0, 1.0]`` when normalizing.
        trim_silence: Trim leading and trailing silence on WAV/PCM audio.
        silence_threshold: Normalized amplitude threshold in ``[0.0, 1.0]`` below which
            samples are treated as silence.
        silence_padding_ms: Milliseconds of audio to preserve around trimmed edges.
        max_file_size_bytes: Maximum accepted audio payload size in bytes.
        max_duration_seconds: Optional maximum duration allowed in seconds.
        min_duration_seconds: Optional minimum duration allowed in seconds.
    """

    target_sample_rate: int | None = 16_000
    convert_to_mono: bool = True
    normalize_audio: bool = True
    target_peak: float = 0.9
    trim_silence: bool = False
    silence_threshold: float = 0.015
    silence_padding_ms: int = 100
    max_file_size_bytes: int = 25 * 1024 * 1024  # 25 MiB
    max_duration_seconds: float | None = 300.0
    min_duration_seconds: float | None = 0.0

    def __post_init__(self) -> None:
        if self.target_sample_rate is not None and self.target_sample_rate <= 0:
            raise ConfigurationError(
                f"target_sample_rate must be positive, got {self.target_sample_rate}"
            )
        if not 0.0 < self.target_peak <= 1.0:
            raise ConfigurationError(
                f"target_peak must be in (0.0, 1.0], got {self.target_peak}"
            )
        if not 0.0 <= self.silence_threshold <= 1.0:
            raise ConfigurationError(
                f"silence_threshold must be in [0.0, 1.0], got {self.silence_threshold}"
            )
        if self.silence_padding_ms < 0:
            raise ConfigurationError(
                f"silence_padding_ms must be non-negative, got {self.silence_padding_ms}"
            )
        if self.max_file_size_bytes <= 0:
            raise ConfigurationError(
                f"max_file_size_bytes must be positive, got {self.max_file_size_bytes}"
            )
        if self.max_duration_seconds is not None and self.max_duration_seconds <= 0:
            raise ConfigurationError(
                f"max_duration_seconds must be positive, got {self.max_duration_seconds}"
            )
        if self.min_duration_seconds is not None and self.min_duration_seconds < 0:
            raise ConfigurationError(
                f"min_duration_seconds must be non-negative, got {self.min_duration_seconds}"
            )
        if (
            self.min_duration_seconds is not None
            and self.max_duration_seconds is not None
            and self.min_duration_seconds > self.max_duration_seconds
        ):
            raise ConfigurationError(
                "min_duration_seconds cannot exceed max_duration_seconds"
            )


@dataclass(frozen=True, slots=True)
class PostprocessingConfig:
    """Transcript post-processing and Romanization settings.

    Attributes:
        romanize_devanagari: Automatically transliterate Devanagari script to Roman Hinglish.
        strip_non_roman_diacritics: Fold Latin diacritics (e.g. ``ā -> a``) to plain ASCII Roman.
        normalize_whitespace: Collapse repeated whitespace and trim leading/trailing spaces.
        normalize_punctuation: Normalize Devanagari danda (``।``) and spacing around punctuation.
        default_confidence: Fallback confidence when a provider supplies neither confidence,
            segment/word scores, nor log-probabilities for non-empty text.
        min_confidence: Threshold used to populate ``TranscriptionResult.is_confident``.
        extra_hinglish_markers: Additional lowercase Roman Hindi words recognized as Hinglish.
    """

    romanize_devanagari: bool = True
    strip_non_roman_diacritics: bool = True
    normalize_whitespace: bool = True
    normalize_punctuation: bool = True
    default_confidence: float = 0.0
    min_confidence: float = 0.6
    extra_hinglish_markers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        try:
            validate_confidence(
                self.default_confidence, field_name="default_confidence"
            )
            validate_confidence(self.min_confidence, field_name="min_confidence")
        except ValueError as exc:
            raise ConfigurationError(str(exc)) from exc
        if not isinstance(self.extra_hinglish_markers, tuple):
            object.__setattr__(
                self,
                "extra_hinglish_markers",
                tuple(
                    word.strip().lower()
                    for word in self.extra_hinglish_markers
                    if word.strip()
                ),
            )


@dataclass(frozen=True, slots=True)
class STTConfig:
    """Top-level configuration for ``STTEngine``.

    Compatible with standalone Python construction as well as ``config/stt.toml``.
    """

    default_language: Language = Language.AUTO
    prefer_roman_output: bool = True
    default_prompt: str | None = None
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    postprocessing: PostprocessingConfig = field(default_factory=PostprocessingConfig)
    provider_settings: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.default_language, Language):
            object.__setattr__(
                self,
                "default_language",
                Language.from_code(self.default_language),
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> STTConfig:
        """Build an ``STTConfig`` from a nested mapping (e.g. parsed TOML/JSON).

        Accepts either top-level keys directly or keys nested under an ``[stt]`` table.
        """
        root = data.get("stt", data) if isinstance(data.get("stt"), dict) else data
        try:
            pre_raw = dict(root.get("preprocessing", {}))
            post_raw = dict(root.get("postprocessing", {}))
            if "extra_hinglish_markers" in post_raw and isinstance(
                post_raw["extra_hinglish_markers"], list
            ):
                post_raw["extra_hinglish_markers"] = tuple(
                    post_raw["extra_hinglish_markers"]
                )

            preprocessing = PreprocessingConfig(**pre_raw)
            postprocessing = PostprocessingConfig(**post_raw)

            return cls(
                default_language=Language.from_code(
                    root.get("default_language", Language.AUTO)
                ),
                prefer_roman_output=bool(root.get("prefer_roman_output", True)),
                default_prompt=root.get("default_prompt"),
                preprocessing=preprocessing,
                postprocessing=postprocessing,
                provider_settings=dict(
                    root.get("provider", root.get("provider_settings", {}))
                ),
            )
        except ConfigurationError:
            raise
        except (TypeError, ValueError) as exc:
            raise ConfigurationError(f"Invalid STT configuration: {exc}") from exc

    @classmethod
    def from_toml(cls, path: Path | str) -> STTConfig:
        """Load an ``STTConfig`` from a TOML file (such as ``config/stt.toml``)."""
        config_path = Path(path)
        if not config_path.is_file():
            raise ConfigurationError(f"STT config file not found: {config_path}")
        try:
            with config_path.open("rb") as fh:
                parsed = tomllib.load(fh)
        except tomllib.TOMLDecodeError as exc:
            raise ConfigurationError(f"Malformed TOML in {config_path}: {exc}") from exc
        return cls.from_dict(parsed)
