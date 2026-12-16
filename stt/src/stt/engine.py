"""Main STTEngine orchestrating preprocessing, fluid provider invocation, and Romanization."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from stt.config import STTConfig
from stt.exceptions import (
    PostprocessingError,
    ProviderError,
    ProviderNotConfiguredError,
)
from stt.models import (
    AudioInput,
    AudioPayload,
    Language,
    ProviderTranscript,
    TranscriptionOptions,
    TranscriptionResult,
)
from stt.postprocessing import (
    DefaultTranscriptPostprocessor,
    Romanizer,
    TranscriptPostprocessor,
)
from stt.preprocessing import AudioPreprocessor, DefaultAudioPreprocessor
from stt.providers import (
    AnySTTProvider,
    AsyncCallableSTTProvider,
    AsyncTranscribeFn,
    CallableSTTProvider,
    SyncTranscribeFn,
    is_async_provider,
)


class STTEngine:
    """Provider-agnostic Speech-to-Text engine for Hindi, English, and Hinglish audio.

    The engine decouples audio preprocessing, provider transcription, and Roman-script
    post-processing so implementers can supply or swap any STT backend at construction
    time, runtime, or per call.

    Pipeline:
        ``AudioInput`` -> ``AudioPreprocessor`` -> ``STTProvider`` -> ``TranscriptPostprocessor``
        -> ``TranscriptionResult`` (Roman Hinglish or pure English + calibrated confidence)
    """

    def __init__(
        self,
        provider: AnySTTProvider | None = None,
        *,
        config: STTConfig | None = None,
        preprocessor: AudioPreprocessor | None = None,
        postprocessor: TranscriptPostprocessor | None = None,
        romanizer: Romanizer | None = None,
    ) -> None:
        self._config = config or STTConfig()
        self._provider = provider
        self._preprocessor: AudioPreprocessor = (
            preprocessor or DefaultAudioPreprocessor(self._config.preprocessing)
        )
        self._postprocessor: TranscriptPostprocessor = (
            postprocessor
            or DefaultTranscriptPostprocessor(
                self._config.postprocessing,
                romanizer=romanizer,
            )
        )

    @classmethod
    def from_config(
        cls,
        config: STTConfig,
        *,
        provider: AnySTTProvider | None = None,
        preprocessor: AudioPreprocessor | None = None,
        postprocessor: TranscriptPostprocessor | None = None,
        romanizer: Romanizer | None = None,
    ) -> STTEngine:
        """Create an ``STTEngine`` from an ``STTConfig`` instance."""
        return cls(
            provider=provider,
            config=config,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            romanizer=romanizer,
        )

    @classmethod
    def from_toml(
        cls,
        path: Path | str,
        *,
        provider: AnySTTProvider | None = None,
        preprocessor: AudioPreprocessor | None = None,
        postprocessor: TranscriptPostprocessor | None = None,
        romanizer: Romanizer | None = None,
    ) -> STTEngine:
        """Create an ``STTEngine`` configured from a TOML file (e.g. ``config/stt.toml``)."""
        config = STTConfig.from_toml(path)
        return cls.from_config(
            config,
            provider=provider,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            romanizer=romanizer,
        )

    @classmethod
    def from_callable(
        cls,
        fn: SyncTranscribeFn,
        *,
        name: str | None = None,
        config: STTConfig | None = None,
        preprocessor: AudioPreprocessor | None = None,
        postprocessor: TranscriptPostprocessor | None = None,
        romanizer: Romanizer | None = None,
    ) -> STTEngine:
        """Create an ``STTEngine`` backed by a plain synchronous function."""
        return cls(
            provider=CallableSTTProvider(fn, name=name),
            config=config,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            romanizer=romanizer,
        )

    @classmethod
    def from_async_callable(
        cls,
        fn: AsyncTranscribeFn,
        *,
        name: str | None = None,
        config: STTConfig | None = None,
        preprocessor: AudioPreprocessor | None = None,
        postprocessor: TranscriptPostprocessor | None = None,
        romanizer: Romanizer | None = None,
    ) -> STTEngine:
        """Create an ``STTEngine`` backed by a plain async function."""
        return cls(
            provider=AsyncCallableSTTProvider(fn, name=name),
            config=config,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            romanizer=romanizer,
        )

    @property
    def config(self) -> STTConfig:
        """Return the active ``STTConfig``."""
        return self._config

    @property
    def provider(self) -> AnySTTProvider | None:
        """Return the currently bound STT provider, if any."""
        return self._provider

    def set_provider(self, provider: AnySTTProvider) -> None:
        """Replace the active STT provider in place."""
        self._provider = provider

    def with_provider(self, provider: AnySTTProvider) -> STTEngine:
        """Return a lightweight ``STTEngine`` copy bound to ``provider`` without mutating self."""
        return STTEngine(
            provider=provider,
            config=self._config,
            preprocessor=self._preprocessor,
            postprocessor=self._postprocessor,
        )

    def _resolve_provider(self, override: AnySTTProvider | None) -> AnySTTProvider:
        active = override if override is not None else self._provider
        if active is None:
            raise ProviderNotConfiguredError(
                "No STT provider configured. Pass a provider to STTEngine(...), "
                "call set_provider(...), or pass provider=... to transcribe()."
            )
        return active

    def _resolve_options(
        self, options: TranscriptionOptions | None
    ) -> TranscriptionOptions:
        if options is None:
            return TranscriptionOptions(
                language_hint=self._config.default_language,
                prefer_roman_output=self._config.prefer_roman_output,
                prompt=self._config.default_prompt,
                min_confidence=self._config.postprocessing.min_confidence,
            )

        language_hint = (
            options.language_hint
            if options.language_hint is not Language.AUTO
            else self._config.default_language
        )
        prompt = (
            options.prompt
            if options.prompt is not None
            else self._config.default_prompt
        )
        min_confidence = (
            options.min_confidence
            if options.min_confidence is not None
            else self._config.postprocessing.min_confidence
        )
        return TranscriptionOptions(
            language_hint=language_hint,
            prefer_roman_output=options.prefer_roman_output,
            prompt=prompt,
            include_timestamps=options.include_timestamps,
            min_confidence=min_confidence,
            extra=dict(options.extra),
        )

    def _build_result(
        self,
        *,
        transcript: ProviderTranscript,
        payload: AudioPayload,
        options: TranscriptionOptions,
        provider_name: str,
    ) -> TranscriptionResult:
        try:
            processed = self._postprocessor.process(
                transcript,
                provider_name=provider_name,
                min_confidence=options.min_confidence,
                audio_duration_seconds=payload.duration_seconds,
            )
        except PostprocessingError:
            raise
        except Exception as exc:
            raise PostprocessingError(
                f"Transcript post-processing failed: {exc}"
            ) from exc

        combined_metadata: dict[str, Any] = {}
        if payload.metadata:
            combined_metadata["audio"] = dict(payload.metadata)
        if transcript.metadata:
            combined_metadata["provider"] = dict(transcript.metadata)

        resolved_provider_name = str(
            transcript.metadata.get("selected_provider", provider_name)
        )

        return TranscriptionResult(
            text=processed.text,
            confidence=processed.confidence,
            detected_language=processed.detected_language,
            output_style=processed.output_style,
            raw_text=processed.raw_text,
            was_romanized=processed.was_romanized,
            confidence_source=processed.confidence_source,
            min_confidence=processed.min_confidence,
            provider_name=resolved_provider_name,
            duration_seconds=processed.duration_seconds,
            segments=processed.segments,
            metadata=combined_metadata,
        )

    def transcribe(
        self,
        audio: AudioInput,
        *,
        options: TranscriptionOptions | None = None,
        provider: AnySTTProvider | None = None,
    ) -> TranscriptionResult:
        """Synchronously transcribe ``audio`` into Roman Hinglish or pure English.

        Args:
            audio: Audio path, bytes, binary stream, or ``AudioPayload``.
            options: Optional per-request ``TranscriptionOptions``.
            provider: Optional per-call provider override.

        Returns:
            ``TranscriptionResult`` containing Roman-script text, confidence score,
            detected language, output style, and metadata.

        Raises:
            ProviderNotConfiguredError: If no provider is bound or supplied.
            AudioPreprocessingError: If audio loading or validation fails.
            ProviderError: If the provider is async-only or raises during transcription.
            PostprocessingError: If transcript post-processing fails.
        """
        active_provider = self._resolve_provider(provider)
        if is_async_provider(active_provider):
            raise ProviderError(
                "Async STT provider cannot be called from synchronous transcribe(); "
                "use await engine.atranscribe(...) instead.",
                provider_name=active_provider.name,
            )

        resolved_options = self._resolve_options(options)
        payload = self._preprocessor.process(audio)

        try:
            transcript = active_provider.transcribe(payload, resolved_options)  # type: ignore[union-attr]
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"Transcription failed: {exc}",
                provider_name=active_provider.name,
                cause=exc,
            ) from exc

        if not isinstance(transcript, ProviderTranscript):
            raise ProviderError(
                f"Provider returned {type(transcript).__name__}, expected ProviderTranscript.",
                provider_name=active_provider.name,
            )

        return self._build_result(
            transcript=transcript,
            payload=payload,
            options=resolved_options,
            provider_name=active_provider.name,
        )

    async def atranscribe(
        self,
        audio: AudioInput,
        *,
        options: TranscriptionOptions | None = None,
        provider: AnySTTProvider | None = None,
    ) -> TranscriptionResult:
        """Asynchronously transcribe ``audio`` into Roman Hinglish or pure English.

        Supports both ``AsyncSTTProvider`` (awaited directly) and synchronous
        ``STTProvider`` (executed in a worker thread via ``asyncio.to_thread``).
        """
        active_provider = self._resolve_provider(provider)
        resolved_options = self._resolve_options(options)
        payload = await asyncio.to_thread(self._preprocessor.process, audio)

        try:
            if is_async_provider(active_provider):
                transcript = await active_provider.transcribe(payload, resolved_options)  # type: ignore[misc]
            else:
                transcript = await asyncio.to_thread(
                    active_provider.transcribe,  # type: ignore[arg-type]
                    payload,
                    resolved_options,
                )
        except ProviderError:
            raise
        except Exception as exc:
            raise ProviderError(
                f"Transcription failed: {exc}",
                provider_name=active_provider.name,
                cause=exc,
            ) from exc

        if not isinstance(transcript, ProviderTranscript):
            raise ProviderError(
                f"Provider returned {type(transcript).__name__}, expected ProviderTranscript.",
                provider_name=active_provider.name,
            )

        return self._build_result(
            transcript=transcript,
            payload=payload,
            options=resolved_options,
            provider_name=active_provider.name,
        )
