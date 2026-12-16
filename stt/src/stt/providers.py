"""Fluid, vendor-agnostic STT provider interfaces, adapters, and composition helpers."""

from __future__ import annotations

import asyncio
import inspect
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from stt.exceptions import ConfigurationError, ProviderError
from stt.models import AudioPayload, ProviderTranscript, TranscriptionOptions


@runtime_checkable
class STTProvider(Protocol):
    """Synchronous Speech-to-Text provider protocol.

    Implementers of this library supply their own concrete provider (e.g., Whisper,
    Sarvam AI, Deepgram, Google Cloud STT, Gemini, Azure Speech, or a custom service)
    by matching this structural interface—inheritance is optional.
    """

    @property
    def name(self) -> str:
        """Human-readable provider identifier (e.g. ``'sarvam'``, ``'whisper-large-v3'``)."""
        ...

    def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        """Transcribe preprocessed audio and return a raw ``ProviderTranscript``."""
        ...


@runtime_checkable
class AsyncSTTProvider(Protocol):
    """Asynchronous Speech-to-Text provider protocol for async backends."""

    @property
    def name(self) -> str:
        """Human-readable provider identifier."""
        ...

    async def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        """Asynchronously transcribe preprocessed audio and return a ``ProviderTranscript``."""
        ...


type AnySTTProvider = STTProvider | AsyncSTTProvider
type SyncTranscribeFn = Callable[
    [AudioPayload, TranscriptionOptions], ProviderTranscript
]
type AsyncTranscribeFn = Callable[
    [AudioPayload, TranscriptionOptions],
    Awaitable[ProviderTranscript],
]


def is_async_provider(provider: AnySTTProvider) -> bool:
    """Return ``True`` if ``provider.transcribe`` is an async coroutine function."""
    transcribe_attr = getattr(provider, "transcribe", None)
    return inspect.iscoroutinefunction(transcribe_attr)


class BaseSTTProvider(ABC):
    """Optional convenience ABC for synchronous ``STTProvider`` implementations."""

    @property
    def name(self) -> str:
        """Default provider name derived from the concrete class name."""
        return self.__class__.__name__

    @abstractmethod
    def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        """Transcribe ``audio`` and return a ``ProviderTranscript``."""


class BaseAsyncSTTProvider(ABC):
    """Optional convenience ABC for asynchronous ``AsyncSTTProvider`` implementations."""

    @property
    def name(self) -> str:
        """Default provider name derived from the concrete class name."""
        return self.__class__.__name__

    @abstractmethod
    async def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        """Asynchronously transcribe ``audio`` and return a ``ProviderTranscript``."""


class CallableSTTProvider:
    """Wrap a plain synchronous callable into an ``STTProvider``."""

    def __init__(self, fn: SyncTranscribeFn, *, name: str | None = None) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable")
        if inspect.iscoroutinefunction(fn):
            raise TypeError(
                "Async callables must be wrapped with AsyncCallableSTTProvider, "
                "not CallableSTTProvider."
            )
        self._fn = fn
        self._name = name or getattr(fn, "__name__", "callable-stt")

    @property
    def name(self) -> str:
        """Return the configured provider name."""
        return self._name

    def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        """Invoke the wrapped transcription function."""
        return self._fn(audio, options)


class AsyncCallableSTTProvider:
    """Wrap an async callable into an ``AsyncSTTProvider``."""

    def __init__(self, fn: AsyncTranscribeFn, *, name: str | None = None) -> None:
        if not callable(fn):
            raise TypeError("fn must be callable")
        self._fn = fn
        self._name = name or getattr(fn, "__name__", "async-callable-stt")

    @property
    def name(self) -> str:
        """Return the configured provider name."""
        return self._name

    async def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        """Await the wrapped async transcription function."""
        return await self._fn(audio, options)


class FallbackSTTProvider:
    """Composite synchronous provider that tries providers in priority order.

    Falls back to the next provider when a provider raises an error or optionally
    returns a transcript whose confidence is below ``min_confidence``.
    """

    def __init__(
        self,
        providers: Sequence[STTProvider],
        *,
        min_confidence: float | None = None,
        name: str | None = None,
    ) -> None:
        if not providers:
            raise ConfigurationError(
                "FallbackSTTProvider requires at least one provider."
            )
        self._providers = tuple(providers)
        self._min_confidence = min_confidence
        self._name = (
            name or "fallback(" + ",".join(p.name for p in self._providers) + ")"
        )

    @property
    def name(self) -> str:
        """Return composite fallback provider identifier."""
        return self._name

    @property
    def providers(self) -> tuple[STTProvider, ...]:
        """Return ordered providers in this fallback chain."""
        return self._providers

    def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        """Try each provider until one succeeds and satisfies ``min_confidence``."""
        errors: list[str] = []
        best_low_conf: ProviderTranscript | None = None
        best_provider_name: str | None = None

        for provider in self._providers:
            try:
                transcript = provider.transcribe(audio, options)
            except Exception as exc:  # noqa: BLE001 - intentional fallback over arbitrary SDK errors
                errors.append(f"{provider.name}: {exc}")
                continue

            if (
                self._min_confidence is not None
                and transcript.confidence is not None
                and transcript.confidence < self._min_confidence
            ):
                if best_low_conf is None or (
                    transcript.confidence > (best_low_conf.confidence or -1.0)
                ):
                    best_low_conf = transcript
                    best_provider_name = provider.name
                errors.append(
                    f"{provider.name}: confidence {transcript.confidence:.3f} "
                    f"< {self._min_confidence:.3f}"
                )
                continue

            meta = dict(transcript.metadata)
            meta["selected_provider"] = provider.name
            if errors:
                meta["fallback_history"] = errors
            return ProviderTranscript(
                text=transcript.text,
                confidence=transcript.confidence,
                language=transcript.language,
                segments=transcript.segments,
                avg_logprob=transcript.avg_logprob,
                duration_seconds=transcript.duration_seconds,
                metadata=meta,
            )

        if best_low_conf is not None:
            meta = dict(best_low_conf.metadata)
            meta["selected_provider"] = best_provider_name
            meta["fallback_history"] = errors
            return ProviderTranscript(
                text=best_low_conf.text,
                confidence=best_low_conf.confidence,
                language=best_low_conf.language,
                segments=best_low_conf.segments,
                avg_logprob=best_low_conf.avg_logprob,
                duration_seconds=best_low_conf.duration_seconds,
                metadata=meta,
            )

        raise ProviderError(
            "All fallback STT providers failed: " + "; ".join(errors),
            provider_name=self.name,
        )


class AsyncFallbackSTTProvider:
    """Composite asynchronous provider supporting both async and sync child providers."""

    def __init__(
        self,
        providers: Sequence[AnySTTProvider],
        *,
        min_confidence: float | None = None,
        name: str | None = None,
    ) -> None:
        if not providers:
            raise ConfigurationError(
                "AsyncFallbackSTTProvider requires at least one provider."
            )
        self._providers = tuple(providers)
        self._min_confidence = min_confidence
        self._name = (
            name or "async-fallback(" + ",".join(p.name for p in self._providers) + ")"
        )

    @property
    def name(self) -> str:
        """Return composite async fallback provider identifier."""
        return self._name

    @property
    def providers(self) -> tuple[AnySTTProvider, ...]:
        """Return ordered providers in this fallback chain."""
        return self._providers

    async def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        """Asynchronously try each provider in order until one succeeds."""
        errors: list[str] = []
        best_low_conf: ProviderTranscript | None = None
        best_provider_name: str | None = None

        for provider in self._providers:
            try:
                if is_async_provider(provider):
                    transcript = await provider.transcribe(audio, options)  # type: ignore[misc]
                else:
                    transcript = await asyncio.to_thread(
                        provider.transcribe, audio, options
                    )  # type: ignore[arg-type]
            except Exception as exc:  # noqa: BLE001 - intentional fallback over arbitrary SDK errors
                errors.append(f"{provider.name}: {exc}")
                continue

            if (
                self._min_confidence is not None
                and transcript.confidence is not None
                and transcript.confidence < self._min_confidence
            ):
                if best_low_conf is None or (
                    transcript.confidence > (best_low_conf.confidence or -1.0)
                ):
                    best_low_conf = transcript
                    best_provider_name = provider.name
                errors.append(
                    f"{provider.name}: confidence {transcript.confidence:.3f} "
                    f"< {self._min_confidence:.3f}"
                )
                continue

            meta = dict(transcript.metadata)
            meta["selected_provider"] = provider.name
            if errors:
                meta["fallback_history"] = errors
            return ProviderTranscript(
                text=transcript.text,
                confidence=transcript.confidence,
                language=transcript.language,
                segments=transcript.segments,
                avg_logprob=transcript.avg_logprob,
                duration_seconds=transcript.duration_seconds,
                metadata=meta,
            )

        if best_low_conf is not None:
            meta = dict(best_low_conf.metadata)
            meta["selected_provider"] = best_provider_name
            meta["fallback_history"] = errors
            return ProviderTranscript(
                text=best_low_conf.text,
                confidence=best_low_conf.confidence,
                language=best_low_conf.language,
                segments=best_low_conf.segments,
                avg_logprob=best_low_conf.avg_logprob,
                duration_seconds=best_low_conf.duration_seconds,
                metadata=meta,
            )

        raise ProviderError(
            "All async fallback STT providers failed: " + "; ".join(errors),
            provider_name=self.name,
        )


class ProviderRegistry:
    """Dynamic registry for registering and resolving STT providers by name.

    Enables implementers to switch providers purely through configuration or runtime
    selection without coupling application code to concrete provider classes.
    """

    def __init__(self) -> None:
        self._instances: dict[str, AnySTTProvider] = {}
        self._factories: dict[str, Callable[..., AnySTTProvider]] = {}

    def register(
        self, name: str, provider: AnySTTProvider, *, replace: bool = True
    ) -> None:
        """Register a concrete provider instance under ``name``."""
        key = _normalize_registry_key(name)
        if not replace and (key in self._instances or key in self._factories):
            raise ConfigurationError(f"STT provider {name!r} is already registered.")
        self._factories.pop(key, None)
        self._instances[key] = provider

    def register_factory(
        self,
        name: str,
        factory: Callable[..., AnySTTProvider],
        *,
        replace: bool = True,
    ) -> None:
        """Register a provider factory callable under ``name``."""
        key = _normalize_registry_key(name)
        if not callable(factory):
            raise TypeError("factory must be callable")
        if not replace and (key in self._instances or key in self._factories):
            raise ConfigurationError(f"STT provider {name!r} is already registered.")
        self._instances.pop(key, None)
        self._factories[key] = factory

    def unregister(self, name: str) -> None:
        """Remove a registered provider or factory if present."""
        key = _normalize_registry_key(name)
        self._instances.pop(key, None)
        self._factories.pop(key, None)

    def get(self, name: str, **kwargs: Any) -> AnySTTProvider:
        """Resolve a provider by ``name``, invoking its factory with ``kwargs`` if applicable."""
        key = _normalize_registry_key(name)
        if key in self._instances:
            if kwargs:
                raise ConfigurationError(
                    f"Provider {name!r} is registered as an instance and does not accept kwargs."
                )
            return self._instances[key]
        if key in self._factories:
            return self._factories[key](**kwargs)
        available = ", ".join(self.list_names()) or "<none>"
        raise ConfigurationError(
            f"Unknown STT provider {name!r}. Registered providers: {available}."
        )

    def list_names(self) -> list[str]:
        """Return sorted names of all registered providers and factories."""
        return sorted(set(self._instances) | set(self._factories))

    def __contains__(self, name: str) -> bool:
        key = name.strip().lower()
        return key in self._instances or key in self._factories


def _normalize_registry_key(name: str) -> str:
    key = name.strip().lower()
    if not key:
        raise ConfigurationError("Provider name cannot be empty.")
    return key
