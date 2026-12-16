"""Tests for fluid provider abstractions, fallback chains, and ProviderRegistry."""

from __future__ import annotations

import asyncio

import pytest
from stt.exceptions import ConfigurationError, ProviderError
from stt.models import (
    AudioFormat,
    AudioPayload,
    ProviderTranscript,
    TranscriptionOptions,
)
from stt.providers import (
    AsyncCallableSTTProvider,
    AsyncFallbackSTTProvider,
    AsyncSTTProvider,
    BaseAsyncSTTProvider,
    BaseSTTProvider,
    CallableSTTProvider,
    FallbackSTTProvider,
    ProviderRegistry,
    STTProvider,
)


class _DuckTypedSyncProvider:
    """Matches STTProvider structurally without inheriting from BaseSTTProvider."""

    @property
    def name(self) -> str:
        return "duck-sync"

    def transcribe(
        self, audio: AudioPayload, options: TranscriptionOptions
    ) -> ProviderTranscript:
        return ProviderTranscript(text="hello from duck", confidence=0.9)


class _DuckTypedAsyncProvider:
    @property
    def name(self) -> str:
        return "duck-async"

    async def transcribe(
        self, audio: AudioPayload, options: TranscriptionOptions
    ) -> ProviderTranscript:
        return ProviderTranscript(text="namaste async", confidence=0.95)


class _SubclassProvider(BaseSTTProvider):
    def transcribe(
        self, audio: AudioPayload, options: TranscriptionOptions
    ) -> ProviderTranscript:
        return ProviderTranscript(text="from subclass", confidence=0.8)


class _SubclassAsyncProvider(BaseAsyncSTTProvider):
    async def transcribe(
        self, audio: AudioPayload, options: TranscriptionOptions
    ) -> ProviderTranscript:
        return ProviderTranscript(text="from async subclass", confidence=0.85)


def test_structural_and_subclass_protocol_conformance() -> None:
    assert isinstance(_DuckTypedSyncProvider(), STTProvider)
    assert isinstance(_SubclassProvider(), STTProvider)
    assert isinstance(_DuckTypedAsyncProvider(), AsyncSTTProvider)
    assert isinstance(_SubclassAsyncProvider(), AsyncSTTProvider)
    assert _SubclassProvider().name == "_SubclassProvider"


def test_callable_provider_adapters() -> None:
    payload = AudioPayload(data=b"1234", audio_format=AudioFormat.PCM)
    options = TranscriptionOptions()

    sync_provider = CallableSTTProvider(
        lambda audio, opts: ProviderTranscript(
            text=f"len={audio.size_bytes}", confidence=0.9
        ),
        name="lambda-stt",
    )
    assert sync_provider.name == "lambda-stt"
    assert sync_provider.transcribe(payload, options).text == "len=4"

    async def _async_fn(
        audio: AudioPayload, opts: TranscriptionOptions
    ) -> ProviderTranscript:
        return ProviderTranscript(text="async-ok", confidence=0.92)

    with pytest.raises(TypeError, match="AsyncCallableSTTProvider"):
        CallableSTTProvider(_async_fn)  # type: ignore[arg-type]

    async_provider = AsyncCallableSTTProvider(_async_fn, name="async-fn")
    res = asyncio.run(async_provider.transcribe(payload, options))
    assert res.text == "async-ok"


def test_fallback_provider_recovers_from_error_and_low_confidence() -> None:
    payload = AudioPayload(data=b"audio", audio_format=AudioFormat.PCM)
    options = TranscriptionOptions()

    failing = CallableSTTProvider(
        lambda a, o: (_ for _ in ()).throw(RuntimeError("network timeout")),
        name="primary-down",
    )
    low_conf = CallableSTTProvider(
        lambda a, o: ProviderTranscript(text="unclear", confidence=0.35),
        name="secondary-low",
    )
    healthy = CallableSTTProvider(
        lambda a, o: ProviderTranscript(text="clear transcript", confidence=0.93),
        name="tertiary-ok",
    )

    fallback = FallbackSTTProvider([failing, low_conf, healthy], min_confidence=0.7)
    transcript = fallback.transcribe(payload, options)

    assert transcript.text == "clear transcript"
    assert transcript.confidence == pytest.approx(0.93)
    assert transcript.metadata["selected_provider"] == "tertiary-ok"
    assert len(transcript.metadata["fallback_history"]) == 2


def test_fallback_provider_returns_best_low_conf_or_raises_if_all_fail() -> None:
    payload = AudioPayload(data=b"audio", audio_format=AudioFormat.PCM)
    options = TranscriptionOptions()

    p1 = CallableSTTProvider(
        lambda a, o: ProviderTranscript(text="low1", confidence=0.3), name="p1"
    )
    p2 = CallableSTTProvider(
        lambda a, o: ProviderTranscript(text="low2", confidence=0.5), name="p2"
    )
    res = FallbackSTTProvider([p1, p2], min_confidence=0.8).transcribe(payload, options)
    assert res.text == "low2"
    assert res.metadata["selected_provider"] == "p2"

    err1 = CallableSTTProvider(
        lambda a, o: (_ for _ in ()).throw(RuntimeError("boom")),
        name="err1",
    )
    with pytest.raises(ProviderError, match="All fallback STT providers failed"):
        FallbackSTTProvider([err1]).transcribe(payload, options)


def test_async_fallback_provider_supports_mixed_sync_and_async() -> None:
    payload = AudioPayload(data=b"audio", audio_format=AudioFormat.PCM)
    options = TranscriptionOptions()

    async def failing_async(
        a: AudioPayload, o: TranscriptionOptions
    ) -> ProviderTranscript:
        raise RuntimeError("rate limited")

    sync_backup = CallableSTTProvider(
        lambda a, o: ProviderTranscript(text="backup worked", confidence=0.88),
        name="sync-backup",
    )

    chain = AsyncFallbackSTTProvider(
        [AsyncCallableSTTProvider(failing_async, name="async-primary"), sync_backup]
    )
    res = asyncio.run(chain.transcribe(payload, options))
    assert res.text == "backup worked"
    assert res.metadata["selected_provider"] == "sync-backup"


def test_provider_registry_register_resolve_and_factories() -> None:
    registry = ProviderRegistry()
    duck = _DuckTypedSyncProvider()
    registry.register("Primary", duck)
    assert "primary" in registry
    assert registry.get("PRIMARY") is duck

    registry.register_factory(
        "whisper",
        lambda model="large-v3": CallableSTTProvider(
            lambda a, o: ProviderTranscript(text=model, confidence=0.9),
            name=f"whisper-{model}",
        ),
    )
    resolved = registry.get("whisper", model="turbo")
    assert resolved.name == "whisper-turbo"
    assert registry.list_names() == ["primary", "whisper"]

    with pytest.raises(ConfigurationError, match="already registered"):
        registry.register("primary", duck, replace=False)

    with pytest.raises(ConfigurationError, match="Unknown STT provider"):
        registry.get("nonexistent")

    registry.unregister("primary")
    assert "primary" not in registry
