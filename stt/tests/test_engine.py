"""End-to-end tests for STTEngine, fluid provider swapping, and TOML configuration."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from stt import (
    AudioPayload,
    CallableSTTProvider,
    ConfidenceSource,
    Language,
    OutputStyle,
    ProviderError,
    ProviderNotConfiguredError,
    ProviderTranscript,
    STTConfig,
    STTEngine,
    TranscriptionOptions,
)


class _CapturingProvider:
    def __init__(
        self, transcript: ProviderTranscript, *, name: str = "capturing"
    ) -> None:
        self._name = name
        self._transcript = transcript
        self.last_audio: AudioPayload | None = None
        self.last_options: TranscriptionOptions | None = None

    @property
    def name(self) -> str:
        return self._name

    def transcribe(
        self, audio: AudioPayload, options: TranscriptionOptions
    ) -> ProviderTranscript:
        self.last_audio = audio
        self.last_options = options
        return self._transcript


def test_engine_transcribes_hindi_devanagari_to_roman_hinglish(
    sample_wav_bytes: bytes,
) -> None:
    provider = _CapturingProvider(
        ProviderTranscript(
            text="रमेश को ५०० रुपये दे दिए।",
            confidence=0.92,
            language="hi-IN",
        ),
        name="mock-sarvam",
    )
    engine = STTEngine(provider=provider)
    result = engine.transcribe(sample_wav_bytes)

    assert result.text == "ramesh ko 500 rupaye de diye."
    assert result.raw_text == "रमेश को ५०० रुपये दे दिए।"
    assert result.confidence == pytest.approx(0.92)
    assert result.confidence_source is ConfidenceSource.PROVIDER
    assert result.detected_language is Language.HINDI
    assert result.output_style is OutputStyle.HINGLISH
    assert result.was_romanized is True
    assert result.is_confident is True
    assert result.provider_name == "mock-sarvam"
    assert result.duration_seconds == pytest.approx(0.25, abs=0.01)


def test_engine_transcribes_pure_english(sample_wav_bytes: bytes) -> None:
    provider = _CapturingProvider(
        ProviderTranscript(
            text="Add 1200 rupees to Verma Hardware ledger.",
            confidence=0.96,
            language="en-IN",
        ),
        name="mock-deepgram",
    )
    engine = STTEngine(provider=provider)
    result = engine.transcribe(sample_wav_bytes)

    assert result.text == "Add 1200 rupees to Verma Hardware ledger."
    assert result.confidence == pytest.approx(0.96)
    assert result.detected_language is Language.ENGLISH
    assert result.output_style is OutputStyle.PURE_ENGLISH
    assert result.was_romanized is False
    assert result.is_confident is True


def test_engine_transcribes_mixed_hinglish_and_flags_low_confidence(
    sample_ogg_opus_bytes: bytes,
) -> None:
    provider = _CapturingProvider(
        ProviderTranscript(
            text="Ramesh को 500 rupees का bill भेज दो",
            confidence=0.42,
            language="hi-en",
        ),
        name="mock-whisper",
    )
    engine = STTEngine(provider=provider)
    result = engine.transcribe(
        sample_ogg_opus_bytes,
        options=TranscriptionOptions(min_confidence=0.7),
    )

    assert result.text == "Ramesh ko 500 rupees ka bill bhej do"
    assert result.detected_language is Language.HINGLISH
    assert result.output_style is OutputStyle.HINGLISH
    assert result.confidence == pytest.approx(0.42)
    assert result.is_confident is False


def test_engine_supports_fluid_provider_swapping_and_per_call_override(
    sample_wav_bytes: bytes,
) -> None:
    p1 = CallableSTTProvider(
        lambda a, o: ProviderTranscript(
            text="first provider", confidence=0.85, language="en"
        ),
        name="provider-one",
    )
    p2 = CallableSTTProvider(
        lambda a, o: ProviderTranscript(
            text="dusra provider hai", confidence=0.9, language="hi-en"
        ),
        name="provider-two",
    )
    p3 = CallableSTTProvider(
        lambda a, o: ProviderTranscript(
            text="override result", confidence=0.99, language="en"
        ),
        name="provider-three",
    )

    # Engine can start without a provider and accept one per call or later via set_provider
    unbound = STTEngine()
    with pytest.raises(ProviderNotConfiguredError):
        unbound.transcribe(sample_wav_bytes)

    override_res = unbound.transcribe(sample_wav_bytes, provider=p3)
    assert override_res.text == "override result"
    assert override_res.provider_name == "provider-three"

    # Bind p1, create immutable copy with p2, and mutate via set_provider
    unbound.set_provider(p1)
    alt_engine = unbound.with_provider(p2)

    assert unbound.transcribe(sample_wav_bytes).provider_name == "provider-one"
    alt_res = alt_engine.transcribe(sample_wav_bytes)
    assert alt_res.provider_name == "provider-two"
    assert alt_res.output_style is OutputStyle.HINGLISH


def test_engine_async_transcribe_with_async_and_sync_providers(
    sample_wav_bytes: bytes,
) -> None:
    async def async_backend(
        audio: AudioPayload, options: TranscriptionOptions
    ) -> ProviderTranscript:
        return ProviderTranscript(
            text="कल का हिसाब दिखाइए",
            confidence=0.89,
            language="hi",
        )

    async_engine = STTEngine.from_async_callable(async_backend, name="async-gemini")
    # Calling sync transcribe on async-only provider raises clear ProviderError
    with pytest.raises(ProviderError, match="atranscribe"):
        async_engine.transcribe(sample_wav_bytes)

    async_res = asyncio.run(async_engine.atranscribe(sample_wav_bytes))
    assert async_res.text == "kal ka hisab dikhaiye"
    assert async_res.output_style is OutputStyle.HINGLISH
    assert async_res.confidence == pytest.approx(0.89)

    # Sync provider also works cleanly via atranscribe
    sync_engine = STTEngine.from_callable(
        lambda a, o: ProviderTranscript(
            text="Payment received.", confidence=0.97, language="en"
        ),
        name="sync-local",
    )
    sync_via_async = asyncio.run(sync_engine.atranscribe(sample_wav_bytes))
    assert sync_via_async.text == "Payment received."
    assert sync_via_async.output_style is OutputStyle.PURE_ENGLISH


def test_engine_custom_romanizer_injection(sample_wav_bytes: bytes) -> None:
    class _UpperRomanizer:
        def romanize(self, text: str) -> str:
            return "CUSTOM ROMANIZED HINGLISH"

    engine = STTEngine.from_callable(
        lambda a, o: ProviderTranscript(text="नमस्ते", confidence=0.95, language="hi"),
        romanizer=_UpperRomanizer(),
    )
    res = engine.transcribe(sample_wav_bytes)
    assert res.text == "CUSTOM ROMANIZED HINGLISH"
    assert res.was_romanized is True


def test_engine_loads_from_toml_config(tmp_path: Path, sample_wav_bytes: bytes) -> None:
    toml_file = tmp_path / "stt.toml"
    toml_file.write_text(
        """
[stt]
default_language = "hi-en"
prefer_roman_output = true
default_prompt = "MunimAI ledger terms: khata, udhaar, jama"

[stt.preprocessing]
target_sample_rate = 16000
convert_to_mono = true
normalize_audio = true

[stt.postprocessing]
min_confidence = 0.75
extra_hinglish_markers = ["munimji", "parchi"]
""".strip(),
        encoding="utf-8",
    )

    provider = _CapturingProvider(
        ProviderTranscript(text="munimji parchi print", confidence=0.82),
        name="toml-provider",
    )
    engine = STTEngine.from_toml(toml_file, provider=provider)
    result = engine.transcribe(sample_wav_bytes)

    assert provider.last_options is not None
    assert provider.last_options.language_hint is Language.HINGLISH
    assert provider.last_options.prompt == "MunimAI ledger terms: khata, udhaar, jama"
    assert result.output_style is OutputStyle.HINGLISH
    assert result.min_confidence == pytest.approx(0.75)
    assert result.is_confident is True

    # Direct STTConfig.from_toml sanity check
    loaded_cfg = STTConfig.from_toml(toml_file)
    assert loaded_cfg.default_language is Language.HINGLISH
    assert "munimji" in loaded_cfg.postprocessing.extra_hinglish_markers


def test_engine_wraps_unexpected_provider_exceptions(sample_wav_bytes: bytes) -> None:
    broken = CallableSTTProvider(
        lambda a, o: (_ for _ in ()).throw(ValueError("API key expired")),
        name="broken-api",
    )
    engine = STTEngine(provider=broken)
    with pytest.raises(
        ProviderError, match=r"\[broken-api\] Transcription failed"
    ) as exc_info:
        engine.transcribe(sample_wav_bytes)
    assert isinstance(exc_info.value.cause, ValueError)
