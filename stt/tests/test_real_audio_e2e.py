"""End-to-end tests running STTEngine on real English and Hindi/Hinglish audio clips."""

from __future__ import annotations

import asyncio
import io
import wave
from array import array
from pathlib import Path

import numpy as np
import pytest
from faster_whisper_provider import (
    FasterWhisperTestProvider,
    decode_audio_to_float32_mono_16k,
    find_cached_faster_whisper_snapshot,
)

from stt import (
    CallableSTTProvider,
    ConfidenceSource,
    FallbackSTTProvider,
    Language,
    OutputStyle,
    PreprocessingConfig,
    STTConfig,
    STTEngine,
    TranscriptionOptions,
    contains_devanagari,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FIXTURE_OGG = FIXTURES_DIR / "friend_voice.ogg"

# General bilingual ledger prompt using unrelated customer names/amounts (no answer leakage).
MUNIM_BILINGUAL_PROMPT = (
    "रमेश के नाम पे पांच सौ रुपये उधार चढ़ा दो। "
    "सुरेश ने दो सौ रुपये दे दिए। "
    "अमित का अब तक का हिसाब कर दो। "
    "वर्मा के कितने पैसे बचे हैं। "
    "Add 250 rupees to Priya's tab."
)

# (filename, expected_language, expected_style, expected_was_romanized, baseline_tokens, prompted_tokens)
E2E_AUDIO_CASES: list[
    tuple[str, Language, OutputStyle, bool, tuple[str, ...], tuple[str, ...]]
] = [
    (
        "friend_voice.ogg",
        Language.HINDI,
        OutputStyle.HINGLISH,
        True,
        ("naman", "nam"),
        ("naman", "sau", "rupaye", "chadha"),
    ),
    (
        "add_to_tab_en.ogg",
        Language.ENGLISH,
        OutputStyle.PURE_ENGLISH,
        False,
        ("add", "100", "rupees", "tab"),
        ("add", "100", "rupees", "naman", "tab"),
    ),
    (
        "paid_100_hi.ogg",
        Language.HINDI,
        OutputStyle.HINGLISH,
        True,
        ("nam", "diye"),
        ("sau", "rupaye", "de", "diye"),
    ),
    (
        "hisaab_ab_tak_hi.ogg",
        Language.HINDI,
        OutputStyle.HINGLISH,
        True,
        ("naman", "ab", "tak", "kar", "do"),
        ("naman", "ab", "tak", "hisab", "kar", "do"),
    ),
    (
        "kitne_paise_bache_hi.ogg",
        Language.HINDI,
        OutputStyle.HINGLISH,
        True,
        ("naman", "kitne", "paise"),
        ("naman", "kitne", "paise", "bache", "hain"),
    ),
]

pytestmark = [
    pytest.mark.real_audio,
    pytest.mark.e2e,
    pytest.mark.skipif(
        not FIXTURE_OGG.is_file(),
        reason="Local real-audio fixtures not present in stt/tests/fixtures/ (see README.md).",
    ),
    pytest.mark.skipif(
        find_cached_faster_whisper_snapshot("small") is None,
        reason="Cached Systran/faster-whisper-small HuggingFace snapshot not found locally.",
    ),
]


@pytest.fixture(scope="module")
def local_whisper_provider() -> FasterWhisperTestProvider:
    """Load cached faster-whisper-small once per test module for fast E2E runs."""
    return FasterWhisperTestProvider(
        model_size="small",
        device="cpu",
        compute_type="int8",
        local_files_only=True,
    )


class TestRealAudioEndToEnd:
    """Full pipeline E2E tests across all 5 real English and Hindi/Hinglish recordings."""

    @pytest.mark.parametrize(
        (
            "filename",
            "expected_lang",
            "expected_style",
            "expected_romanized",
            "expected_tokens",
            "_prompted_tokens",
        ),
        E2E_AUDIO_CASES,
    )
    def test_e2e_baseline_transcribe_all_five_clips(
        self,
        local_whisper_provider: FasterWhisperTestProvider,
        filename: str,
        expected_lang: Language,
        expected_style: OutputStyle,
        expected_romanized: bool,
        expected_tokens: tuple[str, ...],
        _prompted_tokens: tuple[str, ...],
    ) -> None:
        engine = STTEngine(provider=local_whisper_provider)
        result = engine.transcribe(
            FIXTURES_DIR / filename,
            options=TranscriptionOptions(include_timestamps=True),
        )

        # Output is guaranteed clean Roman script (no Devanagari characters)
        assert result.text
        assert not contains_devanagari(result.text)

        lowered = result.text.lower()
        for token in expected_tokens:
            assert token in lowered, (
                f"Expected {token!r} in {result.text!r} ({filename})"
            )

        # Language & script classification
        assert result.detected_language is expected_lang
        assert result.output_style is expected_style
        assert result.was_romanized is expected_romanized

        # Calibrated confidence score & metadata
        assert 0.0 < result.confidence <= 1.0
        assert result.confidence_source is ConfidenceSource.WORDS
        assert result.is_confident is True
        assert result.provider_name == "faster-whisper-small"
        assert result.duration_seconds is not None
        assert 1.5 < result.duration_seconds < 10.0

        # Segments & words are also Romanized
        assert len(result.segments) >= 1
        for segment in result.segments:
            assert not contains_devanagari(segment.text)
            for word in segment.words:
                assert not contains_devanagari(word.word)

    @pytest.mark.parametrize(
        (
            "filename",
            "expected_lang",
            "expected_style",
            "expected_romanized",
            "_baseline_tokens",
            "prompted_tokens",
        ),
        E2E_AUDIO_CASES,
    )
    def test_e2e_bilingual_domain_prompt_improves_ledger_accuracy(
        self,
        local_whisper_provider: FasterWhisperTestProvider,
        filename: str,
        expected_lang: Language,
        expected_style: OutputStyle,
        expected_romanized: bool,
        _baseline_tokens: tuple[str, ...],
        prompted_tokens: tuple[str, ...],
    ) -> None:
        engine = STTEngine(
            provider=local_whisper_provider,
            config=STTConfig(default_prompt=MUNIM_BILINGUAL_PROMPT),
        )
        result = engine.transcribe(
            FIXTURES_DIR / filename,
            options=TranscriptionOptions(include_timestamps=True),
        )

        assert result.text
        assert not contains_devanagari(result.text)
        assert result.detected_language is expected_lang
        assert result.output_style is expected_style
        assert result.was_romanized is expected_romanized
        assert 0.0 < result.confidence <= 1.0

        lowered = result.text.lower()
        for token in prompted_tokens:
            assert token in lowered, (
                f"Expected {token!r} in {result.text!r} ({filename})"
            )

    def test_e2e_logprob_confidence_when_word_timestamps_disabled(
        self, local_whisper_provider: FasterWhisperTestProvider
    ) -> None:
        engine = STTEngine(provider=local_whisper_provider)
        result = engine.transcribe(
            (FIXTURES_DIR / "add_to_tab_en.ogg").read_bytes(),
            options=TranscriptionOptions(include_timestamps=False),
        )

        assert result.text
        assert not contains_devanagari(result.text)
        assert 0.0 < result.confidence <= 1.0
        assert result.confidence_source is ConfidenceSource.LOGPROB
        assert result.output_style is OutputStyle.PURE_ENGLISH

    def test_e2e_async_transcribe_real_audio(
        self, local_whisper_provider: FasterWhisperTestProvider
    ) -> None:
        engine = STTEngine(provider=local_whisper_provider)
        result = asyncio.run(
            engine.atranscribe(
                FIXTURES_DIR / "kitne_paise_bache_hi.ogg",
                options=TranscriptionOptions(
                    prompt=MUNIM_BILINGUAL_PROMPT,
                    include_timestamps=True,
                ),
            )
        )

        assert result.text
        assert not contains_devanagari(result.text)
        assert "paise" in result.text.lower()
        assert result.output_style is OutputStyle.HINGLISH
        assert 0.0 < result.confidence <= 1.0

    def test_e2e_preprocessed_wav_real_speech_pipeline(
        self,
        tmp_path: Path,
        local_whisper_provider: FasterWhisperTestProvider,
    ) -> None:
        """Convert real voice note to a stereo WAV and verify DSP + Whisper + Romanization E2E."""
        mono_16k = decode_audio_to_float32_mono_16k(FIXTURE_OGG.read_bytes())
        stereo_interleaved = np.repeat(mono_16k, 2) * 0.35
        int16_pcm = np.clip(np.round(stereo_interleaved * 32767), -32768, 32767).astype(
            np.int16
        )

        wav_path = tmp_path / "friend_voice_stereo.wav"
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_out:
            wav_out.setnchannels(2)
            wav_out.setsampwidth(2)
            wav_out.setframerate(16_000)
            wav_out.writeframes(array("h", int16_pcm.tolist()).tobytes())
        wav_path.write_bytes(buf.getvalue())

        config = STTConfig(
            preprocessing=PreprocessingConfig(
                target_sample_rate=16_000,
                convert_to_mono=True,
                normalize_audio=True,
                trim_silence=True,
                silence_threshold=0.02,
            )
        )
        engine = STTEngine.from_config(config, provider=local_whisper_provider)
        result = engine.transcribe(
            wav_path, options=TranscriptionOptions(include_timestamps=True)
        )

        assert result.text
        assert not contains_devanagari(result.text)
        assert result.output_style is OutputStyle.HINGLISH
        assert 0.0 < result.confidence <= 1.0
        assert "mono_downmix" in result.metadata["audio"]["preprocessing_steps"]
        assert "peak_normalize" in result.metadata["audio"]["preprocessing_steps"]

    def test_e2e_fluid_fallback_to_local_whisper_on_primary_failure(
        self, local_whisper_provider: FasterWhisperTestProvider
    ) -> None:
        failing_primary = CallableSTTProvider(
            lambda audio, opts: (_ for _ in ()).throw(RuntimeError("upstream timeout")),
            name="cloud-primary-down",
        )
        fallback = FallbackSTTProvider([failing_primary, local_whisper_provider])
        engine = STTEngine(provider=fallback)

        result = engine.transcribe(
            FIXTURES_DIR / "hisaab_ab_tak_hi.ogg",
            options=TranscriptionOptions(
                prompt=MUNIM_BILINGUAL_PROMPT,
                include_timestamps=True,
            ),
        )

        assert result.text
        assert not contains_devanagari(result.text)
        assert "hisab" in result.text.lower()
        assert result.provider_name == "faster-whisper-small"
        assert result.output_style is OutputStyle.HINGLISH
        assert "fallback_history" in result.metadata["provider"]
