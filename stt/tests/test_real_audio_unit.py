"""Unit tests exercising the STT library and test adapter against actual recorded audio."""

from __future__ import annotations

import io
import tomllib
import wave
from array import array
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from faster_whisper_provider import (
    FasterWhisperTestProvider,
    decode_audio_to_float32_mono_16k,
)

from stt import (
    AudioFormat,
    AudioPreprocessingError,
    DefaultAudioPreprocessor,
    Language,
    PreprocessingConfig,
    STTProvider,
    TranscriptionOptions,
    detect_audio_format,
    load_audio,
)

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FIXTURE_OGG = FIXTURES_DIR / "friend_voice.ogg"
STT_ROOT = Path(__file__).resolve().parents[1]

REAL_AUDIO_CLIPS: list[tuple[str, AudioFormat, str]] = [
    ("friend_voice.ogg", AudioFormat.OPUS, "audio/opus"),
    ("add_to_tab_en.ogg", AudioFormat.OGG, "audio/ogg"),
    ("paid_100_hi.ogg", AudioFormat.OGG, "audio/ogg"),
    ("hisaab_ab_tak_hi.ogg", AudioFormat.OGG, "audio/ogg"),
    ("kitne_paise_bache_hi.ogg", AudioFormat.OGG, "audio/ogg"),
]


@pytest.mark.real_audio
@pytest.mark.skipif(
    not FIXTURE_OGG.is_file(),
    reason="Local real-audio fixtures not present in stt/tests/fixtures/ (see README.md).",
)
class TestRealAudioPreprocessingUnit:
    """Unit tests validating audio loading and DSP on all 5 real recorded clips."""

    @pytest.mark.parametrize(
        ("filename", "expected_format", "expected_mime"), REAL_AUDIO_CLIPS
    )
    def test_loads_real_clip_from_path_bytes_and_stream(
        self,
        filename: str,
        expected_format: AudioFormat,
        expected_mime: str,
    ) -> None:
        clip_path = FIXTURES_DIR / filename
        assert clip_path.is_file(), f"Missing real audio fixture: {clip_path}"
        raw_bytes = clip_path.read_bytes()

        from_path = load_audio(clip_path)
        from_str = load_audio(str(clip_path))
        from_bytes = load_audio(raw_bytes)
        with clip_path.open("rb") as fh:
            from_stream = load_audio(fh)

        for payload in (from_path, from_str, from_bytes, from_stream):
            assert payload.audio_format is expected_format
            assert payload.resolved_mime_type == expected_mime
            assert payload.size_bytes == len(raw_bytes)
            assert payload.data == raw_bytes

        assert from_path.filename == filename
        assert detect_audio_format(raw_bytes) is expected_format

    @pytest.mark.parametrize(("filename", "expected_format", "_mime"), REAL_AUDIO_CLIPS)
    def test_default_preprocessor_preserves_compressed_clips_and_enforces_size_limit(
        self,
        filename: str,
        expected_format: AudioFormat,
        _mime: str,
    ) -> None:
        clip_path = FIXTURES_DIR / filename
        raw_bytes = clip_path.read_bytes()
        processed = DefaultAudioPreprocessor().process(clip_path)

        assert processed.audio_format is expected_format
        assert processed.data == raw_bytes

        strict = PreprocessingConfig(max_file_size_bytes=1024)
        with pytest.raises(AudioPreprocessingError, match="exceeds maximum"):
            DefaultAudioPreprocessor(strict).process(clip_path)

    def test_wav_dsp_pipeline_on_real_recorded_speech(self) -> None:
        """Decode real voice note into 32 kHz stereo WAV and verify pure-Python DSP."""
        mono_16k = decode_audio_to_float32_mono_16k(FIXTURE_OGG.read_bytes())
        assert mono_16k.size > 16_000  # > 1 second of real speech

        # Create a quieter 32 kHz stereo WAV from the real recording to exercise every DSP step
        stereo_samples = np.repeat(mono_16k, 4) * 0.25
        int16_pcm = np.clip(np.round(stereo_samples * 32767), -32768, 32767).astype(
            np.int16
        )

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_out:
            wav_out.setnchannels(2)
            wav_out.setsampwidth(2)
            wav_out.setframerate(32_000)
            wav_out.writeframes(array("h", int16_pcm.tolist()).tobytes())
        stereo_wav_bytes = buf.getvalue()

        preprocessor = DefaultAudioPreprocessor(
            PreprocessingConfig(
                target_sample_rate=16_000,
                convert_to_mono=True,
                trim_silence=True,
                silence_threshold=0.02,
                silence_padding_ms=50,
                normalize_audio=True,
                target_peak=0.9,
            )
        )
        processed = preprocessor.process(stereo_wav_bytes)

        assert processed.audio_format is AudioFormat.WAV
        assert processed.channels == 1
        assert processed.sample_rate == 16_000
        assert processed.sample_width == 2
        assert processed.duration_seconds is not None
        assert 1.0 < processed.duration_seconds < (len(mono_16k) / 16_000)
        assert processed.metadata["preprocessing_steps"] == [
            "mono_downmix",
            "resample_16000hz",
            "trim_silence",
            "peak_normalize",
        ]


@pytest.mark.real_audio
@pytest.mark.skipif(
    not FIXTURE_OGG.is_file(),
    reason="Local real-audio fixtures not present in stt/tests/fixtures/ (see README.md).",
)
class TestFasterWhisperAdapterUnit:
    """Fast unit tests for the test-only faster-whisper adapter without running ML inference."""

    @pytest.mark.parametrize(("filename", "_fmt", "_mime"), REAL_AUDIO_CLIPS)
    def test_decodes_all_real_clips_to_16k_mono_float32(
        self,
        filename: str,
        _fmt: AudioFormat,
        _mime: str,
    ) -> None:
        samples = decode_audio_to_float32_mono_16k(
            (FIXTURES_DIR / filename).read_bytes()
        )
        assert samples.dtype == np.float32
        assert samples.ndim == 1
        duration = len(samples) / 16_000.0
        assert 1.5 < duration < 10.0
        assert float(np.max(np.abs(samples))) > 0.05

    def test_adapter_conforms_to_protocol_and_forwards_options(self) -> None:
        captured: dict[str, object] = {}

        class _FakeWhisperModel:
            def transcribe(
                self,
                audio: np.ndarray,
                *,
                language: str | None = None,
                initial_prompt: str | None = None,
                word_timestamps: bool = False,
            ):
                captured["audio_len"] = len(audio)
                captured["language"] = language
                captured["initial_prompt"] = initial_prompt
                captured["word_timestamps"] = word_timestamps
                seg = SimpleNamespace(
                    text=" नमन के नाम पे ",
                    start=1.2,
                    end=3.4,
                    avg_logprob=-0.25,
                    words=[
                        SimpleNamespace(
                            word=" नमन", start=1.2, end=1.8, probability=0.88
                        ),
                        SimpleNamespace(
                            word=" के", start=1.8, end=2.1, probability=0.92
                        ),
                    ],
                )
                info = SimpleNamespace(
                    language="hi", language_probability=0.91, duration=5.47
                )
                return iter([seg]), info

        provider = FasterWhisperTestProvider(
            model=_FakeWhisperModel(), model_size="small"
        )
        assert isinstance(provider, STTProvider)
        assert provider.name == "faster-whisper-small"

        payload = load_audio(FIXTURE_OGG)
        transcript = provider.transcribe(
            payload,
            TranscriptionOptions(
                language_hint=Language.HINDI,
                prompt="MunimAI ledger",
                include_timestamps=True,
            ),
        )

        assert captured["language"] == "hi"
        assert captured["initial_prompt"] == "MunimAI ledger"
        assert captured["word_timestamps"] is True
        assert int(captured["audio_len"]) > 16_000  # type: ignore[arg-type]
        assert transcript.text == "नमन के नाम पे"
        assert transcript.language == "hi"
        assert transcript.duration_seconds == pytest.approx(5.47)
        assert len(transcript.segments) == 1
        assert len(transcript.segments[0].words) == 2
        assert transcript.segments[0].words[0].confidence == pytest.approx(0.88)


def test_main_library_remains_fluid_and_free_of_faster_whisper() -> None:
    """Guardrail ensuring faster-whisper stays strictly in dev/test code, never in stt/src."""
    pyproject_data = tomllib.loads(
        (STT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    runtime_deps = pyproject_data["project"]["dependencies"]
    assert all("faster-whisper" not in dep for dep in runtime_deps)

    src_dir = STT_ROOT / "src" / "stt"
    for py_file in src_dir.glob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "faster_whisper" not in content, f"Found faster_whisper in {py_file}"
        assert "faster-whisper" not in content, f"Found faster-whisper in {py_file}"
