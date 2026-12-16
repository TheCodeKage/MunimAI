"""Tests for audio loading, format detection, and WAV/PCM preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import pytest
from stt.config import PreprocessingConfig
from stt.exceptions import AudioPreprocessingError
from stt.models import AudioFormat, AudioPayload
from stt.preprocessing import (
    DefaultAudioPreprocessor,
    PassthroughAudioPreprocessor,
    detect_audio_format,
    load_audio,
)


class TestFormatDetection:
    def test_detects_wav_from_magic_bytes(self, sample_wav_bytes: bytes) -> None:
        assert detect_audio_format(sample_wav_bytes) is AudioFormat.WAV

    def test_detects_opus_from_ogg_header(self, sample_ogg_opus_bytes: bytes) -> None:
        assert detect_audio_format(sample_ogg_opus_bytes) is AudioFormat.OPUS

    def test_detects_ogg_without_opus_signature(self) -> None:
        assert detect_audio_format(b"OggS" + b"\x00" * 32) is AudioFormat.OGG

    def test_detects_mp3_flac_webm_m4a(self) -> None:
        assert detect_audio_format(b"ID3\x03\x00\x00\x00") is AudioFormat.MP3
        assert detect_audio_format(b"fLaC\x00\x00\x00\x22") is AudioFormat.FLAC
        assert detect_audio_format(b"\x1a\x45\xdf\xa3\x01\x00") is AudioFormat.WEBM
        assert detect_audio_format(b"\x00\x00\x00\x18ftypM4A ") is AudioFormat.M4A

    def test_falls_back_to_filename_and_mime(self) -> None:
        assert (
            detect_audio_format(b"\x01\x02\x03", filename="note.mp3") is AudioFormat.MP3
        )
        assert (
            detect_audio_format(b"\x01\x02\x03", mime_type="audio/ogg; codecs=opus")
            is AudioFormat.OGG
        )
        assert detect_audio_format(b"\x01\x02\x03") is AudioFormat.UNKNOWN


class TestAudioLoading:
    def test_loads_from_file_path(
        self, tmp_path: Path, sample_wav_bytes: bytes
    ) -> None:
        wav_path = tmp_path / "voice.wav"
        wav_path.write_bytes(sample_wav_bytes)

        payload = load_audio(wav_path)
        assert payload.audio_format is AudioFormat.WAV
        assert payload.filename == "voice.wav"
        assert payload.sample_rate == 16_000
        assert payload.channels == 1
        assert payload.sample_width == 2
        assert payload.duration_seconds == pytest.approx(0.25, abs=0.01)

    def test_loads_from_binary_stream(self, sample_wav_bytes: bytes) -> None:
        stream = io.BytesIO(sample_wav_bytes)
        payload = load_audio(stream)
        assert payload.audio_format is AudioFormat.WAV
        assert payload.sample_rate == 16_000

    def test_rejects_empty_and_missing_inputs(self, tmp_path: Path) -> None:
        with pytest.raises(AudioPreprocessingError, match="empty"):
            load_audio(b"")
        with pytest.raises(AudioPreprocessingError, match="not found"):
            load_audio(tmp_path / "missing.wav")
        with pytest.raises(AudioPreprocessingError, match="empty"):
            load_audio(AudioPayload(data=b""))


class TestDefaultAudioPreprocessor:
    def test_downmixes_resamples_and_normalizes_wav(
        self, sample_stereo_wav_bytes: bytes
    ) -> None:
        config = PreprocessingConfig(
            target_sample_rate=16_000,
            convert_to_mono=True,
            normalize_audio=True,
            target_peak=0.9,
        )
        preprocessor = DefaultAudioPreprocessor(config)
        processed = preprocessor.process(sample_stereo_wav_bytes)

        assert processed.audio_format is AudioFormat.WAV
        assert processed.channels == 1
        assert processed.sample_rate == 16_000
        assert processed.sample_width == 2
        assert processed.duration_seconds == pytest.approx(0.2, abs=0.02)
        assert "mono_downmix" in processed.metadata["preprocessing_steps"]
        assert "resample_16000hz" in processed.metadata["preprocessing_steps"]
        assert "peak_normalize" in processed.metadata["preprocessing_steps"]

    def test_trims_leading_and_trailing_silence(self, wav_factory) -> None:
        padded_wav = wav_factory(
            sample_rate=16_000,
            channels=1,
            duration_seconds=0.1,
            leading_silence_s=0.3,
            trailing_silence_s=0.3,
            amplitude=0.5,
        )
        config = PreprocessingConfig(
            target_sample_rate=16_000,
            trim_silence=True,
            silence_threshold=0.05,
            silence_padding_ms=20,
            normalize_audio=False,
        )
        processed = DefaultAudioPreprocessor(config).process(padded_wav)
        assert processed.duration_seconds is not None
        assert processed.duration_seconds < 0.25

    def test_passes_compressed_ogg_opus_through_intact(
        self, sample_ogg_opus_bytes: bytes
    ) -> None:
        processed = DefaultAudioPreprocessor().process(sample_ogg_opus_bytes)
        assert processed.audio_format is AudioFormat.OPUS
        assert processed.data == sample_ogg_opus_bytes
        assert processed.resolved_mime_type == "audio/opus"

    def test_enforces_size_and_duration_bounds(self, sample_wav_bytes: bytes) -> None:
        too_small_limit = PreprocessingConfig(max_file_size_bytes=32)
        with pytest.raises(AudioPreprocessingError, match="exceeds maximum"):
            DefaultAudioPreprocessor(too_small_limit).process(sample_wav_bytes)

        too_short_limit = PreprocessingConfig(min_duration_seconds=1.0)
        with pytest.raises(AudioPreprocessingError, match="shorter than minimum"):
            DefaultAudioPreprocessor(too_short_limit).process(sample_wav_bytes)

        too_long_limit = PreprocessingConfig(max_duration_seconds=0.1)
        with pytest.raises(AudioPreprocessingError, match="exceeds maximum"):
            DefaultAudioPreprocessor(too_long_limit).process(sample_wav_bytes)

    def test_passthrough_preserves_original_bytes(
        self, sample_stereo_wav_bytes: bytes
    ) -> None:
        processed = PassthroughAudioPreprocessor().process(sample_stereo_wav_bytes)
        assert processed.data == sample_stereo_wav_bytes
        assert processed.channels == 2
        assert processed.sample_rate == 44_100
