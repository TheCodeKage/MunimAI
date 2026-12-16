"""Shared fixtures for the stt test suite."""

from __future__ import annotations

import io
import math
import wave
from array import array
from pathlib import Path

import pytest

FIXTURES_DIR = Path(__file__).parent / "fixtures"
FRIEND_VOICE_OGG = FIXTURES_DIR / "friend_voice.ogg"


def make_wav_bytes(
    *,
    sample_rate: int = 16_000,
    channels: int = 1,
    duration_seconds: float = 0.2,
    amplitude: float = 0.25,
    frequency_hz: float = 440.0,
    leading_silence_s: float = 0.0,
    trailing_silence_s: float = 0.0,
) -> bytes:
    """Synthesize a valid 16-bit PCM WAV byte buffer for tests."""
    lead_frames = round(sample_rate * leading_silence_s)
    tone_frames = round(sample_rate * duration_seconds)
    trail_frames = round(sample_rate * trailing_silence_s)

    samples: list[int] = []
    samples.extend([0] * (lead_frames * channels))
    for i in range(tone_frames):
        val = round(
            amplitude * 32767 * math.sin(2 * math.pi * frequency_hz * i / sample_rate)
        )
        for ch in range(channels):
            # Slightly offset second channel so stereo downmix is meaningful
            samples.append(val if ch == 0 else val // 2)
    samples.extend([0] * (trail_frames * channels))

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav_out:
        wav_out.setnchannels(channels)
        wav_out.setsampwidth(2)
        wav_out.setframerate(sample_rate)
        wav_out.writeframes(array("h", samples).tobytes())
    return buf.getvalue()


@pytest.fixture
def wav_factory():
    """Return helper callable for generating custom synthetic WAV buffers."""
    return make_wav_bytes


@pytest.fixture
def sample_wav_bytes() -> bytes:
    """Return a short 16 kHz mono WAV buffer."""
    return make_wav_bytes(sample_rate=16_000, channels=1, duration_seconds=0.25)


@pytest.fixture
def sample_stereo_wav_bytes() -> bytes:
    """Return a short 44.1 kHz stereo WAV buffer with low amplitude."""
    return make_wav_bytes(
        sample_rate=44_100, channels=2, duration_seconds=0.2, amplitude=0.2
    )


@pytest.fixture
def sample_ogg_opus_bytes() -> bytes:
    """Return synthetic OGG/Opus header bytes mimicking a WhatsApp voice note."""
    return (
        b"OggS\x00\x02"
        + b"\x00" * 22
        + b"OpusHead"
        + b"\x01\x01\x00\x00"
        + b"\xab" * 64
    )
