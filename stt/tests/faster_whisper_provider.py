"""Test-only local faster-whisper STT provider adapter.

This module lives strictly inside ``stt/tests/`` so that the production ``stt`` library
remains completely vendor-agnostic and free of ``faster-whisper`` / ``av`` / ``numpy``
runtime dependencies.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import av
import numpy as np
from faster_whisper import WhisperModel

from stt import (
    AudioPayload,
    Language,
    ProviderTranscript,
    TranscriptionOptions,
    TranscriptSegment,
    WordTiming,
)

DEFAULT_MODEL_SIZE = "small"


def find_cached_faster_whisper_snapshot(
    model_size: str = DEFAULT_MODEL_SIZE,
) -> Path | None:
    """Return the local HuggingFace snapshot directory if the model is cached on disk."""
    cache_dir = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / f"models--Systran--faster-whisper-{model_size}"
        / "snapshots"
    )
    if not cache_dir.is_dir():
        return None
    snapshots = [
        p for p in cache_dir.iterdir() if p.is_dir() and (p / "model.bin").is_file()
    ]
    return snapshots[0] if snapshots else None


def decode_audio_to_float32_mono_16k(data: bytes) -> np.ndarray:
    """Decode any PyAV-supported audio bytes into a 16 kHz mono float32 numpy array.

    Decodes directly via ``av.open(..., mode='r')`` so it stays compatible with PyAV 19+
    (where ``faster_whisper.audio.decode_audio``'s ``metadata_errors`` kwarg was removed).
    """
    with av.open(io.BytesIO(data), mode="r") as container:
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16_000)
        chunks: list[np.ndarray] = []
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32)


class FasterWhisperTestProvider:
    """Test-only ``STTProvider`` backed by a local ``faster-whisper`` ``WhisperModel``."""

    def __init__(
        self,
        model: Any | None = None,
        *,
        model_size: str = DEFAULT_MODEL_SIZE,
        device: str = "cpu",
        compute_type: str = "int8",
        local_files_only: bool = True,
    ) -> None:
        self._model_size = model_size
        self._model = model or WhisperModel(
            model_size,
            device=device,
            compute_type=compute_type,
            local_files_only=local_files_only,
        )

    @property
    def name(self) -> str:
        """Return provider identifier."""
        return f"faster-whisper-{self._model_size}"

    def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        """Decode ``audio`` and run local ``faster-whisper`` transcription."""
        audio_array = decode_audio_to_float32_mono_16k(audio.data)
        whisper_lang = (
            options.language_hint.value
            if options.language_hint in (Language.ENGLISH, Language.HINDI)
            else None
        )

        segments_iter, info = self._model.transcribe(
            audio_array,
            language=whisper_lang,
            initial_prompt=options.prompt,
            word_timestamps=options.include_timestamps,
        )
        raw_segments = list(segments_iter)

        segments = tuple(
            TranscriptSegment(
                text=seg.text.strip(),
                start_seconds=float(seg.start),
                end_seconds=float(seg.end),
                avg_logprob=float(seg.avg_logprob),
                words=tuple(
                    WordTiming(
                        word=word.word.strip(),
                        start_seconds=float(word.start),
                        end_seconds=float(word.end),
                        confidence=float(word.probability),
                    )
                    for word in (seg.words or [])
                    if word.word.strip()
                ),
            )
            for seg in raw_segments
            if seg.text.strip()
        )

        full_text = " ".join(seg.text for seg in segments).strip()
        avg_logprob = (
            sum(seg.avg_logprob for seg in segments if seg.avg_logprob is not None)
            / len(segments)
            if segments
            else None
        )

        return ProviderTranscript(
            text=full_text,
            language=getattr(info, "language", None),
            segments=segments,
            avg_logprob=avg_logprob,
            duration_seconds=float(getattr(info, "duration", 0.0)),
            metadata={
                "language_probability": float(
                    getattr(info, "language_probability", 0.0)
                ),
                "model_size": self._model_size,
            },
        )
