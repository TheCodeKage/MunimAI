"""Pluggable STT provider implementations and factory wired from ``config/stt.toml``."""

from __future__ import annotations

import io
import logging
import os
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import av
import numpy as np

from stt import (
    AnySTTProvider,
    AudioPayload,
    Language,
    ProviderTranscript,
    STTConfig,
    STTEngine,
    TranscriptionOptions,
    TranscriptSegment,
    WordTiming,
)

logger = logging.getLogger(__name__)

ProviderFactory = Callable[[Mapping[str, Any]], AnySTTProvider]


def decode_audio_to_float32_mono_16k(data: bytes) -> np.ndarray:
    """Decode any PyAV-supported audio container (OGG/Opus, WAV, MP3, M4A) to 16 kHz mono float32."""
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


class FasterWhisperSTTProvider:
    """Thread-safe local ``faster-whisper`` provider matching :class:`stt.STTProvider`.

    Loads the underlying ``WhisperModel`` lazily on first transcription (or eagerly via
    :meth:`warmup`) so server startup and tests without local weights stay fast and clean.
    """

    def __init__(
        self,
        *,
        model: Any | None = None,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
        local_files_only: bool = False,
        beam_size: int = 5,
    ) -> None:
        self._model_size = model_size
        self._device = device
        self._compute_type = compute_type
        self._local_files_only = local_files_only
        self._beam_size = beam_size
        self._model = model
        self._lock = threading.Lock()

    @property
    def name(self) -> str:
        return f"faster-whisper-{self._model_size}"

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is None:
                from faster_whisper import WhisperModel

                logger.info(
                    "Loading faster-whisper model size=%s device=%s compute_type=%s local_files_only=%s",
                    self._model_size,
                    self._device,
                    self._compute_type,
                    self._local_files_only,
                )
                self._model = WhisperModel(
                    self._model_size,
                    device=self._device,
                    compute_type=self._compute_type,
                    local_files_only=self._local_files_only,
                )
            return self._model

    def warmup(self) -> None:
        """Eagerly load the model weights into memory."""
        self._get_model()

    def transcribe(
        self,
        audio: AudioPayload,
        options: TranscriptionOptions,
    ) -> ProviderTranscript:
        model = self._get_model()
        audio_array = decode_audio_to_float32_mono_16k(audio.data)
        whisper_lang = (
            options.language_hint.value
            if options.language_hint in (Language.ENGLISH, Language.HINDI)
            else None
        )

        with self._lock:
            segments_iter, info = model.transcribe(
                audio_array,
                language=whisper_lang,
                initial_prompt=options.prompt,
                word_timestamps=options.include_timestamps,
                beam_size=self._beam_size,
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
            sum(seg.avg_logprob for seg in segments if seg.avg_logprob is not None) / len(segments)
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
                "language_probability": float(getattr(info, "language_probability", 0.0)),
                "model_size": self._model_size,
            },
        )


def _build_faster_whisper_provider(options: Mapping[str, Any]) -> AnySTTProvider:
    model_size = str(os.environ.get("MUNIMAI_STT_MODEL_SIZE") or options.get("model_size", "small"))
    device = str(os.environ.get("MUNIMAI_STT_DEVICE") or options.get("device", "cpu"))
    compute_type = str(
        os.environ.get("MUNIMAI_STT_COMPUTE_TYPE") or options.get("compute_type", "int8")
    )
    local_env = os.environ.get("MUNIMAI_STT_LOCAL_FILES_ONLY")
    if local_env is not None:
        local_files_only = local_env.strip().lower() in {"1", "true", "yes", "on"}
    else:
        local_files_only = bool(options.get("local_files_only", False))
    beam_size = int(options.get("beam_size", 5))
    return FasterWhisperSTTProvider(
        model_size=model_size,
        device=device,
        compute_type=compute_type,
        local_files_only=local_files_only,
        beam_size=beam_size,
    )


DEFAULT_STT_PROVIDER_FACTORIES: dict[str, ProviderFactory] = {
    "faster_whisper": _build_faster_whisper_provider,
    "faster-whisper": _build_faster_whisper_provider,
}


def create_stt_engine(
    stt_config_path: Path | str | None = None,
    *,
    provider: AnySTTProvider | None = None,
    provider_factories: Mapping[str, ProviderFactory] | None = None,
) -> tuple[STTEngine, TranscriptionOptions]:
    """Build a configured :class:`stt.STTEngine` and default :class:`TranscriptionOptions`."""
    config_file = Path(stt_config_path) if stt_config_path is not None else None
    if config_file is not None and config_file.is_file():
        stt_config = STTConfig.from_toml(config_file)
    else:
        stt_config = STTConfig()

    provider_opts = dict(stt_config.provider_settings)
    resolved_provider = provider
    if resolved_provider is None:
        factories = {**DEFAULT_STT_PROVIDER_FACTORIES, **(provider_factories or {})}
        provider_type = str(
            os.environ.get("MUNIMAI_STT_PROVIDER")
            or provider_opts.get("type")
            or "faster_whisper"
        ).strip().lower()
        factory = factories.get(provider_type)
        if factory is None:
            supported = ", ".join(sorted(factories))
            raise ValueError(
                f"Unknown STT provider type {provider_type!r}. Supported: {supported}"
            )
        resolved_provider = factory(provider_opts)
        logger.info("Configured STT provider '%s' (type=%s)", resolved_provider.name, provider_type)

    default_options = TranscriptionOptions(
        language_hint=stt_config.default_language,
        prefer_roman_output=stt_config.prefer_roman_output,
        prompt=str(provider_opts["domain_prompt"])
        if provider_opts.get("domain_prompt")
        else stt_config.default_prompt,
        include_timestamps=bool(provider_opts.get("include_timestamps", True)),
    )
    engine = STTEngine.from_config(stt_config, provider=resolved_provider)
    return engine, default_options


def build_dynamic_stt_prompt(
    base_prompt: str | None,
    customer_names: Sequence[str],
    *,
    max_names: int = 30,
) -> str | None:
    """Append known customer names to the STT domain prompt to boost ASR name recognition."""
    cleaned_names = [n.strip() for n in customer_names if n and n.strip()][:max_names]
    parts: list[str] = []
    if base_prompt and base_prompt.strip():
        parts.append(base_prompt.strip())
    if cleaned_names:
        parts.append("Customers: " + ", ".join(cleaned_names) + ".")
    return " ".join(parts) if parts else None
