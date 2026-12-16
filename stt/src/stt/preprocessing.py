"""Audio loading, format detection, validation, and WAV/PCM preprocessing."""

from __future__ import annotations

import io
import struct
import wave
from array import array
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from stt.config import PreprocessingConfig
from stt.exceptions import AudioPreprocessingError, UnsupportedAudioFormatError
from stt.models import AudioFormat, AudioInput, AudioPayload

_INT16_MAX = 32767
_INT16_MIN = -32768


@runtime_checkable
class AudioPreprocessor(Protocol):
    """Protocol for pluggable audio preprocessing pipelines."""

    def process(self, audio: AudioInput) -> AudioPayload:
        """Load, validate, and optionally transform an audio input into an ``AudioPayload``."""
        ...


def detect_audio_format(
    data: bytes,
    *,
    filename: str | None = None,
    mime_type: str | None = None,
) -> AudioFormat:
    """Detect ``AudioFormat`` from magic bytes, falling back to filename and MIME type.

    Args:
        data: Raw audio bytes.
        filename: Optional filename or path string.
        mime_type: Optional MIME type hint.

    Returns:
        Best-effort ``AudioFormat`` (``AudioFormat.UNKNOWN`` if unrecognizable).
    """
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return AudioFormat.WAV
    if len(data) >= 4 and data[:4] == b"OggS":
        if b"OpusHead" in data[:64]:
            return AudioFormat.OPUS
        return AudioFormat.OGG
    if len(data) >= 4 and data[:4] == b"fLaC":
        return AudioFormat.FLAC
    if len(data) >= 4 and data[:4] == b"\x1a\x45\xdf\xa3":
        return AudioFormat.WEBM
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return AudioFormat.M4A
    if len(data) >= 3 and data[:3] == b"ID3":
        return AudioFormat.MP3
    if len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        return AudioFormat.MP3

    if filename:
        ext = Path(filename).suffix
        if ext:
            from_ext = AudioFormat.from_extension(ext)
            if from_ext is not AudioFormat.UNKNOWN:
                return from_ext

    if mime_type:
        from_mime = AudioFormat.from_mime_type(mime_type)
        if from_mime is not AudioFormat.UNKNOWN:
            return from_mime

    return AudioFormat.UNKNOWN


def _inspect_wav_metadata(data: bytes) -> tuple[int, int, int, float]:
    """Read sample rate, channel count, sample width, and duration from WAV bytes."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            n_frames = wav_file.getnframes()
            duration = n_frames / float(sample_rate) if sample_rate > 0 else 0.0
            return sample_rate, channels, sample_width, duration
    except (wave.Error, EOFError, struct.error) as exc:
        raise AudioPreprocessingError(f"Invalid or corrupted WAV audio: {exc}") from exc


def load_audio(
    audio: AudioInput,
    *,
    audio_format: AudioFormat | None = None,
    filename: str | None = None,
    mime_type: str | None = None,
) -> AudioPayload:
    """Load any supported ``AudioInput`` into an ``AudioPayload`` with inferred metadata.

    Supports ``AudioPayload``, ``bytes`` / ``bytearray``, filesystem paths (``Path`` / ``str``),
    and binary file-like objects (``BinaryIO``).

    Args:
        audio: Raw audio source.
        audio_format: Optional explicit format override.
        filename: Optional filename hint.
        mime_type: Optional MIME type hint.

    Returns:
        Populated ``AudioPayload``.

    Raises:
        AudioPreprocessingError: If the audio cannot be read or is empty.
    """
    if isinstance(audio, AudioPayload):
        if not audio.data:
            raise AudioPreprocessingError("Audio payload is empty.")
        resolved_format = audio_format or (
            audio.audio_format
            if audio.audio_format is not AudioFormat.UNKNOWN
            else detect_audio_format(
                audio.data,
                filename=filename or audio.filename,
                mime_type=mime_type or audio.mime_type,
            )
        )
        sample_rate = audio.sample_rate
        channels = audio.channels
        sample_width = audio.sample_width
        duration = audio.duration_seconds
        if resolved_format is AudioFormat.WAV and (
            sample_rate is None
            or channels is None
            or sample_width is None
            or duration is None
        ):
            w_rate, w_channels, w_width, w_duration = _inspect_wav_metadata(audio.data)
            sample_rate = sample_rate or w_rate
            channels = channels or w_channels
            sample_width = sample_width or w_width
            duration = duration if duration is not None else w_duration

        return AudioPayload(
            data=audio.data,
            audio_format=resolved_format,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            duration_seconds=duration,
            filename=filename or audio.filename,
            mime_type=mime_type or audio.mime_type,
            metadata=dict(audio.metadata),
        )

    raw_bytes: bytes
    resolved_filename = filename

    if isinstance(audio, (bytes, bytearray)):
        raw_bytes = bytes(audio)
    elif isinstance(audio, (Path, str)):
        path = Path(audio)
        if not path.is_file():
            raise AudioPreprocessingError(f"Audio file not found: {path}")
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            raise AudioPreprocessingError(
                f"Failed to read audio file {path}: {exc}"
            ) from exc
        resolved_filename = resolved_filename or path.name
    elif hasattr(audio, "read"):
        try:
            stream_data = audio.read()
        except OSError as exc:
            raise AudioPreprocessingError(
                f"Failed to read audio stream: {exc}"
            ) from exc
        if not isinstance(stream_data, (bytes, bytearray)):
            raise AudioPreprocessingError(
                "Audio stream must be opened in binary mode and return bytes."
            )
        raw_bytes = bytes(stream_data)
        stream_name = getattr(audio, "name", None)
        if isinstance(stream_name, (str, Path)) and not resolved_filename:
            resolved_filename = Path(stream_name).name
    else:
        raise AudioPreprocessingError(
            f"Unsupported audio input type: {type(audio).__name__}"
        )

    if not raw_bytes:
        raise AudioPreprocessingError("Audio input is empty (0 bytes).")

    resolved_format = audio_format or detect_audio_format(
        raw_bytes,
        filename=resolved_filename,
        mime_type=mime_type,
    )

    sample_rate: int | None = None
    channels: int | None = None
    sample_width: int | None = None
    duration_seconds: float | None = None

    if resolved_format is AudioFormat.WAV:
        sample_rate, channels, sample_width, duration_seconds = _inspect_wav_metadata(
            raw_bytes
        )

    return AudioPayload(
        data=raw_bytes,
        audio_format=resolved_format,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        duration_seconds=duration_seconds,
        filename=resolved_filename,
        mime_type=mime_type,
    )


def _decode_pcm_to_floats(frames: bytes, sample_width: int) -> list[float]:
    """Decode little-endian PCM byte frames into normalized floats in ``[-1.0, 1.0]``."""
    if sample_width == 1:
        # 8-bit WAV PCM is unsigned [0, 255] centered at 128
        return [(byte - 128) / 128.0 for byte in frames]
    if sample_width == 2:
        arr = array("h")
        arr.frombytes(frames)
        return [sample / 32768.0 for sample in arr]
    if sample_width == 3:
        samples: list[float] = []
        for idx in range(0, len(frames) - (len(frames) % 3), 3):
            b0, b1, b2 = frames[idx], frames[idx + 1], frames[idx + 2]
            val = b0 | (b1 << 8) | (b2 << 16)
            if val & 0x800000:
                val -= 0x1000000
            samples.append(val / 8388608.0)
        return samples
    if sample_width == 4:
        arr = array("i")
        arr.frombytes(frames)
        return [sample / 2147483648.0 for sample in arr]
    raise UnsupportedAudioFormatError(
        f"Unsupported PCM sample width: {sample_width} bytes"
    )


def _encode_floats_to_int16(samples: list[float]) -> bytes:
    """Encode normalized float samples in ``[-1.0, 1.0]`` to little-endian 16-bit PCM bytes."""
    int_samples = array(
        "h",
        (
            max(_INT16_MIN, min(_INT16_MAX, round(sample * _INT16_MAX)))
            for sample in samples
        ),
    )
    return int_samples.tobytes()


def _downmix_to_mono(samples: list[float], channels: int) -> list[float]:
    """Average interleaved multi-channel samples into a single mono channel."""
    if channels <= 1:
        return samples
    frame_count = len(samples) // channels
    inv_channels = 1.0 / channels
    return [
        sum(samples[idx * channels : (idx + 1) * channels]) * inv_channels
        for idx in range(frame_count)
    ]


def _resample_linear_interleaved(
    samples: list[float],
    channels: int,
    src_rate: int,
    dst_rate: int,
) -> list[float]:
    """Resample interleaved audio samples via linear interpolation."""
    if src_rate == dst_rate or not samples:
        return samples

    src_frames = len(samples) // channels
    if src_frames <= 1:
        return samples

    dst_frames = max(1, round(src_frames * dst_rate / src_rate))
    ratio = (src_frames - 1) / max(1, dst_frames - 1) if dst_frames > 1 else 0.0

    output: list[float] = []
    for dst_idx in range(dst_frames):
        src_pos = dst_idx * ratio
        left = int(src_pos)
        right = min(left + 1, src_frames - 1)
        frac = src_pos - left
        left_base = left * channels
        right_base = right * channels
        for ch in range(channels):
            val = (
                samples[left_base + ch] * (1.0 - frac) + samples[right_base + ch] * frac
            )
            output.append(val)
    return output


def _trim_silence_interleaved(
    samples: list[float],
    channels: int,
    sample_rate: int,
    threshold: float,
    padding_ms: int,
) -> list[float]:
    """Trim leading and trailing frames whose peak amplitude stays below ``threshold``."""
    frame_count = len(samples) // channels
    if frame_count == 0:
        return samples

    first_active: int | None = None
    last_active: int | None = None

    for frame_idx in range(frame_count):
        base = frame_idx * channels
        peak = max(abs(samples[base + ch]) for ch in range(channels))
        if peak >= threshold:
            if first_active is None:
                first_active = frame_idx
            last_active = frame_idx

    if first_active is None or last_active is None:
        return samples

    pad_frames = round(sample_rate * padding_ms / 1000.0)
    start = max(0, first_active - pad_frames)
    end = min(frame_count, last_active + pad_frames + 1)
    return samples[start * channels : end * channels]


def _normalize_peak(samples: list[float], target_peak: float) -> list[float]:
    """Scale samples so maximum absolute amplitude matches ``target_peak``."""
    if not samples:
        return samples
    peak = max(abs(sample) for sample in samples)
    if peak <= 1e-9:
        return samples
    gain = target_peak / peak
    return [max(-1.0, min(1.0, sample * gain)) for sample in samples]


def _encode_wav(samples: list[float], sample_rate: int, channels: int) -> bytes:
    """Write normalized float samples into a 16-bit PCM WAV byte buffer."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav_out:
        wav_out.setnchannels(channels)
        wav_out.setsampwidth(2)
        wav_out.setframerate(sample_rate)
        wav_out.writeframes(_encode_floats_to_int16(samples))
    return buffer.getvalue()


class PassthroughAudioPreprocessor:
    """Minimal preprocessor that loads and validates audio without altering audio bytes."""

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self._config = config or PreprocessingConfig()

    def process(self, audio: AudioInput) -> AudioPayload:
        """Load audio and validate payload size and duration bounds."""
        payload = load_audio(audio)
        _validate_payload_bounds(payload, self._config)
        return payload


class DefaultAudioPreprocessor:
    """Default audio preprocessor supporting WAV/PCM DSP and compressed pass-through.

    For uncompressed WAV audio, applies optional mono downmixing, linear resampling,
    silence trimming, and peak normalization using pure Python stdlib modules.
    For compressed container formats (OGG/Opus from WhatsApp, MP3, M4A, FLAC, WEBM),
    validates payload limits and passes the encoded bytes through cleanly with detected
    format and MIME metadata intact.
    """

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self._config = config or PreprocessingConfig()

    @property
    def config(self) -> PreprocessingConfig:
        """Return the active ``PreprocessingConfig``."""
        return self._config

    def process(self, audio: AudioInput) -> AudioPayload:
        """Load, validate, and preprocess audio according to ``PreprocessingConfig``."""
        payload = load_audio(audio)
        _validate_payload_bounds(payload, self._config)

        if payload.audio_format is not AudioFormat.WAV:
            return payload

        return self._process_wav(payload)

    def _process_wav(self, payload: AudioPayload) -> AudioPayload:
        try:
            with wave.open(io.BytesIO(payload.data), "rb") as wav_in:
                comp_type = wav_in.getcomptype()
                if comp_type != "NONE":
                    return payload
                sample_rate = wav_in.getframerate()
                channels = wav_in.getnchannels()
                sample_width = wav_in.getsampwidth()
                frames = wav_in.readframes(wav_in.getnframes())
        except (wave.Error, EOFError, struct.error) as exc:
            raise AudioPreprocessingError(f"Failed to decode WAV audio: {exc}") from exc

        needs_dsp = (
            (self._config.convert_to_mono and channels > 1)
            or (
                self._config.target_sample_rate is not None
                and sample_rate != self._config.target_sample_rate
            )
            or self._config.trim_silence
            or self._config.normalize_audio
        )
        if not needs_dsp:
            return payload

        samples = _decode_pcm_to_floats(frames, sample_width)
        applied_steps: list[str] = []

        if self._config.convert_to_mono and channels > 1:
            samples = _downmix_to_mono(samples, channels)
            channels = 1
            applied_steps.append("mono_downmix")

        if (
            self._config.target_sample_rate is not None
            and sample_rate != self._config.target_sample_rate
        ):
            samples = _resample_linear_interleaved(
                samples,
                channels=channels,
                src_rate=sample_rate,
                dst_rate=self._config.target_sample_rate,
            )
            sample_rate = self._config.target_sample_rate
            applied_steps.append(f"resample_{sample_rate}hz")

        if self._config.trim_silence:
            samples = _trim_silence_interleaved(
                samples,
                channels=channels,
                sample_rate=sample_rate,
                threshold=self._config.silence_threshold,
                padding_ms=self._config.silence_padding_ms,
            )
            applied_steps.append("trim_silence")

        if self._config.normalize_audio:
            samples = _normalize_peak(samples, self._config.target_peak)
            applied_steps.append("peak_normalize")

        processed_bytes = _encode_wav(
            samples, sample_rate=sample_rate, channels=channels
        )
        duration_seconds = (
            (len(samples) // channels) / float(sample_rate) if sample_rate else 0.0
        )

        metadata: dict[str, Any] = dict(payload.metadata)
        metadata["preprocessing_steps"] = applied_steps

        processed_payload = AudioPayload(
            data=processed_bytes,
            audio_format=AudioFormat.WAV,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=2,
            duration_seconds=duration_seconds,
            filename=payload.filename,
            mime_type=AudioFormat.WAV.mime_type,
            metadata=metadata,
        )
        _validate_payload_bounds(processed_payload, self._config)
        return processed_payload


def _validate_payload_bounds(
    payload: AudioPayload, config: PreprocessingConfig
) -> None:
    """Validate audio payload size and duration against configured limits."""
    if payload.size_bytes > config.max_file_size_bytes:
        raise AudioPreprocessingError(
            f"Audio size ({payload.size_bytes} bytes) exceeds maximum allowed "
            f"({config.max_file_size_bytes} bytes)."
        )
    if payload.duration_seconds is not None:
        if (
            config.min_duration_seconds is not None
            and payload.duration_seconds < config.min_duration_seconds
        ):
            raise AudioPreprocessingError(
                f"Audio duration ({payload.duration_seconds:.2f}s) is shorter than "
                f"minimum allowed ({config.min_duration_seconds:.2f}s)."
            )
        if (
            config.max_duration_seconds is not None
            and payload.duration_seconds > config.max_duration_seconds
        ):
            raise AudioPreprocessingError(
                f"Audio duration ({payload.duration_seconds:.2f}s) exceeds maximum allowed "
                f"({config.max_duration_seconds:.2f}s)."
            )
