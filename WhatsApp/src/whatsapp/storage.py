"""Downloading and persisting WhatsApp voice notes to the local audio directory."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import inspect
import mimetypes
import os
import re
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from whatsapp.exceptions import MediaDownloadError
from whatsapp.filters import extract_message_id, normalize_jid
from whatsapp.models import StoredVoiceNote

_MIMETYPE_EXTENSIONS: dict[str, str] = {
    "audio/ogg": ".ogg",
    "audio/opus": ".opus",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/m4a": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/webm": ".webm",
    "audio/aac": ".aac",
    "audio/flac": ".flac",
    "audio/x-flac": ".flac",
    "audio/amr": ".amr",
}

_SAFE_TOKEN_RE = re.compile(r"[^A-Za-z0-9_-]+")


def clean_mimetype(mimetype: str | None, *, default: str = "audio/ogg") -> str:
    """Strip codec parameters from a MIME type string (e.g. ``audio/ogg; codecs=opus``)."""
    if not mimetype or not isinstance(mimetype, str):
        return default
    base = mimetype.split(";", 1)[0].strip().lower()
    return base or default


def extension_for_mimetype(mimetype: str | None, *, default: str = ".ogg") -> str:
    """Map an audio MIME type to a clean lowercase file extension."""
    base = clean_mimetype(mimetype, default="")
    if base in _MIMETYPE_EXTENSIONS:
        return _MIMETYPE_EXTENSIONS[base]
    if base:
        guessed = mimetypes.guess_extension(base)
        if guessed:
            return guessed.lower()
    return default


def build_audio_filename(
    message_id: str,
    *,
    timestamp: float | None = None,
    extension: str = ".ogg",
) -> str:
    """Build a sortable, filesystem-safe filename for a stored voice note."""
    if timestamp is not None:
        dt = datetime.fromtimestamp(float(timestamp), tz=UTC)
    else:
        dt = datetime.now(tz=UTC)
    stamp = dt.strftime("%Y%m%dT%H%M%SZ")

    # Prefer the WhatsApp stanza ID segment (e.g. true_<jid>_<stanza_id>[_out]).
    parts = message_id.split("_")
    tail = message_id
    if len(parts) >= 3 and "@" in parts[1]:
        tail = parts[2]
    elif len(parts) >= 2:
        tail = parts[-2] if parts[-1].lower() in {"in", "out"} and len(parts) >= 3 else parts[-1]
    sanitized = _SAFE_TOKEN_RE.sub("", tail)[:32]
    if not sanitized:
        sanitized = hashlib.sha256(message_id.encode("utf-8")).hexdigest()[:16]

    ext = extension if extension.startswith(".") else f".{extension}"
    return f"{stamp}_{sanitized}{ext}"


def decode_base64_media(raw_media: str | bytes) -> tuple[bytes, str | None]:
    """Decode base64 data URI, plain base64 string, or raw bytes returned by WPP_Whatsapp."""
    if isinstance(raw_media, bytes):
        if not raw_media:
            raise MediaDownloadError("Downloaded media payload is empty")
        return raw_media, None

    if not isinstance(raw_media, str) or not raw_media.strip():
        raise MediaDownloadError("Downloaded media payload is empty or invalid")

    text = raw_media.strip()
    detected_mime: str | None = None
    payload = text

    if text.lower().startswith("data:"):
        header, sep, body = text.partition(",")
        if not sep:
            raise MediaDownloadError("Malformed data URI returned by downloadMedia")
        # e.g. "data:audio/ogg; codecs=opus;base64"
        mime_section = header[5:]
        if ";base64" in mime_section.lower():
            idx = mime_section.lower().rfind(";base64")
            mime_section = mime_section[:idx]
        detected_mime = clean_mimetype(mime_section, default="") or None
        payload = body

    try:
        decoded = base64.b64decode(payload, validate=False)
    except (binascii.Error, ValueError) as exc:
        raise MediaDownloadError(f"Failed to decode base64 media payload: {exc}") from exc

    if not decoded:
        raise MediaDownloadError("Decoded media payload is empty")
    return decoded, detected_mime


def _parse_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.strip():
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _compute_relative_path(path: Path, *, base_dir: Path | None = None) -> str | None:
    anchor = (base_dir or Path.cwd()).resolve()
    try:
        return path.resolve().relative_to(anchor).as_posix()
    except ValueError:
        return None


class VoiceNoteStorage:
    """Manages atomic storage of WhatsApp voice notes inside ``audio_dir``."""

    def __init__(self, audio_dir: Path | str, *, max_bytes: int = 25 * 1024 * 1024) -> None:
        self.audio_dir = Path(audio_dir)
        self.max_bytes = max_bytes

    def ensure_dir(self) -> Path:
        """Create ``audio_dir`` (and parents) if it does not already exist."""
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        return self.audio_dir

    def _unique_target_path(self, filename: str) -> Path:
        target = self.audio_dir / filename
        if not target.exists():
            return target
        stem = target.stem
        suffix = target.suffix
        for counter in range(1, 1000):
            candidate = self.audio_dir / f"{stem}_{counter}{suffix}"
            if not candidate.exists():
                return candidate
        return self.audio_dir / f"{stem}_{uuid.uuid4().hex[:8]}{suffix}"

    def save_bytes(
        self,
        data: bytes,
        *,
        message: Mapping[str, Any],
        mimetype: str | None = None,
        session: str = "munim-ai",
    ) -> StoredVoiceNote:
        """Atomically persist raw audio bytes to ``audio_dir`` and return metadata."""
        if not data:
            raise MediaDownloadError("Cannot save empty audio payload")
        if len(data) > self.max_bytes:
            raise MediaDownloadError(
                f"Audio size {len(data)} bytes exceeds limit of {self.max_bytes} bytes"
            )

        self.ensure_dir()
        message_id = extract_message_id(message) or uuid.uuid4().hex
        resolved_mime = clean_mimetype(
            mimetype or (message.get("mimetype") if isinstance(message.get("mimetype"), str) else None)
        )
        timestamp = _parse_optional_float(message.get("timestamp", message.get("t")))
        duration = _parse_optional_float(message.get("duration"))

        filename = build_audio_filename(
            message_id,
            timestamp=timestamp,
            extension=extension_for_mimetype(resolved_mime),
        )
        final_path = self._unique_target_path(filename)
        temp_path = self.audio_dir / f".tmp_{uuid.uuid4().hex}{final_path.suffix}"

        digest = hashlib.sha256(data).hexdigest()
        try:
            temp_path.write_bytes(data)
            os.replace(temp_path, final_path)
        except OSError as exc:
            temp_path.unlink(missing_ok=True)
            raise MediaDownloadError(f"Failed writing audio file {final_path}: {exc}") from exc

        return StoredVoiceNote(
            audio_path=final_path.resolve(),
            relative_audio_path=_compute_relative_path(final_path),
            filename=final_path.name,
            mimetype=resolved_mime,
            size_bytes=len(data),
            sha256=digest,
            message_id=message_id,
            chat_id=normalize_jid(message.get("chatId") or message.get("to") or message.get("from"))
            or "",
            sender_id=normalize_jid(message.get("from")) or "",
            message_type=str(message.get("type") or "ptt").lower(),
            timestamp=timestamp,
            duration_seconds=duration,
            session=session,
        )

    async def download_and_save(
        self,
        client: Any,
        message: Mapping[str, Any],
        *,
        session: str = "munim-ai",
    ) -> StoredVoiceNote:
        """Download voice-note media using *client* and persist it to ``audio_dir``.

        Supports both ``WPP_Whatsapp.AsyncClient`` (chunked ``messages.download_media_to``)
        and legacy ``Whatsapp`` clients (``downloadMedia_`` / ``downloadMedia``).
        """
        self.ensure_dir()
        message_id = extract_message_id(message)
        if not message_id:
            raise MediaDownloadError("Message is missing an 'id' field")

        # 1. Preferred path: WPP_Whatsapp 2.x chunked streaming download_media_to
        messages_service = getattr(client, "messages", None)
        download_to_fn = getattr(messages_service, "download_media_to", None)
        if callable(download_to_fn):
            temp_path = self.audio_dir / f".tmp_{uuid.uuid4().hex}.part"
            try:
                info = await download_to_fn(
                    message_id,
                    str(temp_path),
                    max_bytes=self.max_bytes,
                )
                if not isinstance(info, Mapping):
                    raise MediaDownloadError(
                        f"download_media_to returned unexpected result: {type(info).__name__}"
                    )
                blob_mime = info.get("mimetype") if isinstance(info.get("mimetype"), str) else None
                msg_mime = message.get("mimetype") if isinstance(message.get("mimetype"), str) else None
                resolved_mime = clean_mimetype(blob_mime or msg_mime)
                timestamp = _parse_optional_float(message.get("timestamp", message.get("t")))
                duration = _parse_optional_float(message.get("duration"))
                filename = build_audio_filename(
                    message_id,
                    timestamp=timestamp,
                    extension=extension_for_mimetype(resolved_mime),
                )
                final_path = self._unique_target_path(filename)
                os.replace(temp_path, final_path)

                size_bytes = int(info.get("size", final_path.stat().st_size))
                sha256 = str(info.get("sha256") or "")
                if not sha256:
                    sha256 = hashlib.sha256(final_path.read_bytes()).hexdigest()

                return StoredVoiceNote(
                    audio_path=final_path.resolve(),
                    relative_audio_path=_compute_relative_path(final_path),
                    filename=final_path.name,
                    mimetype=resolved_mime,
                    size_bytes=size_bytes,
                    sha256=sha256,
                    message_id=message_id,
                    chat_id=normalize_jid(
                        message.get("chatId") or message.get("to") or message.get("from")
                    )
                    or "",
                    sender_id=normalize_jid(message.get("from")) or "",
                    message_type=str(message.get("type") or "ptt").lower(),
                    timestamp=timestamp,
                    duration_seconds=duration,
                    session=session,
                )
            except MediaDownloadError:
                temp_path.unlink(missing_ok=True)
                raise
            except Exception as exc:
                temp_path.unlink(missing_ok=True)
                raise MediaDownloadError(
                    f"Failed downloading media for message {message_id}: {exc}"
                ) from exc

        # 2. Fallback path: base64 download_media / downloadMedia_ / downloadMedia
        raw_media = await self._download_base64_media(client, message_id)
        data, detected_mime = decode_base64_media(raw_media)
        return self.save_bytes(
            data,
            message=message,
            mimetype=detected_mime,
            session=session,
        )

    async def _download_base64_media(self, client: Any, message_id: str) -> str | bytes:
        messages_service = getattr(client, "messages", None)
        candidates = [
            getattr(messages_service, "download_media", None),
            getattr(client, "downloadMedia_", None),
            getattr(client, "download_media", None),
            getattr(client, "downloadMedia", None),
        ]
        for method in candidates:
            if not callable(method):
                continue
            try:
                if inspect.iscoroutinefunction(method):
                    result = await method(message_id)
                else:
                    result = await asyncio.to_thread(method, message_id)
                    if inspect.isawaitable(result):
                        result = await result
            except Exception as exc:
                raise MediaDownloadError(
                    f"Failed downloading media for message {message_id}: {exc}"
                ) from exc
            if isinstance(result, (str, bytes)):
                return result
            raise MediaDownloadError(
                f"Expected base64 string or bytes from media download, got {type(result).__name__}"
            )

        raise MediaDownloadError(
            "Client does not expose a supported media download method "
            "(messages.download_media_to, messages.download_media, or downloadMedia)"
        )
