"""Tests for voice-note downloading, decoding, and atomic file persistence."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import pytest
from whatsapp.exceptions import MediaDownloadError
from whatsapp.storage import (
    VoiceNoteStorage,
    build_audio_filename,
    decode_base64_media,
    extension_for_mimetype,
)


def test_extension_for_mimetype() -> None:
    assert extension_for_mimetype("audio/ogg; codecs=opus") == ".ogg"
    assert extension_for_mimetype("audio/opus") == ".opus"
    assert extension_for_mimetype("audio/mpeg") == ".mp3"
    assert extension_for_mimetype("audio/mp4") == ".m4a"
    assert extension_for_mimetype("audio/wav") == ".wav"
    assert extension_for_mimetype(None) == ".ogg"


def test_build_audio_filename_is_safe_and_sortable() -> None:
    name = build_audio_filename(
        "true_919876543210@c.us_3EB0:ABC/DEF",
        timestamp=1700000000,
        extension=".ogg",
    )
    assert name == "20231114T221320Z_3EB0ABCDEF.ogg"

    lid_self_name = build_audio_filename(
        "true_11122233344455@lid_FAKE1234567890ABCDEF1234567890AB_out",
        timestamp=1700000000,
        extension=".ogg",
    )
    assert lid_self_name == "20231114T221320Z_FAKE1234567890ABCDEF1234567890AB.ogg"


def test_decode_base64_data_uri_and_plain() -> None:
    raw = b"OggS\x00\x02fake-opus-payload"
    encoded = base64.b64encode(raw).decode("ascii")

    decoded, mime = decode_base64_media(f"data:audio/ogg; codecs=opus;base64,{encoded}")
    assert decoded == raw
    assert mime == "audio/ogg"

    decoded_plain, mime_plain = decode_base64_media(encoded)
    assert decoded_plain == raw
    assert mime_plain is None


@pytest.mark.asyncio
async def test_download_and_save_uses_chunked_download_media_to(tmp_path: Path) -> None:
    sample_bytes = b"OggS\x00\x02chunked-audio-data"
    sample_sha = hashlib.sha256(sample_bytes).hexdigest()

    class _FakeMessages:
        async def download_media_to(
            self, message_id: str, destination: str, *, max_bytes: int
        ) -> dict[str, object]:
            assert message_id == "true_919876543210@c.us_3EB0CHUNK"
            assert max_bytes == 1024
            Path(destination).write_bytes(sample_bytes)
            return {
                "size": len(sample_bytes),
                "sha256": sample_sha,
                "mimetype": "audio/ogg; codecs=opus",
            }

    class _FakeClient:
        messages = _FakeMessages()

    audio_dir = tmp_path / "audio"
    storage = VoiceNoteStorage(audio_dir, max_bytes=1024)
    stored = await storage.download_and_save(
        _FakeClient(),
        {
            "id": "true_919876543210@c.us_3EB0CHUNK",
            "from": "919876543210@c.us",
            "to": "919876543210@c.us",
            "chatId": "919876543210@c.us",
            "type": "ptt",
            "timestamp": 1700000000,
            "duration": "4",
        },
        session="my-session",
    )

    assert audio_dir.is_dir()
    assert stored.audio_path.is_file()
    assert stored.audio_path.parent == audio_dir.resolve()
    assert stored.audio_path.read_bytes() == sample_bytes
    assert stored.filename == "20231114T221320Z_3EB0CHUNK.ogg"
    assert stored.mimetype == "audio/ogg"
    assert stored.size_bytes == len(sample_bytes)
    assert stored.sha256 == sample_sha
    assert stored.duration_seconds == 4.0
    assert stored.session == "my-session"
    # No leftover temp files
    assert list(audio_dir.glob(".tmp_*")) == []


@pytest.mark.asyncio
async def test_download_and_save_falls_back_to_legacy_download_media(tmp_path: Path) -> None:
    sample_bytes = b"OggS\x00\x02legacy-base64-audio"
    data_uri = "data:audio/ogg; codecs=opus;base64," + base64.b64encode(sample_bytes).decode("ascii")

    class _LegacyClient:
        def downloadMedia(self, message_id: str) -> str:
            assert message_id == "true_919876543210@c.us_3EB0LEG"
            return data_uri

    storage = VoiceNoteStorage(tmp_path / "audio")
    stored = await storage.download_and_save(
        _LegacyClient(),
        {
            "id": "true_919876543210@c.us_3EB0LEG",
            "from": "919876543210@c.us",
            "to": "919876543210@c.us",
            "type": "ptt",
            "timestamp": 1700000000,
        },
    )
    assert stored.audio_path.read_bytes() == sample_bytes
    assert stored.filename.endswith(".ogg")


def test_save_bytes_disambiguates_duplicate_filenames_and_enforces_limit(tmp_path: Path) -> None:
    storage = VoiceNoteStorage(tmp_path / "audio", max_bytes=32)
    msg = {
        "id": "true_919876543210@c.us_DUP1",
        "from": "919876543210@c.us",
        "to": "919876543210@c.us",
        "type": "ptt",
        "timestamp": 1700000000,
    }
    first = storage.save_bytes(b"first-note", message=msg)
    second = storage.save_bytes(b"second-note", message=msg)
    assert first.audio_path != second.audio_path
    assert first.audio_path.read_bytes() == b"first-note"
    assert second.audio_path.read_bytes() == b"second-note"

    with pytest.raises(MediaDownloadError, match="exceeds limit"):
        storage.save_bytes(b"x" * 64, message=msg)
