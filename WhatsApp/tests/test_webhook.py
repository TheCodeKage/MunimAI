"""Tests for WebhookNotifier HTTP delivery, payload shape, and retry logic."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from whatsapp.exceptions import WebhookDeliveryError
from whatsapp.models import StoredVoiceNote
from whatsapp.webhook import WebhookNotifier


def _sample_voice_note(tmp_path: Path) -> StoredVoiceNote:
    audio_file = tmp_path / "20261216T112000Z_3EB0TEST.ogg"
    audio_file.write_bytes(b"OggS-test")
    return StoredVoiceNote(
        audio_path=audio_file.resolve(),
        relative_audio_path="data/audio/20261216T112000Z_3EB0TEST.ogg",
        filename=audio_file.name,
        mimetype="audio/ogg",
        size_bytes=9,
        sha256="deadbeef",
        message_id="true_919876543210@c.us_3EB0TEST",
        chat_id="919876543210@c.us",
        sender_id="919876543210@c.us",
        message_type="ptt",
        timestamp=1734348000.0,
        duration_seconds=3.5,
        session="munim-ai",
    )


@pytest.mark.asyncio
async def test_webhook_notifier_sends_audio_location_json(tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(202, json={"queued": True})

    note = _sample_voice_note(tmp_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        notifier = WebhookNotifier(
            "https://hooks.example.com/voice-notes",
            headers={"Authorization": "Bearer secret"},
            http_client=http_client,
        )
        result = await notifier.notify(note)

    assert result.status_code == 202
    assert result.attempts == 1
    assert captured["method"] == "POST"
    assert captured["url"] == "https://hooks.example.com/voice-notes"
    assert captured["auth"] == "Bearer secret"
    body = captured["body"]
    assert isinstance(body, dict)
    assert body["audio_path"] == str(note.audio_path.resolve())
    assert body["filename"] == note.filename
    assert body["message_id"] == note.message_id
    assert body["mimetype"] == "audio/ogg"


@pytest.mark.asyncio
async def test_webhook_notifier_retries_transient_5xx_then_succeeds(tmp_path: Path) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(503, text="temporarily unavailable")
        return httpx.Response(200, text="ok")

    note = _sample_voice_note(tmp_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        notifier = WebhookNotifier(
            "http://127.0.0.1:8000/voice",
            max_retries=3,
            retry_backoff_seconds=0.0,
            http_client=http_client,
        )
        result = await notifier.notify(note)

    assert attempts == 3
    assert result.status_code == 200
    assert result.attempts == 3


@pytest.mark.asyncio
async def test_webhook_notifier_does_not_retry_400_and_raises(tmp_path: Path) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, text="bad request")

    note = _sample_voice_note(tmp_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        notifier = WebhookNotifier(
            "http://127.0.0.1:8000/voice",
            max_retries=3,
            retry_backoff_seconds=0.0,
            http_client=http_client,
        )
        with pytest.raises(WebhookDeliveryError) as exc_info:
            await notifier.notify(note)

    assert attempts == 1
    assert exc_info.value.status_code == 400
    assert exc_info.value.attempts == 1


@pytest.mark.asyncio
async def test_webhook_notifier_retries_network_error_until_exhausted(tmp_path: Path) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("connection refused")

    note = _sample_voice_note(tmp_path)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        notifier = WebhookNotifier(
            "http://127.0.0.1:8000/voice",
            max_retries=2,
            retry_backoff_seconds=0.0,
            http_client=http_client,
        )
        with pytest.raises(WebhookDeliveryError) as exc_info:
            await notifier.notify(note)

    assert attempts == 3
    assert exc_info.value.status_code is None
    assert exc_info.value.attempts == 3
