"""End-to-end integration tests for WhatsAppVoiceNoteListener."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from whatsapp.config import WhatsAppConfig
from whatsapp.listener import WhatsAppVoiceNoteListener
from whatsapp.models import ProcessedVoiceNote
from whatsapp.webhook import WebhookNotifier


class _FakeEvents:
    def __init__(self) -> None:
        self.any_message_callbacks: list[Callable[[dict[str, Any]], Any]] = []
        self.unsubscribed = False

    def on_any_message(self, callback: Callable[[dict[str, Any]], Any]) -> Callable[[], None]:
        self.any_message_callbacks.append(callback)

        def _remove() -> None:
            self.unsubscribed = True
            if callback in self.any_message_callbacks:
                self.any_message_callbacks.remove(callback)

        return _remove

    async def emit_any_message(self, payload: dict[str, Any]) -> None:
        for cb in list(self.any_message_callbacks):
            await cb(payload)


class _FakeMessages:
    def __init__(self, payloads: dict[str, bytes]) -> None:
        self._payloads = payloads
        self.downloaded_ids: list[str] = []

    async def download_media_to(
        self, message_id: str, destination: str, *, max_bytes: int
    ) -> dict[str, Any]:
        self.downloaded_ids.append(message_id)
        data = self._payloads[message_id]
        Path(destination).write_bytes(data)
        return {
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "mimetype": "audio/ogg; codecs=opus",
        }


class _FakeChats:
    async def get_pn_lid_entry(self, jid: str) -> dict[str, str]:
        return {"phoneNumber": "919876543210@c.us", "lid": "777888999@lid"}


class _FakeWPPClient:
    def __init__(self, media_payloads: dict[str, bytes]) -> None:
        self.connected = False
        self.closed = False
        self.events = _FakeEvents()
        self.messages = _FakeMessages(media_payloads)
        self.chats = _FakeChats()

    async def connect(self) -> _FakeWPPClient:
        self.connected = True
        return self

    async def close(self) -> None:
        self.closed = True

    async def get_wid(self) -> str:
        return "919876543210:4@c.us"


@pytest.mark.asyncio
async def test_listener_end_to_end_stores_self_voice_notes_and_notifies_url(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    audio_bytes = b"OggS\x00\x02voice-note-to-self-payload"
    lid_audio_bytes = b"OggS\x00\x02voice-note-lid-payload"
    fake_client = _FakeWPPClient(
        {
            "true_919876543210@c.us_NOTE1": audio_bytes,
            "true_777888999@lid_NOTE2": lid_audio_bytes,
            "false_911111111111@c.us_OTHER": b"should-not-download",
            "true_911111111111@c.us_SENT_OTHER": b"should-not-download",
        }
    )

    received_requests: list[dict[str, Any]] = []

    def webhook_handler(request: httpx.Request) -> httpx.Response:
        received_requests.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"ok": True})

    processed_outcomes: list[ProcessedVoiceNote] = []

    config = WhatsAppConfig(
        webhook_url="http://127.0.0.1:9000/api/voice",
        audio_dir=audio_dir,
        session_name="munim-test",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(webhook_handler)) as http_client:
        notifier = WebhookNotifier(config.webhook_url, http_client=http_client)
        listener = WhatsAppVoiceNoteListener(
            config,
            client=fake_client,
            notifier=notifier,
            on_processed=processed_outcomes.append,
        )

        async with listener:
            assert fake_client.connected is True
            assert audio_dir.is_dir()
            assert listener.self_ids == frozenset({"919876543210@c.us", "777888999@lid"})

            # 1. Self voice note via @c.us -> SHOULD store & notify
            await fake_client.events.emit_any_message(
                {
                    "id": "true_919876543210@c.us_NOTE1",
                    "from": "919876543210@c.us",
                    "to": "919876543210@c.us",
                    "chatId": "919876543210@c.us",
                    "fromMe": True,
                    "type": "ptt",
                    "mimetype": "audio/ogg; codecs=opus",
                    "timestamp": 1734348000,
                    "duration": "6",
                }
            )

            # 2. Duplicate of NOTE1 -> SHOULD be ignored
            await fake_client.events.emit_any_message(
                {
                    "id": "true_919876543210@c.us_NOTE1",
                    "from": "919876543210@c.us",
                    "to": "919876543210@c.us",
                    "chatId": "919876543210@c.us",
                    "fromMe": True,
                    "type": "ptt",
                    "timestamp": 1734348000,
                }
            )

            # 3. Self text message -> SHOULD be ignored
            await fake_client.events.emit_any_message(
                {
                    "id": "true_919876543210@c.us_TEXT1",
                    "from": "919876543210@c.us",
                    "to": "919876543210@c.us",
                    "fromMe": True,
                    "type": "chat",
                    "body": "not a voice note",
                }
            )

            # 4. Incoming voice note from someone else -> SHOULD be ignored
            await fake_client.events.emit_any_message(
                {
                    "id": "false_911111111111@c.us_OTHER",
                    "from": "911111111111@c.us",
                    "to": "919876543210@c.us",
                    "chatId": "911111111111@c.us",
                    "fromMe": False,
                    "type": "ptt",
                }
            )

            # 5. Outgoing voice note sent to someone else -> SHOULD be ignored
            await fake_client.events.emit_any_message(
                {
                    "id": "true_911111111111@c.us_SENT_OTHER",
                    "from": "919876543210@c.us",
                    "to": "911111111111@c.us",
                    "chatId": "911111111111@c.us",
                    "fromMe": True,
                    "type": "ptt",
                }
            )

            # 6. Self voice note via LID chat -> SHOULD store & notify
            await fake_client.events.emit_any_message(
                {
                    "id": "true_777888999@lid_NOTE2",
                    "from": "919876543210@c.us",
                    "to": "777888999@lid",
                    "chatId": "777888999@lid",
                    "fromMe": True,
                    "type": "ptt",
                    "timestamp": 1734348060,
                }
            )

    assert fake_client.events.unsubscribed is True
    assert fake_client.messages.downloaded_ids == [
        "true_919876543210@c.us_NOTE1",
        "true_777888999@lid_NOTE2",
    ]
    assert len(received_requests) == 2
    assert len(processed_outcomes) == 2

    saved_path_1 = Path(received_requests[0]["audio_path"])
    saved_path_2 = Path(received_requests[1]["audio_path"])
    assert saved_path_1.parent == audio_dir.resolve()
    assert saved_path_2.parent == audio_dir.resolve()
    assert saved_path_1.read_bytes() == audio_bytes
    assert saved_path_2.read_bytes() == lid_audio_bytes
    assert received_requests[0]["message_id"] == "true_919876543210@c.us_NOTE1"
    assert received_requests[0]["session"] == "munim-test"
    assert received_requests[1]["message_id"] == "true_777888999@lid_NOTE2"


@pytest.mark.asyncio
async def test_listener_invokes_on_error_when_webhook_fails(tmp_path: Path) -> None:
    audio_dir = tmp_path / "audio"
    fake_client = _FakeWPPClient({"true_919876543210@c.us_FAIL1": b"OggS-fail-test"})
    errors: list[tuple[Exception, dict[str, Any]]] = []

    def failing_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="server error")

    config = WhatsAppConfig(
        webhook_url="http://127.0.0.1:9000/api/voice",
        audio_dir=audio_dir,
        webhook_max_retries=0,
        webhook_retry_backoff_seconds=0.0,
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as http_client:
        notifier = WebhookNotifier(
            config.webhook_url,
            max_retries=0,
            retry_backoff_seconds=0.0,
            http_client=http_client,
        )
        async with WhatsAppVoiceNoteListener(
            config,
            client=fake_client,
            notifier=notifier,
            on_error=lambda exc, msg: errors.append((exc, dict(msg))),
        ) as listener:
            result = await listener.handle_message(
                {
                    "id": "true_919876543210@c.us_FAIL1",
                    "from": "919876543210@c.us",
                    "to": "919876543210@c.us",
                    "fromMe": True,
                    "type": "ptt",
                    "timestamp": 1734348000,
                }
            )

    assert result is None
    assert len(errors) == 1
    # Even if webhook fails, the voice note was already persisted safely to audio_dir
    saved_files = list(audio_dir.glob("*.ogg"))
    assert len(saved_files) == 1
    assert saved_files[0].read_bytes() == b"OggS-fail-test"
