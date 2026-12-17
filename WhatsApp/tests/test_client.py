"""Tests for the high-level WhatsAppClient editable library."""

from __future__ import annotations

import asyncio
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from collections.abc import Callable

import pytest

from whatsapp import (
    ConfirmationResponse,
    ConfirmOption,
    MessageSendError,
    StoredVoiceNote,
    WhatsAppClient,
    WhatsAppConfig,
    normalize_recipient,
)


@dataclass(frozen=True)
class _FakeReceipt:
    operation_id: str
    state: str
    message_id: str | None = None


class _FakeEvents:
    def __init__(self) -> None:
        self.listeners: dict[str, list[Callable[[dict[str, Any]], Any]]] = {}

    def on(self, name: str, callback: Callable[[dict[str, Any]], Any]) -> Callable[[], None]:
        self.listeners.setdefault(name, []).append(callback)

        def _remove() -> None:
            if callback in self.listeners.get(name, []):
                self.listeners[name].remove(callback)

        return _remove

    def on_any_message(self, callback: Callable[[dict[str, Any]], Any]) -> Callable[[], None]:
        return self.on("onAnyMessage", callback)

    async def emit(self, name: str, payload: dict[str, Any]) -> None:
        for cb in list(self.listeners.get(name, [])):
            await cb(payload)


class _FakeMessages:
    def __init__(
        self,
        media_payloads: dict[str, bytes] | None = None,
        *,
        fail_poll: bool = False,
        fail_send: bool = False,
    ) -> None:
        self._media_payloads = media_payloads or {}
        self.fail_poll = fail_poll
        self.fail_send = fail_send
        self.sent_texts: list[tuple[str, str, str | None]] = []
        self.sent_polls: list[tuple[str, str, list[str], dict[str, Any]]] = []
        self._counter = 0

    def _next_id(self, chat_id: str, prefix: str) -> str:
        self._counter += 1
        return f"true_{chat_id}_{prefix}{self._counter}"

    async def download_media_to(
        self, message_id: str, destination: str, *, max_bytes: int
    ) -> dict[str, Any]:
        data = self._media_payloads[message_id]
        Path(destination).write_bytes(data)
        return {
            "size": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "mimetype": "audio/ogg; codecs=opus",
        }

    async def send_text(
        self, to: str, content: str, options: dict[str, Any] | None = None
    ) -> _FakeReceipt:
        if self.fail_send:
            return _FakeReceipt("op_fail", "failed", None)
        quoted = options.get("quotedMsg") if options else None
        self.sent_texts.append((to, content, quoted))
        return _FakeReceipt("op_txt", "confirmed", self._next_id(to, "TXT"))

    async def reply(self, to: str, content: str, quoted_msg: str) -> _FakeReceipt:
        if self.fail_send:
            return _FakeReceipt("op_fail", "failed", None)
        self.sent_texts.append((to, content, quoted_msg))
        return _FakeReceipt("op_rep", "confirmed", self._next_id(to, "REP"))

    async def send_poll_message(
        self, chat_id: str, name: str, choices: list[str], options: dict[str, Any]
    ) -> _FakeReceipt:
        if self.fail_poll:
            raise RuntimeError("Poll creation unsupported")
        self.sent_polls.append((chat_id, name, choices, options))
        return _FakeReceipt("op_poll", "confirmed", self._next_id(chat_id, "POLL"))


class _FakeChats:
    async def get_pn_lid_entry(self, jid: str) -> dict[str, str]:
        return {"id": "1", "phoneNumber": "919876543210@c.us", "lid": "777888999@lid"}


class _FakeWPPClient:
    def __init__(
        self,
        media_payloads: dict[str, bytes] | None = None,
        *,
        fail_poll: bool = False,
        fail_send: bool = False,
    ) -> None:
        self.connected = False
        self.closed = False
        self.events = _FakeEvents()
        self.messages = _FakeMessages(media_payloads, fail_poll=fail_poll, fail_send=fail_send)
        self.chats = _FakeChats()

    async def connect(self) -> _FakeWPPClient:
        self.connected = True
        return self

    async def close(self) -> None:
        self.closed = True

    async def get_wid(self) -> str:
        return "919876543210:4@c.us"


def test_normalize_recipient() -> None:
    assert normalize_recipient("+91 98765-43210") == "919876543210@c.us"
    assert normalize_recipient("919876543210@c.us") == "919876543210@c.us"
    assert normalize_recipient("777888999@lid") == "777888999@lid"
    with pytest.raises(MessageSendError):
        normalize_recipient("")
    with pytest.raises(MessageSendError):
        normalize_recipient("not-a-phone")


@pytest.mark.asyncio
async def test_client_voice_note_and_self_and_contact_messaging(tmp_path: Path) -> None:
    audio_bytes = b"OggS\x00\x02voice-note-data"
    fake = _FakeWPPClient({"true_777888999@lid_VN1_out": audio_bytes})

    received_notes: list[StoredVoiceNote] = []
    wa = WhatsAppClient(
        WhatsAppConfig(audio_dir=tmp_path / "audio", webhook_url=None),
        on_voice_note=received_notes.append,
        client=fake,
    )

    async with wa:
        assert wa.self_chat_id == "919876543210@c.us"
        assert wa.self_ids == frozenset({"919876543210@c.us", "777888999@lid"})

        # 1. Self voice note arrives -> saved & callback triggered
        await fake.events.emit(
            "onAnyMessage",
            {
                "id": "true_777888999@lid_VN1_out",
                "from": "919876543210@c.us",
                "to": "777888999@lid",
                "chatId": "777888999@lid",
                "fromMe": True,
                "type": "ptt",
                "timestamp": 1734348000,
                "duration": 3,
            },
        )
        assert len(received_notes) == 1
        assert received_notes[0].audio_path.read_bytes() == audio_bytes
        assert received_notes[0].filename == "20241216T112000Z_VN1.ogg"

        # 2. Return results to self-chat (quoted reply)
        self_sent = await wa.send_to_self(
            "Added ₹500 for Ramesh.",
            quoted_message_id=received_notes[0].message_id,
        )
        assert self_sent.chat_id == "919876543210@c.us"
        assert self_sent.message_id is not None
        assert fake.messages.sent_texts[-1] == (
            "919876543210@c.us",
            "Added ₹500 for Ramesh.",
            "true_777888999@lid_VN1_out",
        )

        # 3. Send message to another contact as the user
        other_sent = await wa.send_message("+91 99999-88888", "Reminder: ₹500 due.")
        assert other_sent.chat_id == "919999988888@c.us"
        assert fake.messages.sent_texts[-1] == (
            "919999988888@c.us",
            "Reminder: ₹500 due.",
            None,
        )

        # 4. Group & broadcast safety guards
        with pytest.raises(MessageSendError, match="group chat"):
            await wa.send_message("12345@g.us", "Hello group")
        with pytest.raises(MessageSendError, match="broadcast"):
            await wa.send_message("status@broadcast", "Hello status")

        # Explicitly allowing a group succeeds
        grp_sent = await wa.send_message("12345@g.us", "Allowed group", allow_group=True)
        assert grp_sent.chat_id == "12345@g.us"


@pytest.mark.asyncio
async def test_client_poll_confirmation_and_inline_confirm(tmp_path: Path) -> None:
    fake = _FakeWPPClient()
    confirmations: list[ConfirmationResponse] = []

    wa = WhatsAppClient(
        WhatsAppConfig(audio_dir=tmp_path / "audio", webhook_url=None),
        client=fake,
    )
    wa.on_confirmation(confirmations.append)

    async with wa:
        options = [
            ConfirmOption("u1", "Ramesh Sharma"),
            ConfirmOption("u2", "Ramesh Kumar"),
            ConfirmOption("cancel", "Cancel", cancels=True),
        ]
        pending = await wa.request_confirmation(
            "Which Ramesh did you mean?",
            options=options,
            thread_id="thread-42",
        )
        assert pending.mode == "poll"
        assert len(fake.messages.sent_polls) == 1
        assert fake.messages.sent_polls[0][2] == ["Ramesh Sharma", "Ramesh Kumar", "Cancel"]

        # Simulate WhatsApp Web emitting onPollResponse
        await fake.events.emit(
            "onPollResponse",
            {
                "msgId": pending.message_id,
                "chatId": pending.chat_id,
                "selectedOptions": [None, {"name": "Ramesh Kumar", "localId": 1}],
                "timestamp": 1734348100000,
            },
        )

        assert len(confirmations) == 1
        assert confirmations[0].approved is True
        assert confirmations[0].selected_option_id == "u2"
        assert confirmations[0].thread_id == "thread-42"
        assert confirmations[0].source == "poll"
        assert wa.pending_confirmations == ()

        # Inline await wa.confirm()
        async def _tap_cancel() -> None:
            while not wa.pending_confirmations:
                await asyncio.sleep(0.005)
            p = wa.pending_confirmations[0]
            await fake.events.emit(
                "onPollResponse",
                {
                    "msgId": p.message_id,
                    "selectedOptions": [None, {"name": "Cancel", "localId": 1}],
                },
            )

        voter = asyncio.create_task(_tap_cancel())
        inline_resp = await wa.confirm("Remind everyone?", thread_id="thread-99", timeout_seconds=1.0)
        await voter

        assert inline_resp.approved is False
        assert inline_resp.selected_option_id == "cancel"
        assert inline_resp.thread_id == "thread-99"


@pytest.mark.asyncio
async def test_client_poll_fallback_to_text_and_bot_echo_suppression(tmp_path: Path) -> None:
    fake = _FakeWPPClient(fail_poll=True)
    confirmations: list[ConfirmationResponse] = []

    wa = WhatsAppClient(
        WhatsAppConfig(audio_dir=tmp_path / "audio", webhook_url=None),
        on_confirmation=confirmations.append,
        client=fake,
    )

    async with wa:
        pending = await wa.request_confirmation("Add ₹500?", thread_id="thread-txt")
        assert pending.mode == "text"
        assert len(fake.messages.sent_texts) == 1
        sent_text = fake.messages.sent_texts[0][1]
        assert "1. Confirm" in sent_text
        assert "2. Cancel" in sent_text

        # Echo of the bot's own confirmation prompt must be ignored
        await fake.events.emit(
            "onAnyMessage",
            {
                "id": pending.message_id,
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": sent_text,
            },
        )
        assert confirmations == []

        # Echo of a bot send_to_self("ok") must also be ignored
        bot_msg = await wa.send_to_self("ok")
        await fake.events.emit(
            "onAnyMessage",
            {
                "id": bot_msg.message_id,
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "ok",
            },
        )
        assert confirmations == []

        # Actual user reply "1" resolves the confirmation!
        await fake.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_USER_REPLY_1",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "1",
            },
        )
        assert len(confirmations) == 1
        assert confirmations[0].approved is True
        assert confirmations[0].source == "text"
        assert confirmations[0].thread_id == "thread-txt"


@pytest.mark.asyncio
async def test_client_retries_once_on_wpp_post_sync_session_not_ready(tmp_path: Path) -> None:
    class SessionNotReadyError(Exception):
        pass

    attempts = 0

    class _FlakyClient(_FakeWPPClient):
        async def connect(self) -> _FlakyClient:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise SessionNotReadyError("Start the session before changing its connection state")
            return await super().connect()

    wa = WhatsAppClient(
        WhatsAppConfig(audio_dir=tmp_path / "audio", webhook_url=None),
        client_factory=lambda _cfg: _FlakyClient(),
    )
    async with wa:
        assert attempts == 2
        assert wa.is_running is True


@pytest.mark.asyncio
async def test_client_raises_on_failed_delivery_receipt(tmp_path: Path) -> None:
    fake = _FakeWPPClient(fail_send=True)
    wa = WhatsAppClient(
        WhatsAppConfig(audio_dir=tmp_path / "audio", webhook_url=None),
        client=fake,
    )
    async with wa:
        with pytest.raises(MessageSendError, match="failed delivery"):
            await wa.send_to_self("hello")


@pytest.mark.asyncio
async def test_client_text_message_callback_and_contact_search(tmp_path: Path) -> None:
    class _ContactsFakeClient(_FakeWPPClient):
        async def getAllContacts_(self) -> list[dict[str, Any]]:
            return [
                {
                    "id": {"_serialized": "919800011111@c.us", "user": "919800011111"},
                    "name": "Ramesh Verma",
                    "pushname": "Ramesh",
                    "isMyContact": True,
                    "isGroup": False,
                },
                {
                    "id": {"_serialized": "111222333444555@lid", "user": "111222333444555"},
                    "name": "Ramesh Verma",
                    "isMyContact": True,
                    "isGroup": False,
                },
                {
                    "id": {"_serialized": "123456@g.us"},
                    "name": "Ignored Group",
                    "isGroup": True,
                },
            ]

    fake = _ContactsFakeClient()
    texts: list[Any] = []
    wa = WhatsAppClient(
        WhatsAppConfig(audio_dir=tmp_path / "audio", webhook_url=None),
        on_text_message=texts.append,
        client=fake,
    )
    async with wa:
        await fake.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_TEXT_1",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "+919811122233",
            },
        )
        assert len(texts) == 1
        assert texts[0].text == "+919811122233"

        contacts = await wa.search_contacts("ramesh")
        assert len(contacts) == 1
        assert contacts[0].name == "Ramesh Verma"
        assert contacts[0].phone_number == "+919800011111"
        assert contacts[0].is_my_contact is True


@pytest.mark.asyncio
async def test_client_extracts_quoted_message_id_variants_for_swipe_reply(tmp_path: Path) -> None:
    fake = _FakeWPPClient()
    texts: list[Any] = []
    wa = WhatsAppClient(
        WhatsAppConfig(audio_dir=tmp_path / "audio", webhook_url=None),
        on_text_message=texts.append,
        client=fake,
    )
    async with wa:
        # 1. Direct string quotedMsgId
        await fake.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_U1",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "undo",
                "quotedMsgId": "true_919876543210@c.us_ORIG1",
            },
        )
        # 2. Nested quotedMsg.id dict
        await fake.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_U2",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "undo",
                "quotedMsg": {"id": {"_serialized": "true_777888999@lid_ORIG2_out"}},
            },
        )
        # 3. Bare quotedStanzaID fallback inside _data
        await fake.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_U3",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "undo",
                "_data": {"quotedStanzaID": "STANZA_ORIG3"},
            },
        )

    assert [t.quoted_message_id for t in texts] == [
        "true_919876543210@c.us_ORIG1",
        "true_777888999@lid_ORIG2_out",
        "STANZA_ORIG3",
    ]


@pytest.mark.asyncio
async def test_client_clears_stale_session_and_relogs_in_after_phone_logout(
    tmp_path: Path,
) -> None:
    token_dir = tmp_path / "whatsapp_tokens"
    session_dir = token_dir / "munim-ai"
    runtime_cache = token_dir / ".runtime-cache"
    (session_dir / "Default" / "IndexedDB").mkdir(parents=True)
    (session_dir / "Default" / "IndexedDB" / "stale.ldb").write_bytes(b"stale-session")
    runtime_cache.mkdir(parents=True)
    (runtime_cache / "wppconnect-wa.js").write_text("// cached", encoding="utf-8")

    created_configs: list[WhatsAppConfig] = []
    created_clients: list[_FakeWPPClient] = []

    class _LoggedOutOnceClient(_FakeWPPClient):
        async def connect(self) -> _LoggedOutOnceClient:
            if len(created_clients) == 1:
                raise Exception("Phone not connected self.isLogged=False inChat=False")
            # Session directory must already have been cleared before relogin attempt
            assert not session_dir.exists()
            return await super().connect()

    def _factory(cfg: WhatsAppConfig) -> _FakeWPPClient:
        created_configs.append(cfg)
        client = _LoggedOutOnceClient()
        created_clients.append(client)
        return client

    wa = WhatsAppClient(
        WhatsAppConfig(
            audio_dir=tmp_path / "audio",
            token_dir=token_dir,
            session_name="munim-ai",
            log_qr=False,
            webhook_url=None,
        ),
        client_factory=_factory,
    )

    async with wa:
        assert len(created_clients) == 2
        assert created_clients[0].closed is True
        assert created_configs[0].log_qr is False
        assert created_configs[1].log_qr is True
        assert wa.is_running is True
        # Sibling runtime cache must remain untouched
        assert (runtime_cache / "wppconnect-wa.js").is_file()


@pytest.mark.asyncio
async def test_client_handles_phone_logout_then_post_sync_race(tmp_path: Path) -> None:
    class SessionNotReadyError(Exception):
        pass

    token_dir = tmp_path / "whatsapp_tokens"
    session_dir = token_dir / "munim-ai"
    session_dir.mkdir(parents=True)
    (session_dir / "stale.txt").write_text("old", encoding="utf-8")

    attempts = 0

    class _LogoutThenPostSyncClient(_FakeWPPClient):
        async def connect(self) -> _LogoutThenPostSyncClient:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise Exception("Phone not connected self.isLogged=False inChat=False")
            if attempts == 2:
                # Fresh QR scan saved new session files before hitting post-sync race
                assert not (session_dir / "stale.txt").exists()
                session_dir.mkdir(parents=True, exist_ok=True)
                (session_dir / "fresh.txt").write_text("new", encoding="utf-8")
                raise SessionNotReadyError("Start the session before changing its connection state")
            # Post-sync retry MUST preserve newly saved session files
            assert (session_dir / "fresh.txt").is_file()
            return await super().connect()

    wa = WhatsAppClient(
        WhatsAppConfig(
            audio_dir=tmp_path / "audio",
            token_dir=token_dir,
            session_name="munim-ai",
            webhook_url=None,
        ),
        client_factory=lambda _cfg: _LogoutThenPostSyncClient(),
    )

    async with wa:
        assert attempts == 3
        assert wa.is_running is True


@pytest.mark.asyncio
async def test_client_relogs_in_on_login_phase_bridge_navigation_error(tmp_path: Path) -> None:
    class BridgeError(Exception):
        pass

    token_dir = tmp_path / "whatsapp_tokens"
    session_dir = token_dir / "munim-ai"
    session_dir.mkdir(parents=True)
    (session_dir / "stale.dat").write_bytes(b"old")

    attempts = 0

    class _NavFailClient(_FakeWPPClient):
        async def connect(self) -> _NavFailClient:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise BridgeError("Browser operation failed: HostLayer.isInsideChat.0")
            assert not session_dir.exists()
            return await super().connect()

    wa = WhatsAppClient(
        WhatsAppConfig(
            audio_dir=tmp_path / "audio",
            token_dir=token_dir,
            session_name="munim-ai",
            webhook_url=None,
        ),
        client_factory=lambda _cfg: _NavFailClient(),
    )

    async with wa:
        assert attempts == 2
        assert wa.is_running is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc_factory",),
    [
        (lambda: type("ProfileInUseError", (Exception,), {})("Session profile is already owned"),),
        (lambda: Exception("Page Closed"),),
        (lambda: Exception("Phone not connected self.isLogged=True inChat=False"),),
    ],
)
async def test_client_does_not_clear_session_on_non_logout_errors(
    tmp_path: Path,
    exc_factory: Callable[[], Exception],
) -> None:
    token_dir = tmp_path / "whatsapp_tokens"
    session_dir = token_dir / "munim-ai"
    session_dir.mkdir(parents=True)
    marker = session_dir / "keep_me.txt"
    marker.write_text("valid", encoding="utf-8")

    attempts = 0

    class _FailingClient(_FakeWPPClient):
        async def connect(self) -> _FailingClient:
            nonlocal attempts
            attempts += 1
            raise exc_factory()

    wa = WhatsAppClient(
        WhatsAppConfig(
            audio_dir=tmp_path / "audio",
            token_dir=token_dir,
            session_name="munim-ai",
            webhook_url=None,
        ),
        client_factory=lambda _cfg: _FailingClient(),
    )

    with pytest.raises(Exception):
        await wa.start()

    assert attempts == 1
    assert marker.is_file()
    assert wa.is_running is False
    assert wa._client is None


@pytest.mark.asyncio
async def test_client_bounds_relogin_retry_and_raises_if_second_attempt_fails(
    tmp_path: Path,
) -> None:
    token_dir = tmp_path / "whatsapp_tokens"
    session_dir = token_dir / "munim-ai"
    session_dir.mkdir(parents=True)

    attempts = 0

    class _AlwaysLoggedOutClient(_FakeWPPClient):
        async def connect(self) -> _AlwaysLoggedOutClient:
            nonlocal attempts
            attempts += 1
            raise Exception("Phone not connected self.isLogged=False inChat=False")

    wa = WhatsAppClient(
        WhatsAppConfig(
            audio_dir=tmp_path / "audio",
            token_dir=token_dir,
            session_name="munim-ai",
            webhook_url=None,
        ),
        client_factory=lambda _cfg: _AlwaysLoggedOutClient(),
    )

    with pytest.raises(Exception, match="Phone not connected"):
        await wa.start()

    assert attempts == 2
    assert wa.is_running is False
    assert wa._client is None


@pytest.mark.asyncio
async def test_client_clear_session_dir_falls_back_to_in_place_storage_wipe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import shutil
    from whatsapp import client as wa_client_mod

    token_dir = tmp_path / "whatsapp_tokens"
    session_dir = token_dir / "munim-ai"
    idb_dir = session_dir / "Default" / "IndexedDB"
    ls_dir = session_dir / "Default" / "Local Storage"
    locked_file = session_dir / "CrashpadMetrics-active.pma"
    idb_dir.mkdir(parents=True)
    ls_dir.mkdir(parents=True)
    (idb_dir / "wa.ldb").write_bytes(b"old-idb")
    (ls_dir / "wa.ldb").write_bytes(b"old-ls")
    locked_file.write_bytes(b"locked")

    real_rmtree = shutil.rmtree

    def _flaky_rmtree(path: Path | str, *args: Any, **kwargs: Any) -> None:
        if Path(path).resolve() == session_dir.resolve():
            raise PermissionError("WinError 32: Crashpad file locked")
        real_rmtree(path, *args, **kwargs)

    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(wa_client_mod.shutil, "rmtree", _flaky_rmtree)
    monkeypatch.setattr(wa_client_mod.asyncio, "sleep", _no_sleep)

    wa = WhatsAppClient(
        WhatsAppConfig(
            audio_dir=tmp_path / "audio",
            token_dir=token_dir,
            session_name="munim-ai",
            webhook_url=None,
        ),
    )

    await wa._clear_session_dir()

    assert not idb_dir.exists()
    assert not ls_dir.exists()
    assert locked_file.is_file()


@pytest.mark.asyncio
async def test_client_multi_select_poll_confirm_by_poll_option_and_text_message(
    tmp_path: Path,
) -> None:
    fake = _FakeWPPClient()
    confirmations: list[ConfirmationResponse] = []

    wa = WhatsAppClient(
        WhatsAppConfig(audio_dir=tmp_path / "audio", webhook_url=None),
        on_confirmation=confirmations.append,
        client=fake,
    )

    options = [
        ConfirmOption("contact:0", "Amit Sharma (+919800010001)"),
        ConfirmOption("contact:1", "Amit Patel (+919800010002)"),
        ConfirmOption("contact:2", "Amit Verma (+919800010003)"),
        ConfirmOption("confirm", "Confirm & Import Selected", submits=True),
        ConfirmOption("cancel", "Cancel", cancels=True),
    ]

    async with wa:
        # 1. Confirm via Confirm option in multi-select poll (selectableCount=0)
        p1 = await wa.request_confirmation(
            "Select contacts to import:",
            options=options,
            thread_id="cmd_imp1",
            multi_select=True,
        )
        assert p1.multi_select is True
        assert fake.messages.sent_polls[-1][3] == {"selectableCount": 0}

        # Toggle option 0 -> stays pending
        await fake.events.emit(
            "onPollResponse",
            {
                "msgId": p1.message_id,
                "selectedOptions": [{"name": "Amit Sharma (+919800010001)", "localId": 0}],
            },
        )
        assert confirmations == []

        # Toggle option 2 + Confirm -> resolves with both!
        await fake.events.emit(
            "onPollResponse",
            {
                "msgId": p1.message_id,
                "selectedOptions": [
                    {"name": "Amit Sharma (+919800010001)", "localId": 0},
                    None,
                    {"name": "Amit Verma (+919800010003)", "localId": 2},
                    {"name": "Confirm & Import Selected", "localId": 3},
                ],
            },
        )
        assert len(confirmations) == 1
        assert confirmations[0].approved is True
        assert confirmations[0].selected_option_ids == ("contact:0", "contact:2")
        assert confirmations[0].source == "poll"

        # 2. Confirm via text message ('confirm') after ticking poll checkboxes
        p2 = await wa.request_confirmation(
            "Select customers to delete:",
            options=options,
            thread_id="cmd_del2",
            multi_select=True,
        )
        await fake.events.emit(
            "onPollResponse",
            {
                "msgId": p2.message_id,
                "selectedOptions": [None, {"name": "Amit Patel (+919800010002)", "localId": 1}],
            },
        )
        assert len(confirmations) == 1

        await fake.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_USER_CONFIRM_TEXT",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "confirm",
            },
        )
        assert len(confirmations) == 2
        assert confirmations[1].approved is True
        assert confirmations[1].selected_option_ids == ("contact:1",)
        assert confirmations[1].source == "text"
        assert confirmations[1].thread_id == "cmd_del2"
