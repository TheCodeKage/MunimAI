"""High-level async WhatsApp client library for MunimAI built on ``WPP_Whatsapp``.

Provides four core capabilities in a single in-process async library:
1. Listen for voice notes sent to self and persist them to ``audio_dir``.
2. Request and listen for deterministic user confirmations in self-chat (WhatsApp Polls + text fallback).
3. Send results / status messages back to the user's self-chat.
4. Send messages to other WhatsApp contacts as the logged-in user.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import shutil
import time
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Self

from whatsapp.config import WhatsAppConfig
from whatsapp.confirmations import (
    ConfirmationManager,
    format_text_confirmation,
    normalize_options,
)
from whatsapp.exceptions import (
    ConfirmationError,
    MessageSendError,
    WhatsAppNotConnectedError,
)
from whatsapp.filters import (
    extract_message_id,
    extract_quoted_message_id,
    extract_self_ids,
    is_self_message,
    is_self_voice_note,
    normalize_jid,
)
from whatsapp.models import (
    ConfirmationMode,
    ConfirmationResponse,
    ConfirmOption,
    PendingConfirmation,
    SelfTextMessage,
    SentMessage,
    StoredVoiceNote,
    WhatsAppContact,
)
from whatsapp.storage import VoiceNoteStorage

logger = logging.getLogger("whatsapp.client")

VoiceNoteCallback = Callable[[StoredVoiceNote], Any | Awaitable[Any]]
ConfirmationCallback = Callable[[ConfirmationResponse], Any | Awaitable[Any]]
TextMessageCallback = Callable[[SelfTextMessage], Any | Awaitable[Any]]
ErrorCallback = Callable[[Exception, Any], Any | Awaitable[Any]]
ClientFactory = Callable[[WhatsAppConfig], Any]

_PHONE_FORMATTING_RE = re.compile(r"[\s\-()]+")
_TEXT_MESSAGE_TYPES = frozenset({"chat", "extended_text", "text", ""})


def _default_client_factory(config: WhatsAppConfig) -> Any:
    """Create a ``WPP_Whatsapp.AsyncClient`` configured from *config*."""
    from WPP_Whatsapp import AsyncClient

    config.token_dir.mkdir(parents=True, exist_ok=True)
    options: dict[str, Any] = {
        "headless": config.headless,
        "logQR": config.log_qr,
        "autoClose": 0,
        "browser": config.browser,
    }
    if config.channel is not None:
        options["channel"] = config.channel

    return AsyncClient(
        session=config.session_name,
        token_directory=str(config.token_dir),
        wait_for_login=config.wait_for_login,
        **options,
    )


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


def _is_post_sync_session_not_ready(exc: Exception) -> bool:
    """Return True for the WPP_Whatsapp 2.4.0 post-QR-sync lifecycle race."""
    return type(exc).__name__ == "SessionNotReadyError" and "Start the session" in str(exc)


def _is_logged_out_startup_error(exc: Exception, client: Any = None) -> bool:
    """Return True if *exc* indicates a stale/logged-out WhatsApp session during startup.

    When a user logs out of WhatsApp Web from their phone, ``WPP_Whatsapp`` can open the
    cached Chrome profile, briefly treat it as authenticated, and then abort once WhatsApp
    Web reloads back to the QR screen (typically raising
    ``Exception("Phone not connected self.isLogged=False inChat=False")`` or a login-phase
    navigation/bridge error).
    """
    exc_name = type(exc).__name__
    if exc_name in {
        "ProfileInUseError",
        "RuntimeCompatibilityError",
        "WhatsAppConfigError",
        "ImportError",
        "ValueError",
        "TypeError",
    }:
        return False
    if _is_post_sync_session_not_ready(exc):
        return False

    msg_lower = str(exc).strip().lower()
    if "page closed" in msg_lower or "auto close called" in msg_lower:
        return False

    if "phone not connected" in msg_lower and "islogged=true" not in msg_lower:
        return True

    if msg_lower in {
        "not logged",
        "failed to read the qrcode",
        "unknow error",
        "unknown error",
    }:
        return True

    if exc_name == "SessionNotReadyError" and "login" in msg_lower:
        return True

    failure = getattr(client, "_failure", None) if client is not None else None
    failure_phase = getattr(failure, "phase", None)
    if exc_name == "BridgeError" and (
        failure_phase == "login"
        or any(
            op in msg_lower
            for op in (
                "hostlayer.isinsidechat",
                "hostlayer.isauthenticated",
                "hostlayer.scrapeimg",
                "hostlayer._afterpage",
            )
        )
    ):
        return True

    if (
        "execution context was destroyed" in msg_lower
        or "most likely because of a navigation" in msg_lower
    ) and failure_phase in {None, "login", "runtime_start"}:
        return True

    return False


def normalize_recipient(recipient: str) -> str:
    """Normalize a phone number or JID string to a canonical WhatsApp chat ID."""
    if not isinstance(recipient, str) or not recipient.strip():
        raise MessageSendError("Recipient must be a non-empty phone number or WhatsApp JID")

    raw = recipient.strip()
    if "@" not in raw:
        raw = _PHONE_FORMATTING_RE.sub("", raw)

    jid = normalize_jid(raw)
    if not jid or "@" not in jid:
        raise MessageSendError(f"Invalid WhatsApp recipient: {recipient!r}")
    return jid


def _extract_receipt_message_id(result: Any) -> str | None:
    """Extract serialized message ID from a ``DeliveryReceipt`` or raw dict."""
    if result is None:
        return None
    if isinstance(result, str):
        return result.strip() or None

    # WPP_Whatsapp.DeliveryReceipt
    state = getattr(result, "state", None)
    if state is not None:
        state_val = getattr(state, "value", state)
        if str(state_val).lower() == "failed":
            raise MessageSendError(f"WhatsApp reported failed delivery: {result!r}")
    msg_id = getattr(result, "message_id", None)
    if isinstance(msg_id, str) and msg_id.strip():
        return msg_id.strip()

    if isinstance(result, Mapping):
        raw_id = result.get("message_id") or result.get("id")
        if isinstance(raw_id, str) and raw_id.strip():
            return raw_id.strip()
        if isinstance(raw_id, Mapping):
            serialized = raw_id.get("_serialized")
            if isinstance(serialized, str) and serialized.strip():
                return serialized.strip()
    return None


class WhatsAppClient:
    """In-process WhatsApp client library for MunimAI.

    Typical FastAPI ``lifespan`` usage::

        wa = WhatsAppClient(
            WhatsAppConfig.load(),
            on_voice_note=handle_voice_note,
            on_confirmation=handle_confirmation,
        )
        async with wa:
            yield
    """

    def __init__(
        self,
        config: WhatsAppConfig | None = None,
        *,
        on_voice_note: VoiceNoteCallback | None = None,
        on_confirmation: ConfirmationCallback | None = None,
        on_text_message: TextMessageCallback | None = None,
        on_error: ErrorCallback | None = None,
        client: Any | None = None,
        client_factory: ClientFactory | None = None,
        storage: VoiceNoteStorage | None = None,
    ) -> None:
        self.config = config or WhatsAppConfig()
        self._client = client
        self._owns_client = client is None
        self._client_factory = client_factory or _default_client_factory
        self.storage = storage or VoiceNoteStorage(
            self.config.audio_dir,
            max_bytes=self.config.max_audio_bytes,
        )
        self._confirmations = ConfirmationManager()

        self._voice_note_callbacks: list[VoiceNoteCallback] = []
        self._confirmation_callbacks: list[ConfirmationCallback] = []
        self._text_message_callbacks: list[TextMessageCallback] = []
        self._error_callbacks: list[ErrorCallback] = []
        if on_voice_note is not None:
            self._voice_note_callbacks.append(on_voice_note)
        if on_confirmation is not None:
            self._confirmation_callbacks.append(on_confirmation)
        if on_text_message is not None:
            self._text_message_callbacks.append(on_text_message)
        if on_error is not None:
            self._error_callbacks.append(on_error)

        self._self_ids: frozenset[str] = extract_self_ids(configured=self.config.self_chat_ids)
        self._self_chat_id: str | None = self._select_self_chat_id(self._self_ids)
        self._seen_message_ids: OrderedDict[str, None] = OrderedDict()
        self._bot_sent_message_ids: OrderedDict[str, None] = OrderedDict()
        self._recent_bot_texts: list[tuple[str, float]] = []

        self._unsubscribers: list[Callable[[], None]] = []
        self._running = False
        self._stop_event = asyncio.Event()

    # ------------------------------------------------------------------
    # Callback registration
    # ------------------------------------------------------------------

    def on_voice_note(self, callback: VoiceNoteCallback) -> Callable[[], None]:
        """Register a callback invoked with :class:`StoredVoiceNote` on each self voice note."""
        if not callable(callback):
            raise TypeError("on_voice_note callback must be callable")
        self._voice_note_callbacks.append(callback)

        def _unsubscribe() -> None:
            if callback in self._voice_note_callbacks:
                self._voice_note_callbacks.remove(callback)

        return _unsubscribe

    def on_confirmation(self, callback: ConfirmationCallback) -> Callable[[], None]:
        """Register a callback invoked with :class:`ConfirmationResponse` when the user responds."""
        if not callable(callback):
            raise TypeError("on_confirmation callback must be callable")
        self._confirmation_callbacks.append(callback)

        def _unsubscribe() -> None:
            if callback in self._confirmation_callbacks:
                self._confirmation_callbacks.remove(callback)

        return _unsubscribe

    def on_text_message(self, callback: TextMessageCallback) -> Callable[[], None]:
        """Register a callback invoked with :class:`SelfTextMessage` for self-chat text messages."""
        if not callable(callback):
            raise TypeError("on_text_message callback must be callable")
        self._text_message_callbacks.append(callback)

        def _unsubscribe() -> None:
            if callback in self._text_message_callbacks:
                self._text_message_callbacks.remove(callback)

        return _unsubscribe

    def on_error(self, callback: ErrorCallback) -> Callable[[], None]:
        """Register an error hook invoked when event handling fails."""
        if not callable(callback):
            raise TypeError("on_error callback must be callable")
        self._error_callbacks.append(callback)

        def _unsubscribe() -> None:
            if callback in self._error_callbacks:
                self._error_callbacks.remove(callback)

        return _unsubscribe

    # ------------------------------------------------------------------
    # Properties & lifecycle
    # ------------------------------------------------------------------

    @property
    def self_ids(self) -> frozenset[str]:
        """All canonical JIDs (``@c.us`` and ``@lid``) belonging to the logged-in account."""
        return self._self_ids

    @property
    def self_chat_id(self) -> str | None:
        """Primary chat ID used when sending messages or confirmations to self."""
        return self._self_chat_id

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def pending_confirmations(self) -> tuple[PendingConfirmation, ...]:
        """Currently active (unanswered, unexpired) confirmations."""
        return self._confirmations.pending

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    async def start(self) -> None:
        """Ensure ``audio_dir`` exists, connect WPP_Whatsapp, discover self JIDs, and listen."""
        if self._running:
            return

        self.storage.ensure_dir()
        self._stop_event.clear()

        if self._client is None:
            self._client = self._client_factory(self.config)
            self._owns_client = True

        await self._connect_with_recovery()

        await self.refresh_self_ids()
        self._register_event_listeners(self._client)
        self._running = True
        logger.info(
            "WhatsApp client started (session=%s, audio_dir=%s, self_chat_id=%s, self_ids=%s)",
            self.config.session_name,
            self.storage.audio_dir.resolve(),
            self._self_chat_id,
            sorted(self._self_ids),
        )

    async def _connect_with_recovery(self) -> None:
        """Connect WPP_Whatsapp, recovering from phone logouts and post-sync races."""
        relogin_attempted = False
        post_sync_retried = False

        while True:
            connect_fn = getattr(self._client, "connect", None)
            if not callable(connect_fn):
                return
            try:
                await _maybe_await(connect_fn())
                return
            except Exception as exc:
                if not self._owns_client:
                    raise

                # WPP_Whatsapp 2.4.0 can hit a 30s isMainReady timeout during initial QR
                # device sync, raising SessionNotReadyError even though login succeeded and
                # was saved to token_dir. Retry once with a fresh client keeping the session.
                if _is_post_sync_session_not_ready(exc) and not post_sync_retried:
                    post_sync_retried = True
                    logger.warning(
                        "Initial WPP_Whatsapp login hit a post-sync lifecycle race (%s); "
                        "reconnecting with saved session...",
                        exc,
                    )
                    await self._close_client_quietly(self._client)
                    self._client = self._client_factory(self.config)
                    continue

                # Logging out via phone leaves stale credentials in token_dir; WhatsApp Web
                # briefly reports authenticated, then reloads to QR and aborts waitForLogin_().
                # Clear the stale session profile and restart once so the user can scan to relogin.
                if _is_logged_out_startup_error(exc, self._client) and not relogin_attempted:
                    relogin_attempted = True
                    logger.warning(
                        "WhatsApp session '%s' appears logged out or disconnected (%s); "
                        "clearing stale session data and restarting to allow QR relogin...",
                        self.config.session_name,
                        exc,
                    )
                    await self._close_client_quietly(self._client)
                    self._client = None
                    await self._clear_session_dir()
                    relogin_config = (
                        self.config
                        if self.config.log_qr
                        else self.config.with_overrides(log_qr=True)
                    )
                    self._client = self._client_factory(relogin_config)
                    continue

                await self._close_client_quietly(self._client)
                self._client = None
                raise

    async def _close_client_quietly(self, client: Any) -> None:
        if client is None:
            return
        close_fn = getattr(client, "close", None) or getattr(client, "close_async", None)
        if callable(close_fn):
            try:
                await _maybe_await(close_fn())
            except Exception:  # noqa: BLE001 - best-effort cleanup after failed connect
                logger.debug("Ignoring error while closing failed WPP_Whatsapp client", exc_info=True)

    async def _clear_session_dir(self) -> None:
        """Remove stale session profile data in ``token_dir / session_name`` for clean relogin."""
        token_root = self.config.token_dir.resolve()
        session_dir = (token_root / self.config.session_name).resolve()
        if session_dir == token_root or token_root not in session_dir.parents:
            logger.warning("Refusing to clear unexpected session directory: %s", session_dir)
            return
        if not session_dir.exists():
            return

        last_error: OSError | None = None
        for attempt in range(5):
            try:
                await asyncio.to_thread(shutil.rmtree, session_dir)
                logger.info("Cleared stale WhatsApp session directory: %s", session_dir)
                return
            except FileNotFoundError:
                return
            except OSError as exc:
                last_error = exc
                await asyncio.sleep(0.25 * (attempt + 1))

        logger.warning(
            "Could not remove full session directory %s (%s); clearing browser auth storage in place",
            session_dir,
            last_error,
        )

        def _clear_browser_storage() -> None:
            storage_targets: tuple[Path, ...] = (
                session_dir / "Default" / "IndexedDB",
                session_dir / "Default" / "Local Storage",
                session_dir / "Default" / "Session Storage",
                session_dir / "Default" / "Service Worker",
                session_dir / "Default" / "Storage",
                session_dir / "Default" / "Cookies",
                session_dir / "Default" / "Network",
            )
            for target in storage_targets:
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                elif target.exists():
                    try:
                        target.unlink(missing_ok=True)
                    except OSError:
                        pass

        await asyncio.to_thread(_clear_browser_storage)

    async def stop(self) -> None:
        """Unsubscribe listeners, cancel pending confirmation waiters, and close owned client."""
        self._stop_event.set()
        self._running = False
        self._confirmations.clear()

        for unsubscribe in self._unsubscribers:
            try:
                unsubscribe()
            except Exception:
                logger.exception("Error while unsubscribing WhatsApp event listener")
        self._unsubscribers.clear()

        if self._owns_client and self._client is not None:
            close_fn = getattr(self._client, "close", None) or getattr(
                self._client, "close_async", None
            )
            if callable(close_fn):
                try:
                    await _maybe_await(close_fn())
                except Exception:
                    logger.exception("Error while closing WPP_Whatsapp client")
            self._client = None

        logger.info("WhatsApp client stopped (session=%s)", self.config.session_name)

    async def run_forever(self) -> None:
        """Start the client and block until :meth:`stop` is called or cancelled."""
        await self.start()
        try:
            await self._stop_event.wait()
        finally:
            await self.stop()

    # ------------------------------------------------------------------
    # Self-identity discovery
    # ------------------------------------------------------------------

    def _select_self_chat_id(self, ids: frozenset[str]) -> str | None:
        for configured in self.config.self_chat_ids:
            jid = normalize_jid(configured)
            if jid and "@" in jid:
                return jid
        c_us = sorted(jid for jid in ids if jid.endswith("@c.us"))
        if c_us:
            return c_us[0]
        lid = sorted(jid for jid in ids if jid.endswith("@lid"))
        if lid:
            return lid[0]
        return next(iter(sorted(ids)), None)

    async def refresh_self_ids(self) -> frozenset[str]:
        """Resolve the connected account's phone JID (``@c.us``) and LID (``@lid``)."""
        wid: Any = None
        host_device: Any = None
        pn_lid_entry: Any = None

        client = self._client
        if client is not None:
            wid, host_device = await self._query_host_identity(client)
            candidate_ids = extract_self_ids(
                wid=wid,
                host_device=host_device,
                configured=self.config.self_chat_ids,
            )
            pn_lid_entry = await self._query_pn_lid(client, candidate_ids)

        self._self_ids = extract_self_ids(
            wid=wid,
            host_device=host_device,
            pn_lid_entry=pn_lid_entry,
            configured=self.config.self_chat_ids,
        )
        self._self_chat_id = self._select_self_chat_id(self._self_ids)
        return self._self_ids

    async def _query_host_identity(self, client: Any) -> tuple[Any, Any]:
        wid: Any = None
        host_device: Any = None
        context = getattr(client, "_context", None)

        if context is not None and callable(getattr(context, "_evaluate_js", None)):
            try:
                wid = await context._evaluate_js("HostLayer.getWid.0", page=context.page)
            except Exception as exc:  # noqa: BLE001 - optional identity probe
                logger.debug("Could not resolve host WID via bridge: %s", exc)
            try:
                host_device = await context._evaluate_js(
                    "HostLayer.getHostDevice.0", page=context.page
                )
            except Exception as exc:  # noqa: BLE001 - optional identity probe
                logger.debug("Could not resolve host device via bridge: %s", exc)
        else:
            get_wid = getattr(client, "getWid", None) or getattr(client, "get_wid", None)
            if callable(get_wid):
                try:
                    wid = await _maybe_await(get_wid())
                except Exception as exc:  # noqa: BLE001 - optional identity probe
                    logger.debug("Could not resolve host WID: %s", exc)

            get_host = getattr(client, "getHostDevice", None) or getattr(
                client, "get_host_device", None
            )
            if callable(get_host):
                try:
                    host_device = await _maybe_await(get_host())
                except Exception as exc:  # noqa: BLE001 - optional identity probe
                    logger.debug("Could not resolve host device: %s", exc)

        return wid, host_device

    async def _query_pn_lid(self, client: Any, candidate_ids: frozenset[str]) -> Any:
        if not candidate_ids:
            return None
        chats_service = getattr(client, "chats", None)
        lookup = getattr(chats_service, "get_pn_lid_entry", None) or getattr(
            client, "getPnLidEntry_", None
        )
        if not callable(lookup):
            return None

        for jid in sorted(candidate_ids):
            try:
                entry = await _maybe_await(lookup(jid))
                if entry:
                    return entry
            except Exception as exc:  # noqa: BLE001 - optional PN/LID probe
                logger.debug("Could not resolve PN/LID mapping for %s: %s", jid, exc)
        return None

    # ------------------------------------------------------------------
    # Outbound messaging: to self & to other contacts
    # ------------------------------------------------------------------

    def _require_client(self) -> Any:
        if self._client is None:
            raise WhatsAppNotConnectedError("WhatsAppClient is not started; call start() first")
        return self._client

    def _require_self_chat_id(self) -> str:
        if not self._self_chat_id:
            raise WhatsAppNotConnectedError(
                "Self chat ID is unknown; connect the client or configure self_chat_ids"
            )
        return self._self_chat_id

    def _record_bot_text(self, text: str) -> None:
        now = time.monotonic()
        self._recent_bot_texts = [(t, exp) for t, exp in self._recent_bot_texts if exp > now]
        self._recent_bot_texts.append((text.strip(), now + 15.0))

    def _record_bot_message_id(self, message_id: str | None) -> None:
        if not message_id:
            return
        self._bot_sent_message_ids[message_id] = None
        while len(self._bot_sent_message_ids) > 512:
            self._bot_sent_message_ids.popitem(last=False)

    def _is_bot_echo(self, message: Mapping[str, Any]) -> bool:
        message_id = extract_message_id(message)
        if message_id and message_id in self._bot_sent_message_ids:
            return True

        body = message.get("body")
        if isinstance(body, str) and body.strip() and self._recent_bot_texts:
            now = time.monotonic()
            cleaned = body.strip()
            for idx, (sent_text, expires_at) in enumerate(self._recent_bot_texts):
                if expires_at > now and sent_text == cleaned:
                    self._recent_bot_texts.pop(idx)
                    return True
        return False

    async def _dispatch_text(
        self,
        chat_id: str,
        text: str,
        *,
        quoted_message_id: str | None = None,
    ) -> SentMessage:
        client = self._require_client()
        if not isinstance(text, str) or not text.strip():
            raise MessageSendError("Message text must be non-empty")

        messages_service = getattr(client, "messages", None)
        try:
            if quoted_message_id:
                reply_fn = (
                    getattr(messages_service, "reply", None)
                    or getattr(client, "reply_", None)
                    or getattr(client, "reply", None)
                )
                if callable(reply_fn):
                    raw = await self._call_sync_or_async(reply_fn, chat_id, text, quoted_message_id)
                else:
                    raw = await self._call_send_text(
                        client, chat_id, text, options={"quotedMsg": quoted_message_id}
                    )
            else:
                raw = await self._call_send_text(client, chat_id, text)
        except MessageSendError:
            raise
        except Exception as exc:
            raise MessageSendError(f"Failed sending WhatsApp message to {chat_id}: {exc}") from exc

        message_id = _extract_receipt_message_id(raw)
        return SentMessage(
            chat_id=chat_id,
            text=text,
            message_id=message_id,
            quoted_message_id=quoted_message_id,
            raw=raw,
        )

    async def _call_send_text(
        self,
        client: Any,
        chat_id: str,
        text: str,
        *,
        options: dict[str, Any] | None = None,
    ) -> Any:
        messages_service = getattr(client, "messages", None)
        candidates = (
            getattr(messages_service, "send_text", None),
            getattr(client, "sendText_", None),
            getattr(client, "send_text", None),
            getattr(client, "sendText", None),
        )
        for method in candidates:
            if not callable(method):
                continue
            if options:
                return await self._call_sync_or_async(method, chat_id, text, options)
            return await self._call_sync_or_async(method, chat_id, text)

        raise MessageSendError(
            "WPP_Whatsapp client does not expose messages.send_text or sendText"
        )

    async def _call_send_poll(
        self,
        client: Any,
        chat_id: str,
        prompt: str,
        choices: list[str],
        *,
        multi_select: bool = False,
    ) -> Any:
        messages_service = getattr(client, "messages", None)
        poll_options = {"selectableCount": 0 if multi_select else 1}
        candidates = (
            getattr(messages_service, "send_poll_message", None),
            getattr(client, "sendPollMessage_", None),
            getattr(client, "send_poll_message", None),
            getattr(client, "sendPollMessage", None),
        )
        for method in candidates:
            if callable(method):
                return await self._call_sync_or_async(method, chat_id, prompt, choices, poll_options)
        raise MessageSendError(
            "WPP_Whatsapp client does not expose messages.send_poll_message or sendPollMessage"
        )

    async def _call_sync_or_async(self, method: Callable[..., Any], *args: Any) -> Any:
        if inspect.iscoroutinefunction(method):
            return await method(*args)
        result = await asyncio.to_thread(method, *args)
        if inspect.isawaitable(result):
            return await result
        return result

    async def send_to_self(
        self,
        text: str,
        *,
        quoted_message_id: str | None = None,
    ) -> SentMessage:
        """Send a text message (results, status, prompts) to the user's own self-chat."""
        chat_id = self._require_self_chat_id()
        self._record_bot_text(text)
        sent = await self._dispatch_text(chat_id, text, quoted_message_id=quoted_message_id)
        self._record_bot_message_id(sent.message_id)
        logger.info("Sent self-chat message (id=%s)", sent.message_id)
        return sent

    async def send_message(
        self,
        to: str,
        text: str,
        *,
        quoted_message_id: str | None = None,
        allow_group: bool | None = None,
    ) -> SentMessage:
        """Send a text message to another WhatsApp contact as the logged-in user."""
        chat_id = normalize_recipient(to)

        group_allowed = (
            self.config.allow_group_messages if allow_group is None else allow_group
        )
        if chat_id.endswith("@g.us") and not group_allowed:
            raise MessageSendError(
                f"Refusing to send to group chat {chat_id}; enable allow_group_messages to override"
            )
        if (
            chat_id.endswith(("@broadcast", "@newsletter"))
            and not self.config.allow_broadcast_messages
        ):
            raise MessageSendError(
                f"Refusing to send to broadcast/newsletter {chat_id}; "
                "enable allow_broadcast_messages to override"
            )

        is_self_target = chat_id in self._self_ids
        if is_self_target:
            self._record_bot_text(text)

        sent = await self._dispatch_text(chat_id, text, quoted_message_id=quoted_message_id)
        if is_self_target:
            self._record_bot_message_id(sent.message_id)

        logger.info("Sent WhatsApp message to %s (id=%s)", chat_id, sent.message_id)
        return sent

    async def list_contacts(self) -> list[WhatsAppContact]:
        """Fetch saved WhatsApp contacts from the connected account (best-effort)."""
        client = self._client
        if client is None:
            return []

        raw_contacts: Any = None
        context = getattr(client, "_context", None)
        try:
            if context is not None and callable(getattr(context, "_evaluate_js", None)):
                raw_contacts = await context._evaluate_js(
                    "RetrieverLayer.getAllContacts_.0",
                    page=context.page,
                )
            else:
                getter = (
                    getattr(client, "getAllContacts_", None)
                    or getattr(client, "getAllContacts", None)
                    or getattr(client, "get_all_contacts", None)
                )
                if callable(getter):
                    raw_contacts = await self._call_sync_or_async(getter)
        except Exception as exc:  # noqa: BLE001 - contacts fetch is optional/best-effort
            logger.warning("Could not fetch WhatsApp contacts: %s", exc)
            return []

        if not isinstance(raw_contacts, Sequence) or isinstance(raw_contacts, (str, bytes)):
            return []

        contacts: list[WhatsAppContact] = []
        seen_ids: set[str] = set()
        for entry in raw_contacts:
            if not isinstance(entry, Mapping):
                continue
            raw_id = entry.get("id")
            if isinstance(raw_id, Mapping):
                contact_id = str(raw_id.get("_serialized") or raw_id.get("user") or "").strip()
            else:
                contact_id = str(raw_id or "").strip()
            if not contact_id or contact_id in seen_ids:
                continue
            if contact_id.endswith(("@g.us", "@broadcast", "@newsletter", "@lid")):
                continue
            if entry.get("isGroup") or entry.get("isMe"):
                continue

            name = (
                str(entry.get("name") or "").strip()
                or str(entry.get("formattedName") or "").strip()
                or str(entry.get("shortName") or "").strip()
                or str(entry.get("pushname") or "").strip()
            )
            if not name:
                continue

            phone_number: str | None = None
            if contact_id.endswith(("@c.us", "@s.whatsapp.net")):
                digits_source = contact_id.split("@", maxsplit=1)[0]
                if isinstance(raw_id, Mapping) and raw_id.get("user"):
                    digits_source = str(raw_id.get("user"))
                digits = "".join(ch for ch in digits_source if ch.isdigit())
                if 7 <= len(digits) <= 15:
                    phone_number = f"+{digits}"

            pushname_raw = entry.get("pushname")
            pushname = (
                str(pushname_raw).strip()
                if isinstance(pushname_raw, str) and pushname_raw.strip()
                else None
            )
            seen_ids.add(contact_id)
            contacts.append(
                WhatsAppContact(
                    contact_id=contact_id,
                    name=name,
                    phone_number=phone_number,
                    pushname=pushname,
                    is_my_contact=bool(entry.get("isMyContact", False)),
                )
            )
        return contacts

    async def search_contacts(self, query: str, *, limit: int = 5) -> list[WhatsAppContact]:
        """Search WhatsApp contacts by case-insensitive substring match on name/pushname/phone."""
        cleaned = query.strip().casefold()
        if not cleaned or limit <= 0:
            return []

        contacts = await self.list_contacts()
        scored: list[tuple[int, WhatsAppContact]] = []
        for contact in contacts:
            name_cf = contact.name.casefold()
            push_cf = (contact.pushname or "").casefold()
            phone_cf = (contact.phone_number or "").casefold()
            if name_cf == cleaned:
                rank = 0
            elif name_cf.startswith(cleaned):
                rank = 1
            elif cleaned in name_cf:
                rank = 2
            elif push_cf and cleaned in push_cf:
                rank = 3
            elif phone_cf and cleaned in phone_cf:
                rank = 4
            else:
                continue
            scored.append((rank, contact))

        scored.sort(key=lambda item: (item[0], not item[1].is_my_contact, item[1].name.casefold()))
        return [contact for _, contact in scored[:limit]]

    # ------------------------------------------------------------------
    # Self-chat confirmation workflow (Poll + text-reply fallback)
    # ------------------------------------------------------------------

    async def request_confirmation(
        self,
        prompt: str,
        options: Sequence[ConfirmOption] | None = None,
        *,
        thread_id: str | None = None,
        quoted_message_id: str | None = None,
        mode: ConfirmationMode | None = None,
        timeout_seconds: float | None = None,
        confirmation_id: str | None = None,
        multi_select: bool = False,
    ) -> PendingConfirmation:
        """Send a confirmation prompt to self-chat and register it for response tracking.

        When ``mode="poll"`` (the default), sends a WhatsApp Poll (single-select by
        default, or multi-select when ``multi_select=True``) and automatically falls back
        to a numbered text prompt if poll creation fails.
        """
        if not isinstance(prompt, str) or not prompt.strip():
            raise ConfirmationError("Confirmation prompt must be non-empty")

        chat_id = self._require_self_chat_id()
        client = self._require_client()
        normalized_options = normalize_options(options)
        effective_mode: ConfirmationMode = (
            mode if mode is not None else self.config.confirmation_mode  # type: ignore[assignment]
        )
        effective_timeout = (
            self.config.confirmation_timeout_seconds
            if timeout_seconds is None
            else timeout_seconds
        )

        actual_mode: ConfirmationMode = effective_mode
        sent_message_id: str | None = None

        if effective_mode == "poll":
            choices = [opt.label for opt in normalized_options]
            try:
                raw = await self._call_send_poll(
                    client,
                    chat_id,
                    prompt.strip(),
                    choices,
                    multi_select=multi_select,
                )
                sent_message_id = _extract_receipt_message_id(raw)
                self._record_bot_message_id(sent_message_id)
            except Exception as exc:  # noqa: BLE001 - intentional fallback to text confirmation
                logger.warning(
                    "Poll confirmation failed (%s); falling back to numbered text prompt",
                    exc,
                )
                actual_mode = "text"

        if actual_mode == "text":
            formatted = format_text_confirmation(
                prompt, normalized_options, multi_select=multi_select
            )
            sent = await self.send_to_self(formatted, quoted_message_id=quoted_message_id)
            sent_message_id = sent.message_id

        pending = self._confirmations.register(
            prompt=prompt,
            options=normalized_options,
            chat_id=chat_id,
            mode=actual_mode,
            message_id=sent_message_id,
            thread_id=thread_id,
            confirmation_id=confirmation_id,
            timeout_seconds=effective_timeout,
            multi_select=multi_select,
        )
        logger.info(
            "Requested self-chat confirmation %s (thread_id=%s, mode=%s, multi_select=%s, message_id=%s, options=%s)",
            pending.confirmation_id,
            pending.thread_id,
            pending.mode,
            pending.multi_select,
            pending.message_id,
            [opt.label for opt in pending.options],
        )
        return pending

    async def confirm(
        self,
        prompt: str,
        options: Sequence[ConfirmOption] | None = None,
        *,
        thread_id: str | None = None,
        quoted_message_id: str | None = None,
        mode: ConfirmationMode | None = None,
        timeout_seconds: float | None = None,
        multi_select: bool = False,
    ) -> ConfirmationResponse:
        """Send a confirmation prompt to self-chat and await the user's decision inline."""
        pending = await self.request_confirmation(
            prompt,
            options,
            thread_id=thread_id,
            quoted_message_id=quoted_message_id,
            mode=mode,
            timeout_seconds=timeout_seconds,
            multi_select=multi_select,
        )
        return await self._confirmations.wait(pending.confirmation_id, timeout=timeout_seconds)

    def cancel_confirmation(self, confirmation_id: str) -> bool:
        """Cancel a pending confirmation by ID."""
        return self._confirmations.cancel(confirmation_id)

    def cancel_confirmations_for_thread(self, thread_id: str) -> int:
        """Cancel all pending confirmations associated with *thread_id*."""
        return self._confirmations.cancel_for_thread(thread_id)

    # ------------------------------------------------------------------
    # Inbound event handling (voice notes + confirmation responses)
    # ------------------------------------------------------------------

    def _register_event_listeners(self, client: Any) -> None:
        self._unsubscribers.clear()
        events = getattr(client, "events", None)

        # 1. Subscribe to all messages (sent + received) to catch self-chat voice notes & replies
        if events is not None and callable(getattr(events, "on_any_message", None)):
            unsub = events.on_any_message(self.handle_message)
        elif callable(getattr(client, "on_any_message", None)):
            unsub = client.on_any_message(self.handle_message)
        elif callable(getattr(client, "onAnyMessage", None)):
            unsub = client.onAnyMessage(self.handle_message)
        else:
            raise AttributeError(
                "WPP_Whatsapp client does not expose events.on_any_message / on_any_message / onAnyMessage"
            )
        if callable(unsub):
            self._unsubscribers.append(unsub)

        # 2. Subscribe to poll responses for interactive self-chat confirmations
        poll_unsub: Callable[[], None] | None = None
        if events is not None and callable(getattr(events, "on", None)):
            poll_unsub = events.on("onPollResponse", self.handle_poll_response)
        elif callable(getattr(client, "on_poll_response", None)):
            poll_unsub = client.on_poll_response(self.handle_poll_response)
        elif callable(getattr(client, "onPollResponse", None)):
            poll_unsub = client.onPollResponse(self.handle_poll_response)
        if callable(poll_unsub):
            self._unsubscribers.append(poll_unsub)

    def _mark_seen(self, message_id: str) -> bool:
        if not self.config.deduplicate_messages:
            return True
        if message_id in self._seen_message_ids:
            return False
        self._seen_message_ids[message_id] = None
        while len(self._seen_message_ids) > self.config.max_seen_messages:
            self._seen_message_ids.popitem(last=False)
        return True

    async def _emit_error(self, exc: Exception, raw_event: Any) -> None:
        for callback in list(self._error_callbacks):
            try:
                await _maybe_await(callback(exc, raw_event))
            except Exception:
                logger.exception("Error inside on_error callback")

    async def _emit_voice_note(self, voice_note: StoredVoiceNote) -> None:
        for callback in list(self._voice_note_callbacks):
            await _maybe_await(callback(voice_note))

    async def _emit_confirmation(self, response: ConfirmationResponse) -> None:
        for callback in list(self._confirmation_callbacks):
            await _maybe_await(callback(response))

    async def _emit_text_message(self, text_message: SelfTextMessage) -> None:
        for callback in list(self._text_message_callbacks):
            await _maybe_await(callback(text_message))

    async def handle_poll_response(
        self,
        event: Mapping[str, Any],
    ) -> ConfirmationResponse | None:
        """Process a WPP_Whatsapp ``onPollResponse`` event."""
        if not isinstance(event, Mapping):
            return None

        response = self._confirmations.resolve_from_poll(event)
        if response is None:
            return None

        logger.info(
            "Confirmation %s resolved via poll: approved=%s option=%s (%s)",
            response.confirmation_id,
            response.approved,
            response.selected_option_id,
            response.selected_label,
        )
        try:
            await self._emit_confirmation(response)
        except Exception as exc:
            logger.exception(
                "Error inside on_confirmation callback for %s",
                response.confirmation_id,
            )
            await self._emit_error(exc, event)
        return response

    async def handle_message(
        self,
        message: Mapping[str, Any],
    ) -> StoredVoiceNote | ConfirmationResponse | SelfTextMessage | None:
        """Process a single WPP_Whatsapp ``onAnyMessage`` event.

        Routes:
        - Self-chat voice notes -> downloads to ``audio_dir`` and invokes ``on_voice_note``.
        - Self-chat text replies (when a confirmation is pending) -> resolves confirmation
          and invokes ``on_confirmation``.
        """
        if not isinstance(message, Mapping):
            return None

        message_id = extract_message_id(message)

        # 1. Self-chat voice notes
        if is_self_voice_note(
            message,
            self_ids=self._self_ids,
            include_audio_files=self.config.include_audio_files,
        ):
            if message_id and not self._mark_seen(message_id):
                logger.debug("Skipping duplicate voice note %s", message_id)
                return None
            try:
                stored = await self.storage.download_and_save(
                    self._client,
                    message,
                    session=self.config.session_name,
                )
                logger.info(
                    "Saved self voice note %s -> %s (%d bytes, %s)",
                    stored.message_id,
                    stored.audio_path,
                    stored.size_bytes,
                    stored.mimetype,
                )
                await self._emit_voice_note(stored)
                return stored
            except Exception as exc:
                logger.exception(
                    "Failed processing self voice note %s",
                    message_id or "<unknown>",
                )
                await self._emit_error(exc, message)
                return None

        # 2. Self-chat text confirmation replies
        if not is_self_message(message, self_ids=self._self_ids):
            return None

        msg_type = message.get("type")
        normalized_type = msg_type.strip().lower() if isinstance(msg_type, str) else ""
        if normalized_type not in _TEXT_MESSAGE_TYPES:
            return None

        if self._is_bot_echo(message):
            return None

        if message_id and not self._mark_seen(message_id):
            return None

        response = self._confirmations.resolve_from_text(message)
        if response is None:
            body = message.get("body")
            if isinstance(body, str) and body.strip() and self._text_message_callbacks:
                raw_ts = message.get("timestamp", message.get("t"))
                ts = (
                    float(raw_ts)
                    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool)
                    else None
                )
                quoted_id = extract_quoted_message_id(message)
                raw_chat = message.get("chatId") or message.get("to") or message.get("from")
                chat_id = (
                    normalize_jid(raw_chat)
                    if isinstance(raw_chat, (str, Mapping))
                    else None
                ) or self._self_chat_id or ""
                raw_sender = message.get("sender") or message.get("author") or message.get("from")
                sender_id = (
                    normalize_jid(raw_sender)
                    if isinstance(raw_sender, (str, Mapping))
                    else None
                )
                text_msg = SelfTextMessage(
                    text=body.strip(),
                    chat_id=chat_id,
                    message_id=message_id,
                    sender_id=sender_id,
                    timestamp=ts,
                    quoted_message_id=quoted_id,
                )
                try:
                    await self._emit_text_message(text_msg)
                except Exception as exc:
                    logger.exception("Error inside on_text_message callback for %s", message_id)
                    await self._emit_error(exc, message)
                return text_msg
            return None

        logger.info(
            "Confirmation %s resolved via text reply: approved=%s option=%s (%s)",
            response.confirmation_id,
            response.approved,
            response.selected_option_id,
            response.selected_label,
        )
        try:
            await self._emit_confirmation(response)
        except Exception as exc:
            logger.exception(
                "Error inside on_confirmation callback for %s",
                response.confirmation_id,
            )
            await self._emit_error(exc, message)
        return response
