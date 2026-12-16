"""Optional webhook-forwarding adapter built on top of :class:`WhatsAppClient`."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Self

from whatsapp.client import ClientFactory, WhatsAppClient, _maybe_await
from whatsapp.config import WhatsAppConfig
from whatsapp.exceptions import WhatsAppConfigError
from whatsapp.models import ProcessedVoiceNote, StoredVoiceNote
from whatsapp.storage import VoiceNoteStorage
from whatsapp.webhook import WebhookNotifier

logger = logging.getLogger("whatsapp.listener")

ProcessedCallback = Callable[[ProcessedVoiceNote], Any | Awaitable[Any]]
ErrorCallback = Callable[[Exception, Mapping[str, Any]], Any | Awaitable[Any]]


class WhatsAppVoiceNoteListener:
    """Thin adapter that forwards self voice notes from :class:`WhatsAppClient` to a webhook URL."""

    def __init__(
        self,
        config: WhatsAppConfig,
        *,
        client: Any | None = None,
        client_factory: ClientFactory | None = None,
        storage: VoiceNoteStorage | None = None,
        notifier: WebhookNotifier | None = None,
        on_processed: ProcessedCallback | None = None,
        on_error: ErrorCallback | None = None,
    ) -> None:
        if notifier is None and not config.webhook_url:
            raise WhatsAppConfigError(
                "WhatsAppVoiceNoteListener requires config.webhook_url or an explicit notifier"
            )
        self.config = config
        self.notifier = notifier or WebhookNotifier(
            config.webhook_url or "",
            method=config.webhook_method,
            timeout_seconds=config.webhook_timeout_seconds,
            max_retries=config.webhook_max_retries,
            retry_backoff_seconds=config.webhook_retry_backoff_seconds,
            headers=config.webhook_headers,
        )
        self._owns_notifier = notifier is None
        self._on_processed = on_processed
        self._on_error = on_error
        self._last_outcome: ProcessedVoiceNote | None = None

        self.wa = WhatsAppClient(
            config,
            on_voice_note=self._handle_voice_note,
            on_error=self._handle_error,
            client=client,
            client_factory=client_factory,
            storage=storage,
        )

    @property
    def _client(self) -> Any:
        return self.wa._client

    @property
    def storage(self) -> VoiceNoteStorage:
        return self.wa.storage

    @property
    def self_ids(self) -> frozenset[str]:
        return self.wa.self_ids

    @property
    def is_running(self) -> bool:
        return self.wa.is_running

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    async def start(self) -> None:
        await self.wa.start()

    async def stop(self) -> None:
        await self.wa.stop()
        if self._owns_notifier:
            await self.notifier.aclose()

    async def run_forever(self) -> None:
        await self.start()
        try:
            await self.wa._stop_event.wait()
        finally:
            await self.stop()

    async def refresh_self_ids(self) -> frozenset[str]:
        return await self.wa.refresh_self_ids()

    async def _handle_voice_note(self, stored: StoredVoiceNote) -> None:
        delivery = await self.notifier.notify(stored)
        outcome = ProcessedVoiceNote(voice_note=stored, delivery=delivery)
        self._last_outcome = outcome
        if self._on_processed is not None:
            await _maybe_await(self._on_processed(outcome))

    async def _handle_error(self, exc: Exception, raw_event: Any) -> None:
        if self._on_error is not None:
            await _maybe_await(self._on_error(exc, raw_event))

    async def handle_message(self, message: Mapping[str, Any]) -> ProcessedVoiceNote | None:
        """Process a single message event and return the webhook delivery outcome if matched."""
        self._last_outcome = None
        await self.wa.handle_message(message)
        return self._last_outcome
