"""HTTP webhook notifier that sends stored voice-note locations to a configurable URL."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping

import httpx

from whatsapp.exceptions import WebhookDeliveryError
from whatsapp.models import StoredVoiceNote, WebhookDeliveryResult

logger = logging.getLogger("whatsapp.webhook")

_RETRYABLE_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504})


class WebhookNotifier:
    """Delivers JSON notifications containing the saved audio path to a configurable URL."""

    def __init__(
        self,
        url: str,
        *,
        method: str = "POST",
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        retry_backoff_seconds: float = 1.0,
        headers: Mapping[str, str] | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.url = url
        self.method = method.upper()
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.headers = dict(headers or {})
        self._external_client = http_client
        self._owned_client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._external_client is not None:
            return self._external_client
        if self._owned_client is None or self._owned_client.is_closed:
            self._owned_client = httpx.AsyncClient(
                timeout=self.timeout_seconds,
                headers=self.headers,
            )
        return self._owned_client

    async def aclose(self) -> None:
        """Close the internally managed HTTP client, if one was created."""
        if self._owned_client is not None and not self._owned_client.is_closed:
            await self._owned_client.aclose()
            self._owned_client = None

    async def notify(self, voice_note: StoredVoiceNote) -> WebhookDeliveryResult:
        """Send an HTTP request with the stored voice note's audio location and metadata."""
        payload = voice_note.to_payload()
        client = self._get_client()
        request_headers = {"Content-Type": "application/json", **self.headers}

        total_attempts = self.max_retries + 1
        last_status: int | None = None
        last_error: str = ""

        for attempt in range(1, total_attempts + 1):
            try:
                response = await client.request(
                    self.method,
                    self.url,
                    json=payload,
                    headers=request_headers,
                    timeout=self.timeout_seconds,
                )
                last_status = response.status_code
                if 200 <= response.status_code < 300:
                    logger.info(
                        "Delivered voice note %s (%s) to %s [HTTP %d, attempt %d/%d]",
                        voice_note.message_id,
                        voice_note.audio_path,
                        self.url,
                        response.status_code,
                        attempt,
                        total_attempts,
                    )
                    return WebhookDeliveryResult(
                        url=self.url,
                        status_code=response.status_code,
                        attempts=attempt,
                        response_body=response.text,
                    )

                last_error = f"HTTP {response.status_code}: {response.text[:300]}"
                if response.status_code not in _RETRYABLE_STATUS_CODES or attempt == total_attempts:
                    raise WebhookDeliveryError(
                        f"Webhook request to {self.url} failed ({last_error})",
                        url=self.url,
                        status_code=response.status_code,
                        attempts=attempt,
                    )
                logger.warning(
                    "Transient webhook failure (%s) on attempt %d/%d; retrying...",
                    last_error,
                    attempt,
                    total_attempts,
                )
            except WebhookDeliveryError:
                raise
            except httpx.HTTPError as exc:
                last_status = None
                last_error = f"{type(exc).__name__}: {exc}"
                if attempt == total_attempts:
                    raise WebhookDeliveryError(
                        f"Webhook request to {self.url} failed after {attempt} attempt(s): {last_error}",
                        url=self.url,
                        status_code=None,
                        attempts=attempt,
                    ) from exc
                logger.warning(
                    "Webhook network error (%s) on attempt %d/%d; retrying...",
                    last_error,
                    attempt,
                    total_attempts,
                )

            if self.retry_backoff_seconds > 0:
                delay = self.retry_backoff_seconds * (2 ** (attempt - 1))
                await asyncio.sleep(delay)

        raise WebhookDeliveryError(
            f"Webhook request to {self.url} failed: {last_error}",
            url=self.url,
            status_code=last_status,
            attempts=total_attempts,
        )
