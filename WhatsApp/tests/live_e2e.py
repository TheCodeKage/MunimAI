"""Interactive live end-to-end test for the MunimAI WhatsApp voice-note listener.

Starts a local HTTP webhook receiver, launches WPP_Whatsapp (Chrome), waits for you to
send a voice note to yourself ("Message Yourself"), verifies it is saved in ``data/audio/``
and delivered to the webhook URL, then prints the result and exits.

Run with:
    uv run python WhatsApp/tests/live_e2e.py
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from aiohttp import web

from whatsapp import ProcessedVoiceNote, WhatsAppConfig, WhatsAppVoiceNoteListener

logger = logging.getLogger("whatsapp.live_e2e")


async def run_live_e2e(*, audio_dir: Path, timeout_seconds: float) -> int:
    received_webhooks: list[dict[str, Any]] = []
    done_event = asyncio.Event()
    outcomes: list[ProcessedVoiceNote] = []
    errors: list[Exception] = []

    async def handle_webhook(request: web.Request) -> web.Response:
        payload = await request.json()
        received_webhooks.append(payload)
        logger.info("Local webhook received POST %s: %s", request.path, json.dumps(payload, indent=2))
        return web.json_response({"status": "received", "audio_path": payload.get("audio_path")})

    app = web.Application()
    app.router.add_post("/api/v1/voice-notes", handle_webhook)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()

    sockets = site._server.sockets  # type: ignore[union-attr]
    port = sockets[0].getsockname()[1]
    webhook_url = f"http://127.0.0.1:{port}/api/v1/voice-notes"

    config = WhatsAppConfig(
        webhook_url=webhook_url,
        audio_dir=audio_dir,
        token_dir=Path("data/whatsapp_tokens"),
        session_name="munim-ai",
        headless=False,
        log_qr=True,
    )

    def on_processed(outcome: ProcessedVoiceNote) -> None:
        outcomes.append(outcome)
        done_event.set()

    def on_error(exc: Exception, message: Any) -> None:
        errors.append(exc)
        logger.error("Error handling message %s: %s", message.get("id") if isinstance(message, dict) else message, exc)

    listener = WhatsAppVoiceNoteListener(
        config,
        on_processed=on_processed,
        on_error=on_error,
    )

    print("=" * 72, flush=True)
    print("MunimAI WhatsApp Live End-to-End Test", flush=True)
    print(f"  Audio directory : {audio_dir.resolve()}", flush=True)
    print(f"  Local webhook   : {webhook_url}", flush=True)
    print("  Step 1: Scan the WhatsApp QR code in the Chrome window (if prompted).", flush=True)
    print("  Step 2: Send a voice note to yourself ('Message Yourself' chat).", flush=True)
    print(f"  Waiting up to {int(timeout_seconds)}s...", flush=True)
    print("=" * 72, flush=True)

    try:
        async with listener:
            # Attach lightweight metadata trace to help diagnose any live WA-JS field quirks
            if listener._client is not None and hasattr(listener._client, "events"):
                def _trace_message(msg: Any) -> None:
                    if isinstance(msg, dict):
                        logger.info(
                            "Observed onAnyMessage: type=%r fromMe=%r from=%r to=%r chatId=%r isGroupMsg=%r mimetype=%r",
                            msg.get("type"),
                            msg.get("fromMe"),
                            msg.get("from"),
                            msg.get("to"),
                            msg.get("chatId"),
                            msg.get("isGroupMsg"),
                            msg.get("mimetype"),
                        )

                listener._client.events.on_any_message(_trace_message)

            print(
                f"\nREADY! Connected to WhatsApp Web. Detected self IDs: {sorted(listener.self_ids)}",
                flush=True,
            )
            print("Send a voice note to yourself now...", flush=True)

            try:
                await asyncio.wait_for(done_event.wait(), timeout=timeout_seconds)
            except TimeoutError:
                print(
                    f"\nTIMED OUT after {int(timeout_seconds)}s waiting for a voice note to self.",
                    flush=True,
                )
                return 1
    finally:
        await runner.cleanup()

    if not outcomes or not received_webhooks:
        print(f"\nE2E FAILED: outcomes={len(outcomes)}, webhooks={len(received_webhooks)}, errors={errors}", flush=True)
        return 1

    outcome = outcomes[0]
    webhook_payload = received_webhooks[0]
    saved_path = outcome.voice_note.audio_path

    assert saved_path.is_file(), f"Saved audio file missing: {saved_path}"
    assert saved_path.stat().st_size > 0, f"Saved audio file is empty: {saved_path}"
    assert Path(webhook_payload["audio_path"]).resolve() == saved_path.resolve()

    print("\n" + "=" * 72, flush=True)
    print("E2E TEST PASSED!", flush=True)
    print(f"  Saved audio file : {saved_path}", flush=True)
    print(f"  Size (bytes)     : {outcome.voice_note.size_bytes}", flush=True)
    print(f"  MIME type        : {outcome.voice_note.mimetype}", flush=True)
    print(f"  Webhook HTTP     : {outcome.delivery.status_code} ({outcome.delivery.url})", flush=True)
    print("  Webhook JSON     :", flush=True)
    print(json.dumps(webhook_payload, indent=2), flush=True)
    print("=" * 72, flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run interactive live WhatsApp E2E test.")
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("data/audio"),
        help="Directory to store the recorded voice note (default: data/audio).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Seconds to wait for a voice note after connecting (default: 300).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
    return asyncio.run(run_live_e2e(audio_dir=args.audio_dir, timeout_seconds=args.timeout))


if __name__ == "__main__":
    raise SystemExit(main())
