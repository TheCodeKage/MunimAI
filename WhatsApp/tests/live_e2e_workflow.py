"""Barebones live end-to-end test for the MunimAI WhatsApp library:

1. Receive a voice note from self-chat and store it in ``data/audio/``.
2. Ask the user for confirmation in self-chat (WhatsApp Poll, with text-reply fallback).
3. If ``--to`` is provided and confirmed, send ``--message`` to ``--to`` as the logged-in user.
4. Report the result back to the user in self-chat.

Run voice note + confirmation only:
    uv run python WhatsApp/tests/live_e2e_workflow.py

Run full 4-step workflow including sending to another contact:
    uv run python WhatsApp/tests/live_e2e_workflow.py --to +91XXXXXXXXXX --message "Hello from MunimAI"
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path
from typing import Any

from whatsapp import ConfirmOption, StoredVoiceNote, WhatsAppClient, WhatsAppConfig

logger = logging.getLogger("whatsapp.live_e2e_workflow")


async def run_workflow_e2e(
    *,
    to: str | None,
    message: str,
    audio_dir: Path,
    headless: bool,
    timeout_seconds: float,
) -> int:
    voice_note_queue: asyncio.Queue[StoredVoiceNote] = asyncio.Queue()

    config = WhatsAppConfig(
        audio_dir=audio_dir,
        token_dir=Path("data/whatsapp_tokens"),
        session_name="munim-ai",
        headless=headless,
        log_qr=True,
        webhook_url=None,
    )

    wa = WhatsAppClient(
        config,
        on_voice_note=voice_note_queue.put_nowait,
    )

    print("=" * 72, flush=True)
    print("MunimAI WhatsApp Barebones E2E Test", flush=True)
    print(f"  Audio dir       : {audio_dir.resolve()}", flush=True)
    print(f"  Target number   : {to or '(skipped — voice note + confirmation only)'}", flush=True)
    if to:
        print(f"  Message to send : {message!r}", flush=True)
    print(f"  Headless        : {headless}", flush=True)
    print("=" * 72, flush=True)

    async with wa:
        # Lightweight diagnostic trace for live poll responses
        if wa._client is not None and hasattr(wa._client, "events"):
            def _trace_poll(event: Any) -> None:
                logger.info("Observed raw onPollResponse: %r", event)

            wa._client.events.on("onPollResponse", _trace_poll)

        print(
            f"\n[1] Connected! self_chat_id={wa.self_chat_id}, self_ids={sorted(wa.self_ids)}",
            flush=True,
        )
        print("    Send a voice note to yourself ('Message Yourself' chat) now...", flush=True)

        note = await asyncio.wait_for(voice_note_queue.get(), timeout=timeout_seconds)
        assert note.audio_path.is_file() and note.audio_path.stat().st_size > 0
        print(
            f"\n[2] Voice note saved: {note.audio_path} ({note.size_bytes} bytes, {note.mimetype})",
            flush=True,
        )

        if to:
            prompt = f"Voice note received ({note.filename}).\nSend \"{message}\" to {to}?"
            options = [
                ConfirmOption(id="send", label="Yes, send it"),
                ConfirmOption(id="cancel", label="Cancel", cancels=True),
            ]
        else:
            prompt = f"Voice note received ({note.filename}). Confirm this test action?"
            options = [
                ConfirmOption(id="confirm", label="Confirm"),
                ConfirmOption(id="cancel", label="Cancel", cancels=True),
            ]

        print(
            "    Sending confirmation prompt to self-chat. Tap an option (or reply 1/2)...",
            flush=True,
        )
        decision = await wa.confirm(
            prompt=prompt,
            options=options,
            thread_id="live-e2e-test",
            quoted_message_id=note.message_id,
            timeout_seconds=timeout_seconds,
        )
        print(
            f"\n[3] Confirmation received via {decision.source}: "
            f"approved={decision.approved}, option_id={decision.selected_option_id!r}, "
            f"label={decision.selected_label!r}",
            flush=True,
        )

        if to and decision.approved:
            sent_other = await wa.send_message(to, message)
            print(
                f"    Sent message to {sent_other.chat_id} (id={sent_other.message_id})",
                flush=True,
            )
            summary = f"Done! Sent \"{message}\" to {sent_other.chat_id}."
        elif decision.approved:
            summary = f"Confirmed ({decision.selected_label} via {decision.source})!"
        else:
            summary = f"Cancelled ({decision.selected_label} via {decision.source})."

        sent_self = await wa.send_to_self(summary, quoted_message_id=note.message_id)
        print(
            f"\n[4] Reported result back to self-chat (id={sent_self.message_id}): {summary}",
            flush=True,
        )

    print("\n" + "=" * 72, flush=True)
    print("E2E TEST PASSED!", flush=True)
    print("=" * 72, flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Barebones live E2E test: self voice note -> confirm -> optional send -> reply to self."
    )
    parser.add_argument("--to", default=None, help="Optional recipient phone number or WhatsApp JID.")
    parser.add_argument(
        "--message",
        default="Hello from MunimAI",
        help="Message text to send when --to is provided (default: 'Hello from MunimAI').",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        default=Path("data/audio"),
        help="Directory to store the recorded voice note (default: data/audio).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run Chrome headlessly using the saved session.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="Timeout in seconds for each interactive wait step (default: 300).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
    return asyncio.run(
        run_workflow_e2e(
            to=args.to,
            message=args.message,
            audio_dir=args.audio_dir,
            headless=args.headless,
            timeout_seconds=args.timeout,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
