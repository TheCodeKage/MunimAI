# `whatsapp` — Editable WhatsApp Library for MunimAI

Editable subproject of the `MunimAI` `uv` workspace built on [`WPP_Whatsapp`](https://github.com/3mora2/WPP_Whatsapp).

Provides four core capabilities in-process for `api/` (FastAPI):
1. **Self voice-note listener:** Captures voice notes sent to self ("Message Yourself"), saves them atomically into `data/audio/`, and invokes `on_voice_note(StoredVoiceNote)`.
2. **Self-chat confirmations:** Sends a single-select WhatsApp Poll (with automatic numbered-text fallback) via `request_confirmation()` / `confirm()`, listens to both `onPollResponse` and self-chat text replies, and emits deterministic `ConfirmationResponse` decisions.
3. **Self-chat messaging:** `send_to_self(text, quoted_message_id=...)` returns results, status, and errors to the user's self-chat without triggering echo loops.
4. **Contact messaging:** `send_message(to, text, quoted_message_id=...)` sends messages to other contacts as the logged-in user (blocks groups/broadcasts by default).

## Quick Start (FastAPI `lifespan`)

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI
from whatsapp import ConfirmOption, ConfirmationResponse, StoredVoiceNote, WhatsAppClient, WhatsAppConfig

@asynccontextmanager
async def lifespan(app: FastAPI):
    async def handle_voice_note(note: StoredVoiceNote) -> None:
        # 1. Transcribe note.audio_path with `stt`
        # 2. Run `agent` turn
        # 3. Reply with results or ask confirmation:
        await wa.send_to_self(f"Saved {note.filename}", quoted_message_id=note.message_id)

    async def handle_confirmation(resp: ConfirmationResponse) -> None:
        # Pass ConfirmationDecision(approved=resp.approved, selected_user_id=resp.selected_option_id)
        # into `agent.resume_turn(thread_id=resp.thread_id, decision=...)`
        await wa.send_to_self(f"Got choice: {resp.selected_label} (approved={resp.approved})")

    wa = WhatsAppClient(
        WhatsAppConfig.load("config/WhatsApp.toml"),
        on_voice_note=handle_voice_note,
        on_confirmation=handle_confirmation,
    )
    async with wa:
        app.state.whatsapp = wa
        yield

app = FastAPI(lifespan=lifespan)
```

> **Important:** Run `uvicorn` with `workers=1` because `WPP_Whatsapp` holds an exclusive lock on the Chrome profile in `data/whatsapp_tokens/`.

## Configuration

All options live in `config/WhatsApp.toml` and can be overridden via `WHATSAPP_*` environment variables (see `.env.example`).

After scanning the QR code once, set `headless = true` in `config/WhatsApp.toml` (or `WHATSAPP_HEADLESS=true`) for headless background runs.

## Standalone Webhook CLI (Optional)

If you still want to run the voice-note listener as a standalone webhook forwarder:

```bash
uv run munim-whatsapp --webhook-url http://127.0.0.1:8000/api/v1/voice-notes
```
