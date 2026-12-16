# `api` — MunimAI FastAPI Orchestration Wrapper

Main FastAPI application connecting `whatsapp`, `stt`, `agent`, and the SQLite ledger database (`data/assistant.db`).

## Responsibilities

1. **End-to-End Orchestration (`api.services.MunimOrchestrator`)**:
   - Captures WhatsApp self-chat voice notes, runs STT (`stt` + pluggable `faster-whisper` default), executes the LangGraph `agent` workflow, manages confirmations, and replies to self-chat.
2. **Domain Tools (`api.tools`)**:
   - Injects all 6 tools (`fetch_balance`, `fetch_records`, `add_loan`, `remove_loan`, `fuzzy_match`, `remind_user`) into `agent.AgentTools`.
   - `remind_user` dispatches WhatsApp messages to customers with positive balances and saved phone numbers, reporting reminded, skipped, and failed targets.
3. **SQLAlchemy 2.0 Ledger (`api.database.LedgerDatabase`)**:
   - `users`: `(id, name, normalized_name, balance, phone_number, created_at, updated_at)`
   - `transactions`: `(id, user_id, amount_delta, reason, occurred_at, created_at)`
   - `app_settings`: persistent runtime preferences (e.g. language override)
   - SQLAlchemy 2.0 ORM (`DeclarativeBase` + `sessionmaker`) with SQLite WAL mode, E.164 phone normalization via `phonenumbers` (default region `IN`), and `rapidfuzz`-powered normalized fuzzy matching.
4. **Add-New-User Onboarding**:
   - When fuzzy match returns **no match** (on any user-targeted intent) or an **uncertain/low-probability match** on write intents (`add_loan`, `remove_loan`), MunimAI offers to add the customer (including 1-tap suggestions from WhatsApp contacts when available).
   - Choosing "Add new customer" prompts for their phone number in self-chat (accepting a number, `skip`, or `cancel`), creates the user, and immediately executes the original deferred action.
5. **Predefined Bilingual Prompts (`api.messages`)**:
   - Generates all confirmation prompts, final results, errors, and customer reminders from predefined templates in **English** (when the user spoke/typed English) or **Hinglish / Romanized Hindi** otherwise.
   - Optional manual language overrides (`auto` | `en` | `hinglish`) for both your reply language and outgoing customer reminders via `config/settings.toml`, `PATCH /api/v1/settings/language`, or WhatsApp self-chat commands.
6. **WhatsApp Self-Chat Settings & Customer Commands**:
   - `/help`, `/settings`, `/users`
   - `/add <name> [phone]`, `/phone <name> <phone|clear>`, `/rename <old> -> <new>`, `/delete <name>` (all using fuzzy matching + disambiguation/delete confirmation polls)
   - `/importcontacts [query]`, `/lang <auto|en|hinglish>`, `/reminderlang <auto|en|hinglish>`

## Running the Server

Always run with **`workers=1`** so `WPP_Whatsapp` maintains exclusive ownership of `data/whatsapp_tokens/`:

```powershell
# Using the installed console script
uv run munim-api

# Or directly via uvicorn
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000 --workers 1
```

For headless HTTP-only development without launching Chrome/WhatsApp:

```powershell
$env:MUNIMAI_WHATSAPP_ENABLED = "false"
uv run munim-api
```

## Key HTTP Endpoints

- `GET /health` — Service health, DB user count, STT provider, WhatsApp connection state
- `GET /api/v1/settings/language`, `PATCH /api/v1/settings/language` — Get/set `auto` | `en` | `hinglish`
- `GET/POST /api/v1/users`, `GET/PATCH/DELETE /api/v1/users/{user_id}`, `GET /api/v1/users/search?q=...`
- `GET /api/v1/users/whatsapp-contacts`, `POST /api/v1/users/import-contacts`
- `GET /api/v1/transactions`, `POST /api/v1/transactions/loan`, `POST /api/v1/transactions/repayment`
- `POST /api/v1/voice-notes`, `POST /api/v1/voice-notes/upload`, `POST /api/v1/turns/text`
- `POST /api/v1/confirmations/{thread_id}`, `POST /api/v1/confirmations/{thread_id}/phone`, `GET /api/v1/sessions/pending`

## Testing & Linting

```powershell
.\.venv\Scripts\python.exe -m pytest api/tests -v
ruff check api/src api/tests
```
