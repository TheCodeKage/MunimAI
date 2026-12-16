# MunimAI

**MunimAI** is a voice-first, bilingual (**English & Hinglish / Romanized Hindi**) personal ledger (*khata*) assistant built on **WhatsApp**, **FastAPI**, **LangGraph**, **Faster-Whisper**, and **SQLAlchemy**.

Send voice notes to yourself on WhatsApp (*"Message Yourself"*) to record loans (*udhaar*), log repayments (*jama*), check balances, review transaction history, and send payment reminders directly to customers—complete with deterministic safety confirmations, fuzzy customer matching, and automatic new-customer onboarding.

---

## Key Features

- **Voice-First WhatsApp Workflow:** Send voice notes to your own WhatsApp self-chat in English, Hindi, or Hinglish; MunimAI transcribes, extracts intent/entities, updates your SQLite ledger, and replies in self-chat.
- **Bilingual Replies & Separate Reminder Language:** Uses predefined templates in **English** when you speak/type English and **Hinglish (Romanized Hindi)** otherwise. Both your reply language and outgoing customer reminder language can be independently overridden (`auto` | `en` | `hinglish`).
- **Deterministic Risk & Confirmation Gates:**
  - **Low-confidence / illegible audio** → prompts to rerecord and discards the session.
  - **Read queries (`fetch_balance`, `fetch_records`, `fuzzy_match`)** → auto-execute immediately.
  - **Write actions (`add_loan`, `remove_loan`, single `remind_user`)** → send an interactive **WhatsApp Poll** (with automatic numbered-text fallback) whenever STT confidence is not high or fuzzy matching is uncertain/ambiguous (e.g., disambiguating between *Raman* and *Naman*).
  - **Bulk reminders (`remind_user` all)** → **always** require explicit confirmation.
- **Fuzzy Customer Matching & New-Customer Onboarding:** Powered by `rapidfuzz` and `phonenumbers` (E.164 normalization). When a spoken customer isn't found (or has a low-probability match on a loan action), MunimAI offers **1-tap addition from your saved WhatsApp contacts** or lets you add them manually by replying with a phone number (or `skip`) before automatically completing your original request.
- **WhatsApp Self-Chat Management Commands:** Manage settings and customers (`/help`, `/settings`, `/users`, `/add`, `/phone`, `/rename`, `/delete`, `/importcontacts`, `/lang`, `/reminderlang`) directly from WhatsApp self-chat with fuzzy name matching and safety confirmations.
- **Persistent State & Observability:** SQLAlchemy 2.0 SQLite ledger (`data/assistant.db`), persistent LangGraph `SqliteSaver` checkpoints (`data/checkpoints.db`) so pending confirmations survive restarts, REST API + Swagger UI (`/docs`), and rotating UTF-8 logs (`data/logs/munim.log`).
- **Modular & Provider-Agnostic:** Built as four cleanly decoupled editable `uv` workspace packages so you can swap the LLM provider (Gemini, OpenAI, Anthropic, Groq, Ollama) or STT provider (`faster-whisper` default or any cloud/local ASR) without rewriting business logic.

---

## Architecture & Workspace Layout

```text
WhatsApp Self-Chat (Voice Note / Poll Vote / Self-Chat Command)
       │
       ▼
  whatsapp/  (WPP_Whatsapp in-process async client)
       │  downloads voice note -> data/audio/
       ▼
     api/    (FastAPI + MunimOrchestrator + SQLAlchemy 2.0 + Bilingual Templates)
       ├──► stt/    (Zero-dep Romanizer, confidence calibration, language/style detection)
       │              ▲ FasterWhisperSTTProvider (default, pluggable)
       ├──► agent/  (LangGraph workflow: confidence -> LLM NLU -> fuzzy -> risk -> interrupt -> tool)
       └──► data/assistant.db (users, transactions, app_settings) + data/checkpoints.db
```

| Directory | Role | Docs |
| :--- | :--- | :--- |
| `api/` | Main FastAPI wrapper, `MunimOrchestrator`, SQLAlchemy 2.0 ledger, `FasterWhisperSTTProvider`, predefined English/Hinglish templates, REST endpoints, and `munim-api` CLI | [api/README.md](api/README.md) |
| `agent/` | Provider-agnostic LangGraph workflow, deterministic risk/confirmation policies, and strict msgpack checkpoint serializer | [agent/README.md](agent/README.md) |
| `stt/` | Zero-dependency Speech-to-Text pipeline with Devanagari-to-Hinglish Romanization, calibrated confidence scoring, and pluggable provider protocols | [stt/README.md](stt/README.md) |
| `WhatsApp/` | In-process `WPP_Whatsapp` client for self voice-note capture, interactive Polls + text fallback, self-chat commands, contact lookup, and outbound contact messaging | [WhatsApp/README.md](WhatsApp/README.md) |
| `config/` | Centralized TOML configuration: `settings.toml`, `agent.toml`, `stt.toml`, `WhatsApp.toml` | — |
| `data/` | Runtime storage (created automatically): `assistant.db`, `checkpoints.db`, `audio/`, `whatsapp_tokens/`, `logs/munim.log` | — |

---

## Prerequisites

- **Python 3.13+**
- **[`uv`](https://docs.astral.sh/uv/)** package & workspace manager
- **Google Chrome** (used by `WPP_Whatsapp` / Playwright to connect to WhatsApp Web; or leave `channel = ""` in `config/WhatsApp.toml` to use bundled Chromium)
- **An LLM API key** — defaults to Google Gemini (`GEMINI_API_KEY`) via `config/agent.toml`

---

## Installation & Setup

### 1. Clone & Install Workspace Dependencies

From the repository root (`MunimAI/`):

```powershell
uv sync --all-packages
```

This creates `.venv/` and installs all four workspace packages (`api`, `agent`, `stt`, `whatsapp`) in editable mode along with FastAPI, SQLAlchemy 2.0, `faster-whisper`, `rapidfuzz`, `phonenumbers`, `pydantic-settings`, and `WPP-Whatsapp`.

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and set at minimum:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

> All TOML settings in `config/` can also be overridden via `MUNIMAI_*` and `WHATSAPP_*` environment variables (see `.env.example`).

### 3. Review Configuration Files (`config/`)

- **`config/settings.toml`** — App currency (`INR` / `₹`), default reply & reminder language (`auto`), default phone region (`IN`), DB/checkpoint paths, fuzzy-match thresholds, logging levels, and `whatsapp.enabled`.
- **`config/agent.toml`** — Confidence/fuzzy thresholds (`illegible_confidence_threshold = 0.4`, `high_confidence_threshold = 0.8`, `exact_match_threshold = 0.9`, `ambiguity_gap_threshold = 0.1`) and LLM model (`provider = "gemini"`, `model = "gemini-3.5-flash-lite"`).
- **`config/stt.toml`** — Audio preprocessing, Romanization, and `[stt.provider]` (`type = "faster_whisper"`, `model_size = "small"`, `device = "cpu"`, `compute_type = "int8"`).
- **`config/WhatsApp.toml`** — Browser/session settings (`headless = false` for initial QR pairing), `confirmation_mode = "poll"`, timeout (`300s`), and group/broadcast safety guards.

### 4. First-Time Launch & WhatsApp QR Pairing

Start the server (always with **`workers=1`** because `WPP_Whatsapp` holds an exclusive lock on `data/whatsapp_tokens/`):

```powershell
uv run munim-api
```

1. A Chrome window will open to WhatsApp Web showing a QR code (also logged in the terminal).
2. On your phone, open **WhatsApp → Linked Devices → Link a Device** and scan the QR code.
3. Wait a few seconds until the logs show:
   ```text
   MunimAI startup complete (db=data\assistant.db, stt=faster-whisper-small, whatsapp_connected=True, lang=auto)
   ```
4. *(Optional)* After the session is saved in `data/whatsapp_tokens/`, you can set `headless = true` in `config/WhatsApp.toml` (or `WHATSAPP_HEADLESS=true` in `.env`) to run silently in the background on future launches.
5. On the first voice note, `faster-whisper-small` downloads its weights once (~480 MB) into HuggingFace's local cache; subsequent runs are local and fast.

### Headless HTTP-Only Development Mode (No Chrome / WhatsApp)

To test the HTTP API, STT, agent, and database without launching WhatsApp Web:

```powershell
$env:MUNIMAI_WHATSAPP_ENABLED = "false"
uv run munim-api
```

Then open interactive Swagger docs at `http://127.0.0.1:8000/docs` or check `http://127.0.0.1:8000/health`.

---

## Using MunimAI on WhatsApp

### Voice Notes (Send to "Message Yourself")

| Intent | Example Voice Notes | Sensitivity & Confirmation |
| :--- | :--- | :--- |
| **Add Loan** | *"Ramesh ke khate mein 500 udhaar likh do"* / *"Add 500 rupees to Ramesh's tab for groceries"* | **Medium** — confirms if STT confidence `< 0.80` or fuzzy match uncertain |
| **Remove Loan / Payment** | *"Ramesh ne 200 rupaye de diye"* / *"Ramesh paid 200 rupees"* | **Medium** — confirms if STT confidence `< 0.80` or fuzzy match uncertain |
| **Fetch Balance** | *"Ramesh ke kitne paise bache hain?"* / *"Show all balances"* | **Low** — runs immediately |
| **Fetch Records** | *"Ramesh ka pichle hafte ka hisaab dikhao"* / *"Show Ramesh's records"* | **Low** — runs immediately |
| **Find Customer** | *"Ramesh naam ka customer dhundho"* | **Low** — runs immediately |
| **Remind Single Customer** | *"Ramesh ko reminder bhej do"* / *"Remind Ramesh"* | **Medium** — confirms if STT confidence `< 0.80` or fuzzy match uncertain |
| **Remind All Customers** | *"Sabko payment reminder bhej do"* / *"Remind everyone overdue by 7 days"* | **High** — **always** confirms before messaging customers |

> **Note:** Payment reminders are only sent to customers with a **positive pending balance (`balance > 0`)** and a **saved phone number**; zero-balance or missing-phone accounts are reported as skipped.

### Self-Chat Settings & Customer Commands

Type any of these directly in your WhatsApp self-chat (customer names use fuzzy matching with disambiguation polls when multiple names are close):

| Command | Action |
| :--- | :--- |
| `/help` | Show all available commands |
| `/settings` (or `/status`) | Show reply language, reminder language, customer count, and total pending balance |
| `/users` | List all customers with current balance and phone number |
| `/add <name> [phone]` | Add a customer directly (or pick from matching WhatsApp contacts / reply with phone or `skip`) |
| `/phone <name> <phone\|clear>` | Update or clear a customer's phone number (E.164 normalized) |
| `/rename <old name> -> <new name>` | Rename a customer |
| `/delete <name>` | Permanently delete a customer and their transactions (**always** asks confirmation via poll) |
| `/importcontacts [query]` | Bulk-import saved WhatsApp contacts into the ledger |
| `/lang <auto\|en\|hinglish>` | Set your self-chat reply language |
| `/reminderlang <auto\|en\|hinglish>` | Set outgoing customer payment reminder language independently |

---

## REST API Overview

When running (`http://127.0.0.1:8000`), interactive OpenAPI docs are available at `/docs`:

- **Health & Settings:** `GET /health`, `GET/PATCH /api/v1/settings/language`
- **Customers:** `GET/POST /api/v1/users`, `GET/PATCH/DELETE /api/v1/users/{user_id}`, `GET /api/v1/users/search?q=...`, `GET /api/v1/users/{user_id}/records`
- **WhatsApp Contacts:** `GET /api/v1/users/whatsapp-contacts`, `POST /api/v1/users/import-contacts`
- **Transactions:** `GET /api/v1/transactions`, `POST /api/v1/transactions/loan`, `POST /api/v1/transactions/repayment`
- **Voice & Text Turns:** `POST /api/v1/voice-notes/upload`, `POST /api/v1/voice-notes`, `POST /api/v1/turns/text`
- **Confirmations & Sessions:** `POST /api/v1/confirmations/{thread_id}`, `POST /api/v1/confirmations/{thread_id}/phone`, `GET /api/v1/sessions/pending`

---

## Swapping LLM or STT Providers

- **LLM Provider (`config/agent.toml`):** Install the matching extra (e.g., `agent[openai]`, `agent[anthropic]`, `agent[groq]`, `agent[ollama]`) and update `[agent.llm]`:
  ```toml
  [agent.llm]
  provider = "openai"
  model = "gpt-4o-mini"
  ```
- **STT Provider (`config/stt.toml` / `api/src/api/stt_provider.py`):** Implement the structural `stt.STTProvider` or `stt.AsyncSTTProvider` protocol and register a factory in `DEFAULT_STT_PROVIDER_FACTORIES` (or inject `stt_provider=...` into `create_app()`).

---

## Testing & Linting

Run all unit & integration tests from the repository root:

```powershell
$env:LANGGRAPH_STRICT_MSGPACK = "true"

# API unit & integration tests (fast, no Whisper weights needed)
.\.venv\Scripts\python.exe -m pytest api/tests -m "not e2e" -v

# WhatsApp library tests
.\.venv\Scripts\python.exe -m pytest WhatsApp/tests -v

# Agent graph & config tests
.\.venv\Scripts\python.exe -m unittest discover -s agent/test -p "test_config.py" -v
.\.venv\Scripts\python.exe -m unittest discover -s agent/test -p "test_graph.py" -v

# STT unit tests
.\.venv\Scripts\python.exe -m pytest stt/tests -m "not e2e" -v
```

Run full-stack E2E tests (requires cached `faster-whisper-small` model and local audio fixtures; `live_llm` also requires `GEMINI_API_KEY` + internet):

```powershell
$env:LANGGRAPH_STRICT_MSGPACK = "true"

# Offline real-audio full-stack E2E (Whisper + SQLAlchemy + SqliteSaver + FastAPI + WhatsAppClient)
.\.venv\Scripts\python.exe -m pytest api/tests/test_e2e_pipeline.py -m "e2e and not live_llm" -v

# Live Gemini + real-audio E2E
.\.venv\Scripts\python.exe -m pytest api/tests/test_e2e_pipeline.py -m "live_llm" -v
```

> **Reproducing Real-Audio Tests:** Voice recordings are intentionally excluded from git for privacy (`stt/tests/fixtures/*.ogg` is gitignored). To run the real-audio STT and full-stack E2E tests locally, record short `.ogg` (Opus) voice clips matching these utterances and place them in `stt/tests/fixtures/`:
> - `friend_voice.ogg` — *"Naman ke naam pe sau rupaye udhaar chadha do"*
> - `add_to_tab_en.ogg` — *"Add 100 rupees to Naman's tab"*
> - `paid_100_hi.ogg` — *"Naman ne sau rupaye de diye"*
> - `kitne_paise_bache_hi.ogg` — *"Naman ke kitne paise bache hain"*
> - `hisaab_ab_tak_hi.ogg` — *"Naman ka ab tak ka hisaab kar do"*

---

## Troubleshooting

- **Chrome closes right after scanning QR (`Session page is closed`):** This can happen once during initial WhatsApp Web device sync—simply re-run `uv run munim-api` and keep the Chrome window open while testing.
- **Profile lock error on `data/whatsapp_tokens/`:** Make sure only one instance of `munim-api` is running and always keep `workers=1`.
- **Voice note rejected as illegible (`rerecord`):** `config/agent.toml` rejects transcripts with calibrated STT confidence `< 0.40`. Speak clearly or lower `illegible_confidence_threshold` if testing in noisy environments.
- **Logs:** Live server activity (including STT confidence, extracted intents, fuzzy scores, and WhatsApp receipts) is written to both stdout and `data/logs/munim.log`.
