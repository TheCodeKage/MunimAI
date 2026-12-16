# MunimAI Agent (`agent`)

Editable LangGraph workflow library for **MunimAI**, a voice-first ledger (*khata*) assistant that accepts Roman-script English and Hinglish transcripts from STT and dispatches injected domain tools safely with sensitivity-based confirmation gates.

The package is intentionally decoupled from FastAPI routes, SQLite/ORM persistence, WhatsApp transport, and specific LLM provider SDKs so the main application can inject its own tools, checkpointer, and chat model.

---

## Workflow

```text
START
  -> confidence_check
       --[illegible]--> rerecord_request (discard_session=True) -> END
       --[legible]----> extract_intent_entities
                          --[unknown / error]-----> handle_rejection -> END
                          --[user_query present]--> fuzzy_match_entities -> assess_risk
                          --[target_all / none]---> assess_risk
  -> assess_risk
       --[validation error]------> handle_rejection -> END
       --[needs confirmation]----> reconfirm (LangGraph interrupt)
                                     --[approved]--> execute_tool -> report_result -> END
                                     --[rejected]--> handle_rejection -> END
       --[safe to proceed]-------> execute_tool -> report_result -> END
```

### Supported Intents & Sensitivity Matrix

| Intent | Entities | Sensitivity | Confirmation Policy |
| :--- | :--- | :--- | :--- |
| `fetch_balance` | `user_query` or `target_all` | `low` | Proceeds even on low STT confidence or uncertain fuzzy match |
| `fetch_records` | `user_query` (or `target_all`), `start_datetime`, `end_datetime` | `low` | Proceeds even on low STT confidence or uncertain fuzzy match |
| `fuzzy_match` | `user_query` | `low` | Standalone lookup (reuses `fuzzy_match_entities` lookup) |
| `add_loan` | `user_query`, `amount`, optional `reason`, optional `occurred_at` | `medium` | Confirms if STT confidence is not high **or** fuzzy match is uncertain |
| `remove_loan` | `user_query`, `amount`, optional `reason`, optional `occurred_at` | `medium` | Confirms if STT confidence is not high **or** fuzzy match is uncertain |
| `remind_user` (single) | `user_query`, optional `min_overdue_days` | `medium` | Confirms if STT confidence is not high **or** fuzzy match is uncertain |
| `remind_user` (all) | `target_all=True`, optional `min_overdue_days` | `high` | **Always** confirms, even on high STT confidence |

**Fuzzy-match semantics:** `UserMatch.similarity` is normalized to `[0.0, 1.0]` (`1.0` = exact match). A match is marked uncertain when no candidate is returned, top similarity is below `exact_match_threshold` (`0.90`), or the top two candidates are within `ambiguity_gap_threshold` (`0.10`) of each other.

---

## Package Layout

All source code lives under `src/agent/`:

| Module | Responsibility |
| :--- | :--- |
| `graph.py` | **Graph construction only** (`build_graph()`). Wires nodes, edges, and checkpointer. |
| `routing.py` | `NodeName` enum and pure conditional-edge routing predicates. |
| `nodes.py` | `create_nodes(...)` factory binding tools, extractor, reporter, and config into LangGraph nodes. |
| `policies.py` | Pure deterministic rules: legibility gate, fuzzy evaluation, sensitivity & confirmation policy, slot validation, confirmation prompt building, and boolean/structured decision parsing. |
| `schemas.py` | Pydantic v2 models and enums (`Intent`, `SensitivityLevel`, `SessionStatus`, `ExtractedEntities`, `ExtractionResult`, `UserMatch`, `FuzzyMatchResult`, `ConfirmationRequest`, `ConfirmationDecision`, `ToolExecutionResult`). |
| `state.py` | `AgentState` TypedDict and `create_checkpoint_serializer()` for strict LangGraph msgpack checkpointing. |
| `tools.py` | `AgentTools` injection container and `invoke_tool()` supporting plain callables and LangChain `BaseTool`s. |
| `prompts.py` | Roman-script English + Hinglish extraction prompts and grounded reporting prompts. |
| `llm.py` | `IntentExtractor` / `ResponseReporter` protocols, `LLMIntentExtractor`, `LLMResponseReporter`, `DeterministicResponseReporter`, and provider SDK checks (`ensure_provider_installed`, `load_chat_model`). |
| `runner.py` | FastAPI-friendly `AgentRunner` (`start_turn`, `resume_turn`) returning typed `TurnResponse` models. |
| `config.py` | `GraphConfig` thresholds and defaults. |

---

## Installation (Editable Library)

### Inside Another Member of the `MunimAI` Workspace (e.g., `api/`)

Add `agent` to the consuming member's `pyproject.toml`:

```toml
[project]
dependencies = ["agent"]  # or "agent[gemini]"

[tool.uv.sources]
agent = { workspace = true }
```

Then from the `MunimAI` root:

```powershell
uv sync --all-packages
```

### In an External `uv` Project / Workspace

```powershell
# Base (provider-agnostic)
uv add --editable ../MunimAI/agent

# With an optional LLM provider extra (gemini, openai, anthropic, groq, ollama)
uv add --editable "../MunimAI/agent[gemini]"
```

Or declare it manually in the external project's `pyproject.toml`:

```toml
[project]
dependencies = ["agent"]  # or "agent[gemini]"

[tool.uv.sources]
agent = { path = "../MunimAI/agent", editable = true }
```

### With `pip`

```powershell
pip install -e ../MunimAI/agent
# or with a provider SDK:
pip install -e "../MunimAI/agent[gemini]"
```

LLM provider SDKs are kept optional so `agent` stays provider-agnostic. Calling `load_chat_model(provider, model)` checks that the requested provider's SDK is installed and raises a clear `ImportError` if missing.

---

## Usage

### 1. Define & Inject Domain Tools

Each field in `AgentTools` accepts either a plain Python callable (keyword arguments below) or a LangChain `BaseTool`:

```python
from datetime import datetime
from agent import AgentTools, UserMatch

def fetch_balance(*, user_id: str | None = None, fetch_all: bool = False):
    ...

def fetch_records(
    *,
    user_id: str | None = None,
    start_datetime: datetime | None = None,
    end_datetime: datetime | None = None,
):
    ...

def add_loan(
    *,
    user_id: str,
    amount: float,
    reason: str | None = None,
    occurred_at: datetime | None = None,
):
    ...

def remove_loan(
    *,
    user_id: str,
    amount: float,
    reason: str | None = None,
    occurred_at: datetime | None = None,
):
    ...

def fuzzy_match(*, username: str) -> list[UserMatch]:
    # Return matches with similarity in [0.0, 1.0] (1.0 = exact match)
    ...

def remind_user(
    *,
    user_id: str | None = None,
    remind_all: bool = False,
    min_overdue_days: int | None = None,
):
    ...

tools = AgentTools(
    fetch_balance=fetch_balance,
    fetch_records=fetch_records,
    add_loan=add_loan,
    remove_loan=remove_loan,
    fuzzy_match=fuzzy_match,
    remind_user=remind_user,
)
```

### 2. Build the Graph & Runner

```python
from agent import AgentRunner, GraphConfig, build_graph, load_chat_model

# Provider-agnostic: pass any LangChain BaseChatModel or use load_chat_model()
llm = load_chat_model("gemini", "gemini-3.5-flash-lite")

graph = build_graph(
    tools=tools,
    llm=llm,
    config=GraphConfig(
        illegible_confidence_threshold=0.4,
        high_confidence_threshold=0.8,
        exact_match_threshold=0.9,
        ambiguity_gap_threshold=0.1,
        default_currency="INR",
    ),
    # Optional centralized config (overrides local `config` when provided;
    # can also be set via MUNIMAI_CONFIG_DIR or MUNIMAI_AGENT_CONFIG):
    # config_path="config/agent.toml",
    # Set use_llm_reporter=False (or in config/agent.toml) for deterministic replies
    use_llm_reporter=True,
)
runner = AgentRunner(graph)
```

For production persistence across FastAPI restarts, pass a persistent checkpointer (e.g. `SqliteSaver` or `PostgresSaver`) initialized with `create_checkpoint_serializer()` so `agent.schemas` models serialize cleanly under LangGraph strict msgpack mode:

```python
from agent import build_graph, create_checkpoint_serializer

# Example with langgraph-checkpoint-sqlite:
# checkpointer = SqliteSaver(conn, serde=create_checkpoint_serializer())
# graph = build_graph(tools=tools, llm=llm, checkpointer=checkpointer)
```

### 3. Run & Resume Turns (FastAPI Pattern)

```python
from agent import ConfirmationDecision, SessionStatus

# Turn 1: Incoming STT transcript + confidence score
turn = runner.start_turn(
    transcript="Ramesh ke khate mein 500 udhaar likh de",
    stt_confidence=0.68,
    thread_id="whatsapp-session-123",
)

if turn.discard_session:
    # status == SessionStatus.RERECORD -> ask user to rerecord and drop session
    ...
elif turn.status == SessionStatus.NEEDS_CONFIRMATION:
    # Send turn.confirmation.prompt (and optional turn.confirmation.candidates) to the user
    ...

# Turn 2: Deterministic boolean signal (e.g. WhatsApp Confirm/Cancel button)
final = runner.resume_turn(
    thread_id="whatsapp-session-123",
    decision=True,  # or False to cancel
)

# Or disambiguate among multiple fuzzy candidates / override entities:
final = runner.resume_turn(
    thread_id="whatsapp-session-123",
    decision=ConfirmationDecision(
        approved=True,
        selected_user_id="u2",
        corrected_entities={"amount": 450.0},
    ),
)
```

---

## Observability (Logging)

The library logs through Python's standard `logging` module under the `"agent"` namespace (`agent.runner`, `agent.nodes`, `agent.policies`, `agent.tools`, `agent.llm`, `agent.graph`) and attaches a `NullHandler` so the host app controls handlers and formatting.

- **`INFO`**: Turn start/finish + latency (`ms`), legibility pass, extracted intent + latency, fuzzy-match summary, risk/confirmation decision, interrupt pause/resume, and tool execution latency.
- **`WARNING`**: Illegible transcripts (session discarded), validation errors, and invalid confirmation payloads defaulting conservatively to rejected.
- **`ERROR`**: Full tracebacks (`logger.exception`) for failures in injected extractors, tools, or reporters.
- **`DEBUG`**: Raw transcript text, tool arguments, LLM invocation details, and graph compilation metadata.

Enable logs in your host application:

```python
import logging

logging.basicConfig(level=logging.INFO)
logging.getLogger("agent").setLevel(logging.INFO)  # use logging.DEBUG for raw payloads
```

---

## Testing & Linting

From the `MunimAI` root directory:

```powershell
# Lint
ruff check agent/src agent/test

# Run unit & integration tests (with strict LangGraph msgpack enabled)
$env:LANGGRAPH_STRICT_MSGPACK='true'
.\.venv\Scripts\python.exe -m unittest discover -s agent/test -v
```
