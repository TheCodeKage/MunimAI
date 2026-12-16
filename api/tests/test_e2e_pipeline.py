"""Full-stack End-to-End tests wiring WhatsAppClient, real FasterWhisper STT, Agent, and SQLAlchemy."""

from __future__ import annotations

import base64
import os
import re
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

from agent import ExtractedEntities, ExtractionResult, Intent
from stt import contains_devanagari
from whatsapp import WhatsAppClient, WhatsAppConfig

from api.config import AppSettings, DatabaseSettings, LanguagePreference, LoggingSettings
from api.database import LedgerDatabase
from api.main import create_app
from api.stt_provider import FasterWhisperSTTProvider

ROOT_DIR = Path(__file__).resolve().parents[2]
FIXTURES_DIR = ROOT_DIR / "stt" / "tests" / "fixtures"
CONFIG_DIR = ROOT_DIR / "config"


def _has_cached_whisper_small() -> bool:
    cache_dir = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--Systran--faster-whisper-small"
        / "snapshots"
    )
    if not cache_dir.is_dir():
        return False
    return any(p.is_dir() and (p / "model.bin").is_file() for p in cache_dir.iterdir())


def _bilingual_transcript_extractor(transcript: str, _ref: datetime) -> ExtractionResult:
    """Deterministic parser for real Whisper Romanized Hindi + English ledger utterances."""
    lower = transcript.lower()

    # Extract customer name (fixtures all target "Naman" or "Ramesh")
    name = "Naman" if "nam" in lower else ("Ramesh" if "ramesh" in lower else "Unknown")

    # Extract numeric or Hindi-word amount ("100", "sau", "500", "paanch sau")
    num_match = re.search(r"\b(\d+(?:\.\d+)?)\b", lower)
    if num_match:
        amount: float | None = float(num_match.group(1))
    elif "sau" in lower or "so " in lower:
        amount = 100.0
    else:
        amount = None

    if "sabko remind" in lower or "remind all" in lower:
        return ExtractionResult(
            intent=Intent.REMIND_USER,
            entities=ExtractedEntities(target_all=True),
        )
    if "remind" in lower:
        return ExtractionResult(
            intent=Intent.REMIND_USER,
            entities=ExtractedEntities(user_query=name),
        )
    if "hisab" in lower or "hisaab" in lower or "record" in lower:
        return ExtractionResult(
            intent=Intent.FETCH_RECORDS,
            entities=ExtractedEntities(user_query=name),
        )
    if "bache" in lower or "balance" in lower or "kitne paise" in lower:
        return ExtractionResult(
            intent=Intent.FETCH_BALANCE,
            entities=ExtractedEntities(user_query=name),
        )
    if "de diye" in lower or "paid" in lower or "jama" in lower or "diye" in lower:
        return ExtractionResult(
            intent=Intent.REMOVE_LOAN,
            entities=ExtractedEntities(user_query=name, amount=amount or 100.0),
        )
    if "chadha" in lower or "udhar" in lower or "udhaar" in lower or "add" in lower or "tab" in lower:
        return ExtractionResult(
            intent=Intent.ADD_LOAN,
            entities=ExtractedEntities(user_query=name, amount=amount or 100.0),
        )
    return ExtractionResult(intent=Intent.UNKNOWN, entities=ExtractedEntities())


class _ExtractorAdapter:
    def extract(self, transcript: str, reference_datetime: datetime) -> ExtractionResult:
        return _bilingual_transcript_extractor(transcript, reference_datetime)


class _WireWPPClient:
    """Minimal WPP_Whatsapp wire-level fake to test the REAL ``WhatsAppClient`` end-to-end."""

    def __init__(self, *, contacts: list[dict[str, Any]] | None = None) -> None:
        self._listeners: dict[str, list[Callable[..., Any]]] = {}
        self.events = self
        self.messages = self
        self.sent_texts: list[tuple[str, str, str | None]] = []
        self.sent_polls: list[tuple[str, str, list[str]]] = []
        self.media_by_id: dict[str, str] = {}
        self._contacts = contacts or []
        self._counter = 0

    def on_any_message(self, cb: Callable[..., Any]) -> Callable[[], None]:
        return self.on("onAnyMessage", cb)

    def on(self, event_name: str, cb: Callable[..., Any]) -> Callable[[], None]:
        self._listeners.setdefault(event_name, []).append(cb)
        return lambda: self._listeners[event_name].remove(cb)

    async def emit(self, event_name: str, payload: dict[str, Any]) -> None:
        for cb in list(self._listeners.get(event_name, ())):
            res = cb(payload)
            if hasattr(res, "__await__"):
                await res

    async def connect(self) -> _WireWPPClient:
        return self

    async def close(self) -> None:
        return None

    async def getWid(self) -> str:
        return "919999999999@c.us"

    async def getHostDevice(self) -> dict[str, Any]:
        return {"id": "919999999999@c.us"}

    async def getAllContacts_(self) -> list[dict[str, Any]]:
        return list(self._contacts)

    async def downloadMedia(self, message_id: str) -> str:
        return self.media_by_id[message_id]

    async def send_text(self, chat_id: str, text: str, options: dict[str, Any] | None = None) -> dict[str, Any]:
        self._counter += 1
        quoted = options.get("quotedMsg") if isinstance(options, dict) else None
        self.sent_texts.append((chat_id, text, quoted))
        return {"id": f"true_{chat_id}_BOT_{self._counter}"}

    async def reply(self, chat_id: str, text: str, quoted_message_id: str) -> dict[str, Any]:
        self._counter += 1
        self.sent_texts.append((chat_id, text, quoted_message_id))
        return {"id": f"true_{chat_id}_BOT_{self._counter}"}

    async def send_poll_message(
        self,
        chat_id: str,
        prompt: str,
        choices: list[str],
        _poll_options: dict[str, Any],
    ) -> dict[str, Any]:
        self._counter += 1
        self.sent_polls.append((chat_id, prompt, list(choices)))
        return {"id": f"true_{chat_id}_POLL_{self._counter}"}


@pytest.fixture(scope="module")
def real_whisper_provider() -> FasterWhisperSTTProvider:
    """Load local cached faster-whisper-small once per module for fast E2E execution."""
    if not (FIXTURES_DIR / "friend_voice.ogg").is_file():
        pytest.skip("Local real-audio fixtures not present in stt/tests/fixtures/ (see README.md).")
    if not _has_cached_whisper_small():
        pytest.skip("Cached Systran/faster-whisper-small snapshot not found locally.")
    provider = FasterWhisperSTTProvider(
        model_size="small",
        device="cpu",
        compute_type="int8",
        local_files_only=True,
    )
    provider.warmup()
    return provider


@pytest.mark.e2e
class TestFullPipelineRealAudioE2E:
    """End-to-end tests exercising real Whisper audio, SQLAlchemy, SqliteSaver, FastAPI, and WhatsAppClient."""

    def test_http_full_ledger_lifecycle_with_real_english_and_hindi_clips(
        self,
        tmp_path: Path,
        real_whisper_provider: FasterWhisperSTTProvider,
    ) -> None:
        settings = AppSettings(
            name="MunimAI-E2E",
            currency="INR",
            currency_symbol="₹",
            language=LanguagePreference.AUTO,
            default_phone_region="IN",
            whatsapp_enabled=False,
            config_dir=CONFIG_DIR,
            settings_config_path=CONFIG_DIR / "settings.toml",
            agent_config_path=CONFIG_DIR / "agent.toml",
            stt_config_path=CONFIG_DIR / "stt.toml",
            whatsapp_config_path=CONFIG_DIR / "WhatsApp.toml",
            database=DatabaseSettings(
                path=tmp_path / "e2e_ledger.db",
                checkpoint_path=tmp_path / "e2e_checkpoints.db",
            ),
            logging=LoggingSettings(level="INFO", log_file=tmp_path / "e2e.log"),
        )
        app = create_app(
            settings=settings,
            stt_provider=real_whisper_provider,
            extractor=_ExtractorAdapter(),
        )

        with TestClient(app) as client:
            # 1. Hindi clip "friend_voice.ogg" when "Naman" is NOT in DB -> offers Add-New-User in Hinglish!
            r1 = client.post(
                "/api/v1/voice-notes/upload",
                files={"audio": ("friend_voice.ogg", (FIXTURES_DIR / "friend_voice.ogg").read_bytes(), "audio/ogg")},
                data={"thread_id": "e2e-add-naman"},
            )
            assert r1.status_code == 200
            body1 = r1.json()
            assert body1["language"] == "hinglish"
            assert body1["transcript"] and not contains_devanagari(body1["transcript"])
            assert body1["status"] == "needs_confirmation"
            assert body1["proposed_new_user_name"] == "Naman"
            assert "koi customer nahi mila" in body1["response_text"]

            # Confirm Add-New-User -> enters awaiting_phone
            c1 = client.post(
                "/api/v1/confirmations/e2e-add-naman",
                json={"approved": True, "selected_option_id": "add_new_user"},
            )
            assert c1.status_code == 200
            assert c1.json()["status"] == "awaiting_phone"

            # Provide Indian phone without country code -> libphonenumber normalizes to +91...
            p1 = client.post(
                "/api/v1/confirmations/e2e-add-naman/phone",
                json={"text": "9876543210"},
            )
            assert p1.status_code == 200
            done1 = p1.json()
            assert done1["status"] == "completed"
            assert "+919876543210" in done1["response_text"]
            assert "₹100" in done1["response_text"]

            # Verify persisted in SQLAlchemy DB
            users = client.get("/api/v1/users").json()["users"]
            assert len(users) == 1
            naman_id = users[0]["user_id"]
            assert users[0]["name"] == "Naman"
            assert users[0]["phone_number"] == "+919876543210"
            assert users[0]["balance"] == 100.0

            # 2. English clip "add_to_tab_en.ogg" -> adds another ₹100 in English!
            r2 = client.post(
                "/api/v1/voice-notes/upload",
                files={"audio": ("add_to_tab_en.ogg", (FIXTURES_DIR / "add_to_tab_en.ogg").read_bytes(), "audio/ogg")},
                data={"thread_id": "e2e-en-add"},
            )
            assert r2.status_code == 200
            body2 = r2.json()
            assert body2["language"] == "en"
            # Whisper confidence may be <0.80 or >=0.80; handle confirmation if triggered
            if body2["status"] == "needs_confirmation":
                body2 = client.post(
                    "/api/v1/confirmations/e2e-en-add",
                    json={"approved": True, "selected_option_id": "confirm"},
                ).json()
            assert body2["status"] == "completed"
            assert "Added ₹100 loan to Naman" in body2["response_text"]
            assert "₹200" in body2["response_text"]

            # 3. Hindi clip "paid_100_hi.ogg" -> removes ₹100 in Hinglish!
            r3 = client.post(
                "/api/v1/voice-notes/upload",
                files={"audio": ("paid_100_hi.ogg", (FIXTURES_DIR / "paid_100_hi.ogg").read_bytes(), "audio/ogg")},
                data={"thread_id": "e2e-hi-pay"},
            )
            assert r3.status_code == 200
            body3 = r3.json()
            assert body3["language"] == "hinglish"
            if body3["status"] == "needs_confirmation":
                body3 = client.post(
                    "/api/v1/confirmations/e2e-hi-pay",
                    json={"approved": True, "selected_option_id": "confirm"},
                ).json()
            assert body3["status"] == "completed"
            assert "jama/kam ho gaya" in body3["response_text"]
            assert "₹100" in body3["response_text"]

            # 4. Hindi clip "kitne_paise_bache_hi.ogg" -> fetches balance (LOW sensitivity, auto-runs!)
            r4 = client.post(
                "/api/v1/voice-notes/upload",
                files={
                    "audio": (
                        "kitne_paise_bache_hi.ogg",
                        (FIXTURES_DIR / "kitne_paise_bache_hi.ogg").read_bytes(),
                        "audio/ogg",
                    )
                },
            )
            assert r4.status_code == 200
            body4 = r4.json()
            assert body4["status"] == "completed"
            assert body4["language"] == "hinglish"
            assert "₹100" in body4["response_text"]

            # 5. Hindi clip "hisaab_ab_tak_hi.ogg" -> fetches all 3 ledger records!
            r5 = client.post(
                "/api/v1/voice-notes/upload",
                files={
                    "audio": (
                        "hisaab_ab_tak_hi.ogg",
                        (FIXTURES_DIR / "hisaab_ab_tak_hi.ogg").read_bytes(),
                        "audio/ogg",
                    )
                },
            )
            assert r5.status_code == 200
            body5 = r5.json()
            assert body5["status"] == "completed"
            assert body5["language"] == "hinglish"
            assert "3 entries" in body5["response_text"]

            # Verify rotating log file was written cleanly
            assert (tmp_path / "e2e.log").is_file()
            assert client.get(f"/api/v1/users/{naman_id}").json()["balance"] == 100.0

    @pytest.mark.asyncio
    async def test_whatsapp_client_wire_e2e_voice_poll_phone_and_reminder(
        self,
        tmp_path: Path,
        real_whisper_provider: FasterWhisperSTTProvider,
    ) -> None:
        """Full async WhatsApp flow: real voice note -> poll tap -> self-chat phone -> remind_user."""
        wire = _WireWPPClient(
            contacts=[
                {
                    "id": {"_serialized": "919876500111@c.us", "user": "919876500111"},
                    "name": "Naman Agrawal",
                    "isMyContact": True,
                    "isGroup": False,
                }
            ]
        )
        wa_config = WhatsAppConfig(
            audio_dir=tmp_path / "audio",
            token_dir=tmp_path / "tokens",
            webhook_url=None,
            confirmation_mode="poll",
        )
        wa_client = WhatsAppClient(wa_config, client=wire)

        settings = AppSettings(
            name="MunimAI-WA-E2E",
            whatsapp_enabled=True,
            config_dir=CONFIG_DIR,
            settings_config_path=CONFIG_DIR / "settings.toml",
            agent_config_path=CONFIG_DIR / "agent.toml",
            stt_config_path=CONFIG_DIR / "stt.toml",
            whatsapp_config_path=CONFIG_DIR / "WhatsApp.toml",
            database=DatabaseSettings(
                path=tmp_path / "wa_e2e.db",
                checkpoint_path=tmp_path / "wa_cp.db",
            ),
            logging=LoggingSettings(level="WARNING", log_file=None),
        )
        app = create_app(
            settings=settings,
            stt_provider=real_whisper_provider,
            extractor=_ExtractorAdapter(),
            whatsapp_client=wa_client,
        )

        async with app.router.lifespan_context(app):
            # 1. User sends real Hindi voice note to self -> triggers Add-New-User poll with WhatsApp contact option!
            ogg_bytes = (FIXTURES_DIR / "friend_voice.ogg").read_bytes()
            vn_msg_id = "true_919999999999@c.us_VN_1"
            wire.media_by_id[vn_msg_id] = base64.b64encode(ogg_bytes).decode("ascii")
            await wire.emit(
                "onAnyMessage",
                {
                    "id": vn_msg_id,
                    "from": "919999999999@c.us",
                    "to": "919999999999@c.us",
                    "fromMe": True,
                    "type": "ptt",
                    "mimetype": "audio/ogg; codecs=opus",
                },
            )

            assert len(wire.sent_polls) == 1
            poll_chat, poll_prompt, poll_choices = wire.sent_polls[0]
            assert poll_chat == "919999999999@c.us"
            assert "koi customer nahi mila" in poll_prompt
            # 1-tap WhatsApp contact suggestion ("Naman Agrawal") appears first!
            assert any("Naman Agrawal" in c for c in poll_choices)

            # 2. User taps the 1-tap WhatsApp contact poll choice!
            pending = wa_client.pending_confirmations[0]
            await wire.emit(
                "onPollResponse",
                {
                    "msgId": pending.message_id,
                    "selectedOptions": [{"name": poll_choices[0], "localId": 0}],
                },
            )

            # Verify Naman Agrawal was created with WhatsApp phone AND ₹100 loan added!
            db: LedgerDatabase = app.state.db
            naman = db.get_user_by_phone("+919876500111")
            assert naman is not None
            assert naman.name == "Naman Agrawal"
            assert naman.balance == 100.0
            assert any("₹100" in text for _, text, _ in wire.sent_texts)

            # 3. User switches language manually via self-chat text command: "lang en"
            await wire.emit(
                "onAnyMessage",
                {
                    "id": "true_919999999999@c.us_CMD_LANG",
                    "from": "919999999999@c.us",
                    "to": "919999999999@c.us",
                    "fromMe": True,
                    "type": "chat",
                    "body": "lang en",
                },
            )
            assert any("Reply language set to English" in text for _, text, _ in wire.sent_texts)

            # 4. Trigger remind_user(all) -> poll confirmation -> approve -> sends English WhatsApp reminder to Naman!
            orch = app.state.orchestrator
            rem_offer = await orch.process_text_turn(
                transcript="sabko remind karo",
                stt_confidence=0.95,
                thread_id="wa-remind-all",
            )
            await orch._dispatch_outcome_to_whatsapp(rem_offer)
            assert len(wire.sent_polls) == 2

            rem_pending = wa_client.pending_confirmations[0]
            await wire.emit(
                "onPollResponse",
                {
                    "msgId": rem_pending.message_id,
                    "selectedOptions": [{"name": "Confirm", "localId": 0}],
                },
            )

            # Outbound reminder delivered directly to Naman Agrawal's WhatsApp JID in English!
            customer_msgs = [
                (chat, txt) for chat, txt, _ in wire.sent_texts if chat == "919876500111@c.us"
            ]
            assert len(customer_msgs) == 1
            assert "Hello Naman Agrawal" in customer_msgs[0][1]
            assert "₹100" in customer_msgs[0][1]


@pytest.mark.e2e
@pytest.mark.live_llm
def test_live_gemini_and_real_whisper_e2e(
    tmp_path: Path,
    real_whisper_provider: FasterWhisperSTTProvider,
) -> None:
    """Full live E2E test with REAL FasterWhisper + REAL Gemini LLM + REAL SQLAlchemy DB."""
    for candidate in (ROOT_DIR / ".env", ROOT_DIR / "agent" / ".env"):
        if candidate.is_file():
            load_dotenv(candidate, override=False)

    if not os.environ.get("GEMINI_API_KEY"):
        pytest.skip("GEMINI_API_KEY not set; skipping live Gemini E2E test.")

    settings = AppSettings(
        name="MunimAI-Live-E2E",
        whatsapp_enabled=False,
        config_dir=CONFIG_DIR,
        settings_config_path=CONFIG_DIR / "settings.toml",
        agent_config_path=CONFIG_DIR / "agent.toml",
        stt_config_path=CONFIG_DIR / "stt.toml",
        whatsapp_config_path=CONFIG_DIR / "WhatsApp.toml",
        database=DatabaseSettings(
            path=tmp_path / "live_e2e.db",
            checkpoint_path=tmp_path / "live_cp.db",
        ),
        logging=LoggingSettings(level="INFO", log_file=None),
    )
    app = create_app(
        settings=settings,
        stt_provider=real_whisper_provider,
    )

    with TestClient(app) as client:
        # Seed customer "Naman"
        created = client.post(
            "/api/v1/users",
            json={"name": "Naman", "phone_number": "+919876543210"},
        )
        assert created.status_code == 201
        naman_id = created.json()["user_id"]

        # Real English voice note -> Real Whisper -> Real Gemini -> Real SQLAlchemy DB!
        r_en = client.post(
            "/api/v1/voice-notes/upload",
            files={
                "audio": (
                    "add_to_tab_en.ogg",
                    (FIXTURES_DIR / "add_to_tab_en.ogg").read_bytes(),
                    "audio/ogg",
                )
            },
            data={"thread_id": "live-en-1"},
        )
        assert r_en.status_code == 200
        res_en = r_en.json()
        assert res_en["language"] == "en"
        assert res_en["intent"] == "add_loan"
        if res_en["status"] == "needs_confirmation":
            res_en = client.post(
                "/api/v1/confirmations/live-en-1",
                json={"approved": True, "selected_option_id": "confirm"},
            ).json()
        assert res_en["status"] == "completed"
        assert client.get(f"/api/v1/users/{naman_id}").json()["balance"] == 100.0

        # Real Hindi voice note -> Real Whisper -> Real Gemini -> Fetch Balance in Hinglish!
        r_hi = client.post(
            "/api/v1/voice-notes/upload",
            files={
                "audio": (
                    "kitne_paise_bache_hi.ogg",
                    (FIXTURES_DIR / "kitne_paise_bache_hi.ogg").read_bytes(),
                    "audio/ogg",
                )
            },
        )
        assert r_hi.status_code == 200
        res_hi = r_hi.json()
        assert res_hi["status"] == "completed"
        assert res_hi["language"] == "hinglish"
        assert res_hi["intent"] == "fetch_balance"
        assert "₹100" in res_hi["response_text"]
