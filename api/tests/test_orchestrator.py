"""End-to-end orchestration tests covering WhatsApp, STT, Agent, Add-New-User, and Language."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent import AgentRunner, build_graph
from stt import Language, ProviderError, STTEngine, TranscriptionOptions
from whatsapp import ConfirmationResponse, SelfTextMessage, StoredVoiceNote, WhatsAppContact

from api.config import LanguagePreference, ResponseLanguage
from api.database import LedgerDatabase
from api.services import MunimOrchestrator
from api.tools import build_agent_tools

from conftest import (
    FakeExtractor,
    FakeSTTProvider,
    FakeWhatsAppClient,
    default_rule_extractor,
    make_test_settings,
)


def _build_orchestrator(
    tmp_path: Path,
    *,
    stt_provider: FakeSTTProvider | None = None,
    wa_client: FakeWhatsAppClient | None = None,
) -> tuple[MunimOrchestrator, LedgerDatabase, FakeWhatsAppClient, FakeSTTProvider]:
    settings = make_test_settings(tmp_path, whatsapp_enabled=True)
    db = LedgerDatabase(":memory:")
    wa = wa_client or FakeWhatsAppClient()
    provider = stt_provider or FakeSTTProvider()
    stt_engine = STTEngine(provider=provider)
    loop = asyncio.get_running_loop()

    tools = build_agent_tools(
        db=db,
        settings=settings,
        send_whatsapp_message=wa.send_message,
        get_event_loop=lambda: loop,
    )
    graph = build_graph(
        tools=tools,
        extractor=FakeExtractor(default_rule_extractor),
        use_llm_reporter=False,
    )
    orchestrator = MunimOrchestrator(
        settings=settings,
        db=db,
        stt_engine=stt_engine,
        stt_default_options=TranscriptionOptions(include_timestamps=True),
        runner=AgentRunner(graph),
        tools=tools,
        whatsapp=wa,
    )
    return orchestrator, db, wa, provider


@pytest.mark.asyncio
async def test_voice_note_exact_match_high_conf_hinglish_and_english(tmp_path: Path) -> None:
    audio_file = tmp_path / "note.ogg"
    audio_file.write_bytes(b"OggS" + b"\x00" * 64)

    # Hinglish voice note -> Hinglish response
    provider = FakeSTTProvider(
        text="Ramesh ke khate mein 500 udhaar add karo",
        confidence=0.95,
        language=Language.HINGLISH,
    )
    orch, db, wa, _ = _build_orchestrator(tmp_path, stt_provider=provider)
    ramesh = db.create_user(name="Ramesh", phone_number="+919876543210")

    note = StoredVoiceNote(
        audio_path=audio_file,
        filename="note.ogg",
        mimetype="audio/ogg",
        size_bytes=68,
        sha256="abc",
        message_id="m1",
        chat_id="self@c.us",
        sender_id="self@c.us",
        message_type="ptt",
    )
    outcome = await orch.handle_whatsapp_voice_note(note)
    assert outcome is not None
    assert outcome.status == "completed"
    assert outcome.language == ResponseLanguage.HINGLISH
    assert "udhaar add ho gaya" in outcome.response_text
    assert db.get_user(ramesh.id).balance == 500.0  # type: ignore[union-attr]
    assert len(wa.sent_to_self) == 1

    # Switch provider to pure English -> English response
    provider.text = "Ramesh paid 200 rupees"
    provider.language = Language.ENGLISH
    note2 = StoredVoiceNote(
        audio_path=audio_file,
        filename="note.ogg",
        mimetype="audio/ogg",
        size_bytes=68,
        sha256="def",
        message_id="m2",
        chat_id="self@c.us",
        sender_id="self@c.us",
        message_type="ptt",
    )
    outcome2 = await orch.handle_whatsapp_voice_note(note2)
    assert outcome2 is not None
    assert outcome2.status == "completed"
    assert outcome2.language == ResponseLanguage.EN
    assert "Recorded ₹200 payment from Ramesh" in outcome2.response_text
    assert db.get_user(ramesh.id).balance == 300.0  # type: ignore[union-attr]
    db.close()


@pytest.mark.asyncio
async def test_no_fuzzy_match_add_new_user_with_phone_reply_executes_loan(tmp_path: Path) -> None:
    orch, db, wa, _ = _build_orchestrator(tmp_path)

    # Step 1: Voice/text for unknown customer "Vikram" -> offers Add New User
    outcome = await orch.process_text_turn(
        transcript="Vikram add 350 loan",
        stt_confidence=0.95,
        thread_id="t-add-1",
    )
    assert outcome.status == "needs_confirmation"
    assert outcome.proposed_new_user_name == "Vikram"
    assert any(opt.id == "add_new_user" for opt in outcome.options)

    # Step 2: User selects "add_new_user" -> asks for phone number
    awaiting = await orch.handle_whatsapp_confirmation(
        ConfirmationResponse(
            confirmation_id="c1",
            thread_id="t-add-1",
            approved=True,
            selected_option_id="add_new_user",
            selected_label="Add new customer 'Vikram'",
            selected_index=0,
            source="poll",
            responded_at=1.0,
        )
    )
    assert awaiting is not None
    assert awaiting.status == "awaiting_phone"
    assert "phone number" in awaiting.response_text.lower()

    # Step 3: Invalid phone reply prompts again without losing session
    retry = await orch.handle_whatsapp_text_message(
        SelfTextMessage(text="abc", chat_id="self@c.us", message_id="txt1")
    )
    assert retry is not None
    assert retry.status == "awaiting_phone"

    # Step 4: Valid phone reply creates Vikram and executes the ₹350 loan immediately
    done = await orch.handle_whatsapp_text_message(
        SelfTextMessage(text="+91 98111 22233", chat_id="self@c.us", message_id="txt2")
    )
    assert done is not None
    assert done.status == "completed"
    assert "Vikram" in done.response_text
    assert "₹350" in done.response_text

    created = db.get_user_by_phone("+919811122233")
    assert created is not None
    assert created.name == "Vikram"
    assert created.balance == 350.0
    db.close()


@pytest.mark.asyncio
async def test_uncertain_fuzzy_match_on_write_offers_candidates_contact_and_add_new_with_skip(
    tmp_path: Path,
) -> None:
    wa = FakeWhatsAppClient(
        contacts=[
            WhatsAppContact(
                contact_id="919800000999@c.us",
                name="Ramesh Verma",
                phone_number="+919800000999",
                is_my_contact=True,
            )
        ]
    )
    orch, db, wa, _ = _build_orchestrator(tmp_path, wa_client=wa)
    existing = db.create_user(name="Ramesh Kumar", phone_number="+919800000111")

    # Query "Ramesh" matches "Ramesh Kumar" with similarity 0.88 (< 0.90 exact threshold) -> uncertain!
    outcome = await orch.process_text_turn(
        transcript="Ramesh add 400 loan",
        stt_confidence=0.95,
        thread_id="t-uncertain-1",
    )
    assert outcome.status == "needs_confirmation"
    option_ids = [o.id for o in outcome.options]
    assert f"user:{existing.id}" in option_ids
    assert "add_contact:0" in option_ids
    assert "add_new_user" in option_ids
    assert "cancel" in option_ids

    # Choose 1-tap WhatsApp contact suggestion -> creates Ramesh Verma & adds ₹400 immediately
    done = await orch.submit_confirmation(
        thread_id="t-uncertain-1",
        approved=True,
        selected_option_id="add_contact:0",
    )
    assert done.status == "completed"
    verma = db.get_user_by_phone("+919800000999")
    assert verma is not None
    assert verma.name == "Ramesh Verma"
    assert verma.balance == 400.0
    assert db.get_user(existing.id).balance == 0.0  # type: ignore[union-attr]

    # Now test "skip" phone flow on another unknown user
    offer2 = await orch.process_text_turn(
        transcript="Kiran add 150 loan",
        stt_confidence=0.95,
        thread_id="t-skip-1",
    )
    assert offer2.status == "needs_confirmation"
    await orch.submit_confirmation(
        thread_id="t-skip-1",
        approved=True,
        selected_option_id="add_new_user",
    )
    done2 = await orch.submit_phone_reply(thread_id="t-skip-1", text="skip")
    assert done2.status == "completed"
    users = {u.name: u for u in db.list_users()}
    assert "Kiran" in users
    assert users["Kiran"].phone_number is None
    assert users["Kiran"].balance == 150.0
    db.close()


@pytest.mark.asyncio
async def test_manual_language_override_and_remind_all_confirmation(tmp_path: Path) -> None:
    orch, db, wa, _ = _build_orchestrator(tmp_path)
    ramesh = db.create_user(name="Ramesh", phone_number="+919876543210")
    db.add_loan(user_id=ramesh.id, amount=600)

    # Set manual language to English via self-chat command
    await orch.handle_whatsapp_text_message(
        SelfTextMessage(text="lang en", chat_id="self@c.us", message_id="cmd1")
    )
    assert orch.language_preference == LanguagePreference.EN
    assert "Reply language set to English" in wa.sent_to_self[-1][0]

    # Even a Hinglish command now responds and reminds in English
    confirm = await orch.process_text_turn(
        transcript="sabko remind karo",
        stt_confidence=0.95,
        thread_id="t-rem-1",
    )
    assert confirm.status == "needs_confirmation"
    assert confirm.language == ResponseLanguage.EN
    assert "Please confirm:" in confirm.response_text

    final = await orch.submit_confirmation(
        thread_id="t-rem-1",
        approved=True,
        selected_option_id="confirm",
    )
    assert final.status == "completed"
    assert final.language == ResponseLanguage.EN
    assert len(wa.sent_messages) == 1
    assert wa.sent_messages[0][0] == "+919876543210"
    assert "Hello Ramesh" in wa.sent_messages[0][1]
    assert "₹600" in wa.sent_messages[0][1]
    db.close()


@pytest.mark.asyncio
async def test_stt_error_is_isolated_and_reported_to_self_chat(tmp_path: Path) -> None:
    audio_file = tmp_path / "broken.ogg"
    audio_file.write_bytes(b"OggS" + b"\x00" * 32)

    provider = FakeSTTProvider(error=ProviderError("upstream whisper crash"))
    orch, db, wa, _ = _build_orchestrator(tmp_path, stt_provider=provider)

    note = StoredVoiceNote(
        audio_path=audio_file,
        filename="broken.ogg",
        mimetype="audio/ogg",
        size_bytes=36,
        sha256="xyz",
        message_id="m-err",
        chat_id="self@c.us",
        sender_id="self@c.us",
        message_type="ptt",
    )
    result = await orch.handle_whatsapp_voice_note(note)
    assert result is None
    assert len(wa.sent_to_self) == 1
    assert "audio" in wa.sent_to_self[0][0].lower()
    db.close()
