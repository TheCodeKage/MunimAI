"""Tests for WhatsApp self-chat settings & fuzzy-matched customer management commands."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent import AgentRunner, build_graph
from stt import STTEngine, TranscriptionOptions
from whatsapp import SelfTextMessage, WhatsAppContact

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


def _setup(
    tmp_path: Path,
    *,
    contacts: list[WhatsAppContact] | None = None,
) -> tuple[MunimOrchestrator, LedgerDatabase, FakeWhatsAppClient]:
    settings = make_test_settings(tmp_path, whatsapp_enabled=True)
    db = LedgerDatabase(":memory:")
    wa = FakeWhatsAppClient(contacts=contacts or [])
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
    orch = MunimOrchestrator(
        settings=settings,
        db=db,
        stt_engine=STTEngine(provider=FakeSTTProvider()),
        stt_default_options=TranscriptionOptions(),
        runner=AgentRunner(graph),
        tools=tools,
        whatsapp=wa,
    )
    return orch, db, wa


def _msg(text: str, msg_id: str = "m1") -> SelfTextMessage:
    return SelfTextMessage(text=text, chat_id="self@c.us", message_id=msg_id)


@pytest.mark.asyncio
async def test_help_settings_users_and_separate_reminder_language(tmp_path: Path) -> None:
    orch, db, wa = _setup(tmp_path)
    ramesh = db.create_user(name="Ramesh", phone_number="+919876543210")
    db.add_loan(user_id=ramesh.id, amount=500)

    # /help & /users in default Hinglish
    help_out = await orch.handle_whatsapp_text_message(_msg("/help"))
    assert help_out is not None and "/reminderlang" in help_out.response_text

    users_out = await orch.handle_whatsapp_text_message(_msg("/users"))
    assert users_out is not None and "Ramesh" in users_out.response_text and "₹500" in users_out.response_text

    # Set reply language = English, reminder language = Hinglish
    await orch.handle_whatsapp_text_message(_msg("/lang en"))
    await orch.handle_whatsapp_text_message(_msg("/reminderlang hinglish"))
    assert orch.language_preference == LanguagePreference.EN
    assert orch.reminder_language_preference == LanguagePreference.HINGLISH

    settings_out = await orch.handle_whatsapp_text_message(_msg("/settings"))
    assert settings_out is not None
    assert "Reply language: en" in settings_out.response_text
    assert "Reminder language: hinglish" in settings_out.response_text

    # Remind all: confirmation + summary are in English, but outbound customer message is in Hinglish!
    confirm = await orch.process_text_turn(
        transcript="remind all",
        stt_confidence=0.95,
        thread_id="t-remlang",
    )
    assert confirm.language == ResponseLanguage.EN
    assert "Please confirm:" in confirm.response_text

    done = await orch.submit_confirmation(
        thread_id="t-remlang",
        approved=True,
        selected_option_id="confirm",
    )
    assert done.status == "completed"
    assert done.language == ResponseLanguage.EN
    assert "Sent payment reminder" in done.response_text
    assert len(wa.sent_messages) == 1
    assert "Namaste Ramesh" in wa.sent_messages[0][1]
    assert "₹500" in wa.sent_messages[0][1]
    db.close()


@pytest.mark.asyncio
async def test_add_user_command_direct_contact_and_awaiting_phone(tmp_path: Path) -> None:
    contacts = [
        WhatsAppContact(
            contact_id="919811100001@c.us",
            name="Priya Sharma",
            phone_number="+919811100001",
            is_my_contact=True,
        )
    ]
    orch, db, wa = _setup(tmp_path, contacts=contacts)

    # 1. /add with inline phone number -> created immediately (normalized to +91...)
    out1 = await orch.handle_whatsapp_text_message(_msg("/add Ramesh Kumar 9876543210"))
    assert out1 is not None and out1.status == "completed"
    ramesh = db.get_user_by_phone("+919876543210")
    assert ramesh is not None and ramesh.name == "Ramesh Kumar"

    # 2. /add matching WhatsApp contact -> offers 1-tap contact poll
    out2 = await orch.handle_whatsapp_text_message(_msg("/add Priya"))
    assert out2 is not None and out2.status == "needs_confirmation"
    assert any(o.id == "add_contact:0" for o in out2.options)
    res2 = await orch.submit_confirmation(
        thread_id=out2.thread_id,
        approved=True,
        selected_option_id="add_contact:0",
    )
    assert res2.status == "completed"
    assert db.get_user_by_phone("+919811100001") is not None

    # 3. /add with no contact match -> asks for phone -> reply 'skip'
    out3 = await orch.handle_whatsapp_text_message(_msg("/add Kiran"))
    assert out3 is not None and out3.status == "awaiting_phone"
    done3 = await orch.handle_whatsapp_text_message(_msg("skip"))
    assert done3 is not None and done3.status == "completed"
    assert any(u.name == "Kiran" and u.phone_number is None for u in db.list_users())
    db.close()


@pytest.mark.asyncio
async def test_fuzzy_phone_update_rename_and_delete_with_disambiguation(tmp_path: Path) -> None:
    orch, db, _ = _setup(tmp_path)
    await orch.handle_whatsapp_text_message(_msg("/lang en"))

    vishnu = db.create_user(name="vishnoo", phone_number="+919000000001")
    raman = db.create_user(name="Raman", phone_number="+919000000002")
    naman = db.create_user(name="Naman", phone_number="+919000000003")
    db.add_loan(user_id=naman.id, amount=250)

    # 1. Fuzzy /rename on single confident typo match
    ren = await orch.handle_whatsapp_text_message(_msg("/rename vishno -> Vishnu"))
    assert ren is not None and ren.status == "completed"
    assert db.get_user(vishnu.id).name == "Vishnu"  # type: ignore[union-attr]

    # 2. Fuzzy /phone on single confident match & clear phone
    ph1 = await orch.handle_whatsapp_text_message(_msg("/phone vishn 9811122233"))
    assert ph1 is not None and ph1.status == "completed"
    assert db.get_user(vishnu.id).phone_number == "+919811122233"  # type: ignore[union-attr]

    ph_clear = await orch.handle_whatsapp_text_message(_msg("/phone Vishnu clear"))
    assert ph_clear is not None and ph_clear.status == "completed"
    assert db.get_user(vishnu.id).phone_number is None  # type: ignore[union-attr]

    # 3. Ambiguous /phone between Raman & Naman -> sends disambiguation poll -> pick Naman
    ph_amb = await orch.handle_whatsapp_text_message(_msg("/phone aman 9822233344"))
    assert ph_amb is not None and ph_amb.status == "needs_confirmation"
    opt_ids = {o.id for o in ph_amb.options}
    assert f"user:{raman.id}" in opt_ids and f"user:{naman.id}" in opt_ids

    ph_done = await orch.submit_confirmation(
        thread_id=ph_amb.thread_id,
        approved=True,
        selected_option_id=f"user:{naman.id}",
    )
    assert ph_done.status == "completed"
    assert db.get_user(naman.id).phone_number == "+919822233344"  # type: ignore[union-attr]
    assert db.get_user(raman.id).phone_number == "+919000000002"  # type: ignore[union-attr]

    # 4. /delete ALWAYS confirms — cancelling keeps user; approving deletes only chosen user
    del_single = await orch.handle_whatsapp_text_message(_msg("/delete Vishn"))
    assert del_single is not None and del_single.status == "needs_confirmation"
    del_cancel = await orch.submit_confirmation(
        thread_id=del_single.thread_id,
        approved=False,
        selected_option_id="cancel",
    )
    assert del_cancel.status == "cancelled"
    assert db.get_user(vishnu.id) is not None

    del_amb = await orch.handle_whatsapp_text_message(_msg("/delete aman"))
    assert del_amb is not None and del_amb.status == "needs_confirmation"
    del_ok = await orch.submit_confirmation(
        thread_id=del_amb.thread_id,
        approved=True,
        selected_option_id=f"user:{naman.id}",
    )
    assert del_ok.status == "completed"
    assert db.get_user(naman.id) is None
    assert db.get_user(raman.id) is not None
    db.close()


@pytest.mark.asyncio
async def test_import_contacts_command(tmp_path: Path) -> None:
    contacts = [
        WhatsAppContact(
            contact_id="919800010001@c.us",
            name="Amit",
            phone_number="+919800010001",
            is_my_contact=True,
        ),
        WhatsAppContact(
            contact_id="919800010002@c.us",
            name="Stranger",
            phone_number="+919800010002",
            is_my_contact=False,
        ),
    ]
    orch, db, _ = _setup(tmp_path, contacts=contacts)
    out = await orch.handle_whatsapp_text_message(_msg("/importcontacts"))
    assert out is not None and out.status == "completed"
    assert out.data["imported"] == 1
    assert db.get_user_by_phone("+919800010001") is not None
    assert db.get_user_by_phone("+919800010002") is None
    db.close()
