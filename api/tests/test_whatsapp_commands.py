"""Tests for WhatsApp self-chat settings & fuzzy-matched customer management commands."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from agent import AgentRunner, build_graph
from stt import STTEngine, TranscriptionOptions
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


def _msg(text: str, msg_id: str = "m1", quoted_id: str | None = None) -> SelfTextMessage:
    return SelfTextMessage(
        text=text,
        chat_id="self@c.us",
        message_id=msg_id,
        quoted_message_id=quoted_id,
    )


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


@pytest.mark.asyncio
async def test_swipe_reply_undo_requires_confirmation_and_leaves_no_db_trace(tmp_path: Path) -> None:
    audio_file = tmp_path / "vn1.ogg"
    audio_file.write_bytes(b"OggS" + b"\x00" * 40)

    settings = make_test_settings(tmp_path, whatsapp_enabled=True)
    db = LedgerDatabase(":memory:")
    wa = FakeWhatsAppClient()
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
    stt_provider = FakeSTTProvider(text="Vishnu add 500 loan", confidence=0.72)
    orch = MunimOrchestrator(
        settings=settings,
        db=db,
        stt_engine=STTEngine(provider=stt_provider),
        stt_default_options=TranscriptionOptions(),
        runner=AgentRunner(graph),
        tools=tools,
        whatsapp=wa,
    )
    await orch.handle_whatsapp_text_message(_msg("/lang en", msg_id="cmd_lang"))

    vishnu = db.create_user(name="Vishnu", phone_number="+919800099999")

    # 1. Voice note triggers confirmation poll for adding ₹500 to Vishnu
    vn = StoredVoiceNote(
        audio_path=audio_file,
        filename="vn1.ogg",
        mimetype="audio/ogg",
        size_bytes=44,
        sha256="abc",
        message_id="true_777888999@lid_VN500_out",
        chat_id="self@c.us",
        sender_id="self@c.us",
        message_type="ptt",
    )
    first = await orch.handle_whatsapp_voice_note(vn)
    assert first is not None and first.status == "needs_confirmation"
    poll_msg_id = wa.confirmations_sent[-1]["message_id"]

    # Approve the loan
    confirm_resp = ConfirmationResponse(
        confirmation_id="conf_1",
        approved=True,
        selected_option_id="confirm",
        selected_label="Confirm",
        selected_index=0,
        source="poll",
        responded_at=1.0,
        thread_id=first.thread_id,
        raw_message_id=poll_msg_id,
    )
    done = await orch.handle_whatsapp_confirmation(confirm_resp)
    assert done is not None and done.status == "completed"
    assert db.get_user(vishnu.id).balance == 500.0  # type: ignore[union-attr]
    assert len(db.get_records(user_id=vishnu.id)) == 1
    final_bot_msg_id = f"self_{len(wa.sent_to_self)}"

    # Also add a later unrelated ₹200 loan so we verify only the undone thread is removed
    tx_later, _ = db.add_loan(user_id=vishnu.id, amount=200, reason="tea", thread_id="other_thread")
    assert db.get_user(vishnu.id).balance == 700.0  # type: ignore[union-attr]

    # 2. Undo without swipe-right -> usage prompt
    no_quote = await orch.handle_whatsapp_text_message(_msg("undo", msg_id="u_noquote"))
    assert no_quote is not None and no_quote.status == "error"
    assert "swipe right" in no_quote.response_text.lower()

    # 3. Swipe-right 'undo' on the BOT'S FINAL REPLY -> asks confirmation; cancelling keeps ₹500 intact
    undo_ask1 = await orch.handle_whatsapp_text_message(
        _msg("undo", msg_id="u_req1", quoted_id=final_bot_msg_id)
    )
    assert undo_ask1 is not None and undo_ask1.status == "needs_confirmation"
    assert "Confirm undo:" in undo_ask1.response_text
    assert "₹500" in undo_ask1.response_text and "Vishnu" in undo_ask1.response_text

    undo_cancel = await orch.submit_confirmation(
        thread_id=undo_ask1.thread_id,
        approved=False,
        selected_option_id="cancel",
    )
    assert undo_cancel.status == "cancelled"
    assert db.get_user(vishnu.id).balance == 700.0  # type: ignore[union-attr]
    assert len(db.get_records(user_id=vishnu.id)) == 2

    # 4. Swipe-right 'undo' on the ORIGINAL VOICE NOTE (using alternate @c.us JID with same stanza!)
    undo_ask2 = await orch.handle_whatsapp_text_message(
        _msg("undo", msg_id="u_req2", quoted_id="true_919876543210@c.us_VN500")
    )
    assert undo_ask2 is not None and undo_ask2.status == "needs_confirmation"

    undo_done = await orch.submit_confirmation(
        thread_id=undo_ask2.thread_id,
        approved=True,
        selected_option_id="confirm",
    )
    assert undo_done.status == "completed"
    assert "Undone:" in undo_done.response_text
    assert db.get_user(vishnu.id).balance == 200.0  # type: ignore[union-attr]
    # Hard-deleted: only the later ₹200 row remains, NO -500 compensating row
    remaining = db.get_records(user_id=vishnu.id)
    assert [r.id for r in remaining] == [tx_later.id]
    assert db.resolve_thread_by_message_id(poll_msg_id) is None
    assert db.resolve_thread_by_message_id(final_bot_msg_id) is None

    # 5. Trying to undo the same thread again (e.g. via poll message) -> nothing to undo
    undo_again = await orch.handle_whatsapp_text_message(
        _msg("undo", msg_id="u_req3", quoted_id=poll_msg_id)
    )
    assert undo_again is not None and undo_again.status == "error"
    assert "No undoable transaction" in undo_again.response_text
    db.close()


@pytest.mark.asyncio
async def test_undo_keeps_created_user_and_ignores_reminders_and_cancels_pending(
    tmp_path: Path,
) -> None:
    audio_file = tmp_path / "vn_new.ogg"
    audio_file.write_bytes(b"OggS" + b"\x00" * 40)

    settings = make_test_settings(tmp_path, whatsapp_enabled=True)
    db = LedgerDatabase(":memory:")
    wa = FakeWhatsAppClient()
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
    stt_provider = FakeSTTProvider(text="Kiran add 300 loan", confidence=0.95)
    orch = MunimOrchestrator(
        settings=settings,
        db=db,
        stt_engine=STTEngine(provider=stt_provider),
        stt_default_options=TranscriptionOptions(),
        runner=AgentRunner(graph),
        tools=tools,
        whatsapp=wa,
    )
    await orch.handle_whatsapp_text_message(_msg("/lang en", msg_id="cmd_en"))

    # 1. Unknown customer Kiran -> add_user_offer -> awaiting_phone -> skip -> creates user + adds ₹300 loan
    vn = StoredVoiceNote(
        audio_path=audio_file,
        filename="vn_new.ogg",
        mimetype="audio/ogg",
        size_bytes=44,
        sha256="def",
        message_id="true_self@c.us_VNKIRAN",
        chat_id="self@c.us",
        sender_id="self@c.us",
        message_type="ptt",
    )
    offer = await orch.handle_whatsapp_voice_note(vn)
    assert offer is not None and offer.status == "needs_confirmation"

    await orch.handle_whatsapp_confirmation(
        ConfirmationResponse(
            confirmation_id="c_add",
            approved=True,
            selected_option_id="add_new_user",
            selected_label="Add new customer 'Kiran'",
            selected_index=0,
            source="poll",
            responded_at=1.0,
            thread_id=offer.thread_id,
        )
    )
    phone_msg_id = "true_self@c.us_PHONESKIP"
    created_and_added = await orch.handle_whatsapp_text_message(_msg("skip", msg_id=phone_msg_id))
    assert created_and_added is not None and created_and_added.status == "completed"

    users = db.list_users()
    assert len(users) == 1 and users[0].name == "Kiran" and users[0].balance == 300.0
    kiran_id = users[0].id

    # Swipe-right 'undo' on the phone reply message -> confirms & reverts ₹300 loan, KEEPING Kiran user
    undo_req = await orch.handle_whatsapp_text_message(
        _msg("/undo", msg_id="u_kiran", quoted_id=phone_msg_id)
    )
    assert undo_req is not None and undo_req.status == "needs_confirmation"
    undo_ok = await orch.submit_confirmation(
        thread_id=undo_req.thread_id,
        approved=True,
        selected_option_id="confirm",
    )
    assert undo_ok.status == "completed"
    kiran = db.get_user(kiran_id)
    assert kiran is not None  # User creation is NOT undone
    assert kiran.balance == 0.0
    assert db.get_records(user_id=kiran_id) == []

    # 2. Reminder-only thread -> undo reports nothing to undo
    ramesh = db.create_user(name="Ramesh", phone_number="+919811122233")
    db.add_loan(user_id=ramesh.id, amount=400)
    stt_provider.text = "remind all"
    vn_rem = StoredVoiceNote(
        audio_path=audio_file,
        filename="vn_rem.ogg",
        mimetype="audio/ogg",
        size_bytes=44,
        sha256="ghi",
        message_id="true_self@c.us_VNREM",
        chat_id="self@c.us",
        sender_id="self@c.us",
        message_type="ptt",
    )
    rem_confirm = await orch.handle_whatsapp_voice_note(vn_rem)
    assert rem_confirm is not None and rem_confirm.status == "needs_confirmation"
    await orch.submit_confirmation(
        thread_id=rem_confirm.thread_id,
        approved=True,
        selected_option_id="confirm",
    )
    rem_undo = await orch.handle_whatsapp_text_message(
        _msg("undo", msg_id="u_rem", quoted_id="true_self@c.us_VNREM")
    )
    assert rem_undo is not None and rem_undo.status == "error"
    assert "No undoable transaction" in rem_undo.response_text
    assert db.get_user(ramesh.id).balance == 400.0  # type: ignore[union-attr]

    # 3. Replying 'undo' to a still-pending confirmation cancels it cleanly
    stt_provider.text = "Ramesh add 100 loan"
    stt_provider.confidence = 0.72
    vn_pend = StoredVoiceNote(
        audio_path=audio_file,
        filename="vn_pend.ogg",
        mimetype="audio/ogg",
        size_bytes=44,
        sha256="jkl",
        message_id="true_self@c.us_VNPEND",
        chat_id="self@c.us",
        sender_id="self@c.us",
        message_type="ptt",
    )
    pend_out = await orch.handle_whatsapp_voice_note(vn_pend)
    assert pend_out is not None and pend_out.status == "needs_confirmation"
    cancel_out = await orch.handle_whatsapp_text_message(
        _msg("undo", msg_id="u_pend", quoted_id="true_self@c.us_VNPEND")
    )
    assert cancel_out is not None and cancel_out.status == "cancelled"
    assert orch.list_pending_sessions() == []
    db.close()


@pytest.mark.asyncio
async def test_import_contacts_query_multiple_matches_uses_multi_select_poll(tmp_path: Path) -> None:
    contacts = [
        WhatsAppContact(
            contact_id="919800010001@c.us",
            name="Amit Sharma",
            phone_number="+919800010001",
            is_my_contact=True,
        ),
        WhatsAppContact(
            contact_id="919800010002@c.us",
            name="Amit Patel",
            phone_number="+919800010002",
            is_my_contact=True,
        ),
        WhatsAppContact(
            contact_id="919800010003@c.us",
            name="Amit Verma",
            phone_number="+919800010003",
            is_my_contact=False,
        ),
        WhatsAppContact(
            contact_id="919800010004@c.us",
            name="Vishnu Gupta",
            phone_number="+919800010004",
            is_my_contact=True,
        ),
    ]
    orch, db, wa = _setup(tmp_path, contacts=contacts)
    await orch.handle_whatsapp_text_message(_msg("/lang en"))

    # 1. Multiple matches -> MUST NOT auto-add all; sends multi-select poll with Confirm & Cancel
    out = await orch.handle_whatsapp_text_message(_msg("/importcontacts amit"))
    assert out is not None
    assert out.status == "needs_confirmation"
    assert out.multi_select is True
    assert db.list_users() == []  # Nothing imported yet!
    assert wa.confirmations_sent[-1]["multi_select"] is True
    assert any(o.submits for o in out.options)
    assert any(o.cancels for o in out.options)
    contact_opts = [o for o in out.options if o.id.startswith("contact:")]
    assert len(contact_opts) == 3

    # 2. Confirm only 2 of the 3 matched contacts -> only those 2 are added!
    done = await orch.handle_whatsapp_confirmation(
        ConfirmationResponse(
            confirmation_id="conf_imp_1",
            thread_id=out.thread_id,
            approved=True,
            selected_option_id="contact:0",
            selected_label="Amit Sharma (+919800010001), Amit Verma (+919800010003)",
            selected_index=0,
            selected_option_ids=("contact:0", "contact:2"),
            selected_labels=("Amit Sharma (+919800010001)", "Amit Verma (+919800010003)"),
            selected_indices=(0, 2),
            source="poll",
            responded_at=1.0,
        )
    )
    assert done is not None and done.status == "completed"
    assert done.data["imported"] == 2
    assert db.get_user_by_phone("+919800010001") is not None
    assert db.get_user_by_phone("+919800010002") is None  # Unselected contact NOT added!
    assert db.get_user_by_phone("+919800010003") is not None

    # 3. Single remaining match for '/importcontacts amit' -> imports directly
    out_single = await orch.handle_whatsapp_text_message(_msg("/importcontacts amit"))
    assert out_single is not None and out_single.status == "completed"
    assert out_single.data["imported"] == 1
    assert db.get_user_by_phone("+919800010002") is not None

    # 4. Fuzzy typo match on '/importcontacts vishno' -> matches Vishnu Gupta and imports directly
    out_fuzzy = await orch.handle_whatsapp_text_message(_msg("/importcontacts vishno"))
    assert out_fuzzy is not None and out_fuzzy.status == "completed"
    assert db.get_user_by_phone("+919800010004") is not None

    # 5. No match -> friendly error
    out_none = await orch.handle_whatsapp_text_message(_msg("/importcontacts zzzzzz"))
    assert out_none is not None and out_none.status == "error"
    assert "No WhatsApp contacts found" in out_none.response_text
    db.close()


@pytest.mark.asyncio
async def test_delete_multiple_and_duplicate_names_uses_multi_select_poll_without_crashing(
    tmp_path: Path,
) -> None:
    orch, db, wa = _setup(tmp_path)
    await orch.handle_whatsapp_text_message(_msg("/lang en"))

    # Create duplicate identical names (same name, same ₹0 balance, same 100% similarity)
    # Previously this crashed WhatsApp ConfirmationManager.normalize_options with Duplicate label!
    u1 = db.create_user(name="Amit", phone_number="+919811100001")
    u2 = db.create_user(name="Amit", phone_number="+919811100002")
    u3 = db.create_user(name="Amit", phone_number=None)
    u4 = db.create_user(name="Amit", phone_number=None)
    u5 = db.create_user(name="Amit Kumar", phone_number="+919811100005")

    # 1. /delete Amit -> sends multi-select poll cleanly without raising ConfirmationError
    del_out = await orch.handle_whatsapp_text_message(_msg("/delete Amit"))
    assert del_out is not None
    assert del_out.status == "needs_confirmation"
    assert del_out.multi_select is True
    assert wa.confirmations_sent[-1]["multi_select"] is True

    # All option labels must be unique (case-insensitive)
    labels = [o.label.casefold() for o in del_out.options]
    assert len(labels) == len(set(labels))
    assert any(o.submits for o in del_out.options)
    assert any(o.cancels for o in del_out.options)

    # All 5 matching users should be offered (not hidden by confident-single-match!)
    user_opt_ids = {o.id for o in del_out.options if o.id.startswith("user:")}
    assert user_opt_ids == {f"user:{u1.id}", f"user:{u2.id}", f"user:{u3.id}", f"user:{u4.id}", f"user:{u5.id}"}

    # 2. Sending 'confirm' before selecting anything gives a helpful hint and keeps session alive
    hint = await orch.handle_whatsapp_text_message(_msg("confirm", msg_id="m_hint"))
    assert hint is not None
    assert "select at least one option" in hint.response_text.lower()
    assert len(orch.list_pending_sessions()) == 1

    # 3. Select 3 of the 5 users via multi-select confirmation -> deletes only those 3!
    res = await orch.handle_whatsapp_confirmation(
        ConfirmationResponse(
            confirmation_id="conf_del_multi",
            thread_id=del_out.thread_id,
            approved=True,
            selected_option_id=f"user:{u1.id}",
            selected_label="Amit, Amit, Amit Kumar",
            selected_index=0,
            selected_option_ids=(f"user:{u1.id}", f"user:{u3.id}", f"user:{u5.id}"),
            selected_labels=("Amit", "Amit", "Amit Kumar"),
            selected_indices=(0, 2, 4),
            source="poll",
            responded_at=1.0,
        )
    )
    assert res is not None and res.status == "completed"
    assert res.data["deleted_count"] == 3
    assert "Deleted 3 customers" in res.response_text
    assert db.get_user(u1.id) is None
    assert db.get_user(u2.id) is not None
    assert db.get_user(u3.id) is None
    assert db.get_user(u4.id) is not None
    assert db.get_user(u5.id) is None
    db.close()


@pytest.mark.asyncio
async def test_real_whatsapp_client_multi_select_wire_importcontacts_and_delete(
    tmp_path: Path,
) -> None:
    """Full wire test: real WhatsAppClient <-> MunimOrchestrator for multi-select polls."""
    from dataclasses import dataclass
    from typing import Any
    from whatsapp import WhatsAppClient, WhatsAppConfig

    @dataclass(frozen=True)
    class _Receipt:
        state: str
        message_id: str

    class _Events:
        def __init__(self) -> None:
            self.listeners: dict[str, list[Any]] = {}

        def on(self, name: str, cb: Any) -> Any:
            self.listeners.setdefault(name, []).append(cb)
            return lambda: None

        def on_any_message(self, cb: Any) -> Any:
            return self.on("onAnyMessage", cb)

        async def emit(self, name: str, payload: dict[str, Any]) -> None:
            for cb in list(self.listeners.get(name, [])):
                await cb(payload)

    class _Messages:
        def __init__(self) -> None:
            self.sent_polls: list[tuple[str, str, list[str], dict[str, Any]]] = []
            self.sent_texts: list[tuple[str, str]] = []
            self._n = 0

        async def send_poll_message(
            self, chat_id: str, name: str, choices: list[str], options: dict[str, Any]
        ) -> _Receipt:
            self._n += 1
            self.sent_polls.append((chat_id, name, choices, options))
            return _Receipt("confirmed", f"true_{chat_id}_POLL{self._n}")

        async def send_text(self, to: str, content: str, options: dict[str, Any] | None = None) -> _Receipt:
            self._n += 1
            self.sent_texts.append((to, content))
            return _Receipt("confirmed", f"true_{to}_TXT{self._n}")

        async def reply(self, to: str, content: str, quoted_msg: str) -> _Receipt:
            self._n += 1
            self.sent_texts.append((to, content))
            return _Receipt("confirmed", f"true_{to}_REP{self._n}")

    class _Bridge:
        def __init__(self) -> None:
            self.events = _Events()
            self.messages = _Messages()

        async def connect(self) -> Any:
            return self

        async def close(self) -> None:
            return None

        async def get_wid(self) -> str:
            return "919876543210@c.us"

        async def getAllContacts_(self) -> list[dict[str, Any]]:
            return [
                {
                    "id": {"_serialized": "919800020001@c.us", "user": "919800020001"},
                    "name": "Rahul",
                    "isMyContact": True,
                },
                {
                    "id": {"_serialized": "919800020002@c.us", "user": "919800020002"},
                    "name": "Rahul",
                    "isMyContact": True,
                },
                {
                    "id": {"_serialized": "919800020003@c.us", "user": "919800020003"},
                    "name": "Rahul Sharma",
                    "isMyContact": True,
                },
            ]

    bridge = _Bridge()
    wa = WhatsAppClient(
        WhatsAppConfig(audio_dir=tmp_path / "audio", webhook_url=None),
        client=bridge,
    )
    settings = make_test_settings(tmp_path, whatsapp_enabled=True)
    db = LedgerDatabase(":memory:")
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
    wa.on_confirmation(orch.handle_whatsapp_confirmation)
    wa.on_text_message(orch.handle_whatsapp_text_message)

    async with wa:
        await bridge.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_CMD_LANG",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "/lang en",
            },
        )

        # 1. /importcontacts rahul -> multi-select poll (selectableCount=0)
        await bridge.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_CMD_IMP",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "/importcontacts rahul",
            },
        )
        assert len(bridge.messages.sent_polls) == 1
        _, _, imp_choices, imp_opts = bridge.messages.sent_polls[0]
        assert imp_opts == {"selectableCount": 0}
        assert len(imp_choices) == 5  # 3 contacts + Confirm + Cancel
        imp_poll_id = wa.pending_confirmations[0].message_id

        # Tick contacts 0 and 1, then end with text message "done"
        await bridge.events.emit(
            "onPollResponse",
            {
                "msgId": imp_poll_id,
                "selectedOptions": [
                    {"name": imp_choices[0], "localId": 0},
                    {"name": imp_choices[1], "localId": 1},
                ],
            },
        )
        assert db.list_users() == []  # Still waiting for confirmation

        await bridge.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_DONE1",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "done",
            },
        )
        assert len(db.list_users()) == 2
        assert db.get_user_by_phone("+919800020001") is not None
        assert db.get_user_by_phone("+919800020002") is not None
        assert db.get_user_by_phone("+919800020003") is None

        # 2. /delete rahul with TWO identical "Rahul" accounts -> multi-select poll, confirm via poll option
        await bridge.events.emit(
            "onAnyMessage",
            {
                "id": "true_919876543210@c.us_CMD_DEL",
                "from": "919876543210@c.us",
                "to": "919876543210@c.us",
                "fromMe": True,
                "type": "chat",
                "body": "/delete rahul",
            },
        )
        assert len(bridge.messages.sent_polls) == 2
        _, _, del_choices, del_opts = bridge.messages.sent_polls[1]
        assert del_opts == {"selectableCount": 0}
        assert len(del_choices) == 4  # 2 Rahuls + Confirm + Cancel
        del_poll_id = wa.pending_confirmations[0].message_id

        # Select both Rahuls and tap Confirm option in poll
        await bridge.events.emit(
            "onPollResponse",
            {
                "msgId": del_poll_id,
                "selectedOptions": [
                    {"name": del_choices[0], "localId": 0},
                    {"name": del_choices[1], "localId": 1},
                    {"name": del_choices[2], "localId": 2},
                ],
            },
        )
        assert db.list_users() == []
        assert "Deleted 2 customers" in bridge.messages.sent_texts[-1][1]
    db.close()
