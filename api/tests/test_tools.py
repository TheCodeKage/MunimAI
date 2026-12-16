"""Unit tests for ``api.tools.build_agent_tools``."""

from __future__ import annotations

from pathlib import Path

from api.config import ResponseLanguage
from api.database import LedgerDatabase
from api.tools import build_agent_tools, current_turn_language

from conftest import FakeWhatsAppClient, make_test_settings


def test_agent_tools_ledger_and_remind_user_language_and_skips(
    tmp_path: Path,
    ledger_db: LedgerDatabase,
) -> None:
    settings = make_test_settings(tmp_path)
    wa = FakeWhatsAppClient(fail_recipients={"+919000000004"})

    u_ok = ledger_db.create_user(name="Ramesh", phone_number="+919000000001")
    u_zero = ledger_db.create_user(name="Zero", phone_number="+919000000002")
    u_nophone = ledger_db.create_user(name="NoPhone", phone_number=None)
    u_fail = ledger_db.create_user(name="FailUser", phone_number="+919000000004")

    tools = build_agent_tools(
        db=ledger_db,
        settings=settings,
        send_whatsapp_message=wa.send_message,
        get_event_loop=lambda: None,
    )

    res_add = tools.add_loan(user_id=u_ok.id, amount=500, reason="ration")
    assert res_add["new_balance"] == 500.0
    tools.add_loan(user_id=u_nophone.id, amount=300)
    tools.add_loan(user_id=u_fail.id, amount=200)

    res_rem = tools.remove_loan(user_id=u_ok.id, amount=100, reason="part payment")
    assert res_rem["new_balance"] == 400.0

    bal_single = tools.fetch_balance(user_id=u_ok.id, fetch_all=False)
    assert bal_single["balance"] == 400.0

    bal_all = tools.fetch_balance(fetch_all=True)
    assert bal_all["total_pending"] == 900.0
    assert bal_all["count"] == 4

    recs = tools.fetch_records(user_id=u_ok.id)
    assert recs["count"] == 2

    # Remind all in English
    token = current_turn_language.set(ResponseLanguage.EN)
    try:
        rem_result = tools.remind_user(remind_all=True)
    finally:
        current_turn_language.reset(token)

    assert len(rem_result["reminded"]) == 1
    assert rem_result["reminded"][0]["name"] == "Ramesh"
    assert "Hello Ramesh" in wa.sent_messages[0][1]
    assert "₹400" in wa.sent_messages[0][1]
    assert any(s["name"] == "NoPhone" and s["reason"] == "missing_phone_number" for s in rem_result["skipped"])
    assert any(f["name"] == "FailUser" for f in rem_result["failed"])

    # Remind zero-balance single user in Hinglish -> skipped cleanly
    token = current_turn_language.set(ResponseLanguage.HINGLISH)
    try:
        rem_zero = tools.remind_user(user_id=u_zero.id, remind_all=False)
    finally:
        current_turn_language.reset(token)

    assert rem_zero["reminded"] == []
    assert rem_zero["skipped"][0]["reason"] == "no_pending_balance"
