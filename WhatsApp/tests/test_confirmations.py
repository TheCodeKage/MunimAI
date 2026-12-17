"""Tests for ConfirmationManager and deterministic poll/text confirmation parsing."""

from __future__ import annotations

import asyncio
import time

import pytest

from whatsapp.confirmations import (
    ConfirmationManager,
    default_yes_no_options,
    format_text_confirmation,
    normalize_options,
    parse_poll_response,
    parse_text_reply,
)
from whatsapp.exceptions import ConfirmationError, ConfirmationTimeoutError
from whatsapp.models import ConfirmOption, PendingConfirmation


def _sample_pending(
    *,
    options: tuple[ConfirmOption, ...] | None = None,
    message_id: str = "true_919876543210@c.us_POLL1",
) -> PendingConfirmation:
    return PendingConfirmation(
        confirmation_id="conf_test1",
        thread_id="thread_abc",
        prompt="Add ₹500 loan for Ramesh?",
        options=options or default_yes_no_options(),
        chat_id="919876543210@c.us",
        mode="poll",
        message_id=message_id,
        created_at=time.time(),
    )


def test_normalize_options_validation() -> None:
    opts = normalize_options(None)
    assert len(opts) == 2
    assert opts[0].id == "confirm" and opts[0].cancels is False
    assert opts[1].id == "cancel" and opts[1].cancels is True

    with pytest.raises(ConfirmationError, match="at least 2"):
        normalize_options([ConfirmOption("only", "Only")])

    with pytest.raises(ConfirmationError, match="Duplicate confirmation option id"):
        normalize_options([ConfirmOption("dup", "One"), ConfirmOption("dup", "Two")])

    with pytest.raises(ConfirmationError, match="Duplicate confirmation option label"):
        normalize_options([ConfirmOption("a", "Same"), ConfirmOption("b", "same")])


def test_format_text_confirmation() -> None:
    text = format_text_confirmation("Pick customer", [ConfirmOption("u1", "Ramesh"), ConfirmOption("cancel", "Cancel", cancels=True)])
    assert "Pick customer" in text
    assert "1. Ramesh" in text
    assert "2. Cancel" in text


def test_parse_poll_response_sparse_array_and_unvote() -> None:
    pending = _sample_pending()

    # WA-JS sparse array where localId=1 ("Cancel") is selected
    event = {
        "msgId": "true_919876543210@c.us_POLL1",
        "chatId": "919876543210@c.us",
        "selectedOptions": [None, {"name": "Cancel", "localId": 1}],
        "timestamp": 1797420500000,
    }
    resp = parse_poll_response(event, pending)
    assert resp is not None
    assert resp.approved is False
    assert resp.selected_option_id == "cancel"
    assert resp.selected_label == "Cancel"
    assert resp.selected_index == 1
    assert resp.source == "poll"
    assert resp.thread_id == "thread_abc"

    # Empty / unvoted sparse array must return None
    unvote_event = {
        "msgId": "true_919876543210@c.us_POLL1",
        "selectedOptions": [None, None],
    }
    assert parse_poll_response(unvote_event, pending) is None

    # Mismatched parent poll ID must return None
    other_poll = {
        "msgId": "true_919876543210@c.us_OTHER",
        "selectedOptions": [{"name": "Confirm", "localId": 0}],
    }
    assert parse_poll_response(other_poll, pending) is None


def test_parse_text_reply_numbers_labels_shortcuts_and_unrelated_text() -> None:
    yn = _sample_pending()

    assert parse_text_reply("1", yn).approved is True  # type: ignore[union-attr]
    assert parse_text_reply("2.", yn).approved is False  # type: ignore[union-attr]
    assert parse_text_reply("haan", yn).approved is True  # type: ignore[union-attr]
    assert parse_text_reply("nahi", yn).approved is False  # type: ignore[union-attr]
    assert parse_text_reply("✅", yn).approved is True  # type: ignore[union-attr]
    assert parse_text_reply("cancel", yn).approved is False  # type: ignore[union-attr]

    # Arbitrary self-chat text must NOT resolve confirmation
    assert parse_text_reply("remember to buy milk", yn) is None
    assert parse_text_reply("99", yn) is None

    # Disambiguation with 3 options
    disamb = _sample_pending(
        options=(
            ConfirmOption("u1", "Ramesh Sharma"),
            ConfirmOption("u2", "Ramesh Kumar"),
            ConfirmOption("cancel", "Cancel", cancels=True),
        )
    )
    r2 = parse_text_reply("#2", disamb)
    assert r2 is not None
    assert r2.approved is True
    assert r2.selected_option_id == "u2"
    assert r2.selected_label == "Ramesh Kumar"

    # "yes" is ambiguous when there are 2 approving candidates -> must return None
    assert parse_text_reply("yes", disamb) is None
    # "cancel" is unambiguous -> selects Cancel
    rc = parse_text_reply("cancel", disamb)
    assert rc is not None and rc.approved is False and rc.selected_option_id == "cancel"


@pytest.mark.asyncio
async def test_confirmation_manager_quoted_preference_and_timeout() -> None:
    mgr = ConfirmationManager()
    first = mgr.register(
        prompt="First?",
        options=default_yes_no_options(),
        chat_id="919876543210@c.us",
        mode="text",
        message_id="msg_first",
        thread_id="t1",
    )
    second = mgr.register(
        prompt="Second?",
        options=default_yes_no_options(),
        chat_id="919876543210@c.us",
        mode="text",
        message_id="msg_second",
        thread_id="t2",
    )

    # Quoting the first prompt resolves first even though second is newer
    resp1 = mgr.resolve_from_text({"id": "reply_1", "body": "yes", "quotedMsgId": "msg_first"})
    assert resp1 is not None
    assert resp1.confirmation_id == first.confirmation_id
    assert resp1.thread_id == "t1"
    assert resp1.approved is True

    # Remaining pending is second; waiting with tiny timeout raises ConfirmationTimeoutError
    assert len(mgr.pending) == 1
    assert mgr.pending[0].confirmation_id == second.confirmation_id

    with pytest.raises(ConfirmationTimeoutError):
        await mgr.wait(second.confirmation_id, timeout=0.02)

    assert mgr.pending == ()


@pytest.mark.asyncio
async def test_confirmation_manager_wait_resolves_concurrently() -> None:
    mgr = ConfirmationManager()
    pending = mgr.register(
        prompt="Remind all overdue?",
        options=default_yes_no_options(),
        chat_id="919876543210@c.us",
        mode="poll",
        message_id="poll_99",
        thread_id="t_remind",
    )

    async def _vote_soon() -> None:
        await asyncio.sleep(0.01)
        mgr.resolve_from_poll(
            {
                "msgId": "poll_99",
                "selectedOptions": [{"name": "Confirm", "localId": 0}],
            }
        )

    task = asyncio.create_task(_vote_soon())
    result = await mgr.wait(pending.confirmation_id, timeout=1.0)
    await task

    assert result.approved is True
    assert result.selected_option_id == "confirm"
    assert result.thread_id == "t_remind"


def test_multi_select_poll_toggle_uncheck_confirm_and_cancel() -> None:
    mgr = ConfirmationManager()
    options = (
        ConfirmOption("c0", "Amit Sharma (+919800010001)"),
        ConfirmOption("c1", "Amit Patel (+919800010002)"),
        ConfirmOption("c2", "Amit Verma (+919800010003)"),
        ConfirmOption("confirm", "Confirm & Import Selected", submits=True),
        ConfirmOption("cancel", "Cancel", cancels=True),
    )
    pending = mgr.register(
        prompt="Select contacts to import:",
        options=options,
        chat_id="919876543210@c.us",
        mode="poll",
        message_id="true_919876543210@c.us_MPOLL1",
        thread_id="cmd_imp1",
        multi_select=True,
    )

    # Tapping Confirm before selecting any item keeps poll open
    assert (
        mgr.resolve_from_poll(
            {
                "msgId": pending.message_id,
                "selectedOptions": [None, None, None, {"name": "Confirm & Import Selected", "localId": 3}],
            }
        )
        is None
    )
    assert len(mgr.pending) == 1

    # Selecting item 0 and item 2 does not complete until Confirm is selected
    assert (
        mgr.resolve_from_poll(
            {
                "msgId": pending.message_id,
                "selectedOptions": [{"name": "Amit Sharma (+919800010001)", "localId": 0}],
            }
        )
        is None
    )
    assert mgr.get_multi_selection(pending.confirmation_id) == (0,)

    assert (
        mgr.resolve_from_poll(
            {
                "msgId": pending.message_id,
                "selectedOptions": [
                    {"name": "Amit Sharma (+919800010001)", "localId": 0},
                    {"name": "Amit Patel (+919800010002)", "localId": 1},
                    {"name": "Amit Verma (+919800010003)", "localId": 2},
                ],
            }
        )
        is None
    )
    assert mgr.get_multi_selection(pending.confirmation_id) == (0, 1, 2)

    # Uncheck item 1, then tap Confirm -> resolves with (c0, c2)
    resp = mgr.resolve_from_poll(
        {
            "msgId": pending.message_id,
            "selectedOptions": [
                {"name": "Amit Sharma (+919800010001)", "localId": 0},
                None,
                {"name": "Amit Verma (+919800010003)", "localId": 2},
                {"name": "Confirm & Import Selected", "localId": 3},
            ],
        }
    )
    assert resp is not None
    assert resp.approved is True
    assert resp.source == "poll"
    assert resp.selected_option_ids == ("c0", "c2")
    assert resp.selected_indices == (0, 2)
    assert resp.selected_option_id == "c0"
    assert mgr.pending == ()

    # Cancelling via poll Cancel option immediately cancels even if items were ticked
    pending2 = mgr.register(
        prompt="Select customers to delete:",
        options=options,
        chat_id="919876543210@c.us",
        mode="poll",
        message_id="true_919876543210@c.us_MPOLL2",
        thread_id="cmd_del1",
        multi_select=True,
    )
    cancel_resp = mgr.resolve_from_poll(
        {
            "msgId": pending2.message_id,
            "selectedOptions": [
                {"name": "Amit Sharma (+919800010001)", "localId": 0},
                None,
                None,
                None,
                {"name": "Cancel", "localId": 4},
            ],
        }
    )
    assert cancel_resp is not None
    assert cancel_resp.approved is False
    assert cancel_resp.selected_option_id == "cancel"
    assert mgr.pending == ()


def test_multi_select_text_confirm_numbers_and_all() -> None:
    mgr = ConfirmationManager()
    options = (
        ConfirmOption("u1", "Amit Sharma"),
        ConfirmOption("u2", "Amit Patel"),
        ConfirmOption("u3", "Amit Verma"),
        ConfirmOption("confirm", "Confirm & Delete Selected", submits=True),
        ConfirmOption("cancel", "Cancel", cancels=True),
    )

    # 1. Tick options in poll, then finalize by sending 'done' text message
    p1 = mgr.register(
        prompt="Delete which customers?",
        options=options,
        chat_id="919876543210@c.us",
        mode="poll",
        message_id="true_919876543210@c.us_MP_TXT1",
        thread_id="t_mp1",
        multi_select=True,
    )
    # Sending 'done' before selecting anything returns None
    assert mgr.resolve_from_text({"id": "m0", "body": "done"}) is None
    assert len(mgr.pending) == 1

    mgr.resolve_from_poll(
        {
            "msgId": p1.message_id,
            "selectedOptions": [None, {"name": "Amit Patel", "localId": 1}, {"name": "Amit Verma", "localId": 2}],
        }
    )
    resp1 = mgr.resolve_from_text({"id": "m1", "body": "done"})
    assert resp1 is not None
    assert resp1.approved is True
    assert resp1.source == "text"
    assert resp1.selected_option_ids == ("u2", "u3")
    assert mgr.pending == ()

    # 2. Direct comma/space-separated numbers reply
    p2 = mgr.register(
        prompt="Delete which customers?",
        options=options,
        chat_id="919876543210@c.us",
        mode="text",
        message_id="msg_mp2",
        thread_id="t_mp2",
        multi_select=True,
    )
    text_prompt = format_text_confirmation(p2.prompt, p2.options, multi_select=True)
    assert "1, 3" in text_prompt
    resp2 = mgr.resolve_from_text({"id": "m2", "body": "1, 3"})
    assert resp2 is not None
    assert resp2.approved is True
    assert resp2.selected_option_ids == ("u1", "u3")

    # 3. 'all' selects all non-control options
    mgr.register(
        prompt="Import which contacts?",
        options=options,
        chat_id="919876543210@c.us",
        mode="text",
        message_id="msg_mp3",
        thread_id="t_mp3",
        multi_select=True,
    )
    resp3 = mgr.resolve_from_text({"id": "m3", "body": "all"})
    assert resp3 is not None
    assert resp3.approved is True
    assert resp3.selected_option_ids == ("u1", "u2", "u3")

    # 4. Option validation rejects cancels=True & submits=True together
    with pytest.raises(ValueError, match="both cancels=True and submits=True"):
        ConfirmOption("bad", "Bad", cancels=True, submits=True)
