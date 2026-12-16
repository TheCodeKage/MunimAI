"""Unit tests for ``api.database.LedgerDatabase``."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from api.database import (
    DuplicatePhoneError,
    LedgerDatabase,
    UserNotFoundError,
    normalize_phone_number,
)


def test_user_crud_and_phone_normalization(ledger_db: LedgerDatabase) -> None:
    user = ledger_db.create_user(name="  Ramesh   Kumar ", phone_number="+91 98765-43210")
    assert user.name == "Ramesh Kumar"
    assert user.phone_number == "+919876543210"
    assert user.balance == 0.0

    fetched = ledger_db.get_user(user.id)
    assert fetched is not None
    assert fetched.name == "Ramesh Kumar"

    by_phone = ledger_db.get_user_by_phone("919876543210")
    assert by_phone is not None
    assert by_phone.id == user.id

    # Duplicate phone rejected
    with pytest.raises(DuplicatePhoneError):
        ledger_db.create_user(name="Other", phone_number="+919876543210")

    updated = ledger_db.update_user(user.id, name="Ramesh K.", phone_number=None)
    assert updated.name == "Ramesh K."
    assert updated.phone_number is None

    assert ledger_db.delete_user(user.id) is True
    assert ledger_db.get_user(user.id) is None


def test_normalize_phone_validation() -> None:
    assert normalize_phone_number("  +91 (987) 654-3210 ") == "+919876543210"
    assert normalize_phone_number("9876543210") == "+919876543210"
    assert normalize_phone_number("09876543210") == "+919876543210"
    assert normalize_phone_number("+1 (415) 555-2671") == "+14155552671"
    assert normalize_phone_number("   ") is None
    assert normalize_phone_number(None) is None
    with pytest.raises(ValueError):
        normalize_phone_number("123")
    with pytest.raises(ValueError):
        normalize_phone_number("not-a-phone")


def test_atomic_loan_and_records_filtering(ledger_db: LedgerDatabase) -> None:
    user = ledger_db.create_user(name="Suresh", phone_number="+919999900001")
    t1 = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 12, 5, 12, 0, tzinfo=UTC)
    t3 = datetime(2026, 12, 10, 15, 0, tzinfo=UTC)

    tx1, u1 = ledger_db.add_loan(user_id=user.id, amount=500, reason="ration", occurred_at=t1)
    assert tx1.amount_delta == 500.0
    assert u1.balance == 500.0

    tx2, u2 = ledger_db.add_loan(user_id=user.id, amount=250.5, reason="milk", occurred_at=t2)
    assert u2.balance == 750.5

    tx3, u3 = ledger_db.remove_loan(user_id=user.id, amount=200, reason="cash", occurred_at=t3)
    assert tx3.amount_delta == -200.0
    assert u3.balance == 550.5

    window = ledger_db.get_records(
        user_id=user.id,
        start_datetime=datetime(2026, 12, 2, 0, 0, tzinfo=UTC),
        end_datetime=datetime(2026, 12, 11, 0, 0, tzinfo=UTC),
    )
    assert [r.id for r in window] == [tx3.id, tx2.id]

    with pytest.raises(UserNotFoundError):
        ledger_db.add_loan(user_id="missing", amount=100)


def test_fuzzy_search_exact_typo_ambiguity_and_phone(ledger_db: LedgerDatabase) -> None:
    ramesh = ledger_db.create_user(name="Ramesh Kumar", phone_number="+919876543210")
    rajesh = ledger_db.create_user(name="Rajesh Kumar", phone_number="+919876543211")
    priya = ledger_db.create_user(name="Priya Sharma", phone_number="+919000012345")

    exact = ledger_db.fuzzy_search_users("ramesh kumar")
    assert exact[0].user_id == ramesh.id
    assert exact[0].similarity == 1.0

    # Typo still finds Ramesh near top
    typo = ledger_db.fuzzy_search_users("ramsh")
    assert any(m.user_id == ramesh.id for m in typo)
    assert all(0.0 <= m.similarity <= 1.0 for m in typo)

    # First name matching multiple Kumars returns both
    ambiguous = ledger_db.fuzzy_search_users("kumar")
    ids = {m.user_id for m in ambiguous}
    assert {ramesh.id, rajesh.id}.issubset(ids)

    # Phone suffix lookup
    by_digits = ledger_db.fuzzy_search_users("12345")
    assert by_digits[0].user_id == priya.id
    assert by_digits[0].similarity >= 0.9

    # Completely unrelated name returns empty
    assert ledger_db.fuzzy_search_users("Zzzxxxyyy") == []


def test_overdue_candidates_and_settings_persistence(ledger_db: LedgerDatabase) -> None:
    u_old = ledger_db.create_user(name="Old Debtor", phone_number="+919111111111")
    u_new = ledger_db.create_user(name="New Debtor", phone_number="+919222222222")
    now = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)

    ledger_db.add_loan(user_id=u_old.id, amount=400, occurred_at=now - timedelta(days=15))
    ledger_db.add_loan(user_id=u_new.id, amount=100, occurred_at=now - timedelta(days=2))

    candidates = ledger_db.get_overdue_candidates(min_overdue_days=7, now=now)
    by_id = {c["user"].id: c for c in candidates}
    assert by_id[u_old.id]["meets_overdue"] is True
    assert by_id[u_old.id]["overdue_days"] == 15
    assert by_id[u_new.id]["meets_overdue"] is False

    ledger_db.set_setting("language_preference", "en")
    assert ledger_db.get_setting("language_preference") == "en"
    ledger_db.set_setting("language_preference", "hinglish")
    assert ledger_db.get_setting("language_preference") == "hinglish"
