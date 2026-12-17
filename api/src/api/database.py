"""SQLAlchemy 2.0 ledger database for customers, transactions, and persistent settings."""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import phonenumbers
from phonenumbers import NumberParseException, PhoneNumberFormat
from rapidfuzz import fuzz
from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
    delete,
    event,
    func,
    inspect,
    select,
    text,
)
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker
from sqlalchemy.pool import StaticPool

from agent import UserMatch

logger = logging.getLogger(__name__)

_WHITESPACE_RE = re.compile(r"\s+")


class DatabaseError(Exception):
    """Base error raised by :class:`LedgerDatabase`."""


class UserNotFoundError(DatabaseError):
    """Raised when an operation references a non-existent ``user_id``."""


class DuplicatePhoneError(DatabaseError):
    """Raised when attempting to assign a phone number already owned by another user."""


# ----------------------------------------------------------------------
# SQLAlchemy 2.0 ORM Schema
# ----------------------------------------------------------------------


class Base(DeclarativeBase):
    """Declarative base for MunimAI ledger tables."""


class UserORM(Base):
    """Customer/user ledger account table."""

    __tablename__ = "users"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(160), nullable=False)
    normalized_name: Mapped[str] = mapped_column(String(160), nullable=False, index=True)
    balance: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    phone_number: Mapped[str | None] = mapped_column(String(32), unique=True, index=True, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    transactions: Mapped[list[TransactionORM]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class TransactionORM(Base):
    """Ledger transaction entry table (positive = loan added, negative = repaid/removed)."""

    __tablename__ = "transactions"
    __table_args__ = (
        Index("idx_transactions_user_occurred", "user_id", "occurred_at"),
        Index("idx_transactions_occurred", "occurred_at"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(
        String(64),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )
    amount_delta: Mapped[float] = mapped_column(Float, nullable=False)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    thread_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    user: Mapped[UserORM] = relationship(back_populates="transactions")


class ThreadMessageORM(Base):
    """Maps WhatsApp message IDs (and stanza IDs) belonging to a workflow thread."""

    __tablename__ = "thread_messages"
    __table_args__ = (
        Index("idx_thread_messages_thread_id", "thread_id"),
        Index("idx_thread_messages_stanza_id", "stanza_id"),
    )

    message_id: Mapped[str] = mapped_column(String(256), primary_key=True)
    stanza_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    thread_id: Mapped[str] = mapped_column(String(128), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AppSettingORM(Base):
    """Key-value table for persisted application preferences (e.g. language override)."""

    __tablename__ = "app_settings"

    key: Mapped[str] = mapped_column(String(128), primary_key=True)
    value: Mapped[str] = mapped_column(Text, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


# ----------------------------------------------------------------------
# Immutable DTOs returned across threads/layers (never detached ORM state)
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class UserRecord:
    """Immutable customer/user snapshot returned by :class:`LedgerDatabase`."""

    id: str
    name: str
    balance: float
    phone_number: str | None
    created_at: datetime
    updated_at: datetime

    def to_dict(self) -> dict[str, Any]:
        return {
            "user_id": self.id,
            "name": self.name,
            "balance": round(self.balance, 2),
            "phone_number": self.phone_number,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


@dataclass(frozen=True)
class TransactionRecord:
    """Immutable ledger transaction snapshot returned by :class:`LedgerDatabase`."""

    id: int
    user_id: str
    user_name: str
    amount_delta: float
    reason: str | None
    occurred_at: datetime
    created_at: datetime
    thread_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "user_id": self.user_id,
            "user_name": self.user_name,
            "amount_delta": round(self.amount_delta, 2),
            "reason": self.reason,
            "occurred_at": self.occurred_at.isoformat(),
            "created_at": self.created_at.isoformat(),
        }
        if self.thread_id is not None:
            payload["thread_id"] = self.thread_id
        return payload


@dataclass(frozen=True)
class UndoThreadResult:
    """Immutable result of atomically reverting all transactions recorded by a thread."""

    thread_id: str
    reverted_transactions: tuple[TransactionRecord, ...]
    updated_users: tuple[UserRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "reverted_count": len(self.reverted_transactions),
            "reverted_transactions": [tx.to_dict() for tx in self.reverted_transactions],
            "updated_users": [u.to_dict() for u in self.updated_users],
        }


# ----------------------------------------------------------------------
# Normalization helpers
# ----------------------------------------------------------------------


def normalize_name(name: str) -> str:
    """Normalize a customer name for case-insensitive lookup and fuzzy comparison."""
    return _WHITESPACE_RE.sub(" ", name.strip()).casefold()


def normalize_phone_number(
    phone: str | None,
    *,
    default_region: str = "IN",
) -> str | None:
    """Parse and normalize a phone number to E.164 via ``phonenumbers`` (libphonenumber)."""
    if phone is None:
        return None
    cleaned = phone.strip()
    if not cleaned:
        return None

    # Allow international numbers passed without a leading '+' (e.g. '919876543210' from JIDs)
    digits_only = "".join(ch for ch in cleaned if ch.isdigit())
    if not cleaned.startswith("+") and len(digits_only) > 10 and digits_only.startswith("91"):
        cleaned = f"+{digits_only}"

    try:
        parsed = phonenumbers.parse(cleaned, default_region)
    except NumberParseException as exc:
        raise ValueError(f"Invalid phone number {phone!r}: {exc}") from exc

    if not phonenumbers.is_possible_number(parsed):
        raise ValueError(
            f"Invalid phone number {phone!r}: number length is not valid for region {default_region}."
        )
    e164 = phonenumbers.format_number(parsed, PhoneNumberFormat.E164)
    if len(e164.lstrip("+")) < 7:
        raise ValueError(f"Invalid phone number {phone!r}: too short.")
    return e164


def extract_whatsapp_stanza_id(message_id: str | None) -> str | None:
    """Extract the unique stanza token from a WhatsApp key like ``true_<jid>_<stanza>[_out]``."""
    if not message_id:
        return None
    cleaned = message_id.strip()
    if not cleaned:
        return None
    parts = cleaned.split("_", 2)
    if len(parts) < 3 or "@" not in parts[1] or not parts[2]:
        return None
    stanza = parts[2]
    if stanza.endswith("_out"):
        stanza = stanza[:-4]
    # Strip trailing participant JID suffix if present (e.g. ``<stanza>_12345@lid``)
    if "_" in stanza and "@" in stanza.rsplit("_", 1)[-1]:
        stanza = stanza.rsplit("_", 1)[0]
    return stanza or None


def _ensure_utc(value: datetime | None) -> datetime:
    dt = value if value is not None else datetime.now(tz=UTC)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


# ----------------------------------------------------------------------
# Repository facade over SQLAlchemy 2.0
# ----------------------------------------------------------------------


def _build_sqlite_engine(db_path: Path | str) -> tuple[Engine, str]:
    raw_path = str(db_path)
    is_memory = raw_path == ":memory:"

    if is_memory:
        engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
            future=True,
        )
    else:
        resolved = Path(db_path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        raw_path = str(resolved)
        engine = create_engine(
            f"sqlite:///{resolved.as_posix()}",
            connect_args={"check_same_thread": False},
            future=True,
        )

    @event.listens_for(engine, "connect")
    def _configure_sqlite_pragmas(dbapi_conn: Any, _connection_record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys = ON")
        cursor.execute("PRAGMA busy_timeout = 5000")
        if not is_memory:
            cursor.execute("PRAGMA journal_mode = WAL")
            cursor.execute("PRAGMA synchronous = NORMAL")
        cursor.close()

    return engine, raw_path


class LedgerDatabase:
    """SQLAlchemy 2.0 repository managing MunimAI customers, transactions, and settings."""

    def __init__(
        self,
        db_path: Path | str = "data/assistant.db",
        *,
        default_phone_region: str = "IN",
        engine: Engine | None = None,
    ) -> None:
        self._default_phone_region = default_phone_region
        if engine is not None:
            self._engine = engine
            self._db_path_str = str(engine.url)
        else:
            self._engine, self._db_path_str = _build_sqlite_engine(db_path)

        self._session_factory = sessionmaker(
            bind=self._engine,
            expire_on_commit=False,
            future=True,
        )
        self.initialize()

    @property
    def db_path(self) -> str:
        return self._db_path_str

    @property
    def engine(self) -> Engine:
        return self._engine

    def initialize(self) -> None:
        """Create ORM tables and indexes idempotently, applying lightweight column migrations."""
        Base.metadata.create_all(self._engine)
        self._apply_migrations()
        logger.info("Initialized SQLAlchemy ledger database at %s", self._db_path_str)

    def _apply_migrations(self) -> None:
        """Ensure newly added columns/indexes exist on pre-existing SQLite databases."""
        inspector = inspect(self._engine)
        if not inspector.has_table("transactions"):
            return
        existing_cols = {col["name"] for col in inspector.get_columns("transactions")}
        if "thread_id" not in existing_cols:
            with self._engine.begin() as conn:
                conn.execute(text("ALTER TABLE transactions ADD COLUMN thread_id VARCHAR(128)"))
                conn.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS ix_transactions_thread_id "
                        "ON transactions (thread_id)"
                    )
                )
            logger.info("Migrated transactions table: added thread_id column and index")

    def close(self) -> None:
        """Dispose the SQLAlchemy engine and connection pool."""
        self._engine.dispose()

    # ------------------------------------------------------------------
    # Users CRUD
    # ------------------------------------------------------------------

    def create_user(
        self,
        *,
        name: str,
        phone_number: str | None = None,
        initial_balance: float = 0.0,
        user_id: str | None = None,
    ) -> UserRecord:
        """Create and persist a new customer account."""
        cleaned_name = _WHITESPACE_RE.sub(" ", name.strip())
        if not cleaned_name:
            raise ValueError("Customer name must be non-empty.")

        norm_name = normalize_name(cleaned_name)
        norm_phone = normalize_phone_number(
            phone_number, default_region=self._default_phone_region
        )
        resolved_id = (user_id.strip() if user_id and user_id.strip() else None) or (
            f"u_{uuid.uuid4().hex[:8]}"
        )
        now = _ensure_utc(None)
        orm_user = UserORM(
            id=resolved_id,
            name=cleaned_name,
            normalized_name=norm_name,
            balance=round(float(initial_balance), 2),
            phone_number=norm_phone,
            created_at=now,
            updated_at=now,
        )

        try:
            with self._session_factory.begin() as session:
                session.add(orm_user)
        except IntegrityError as exc:
            if "phone_number" in str(exc).lower():
                raise DuplicatePhoneError(
                    f"A customer with phone number '{norm_phone}' already exists."
                ) from exc
            raise DatabaseError(f"Failed to create user '{cleaned_name}': {exc}") from exc

        record = self._to_user_record(orm_user)
        logger.info(
            "Created user id=%s name=%r phone=%s initial_balance=%.2f",
            record.id,
            record.name,
            record.phone_number,
            record.balance,
        )
        return record

    def get_user(self, user_id: str) -> UserRecord | None:
        with self._session_factory() as session:
            orm_user = session.get(UserORM, user_id)
            return self._to_user_record(orm_user) if orm_user is not None else None

    def get_user_by_phone(self, phone_number: str) -> UserRecord | None:
        norm_phone = normalize_phone_number(
            phone_number, default_region=self._default_phone_region
        )
        if not norm_phone:
            return None
        with self._session_factory() as session:
            stmt = select(UserORM).where(UserORM.phone_number == norm_phone).limit(1)
            orm_user = session.scalar(stmt)
            return self._to_user_record(orm_user) if orm_user is not None else None

    def list_users(self) -> list[UserRecord]:
        with self._session_factory() as session:
            stmt = select(UserORM).order_by(UserORM.normalized_name.asc(), UserORM.created_at.asc())
            rows = session.scalars(stmt).all()
            return [self._to_user_record(u) for u in rows]

    def update_user(
        self,
        user_id: str,
        *,
        name: str | None = None,
        phone_number: str | None = ...,  # type: ignore[assignment]
    ) -> UserRecord:
        """Update a customer's name and/or phone number."""
        try:
            with self._session_factory.begin() as session:
                orm_user = session.get(UserORM, user_id)
                if orm_user is None:
                    raise UserNotFoundError(f"User '{user_id}' not found.")

                if name is not None:
                    cleaned = _WHITESPACE_RE.sub(" ", name.strip())
                    if not cleaned:
                        raise ValueError("Customer name must be non-empty.")
                    orm_user.name = cleaned
                    orm_user.normalized_name = normalize_name(cleaned)

                if phone_number is not ...:  # type: ignore[comparison-overlap]
                    orm_user.phone_number = normalize_phone_number(
                        phone_number, default_region=self._default_phone_region
                    )

                orm_user.updated_at = _ensure_utc(None)
                session.flush()
                updated = self._to_user_record(orm_user)
        except IntegrityError as exc:
            if "phone_number" in str(exc).lower():
                raise DuplicatePhoneError(
                    f"A customer with phone number '{phone_number}' already exists."
                ) from exc
            raise DatabaseError(f"Failed to update user '{user_id}': {exc}") from exc

        logger.info("Updated user id=%s name=%r phone=%s", updated.id, updated.name, updated.phone_number)
        return updated

    def delete_user(self, user_id: str) -> bool:
        with self._session_factory.begin() as session:
            orm_user = session.get(UserORM, user_id)
            if orm_user is None:
                return False
            session.delete(orm_user)
        logger.info("Deleted user id=%s", user_id)
        return True

    # ------------------------------------------------------------------
    # Ledger Transactions & Balances
    # ------------------------------------------------------------------

    def record_transaction(
        self,
        *,
        user_id: str,
        amount_delta: float,
        reason: str | None = None,
        occurred_at: datetime | None = None,
        thread_id: str | None = None,
    ) -> tuple[TransactionRecord, UserRecord]:
        """Atomically record a transaction and update the user's running balance."""
        delta = round(float(amount_delta), 2)
        if delta == 0.0:
            raise ValueError("Transaction amount_delta must be non-zero.")

        cleaned_reason = reason.strip() if isinstance(reason, str) and reason.strip() else None
        cleaned_thread_id = (
            thread_id.strip() if isinstance(thread_id, str) and thread_id.strip() else None
        )
        occurred_dt = _ensure_utc(occurred_at)
        now = _ensure_utc(None)

        with self._session_factory.begin() as session:
            orm_user = session.get(UserORM, user_id)
            if orm_user is None:
                raise UserNotFoundError(f"User '{user_id}' not found.")

            orm_user.balance = round(float(orm_user.balance) + delta, 2)
            orm_user.updated_at = now

            orm_tx = TransactionORM(
                user_id=user_id,
                amount_delta=delta,
                reason=cleaned_reason,
                thread_id=cleaned_thread_id,
                occurred_at=occurred_dt,
                created_at=now,
            )
            session.add(orm_tx)
            session.flush()

            user_rec = self._to_user_record(orm_user)
            tx_rec = self._to_tx_record(orm_tx, user_name=orm_user.name)

        logger.info(
            "Recorded transaction id=%d user_id=%s delta=%.2f new_balance=%.2f thread_id=%s reason=%r",
            tx_rec.id,
            user_id,
            delta,
            user_rec.balance,
            cleaned_thread_id,
            cleaned_reason,
        )
        return tx_rec, user_rec

    def add_loan(
        self,
        *,
        user_id: str,
        amount: float,
        reason: str | None = None,
        occurred_at: datetime | None = None,
        thread_id: str | None = None,
    ) -> tuple[TransactionRecord, UserRecord]:
        if amount <= 0:
            raise ValueError("Loan amount must be positive.")
        return self.record_transaction(
            user_id=user_id,
            amount_delta=abs(float(amount)),
            reason=reason,
            occurred_at=occurred_at,
            thread_id=thread_id,
        )

    def remove_loan(
        self,
        *,
        user_id: str,
        amount: float,
        reason: str | None = None,
        occurred_at: datetime | None = None,
        thread_id: str | None = None,
    ) -> tuple[TransactionRecord, UserRecord]:
        if amount <= 0:
            raise ValueError("Repayment/removal amount must be positive.")
        return self.record_transaction(
            user_id=user_id,
            amount_delta=-abs(float(amount)),
            reason=reason,
            occurred_at=occurred_at,
            thread_id=thread_id,
        )

    # ------------------------------------------------------------------
    # Thread-Message Tracking & Clean Transaction Undo
    # ------------------------------------------------------------------

    def register_thread_message(
        self,
        *,
        thread_id: str | None,
        message_id: str | None,
    ) -> None:
        """Persist a WhatsApp message ID (and its stanza ID) as belonging to ``thread_id``."""
        cleaned_thread = thread_id.strip() if isinstance(thread_id, str) else ""
        cleaned_msg = message_id.strip() if isinstance(message_id, str) else ""
        if not cleaned_thread or not cleaned_msg:
            return

        stanza_id = extract_whatsapp_stanza_id(cleaned_msg)
        now = _ensure_utc(None)
        with self._session_factory.begin() as session:
            existing = session.get(ThreadMessageORM, cleaned_msg)
            if existing is None:
                session.add(
                    ThreadMessageORM(
                        message_id=cleaned_msg,
                        stanza_id=stanza_id,
                        thread_id=cleaned_thread,
                        created_at=now,
                    )
                )
            else:
                existing.thread_id = cleaned_thread
                existing.stanza_id = stanza_id

    def resolve_thread_by_message_id(self, message_id: str | None) -> str | None:
        """Look up the ``thread_id`` associated with a WhatsApp message ID or stanza token."""
        if not isinstance(message_id, str):
            return None
        cleaned = message_id.strip()
        if not cleaned:
            return None

        with self._session_factory() as session:
            direct = session.get(ThreadMessageORM, cleaned)
            if direct is not None:
                return direct.thread_id

            stanza = extract_whatsapp_stanza_id(cleaned)
            # Some WhatsApp Web payloads expose only the bare stanza token (quotedStanzaID).
            candidate_stanza = stanza or (cleaned if "@" not in cleaned else None)
            if candidate_stanza:
                stmt = (
                    select(ThreadMessageORM.thread_id)
                    .where(ThreadMessageORM.stanza_id == candidate_stanza)
                    .order_by(ThreadMessageORM.created_at.desc())
                    .limit(1)
                )
                matched = session.scalar(stmt)
                if matched:
                    return matched
        return None

    def delete_thread_messages(self, thread_id: str) -> int:
        """Remove all persisted WhatsApp message mappings for ``thread_id``."""
        cleaned = thread_id.strip()
        if not cleaned:
            return 0
        with self._session_factory.begin() as session:
            result = session.execute(
                delete(ThreadMessageORM).where(ThreadMessageORM.thread_id == cleaned)
            )
            return int(result.rowcount or 0)

    def get_transactions_for_thread(self, thread_id: str) -> list[TransactionRecord]:
        """Return all ledger transactions recorded under ``thread_id`` in chronological order."""
        cleaned = thread_id.strip()
        if not cleaned:
            return []
        stmt = (
            select(TransactionORM, UserORM.name)
            .join(UserORM, TransactionORM.user_id == UserORM.id)
            .where(TransactionORM.thread_id == cleaned)
            .order_by(TransactionORM.id.asc())
        )
        with self._session_factory() as session:
            rows = session.execute(stmt).all()
            return [self._to_tx_record(tx, user_name=uname) for tx, uname in rows]

    def undo_thread(
        self,
        thread_id: str,
        *,
        delete_thread_messages: bool = True,
    ) -> UndoThreadResult:
        """Atomically revert balances and hard-delete all transactions created by ``thread_id``.

        Leaves no compensating entries or soft-delete tombstones in the database.
        """
        cleaned = thread_id.strip()
        if not cleaned:
            return UndoThreadResult(thread_id="", reverted_transactions=(), updated_users=())

        now = _ensure_utc(None)
        with self._session_factory.begin() as session:
            tx_stmt = (
                select(TransactionORM)
                .where(TransactionORM.thread_id == cleaned)
                .order_by(TransactionORM.id.asc())
            )
            orm_txs = list(session.scalars(tx_stmt).all())
            if not orm_txs:
                return UndoThreadResult(
                    thread_id=cleaned,
                    reverted_transactions=(),
                    updated_users=(),
                )

            deltas_by_user: dict[str, float] = {}
            users_by_id: dict[str, UserORM] = {}
            reverted: list[TransactionRecord] = []

            for orm_tx in orm_txs:
                orm_user = users_by_id.get(orm_tx.user_id)
                if orm_user is None:
                    orm_user = session.get(UserORM, orm_tx.user_id)
                    if orm_user is not None:
                        users_by_id[orm_tx.user_id] = orm_user
                user_name = orm_user.name if orm_user is not None else orm_tx.user_id
                reverted.append(self._to_tx_record(orm_tx, user_name=user_name))
                deltas_by_user[orm_tx.user_id] = round(
                    deltas_by_user.get(orm_tx.user_id, 0.0) + float(orm_tx.amount_delta),
                    2,
                )
                session.delete(orm_tx)

            updated_users: list[UserRecord] = []
            for uid, total_delta in deltas_by_user.items():
                orm_user = users_by_id.get(uid)
                if orm_user is None:
                    continue
                orm_user.balance = round(float(orm_user.balance) - total_delta, 2)
                orm_user.updated_at = now
                session.flush()
                updated_users.append(self._to_user_record(orm_user))

            if delete_thread_messages:
                session.execute(
                    delete(ThreadMessageORM).where(ThreadMessageORM.thread_id == cleaned)
                )

        logger.info(
            "Undid thread_id=%s reverted_txs=%d updated_users=%d",
            cleaned,
            len(reverted),
            len(updated_users),
        )
        return UndoThreadResult(
            thread_id=cleaned,
            reverted_transactions=tuple(reverted),
            updated_users=tuple(updated_users),
        )

    def get_records(
        self,
        *,
        user_id: str | None = None,
        start_datetime: datetime | None = None,
        end_datetime: datetime | None = None,
        limit: int = 100,
    ) -> list[TransactionRecord]:
        """Fetch transactions filtered by optional user and inclusive datetime window."""
        stmt = (
            select(TransactionORM, UserORM.name)
            .join(UserORM, TransactionORM.user_id == UserORM.id)
        )
        if user_id is not None:
            stmt = stmt.where(TransactionORM.user_id == user_id)
        if start_datetime is not None:
            stmt = stmt.where(TransactionORM.occurred_at >= _ensure_utc(start_datetime))
        if end_datetime is not None:
            stmt = stmt.where(TransactionORM.occurred_at <= _ensure_utc(end_datetime))

        stmt = stmt.order_by(TransactionORM.occurred_at.desc(), TransactionORM.id.desc()).limit(
            max(1, int(limit))
        )

        with self._session_factory() as session:
            rows = session.execute(stmt).all()
            return [self._to_tx_record(tx, user_name=uname) for tx, uname in rows]

    def get_overdue_candidates(
        self,
        *,
        user_id: str | None = None,
        min_overdue_days: int | None = None,
        now: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Return users along with computed overdue age in days since their latest loan."""
        ref_now = _ensure_utc(now)

        with self._session_factory() as session:
            if user_id is not None:
                orm_user = session.get(UserORM, user_id)
                if orm_user is None:
                    raise UserNotFoundError(f"User '{user_id}' not found.")
                users = [self._to_user_record(orm_user)]
            else:
                stmt = select(UserORM).order_by(UserORM.normalized_name.asc())
                users = [self._to_user_record(u) for u in session.scalars(stmt).all()]

            latest_loan_stmt = (
                select(TransactionORM.user_id, func.max(TransactionORM.occurred_at))
                .where(TransactionORM.amount_delta > 0)
                .group_by(TransactionORM.user_id)
            )
            if user_id is not None:
                latest_loan_stmt = latest_loan_stmt.where(TransactionORM.user_id == user_id)
            latest_by_user: dict[str, datetime] = {
                uid: _ensure_utc(dt) for uid, dt in session.execute(latest_loan_stmt).all() if dt
            }

        results: list[dict[str, Any]] = []
        for user in users:
            anchor_dt = latest_by_user.get(user.id) or user.updated_at
            overdue_days = max(0, (ref_now - anchor_dt).days)
            meets_overdue = True if min_overdue_days is None else overdue_days >= min_overdue_days
            results.append(
                {
                    "user": user,
                    "overdue_days": overdue_days,
                    "meets_overdue": meets_overdue,
                }
            )
        return results

    # ------------------------------------------------------------------
    # Fuzzy Search (powered by RapidFuzz)
    # ------------------------------------------------------------------

    def fuzzy_search_users(
        self,
        query: str,
        *,
        min_similarity: float = 0.45,
        limit: int = 5,
    ) -> list[UserMatch]:
        """Return normalized :class:`agent.UserMatch` candidates sorted by similarity."""
        cleaned = normalize_name(query)
        if not cleaned or limit <= 0:
            return []

        query_digits = "".join(ch for ch in query if ch.isdigit())
        users = self.list_users()
        scored: list[UserMatch] = []

        for user in users:
            norm_candidate = normalize_name(user.name)
            similarity = self._compute_similarity(
                cleaned, query_digits, norm_candidate, user.phone_number
            )
            if similarity >= min_similarity:
                scored.append(
                    UserMatch(
                        user_id=user.id,
                        display_name=user.name,
                        similarity=round(min(1.0, max(0.0, similarity)), 4),
                        metadata={
                            "phone_number": user.phone_number,
                            "balance": round(user.balance, 2),
                        },
                    )
                )

        scored.sort(key=lambda m: (-m.similarity, m.display_name.casefold()))
        return scored[:limit]

    @staticmethod
    def _compute_similarity(
        query_norm: str,
        query_digits: str,
        candidate_norm: str,
        phone_number: str | None,
    ) -> float:
        if query_norm == candidate_norm:
            return 1.0

        if len(query_digits) >= 4 and phone_number:
            phone_digits = "".join(ch for ch in phone_number if ch.isdigit())
            if phone_digits == query_digits:
                return 1.0
            if phone_digits.endswith(query_digits):
                return 0.92

        ratio = fuzz.ratio(query_norm, candidate_norm) / 100.0
        token_sort = fuzz.token_sort_ratio(query_norm, candidate_norm) / 100.0
        wratio = fuzz.WRatio(query_norm, candidate_norm) / 100.0

        candidate_tokens = candidate_norm.split()
        query_tokens = query_norm.split()
        token_bonus = 0.0
        if len(query_tokens) == 1 and candidate_tokens:
            first_token = candidate_tokens[0]
            if query_norm == first_token:
                token_bonus = 0.88 if len(candidate_tokens) > 1 else 1.0
            elif first_token.startswith(query_norm) and len(query_norm) >= 3:
                token_bonus = 0.82

        blended = max(ratio, token_sort, wratio * 0.95, token_bonus)
        return min(0.99, blended)

    # ------------------------------------------------------------------
    # Persistent Settings
    # ------------------------------------------------------------------

    def get_setting(self, key: str) -> str | None:
        with self._session_factory() as session:
            row = session.get(AppSettingORM, key)
            return row.value if row is not None else None

    def set_setting(self, key: str, value: str) -> None:
        now = _ensure_utc(None)
        with self._session_factory.begin() as session:
            existing = session.get(AppSettingORM, key)
            if existing is None:
                session.add(AppSettingORM(key=key, value=value, updated_at=now))
            else:
                existing.value = value
                existing.updated_at = now

    @staticmethod
    def _to_user_record(orm_user: UserORM) -> UserRecord:
        return UserRecord(
            id=orm_user.id,
            name=orm_user.name,
            balance=round(float(orm_user.balance), 2),
            phone_number=orm_user.phone_number,
            created_at=_ensure_utc(orm_user.created_at),
            updated_at=_ensure_utc(orm_user.updated_at),
        )

    @staticmethod
    def _to_tx_record(orm_tx: TransactionORM, *, user_name: str) -> TransactionRecord:
        return TransactionRecord(
            id=int(orm_tx.id),
            user_id=orm_tx.user_id,
            user_name=user_name,
            amount_delta=round(float(orm_tx.amount_delta), 2),
            reason=orm_tx.reason,
            occurred_at=_ensure_utc(orm_tx.occurred_at),
            created_at=_ensure_utc(orm_tx.created_at),
            thread_id=orm_tx.thread_id,
        )
