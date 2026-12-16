"""Ledger (customer, transaction, balance, contact) API schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from api.database import TransactionRecord, UserRecord


class UserDTO(BaseModel):
    user_id: str
    name: str
    balance: float
    phone_number: str | None = None
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_record(cls, record: UserRecord) -> UserDTO:
        return cls(
            user_id=record.id,
            name=record.name,
            balance=round(record.balance, 2),
            phone_number=record.phone_number,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )


class UserCreateRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    phone_number: str | None = Field(default=None, max_length=32)
    initial_balance: float = 0.0


class UserUpdateRequest(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    phone_number: str | None = Field(default=None, max_length=32)
    clear_phone_number: bool = False


class UserMatchDTO(BaseModel):
    user_id: str
    display_name: str
    similarity: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class BalanceListResponse(BaseModel):
    count: int
    total_pending: float
    users: list[UserDTO]


class TransactionDTO(BaseModel):
    id: int
    user_id: str
    user_name: str
    amount_delta: float
    reason: str | None = None
    occurred_at: datetime
    created_at: datetime

    @classmethod
    def from_record(cls, record: TransactionRecord) -> TransactionDTO:
        return cls(
            id=record.id,
            user_id=record.user_id,
            user_name=record.user_name,
            amount_delta=round(record.amount_delta, 2),
            reason=record.reason,
            occurred_at=record.occurred_at,
            created_at=record.created_at,
        )


class TransactionListResponse(BaseModel):
    count: int
    records: list[TransactionDTO]


class LoanActionRequest(BaseModel):
    user_id: str = Field(min_length=1)
    amount: float = Field(gt=0)
    reason: str | None = Field(default=None, max_length=250)
    occurred_at: datetime | None = None


class LoanActionResponse(BaseModel):
    transaction: TransactionDTO
    user: UserDTO


class WhatsAppContactDTO(BaseModel):
    contact_id: str
    name: str
    phone_number: str | None = None
    pushname: str | None = None
    is_my_contact: bool = False


class ContactImportRequest(BaseModel):
    contact_ids: list[str] | None = Field(
        default=None,
        description="Optional list of WhatsApp contact_ids to import; if omitted, imports matching query or all saved contacts.",
    )
    query: str | None = Field(default=None, description="Optional search filter.")
    only_my_contacts: bool = True


class ContactImportResponse(BaseModel):
    imported: list[UserDTO]
    skipped_existing: int
    skipped_no_phone: int
