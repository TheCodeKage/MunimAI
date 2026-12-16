"""Direct ledger transaction query and mutation routes."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException, Query, Request, status

from api.database import UserNotFoundError
from api.schemas.ledger import (
    LoanActionRequest,
    LoanActionResponse,
    TransactionDTO,
    TransactionListResponse,
    UserDTO,
)

router = APIRouter(prefix="/api/v1/transactions", tags=["transactions"])


@router.get("", response_model=TransactionListResponse)
def list_transactions(
    request: Request,
    user_id: str | None = Query(default=None),
    start_datetime: datetime | None = Query(default=None),
    end_datetime: datetime | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> TransactionListResponse:
    db = request.app.state.db
    records = db.get_records(
        user_id=user_id,
        start_datetime=start_datetime,
        end_datetime=end_datetime,
        limit=limit,
    )
    return TransactionListResponse(
        count=len(records),
        records=[TransactionDTO.from_record(r) for r in records],
    )


@router.post("/loan", response_model=LoanActionResponse, status_code=status.HTTP_201_CREATED)
def add_loan_record(payload: LoanActionRequest, request: Request) -> LoanActionResponse:
    db = request.app.state.db
    try:
        tx, user = db.add_loan(
            user_id=payload.user_id,
            amount=payload.amount,
            reason=payload.reason,
            occurred_at=payload.occurred_at,
        )
    except UserNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return LoanActionResponse(
        transaction=TransactionDTO.from_record(tx),
        user=UserDTO.from_record(user),
    )


@router.post("/repayment", response_model=LoanActionResponse, status_code=status.HTTP_201_CREATED)
def remove_loan_record(payload: LoanActionRequest, request: Request) -> LoanActionResponse:
    db = request.app.state.db
    try:
        tx, user = db.remove_loan(
            user_id=payload.user_id,
            amount=payload.amount,
            reason=payload.reason,
            occurred_at=payload.occurred_at,
        )
    except UserNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return LoanActionResponse(
        transaction=TransactionDTO.from_record(tx),
        user=UserDTO.from_record(user),
    )
