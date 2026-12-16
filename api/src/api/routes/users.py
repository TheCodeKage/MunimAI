"""Customer/user ledger CRUD, fuzzy search, and WhatsApp contact import routes."""

from __future__ import annotations

from datetime import datetime

from fastapi import APIRouter, HTTPException, Query, Request, Response, status

from api.database import DuplicatePhoneError, UserNotFoundError
from api.schemas.ledger import (
    BalanceListResponse,
    ContactImportRequest,
    ContactImportResponse,
    TransactionDTO,
    TransactionListResponse,
    UserCreateRequest,
    UserDTO,
    UserMatchDTO,
    UserUpdateRequest,
    WhatsAppContactDTO,
)

router = APIRouter(prefix="/api/v1/users", tags=["users"])


@router.get("", response_model=BalanceListResponse)
def list_users(request: Request) -> BalanceListResponse:
    db = request.app.state.db
    users = db.list_users()
    total_pending = round(sum(u.balance for u in users if u.balance > 0), 2)
    return BalanceListResponse(
        count=len(users),
        total_pending=total_pending,
        users=[UserDTO.from_record(u) for u in users],
    )


@router.post("", response_model=UserDTO, status_code=status.HTTP_201_CREATED)
def create_user(payload: UserCreateRequest, request: Request) -> UserDTO:
    db = request.app.state.db
    try:
        record = db.create_user(
            name=payload.name,
            phone_number=payload.phone_number,
            initial_balance=payload.initial_balance,
        )
    except DuplicatePhoneError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return UserDTO.from_record(record)


@router.get("/search", response_model=list[UserMatchDTO])
def search_users(
    request: Request,
    q: str = Query(..., min_length=1, description="Customer name or phone digits to fuzzy-match."),
    limit: int = Query(default=5, ge=1, le=20),
) -> list[UserMatchDTO]:
    db = request.app.state.db
    settings = request.app.state.settings
    matches = db.fuzzy_search_users(
        q,
        min_similarity=settings.database.fuzzy_min_similarity,
        limit=limit,
    )
    return [
        UserMatchDTO(
            user_id=m.user_id,
            display_name=m.display_name,
            similarity=m.similarity,
            metadata=m.metadata,
        )
        for m in matches
    ]


@router.get("/whatsapp-contacts", response_model=list[WhatsAppContactDTO])
async def list_whatsapp_contacts(
    request: Request,
    q: str | None = Query(default=None, description="Optional search query."),
    limit: int = Query(default=25, ge=1, le=200),
) -> list[WhatsAppContactDTO]:
    whatsapp = request.app.state.whatsapp
    if whatsapp is None or not whatsapp.is_running:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WhatsApp client is not connected.",
        )

    contacts = (
        await whatsapp.search_contacts(q, limit=limit)
        if q and q.strip()
        else (await whatsapp.list_contacts())[:limit]
    )
    return [
        WhatsAppContactDTO(
            contact_id=c.contact_id,
            name=c.name,
            phone_number=c.phone_number,
            pushname=c.pushname,
            is_my_contact=c.is_my_contact,
        )
        for c in contacts
    ]


@router.post("/import-contacts", response_model=ContactImportResponse)
async def import_whatsapp_contacts(
    payload: ContactImportRequest,
    request: Request,
) -> ContactImportResponse:
    whatsapp = request.app.state.whatsapp
    db = request.app.state.db
    if whatsapp is None or not whatsapp.is_running:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WhatsApp client is not connected.",
        )

    contacts = (
        await whatsapp.search_contacts(payload.query, limit=200)
        if payload.query and payload.query.strip()
        else await whatsapp.list_contacts()
    )
    target_ids = set(payload.contact_ids) if payload.contact_ids else None

    imported: list[UserDTO] = []
    skipped_existing = 0
    skipped_no_phone = 0

    for contact in contacts:
        if target_ids is not None and contact.contact_id not in target_ids:
            continue
        if payload.only_my_contacts and not contact.is_my_contact and target_ids is None:
            continue
        if not contact.phone_number:
            skipped_no_phone += 1
            continue
        try:
            created = db.create_user(name=contact.name, phone_number=contact.phone_number)
            imported.append(UserDTO.from_record(created))
        except DuplicatePhoneError:
            skipped_existing += 1
        except ValueError:
            skipped_no_phone += 1

    return ContactImportResponse(
        imported=imported,
        skipped_existing=skipped_existing,
        skipped_no_phone=skipped_no_phone,
    )


@router.get("/{user_id}", response_model=UserDTO)
def get_user(user_id: str, request: Request) -> UserDTO:
    db = request.app.state.db
    record = db.get_user(user_id)
    if record is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"User '{user_id}' not found.")
    return UserDTO.from_record(record)


@router.patch("/{user_id}", response_model=UserDTO)
def update_user(user_id: str, payload: UserUpdateRequest, request: Request) -> UserDTO:
    db = request.app.state.db
    phone_arg: str | None = (
        None
        if payload.clear_phone_number
        else (payload.phone_number if payload.phone_number is not None else ...)  # type: ignore[assignment]
    )
    try:
        updated = db.update_user(user_id, name=payload.name, phone_number=phone_arg)
    except UserNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except DuplicatePhoneError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    return UserDTO.from_record(updated)


@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_user(user_id: str, request: Request) -> Response:
    db = request.app.state.db
    if not db.delete_user(user_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"User '{user_id}' not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/{user_id}/records", response_model=TransactionListResponse)
def get_user_records(
    user_id: str,
    request: Request,
    start_datetime: datetime | None = Query(default=None),
    end_datetime: datetime | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> TransactionListResponse:
    db = request.app.state.db
    if db.get_user(user_id) is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"User '{user_id}' not found.")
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
