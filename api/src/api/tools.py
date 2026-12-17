"""Domain tool implementations injected into ``agent.AgentTools``."""

from __future__ import annotations

import asyncio
import contextvars
import logging
from collections.abc import Awaitable, Callable
from datetime import datetime
from typing import Any

from agent import AgentTools, ExtractedEntities, Intent, UserMatch

from api.config import AppSettings, ResponseLanguage
from api.database import LedgerDatabase, UserNotFoundError
from api.messages import render_customer_reminder

logger = logging.getLogger(__name__)

# Active turn language, reminder language & thread_id propagated into synchronous tool invocations.
current_turn_language: contextvars.ContextVar[ResponseLanguage] = contextvars.ContextVar(
    "current_turn_language",
    default=ResponseLanguage.HINGLISH,
)
current_reminder_language: contextvars.ContextVar[ResponseLanguage | None] = contextvars.ContextVar(
    "current_reminder_language",
    default=None,
)
current_thread_id: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "current_thread_id",
    default=None,
)

SendWhatsAppFn = Callable[[str, str], Awaitable[Any]]
GetLoopFn = Callable[[], asyncio.AbstractEventLoop | None]


def build_agent_tools(
    *,
    db: LedgerDatabase,
    settings: AppSettings,
    send_whatsapp_message: SendWhatsAppFn | None = None,
    get_event_loop: GetLoopFn | None = None,
    reminder_send_timeout_seconds: float = 30.0,
) -> AgentTools:
    """Create the 6 domain tools required by ``agent.build_graph``."""

    def fetch_balance(*, user_id: str | None = None, fetch_all: bool = False) -> dict[str, Any]:
        if fetch_all or user_id is None:
            users = db.list_users()
            total_pending = round(sum(u.balance for u in users if u.balance > 0), 2)
            return {
                "scope": "all",
                "count": len(users),
                "total_pending": total_pending,
                "users": [u.to_dict() for u in users],
            }

        user = db.get_user(user_id)
        if user is None:
            raise UserNotFoundError(f"User '{user_id}' not found.")
        return {
            "scope": "single",
            **user.to_dict(),
        }

    def fetch_records(
        *,
        user_id: str | None = None,
        start_datetime: datetime | None = None,
        end_datetime: datetime | None = None,
    ) -> dict[str, Any]:
        user_name: str | None = None
        if user_id is not None:
            user = db.get_user(user_id)
            if user is None:
                raise UserNotFoundError(f"User '{user_id}' not found.")
            user_name = user.name

        records = db.get_records(
            user_id=user_id,
            start_datetime=start_datetime,
            end_datetime=end_datetime,
        )
        return {
            "user_id": user_id,
            "user_name": user_name,
            "count": len(records),
            "records": [r.to_dict() for r in records],
        }

    def add_loan(
        *,
        user_id: str,
        amount: float,
        reason: str | None = None,
        occurred_at: datetime | None = None,
    ) -> dict[str, Any]:
        tx, updated_user = db.add_loan(
            user_id=user_id,
            amount=amount,
            reason=reason,
            occurred_at=occurred_at,
            thread_id=current_thread_id.get(),
        )
        return {
            "transaction_id": tx.id,
            "user_id": updated_user.id,
            "name": updated_user.name,
            "amount": round(float(amount), 2),
            "amount_delta": tx.amount_delta,
            "new_balance": updated_user.balance,
            "reason": tx.reason,
            "occurred_at": tx.occurred_at.isoformat(),
        }

    def remove_loan(
        *,
        user_id: str,
        amount: float,
        reason: str | None = None,
        occurred_at: datetime | None = None,
    ) -> dict[str, Any]:
        tx, updated_user = db.remove_loan(
            user_id=user_id,
            amount=amount,
            reason=reason,
            occurred_at=occurred_at,
            thread_id=current_thread_id.get(),
        )
        return {
            "transaction_id": tx.id,
            "user_id": updated_user.id,
            "name": updated_user.name,
            "amount": round(float(amount), 2),
            "amount_delta": tx.amount_delta,
            "new_balance": updated_user.balance,
            "reason": tx.reason,
            "occurred_at": tx.occurred_at.isoformat(),
        }

    def fuzzy_match(*, username: str) -> list[UserMatch]:
        return db.fuzzy_search_users(
            username,
            min_similarity=settings.database.fuzzy_min_similarity,
            limit=settings.database.fuzzy_max_candidates,
        )

    def remind_user(
        *,
        user_id: str | None = None,
        remind_all: bool = False,
        min_overdue_days: int | None = None,
    ) -> dict[str, Any]:
        lang = current_reminder_language.get() or current_turn_language.get()
        candidates = db.get_overdue_candidates(
            user_id=None if remind_all else user_id,
            min_overdue_days=min_overdue_days,
        )

        reminded: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        failed: list[dict[str, Any]] = []

        for entry in candidates:
            user = entry["user"]
            overdue_days = int(entry["overdue_days"])
            meets_overdue = bool(entry["meets_overdue"])

            if user.balance <= 0:
                # Only report zero-balance skips when targeting a specific user (or if remind_all has none)
                if not remind_all:
                    skipped.append(
                        {
                            "user_id": user.id,
                            "name": user.name,
                            "balance": user.balance,
                            "reason": "no_pending_balance",
                        }
                    )
                continue

            if not meets_overdue:
                skipped.append(
                    {
                        "user_id": user.id,
                        "name": user.name,
                        "balance": user.balance,
                        "overdue_days": overdue_days,
                        "reason": "not_overdue_yet",
                    }
                )
                continue

            if not user.phone_number:
                skipped.append(
                    {
                        "user_id": user.id,
                        "name": user.name,
                        "balance": user.balance,
                        "reason": "missing_phone_number",
                    }
                )
                continue

            reminder_text = render_customer_reminder(
                user.name,
                user.balance,
                lang,
                currency_symbol=settings.currency_symbol,
            )

            if send_whatsapp_message is None:
                failed.append(
                    {
                        "user_id": user.id,
                        "name": user.name,
                        "phone_number": user.phone_number,
                        "error": "WhatsApp client is not connected",
                    }
                )
                continue

            try:
                _run_async_from_sync(
                    send_whatsapp_message(user.phone_number, reminder_text),
                    get_event_loop=get_event_loop,
                    timeout=reminder_send_timeout_seconds,
                )
                reminded.append(
                    {
                        "user_id": user.id,
                        "name": user.name,
                        "phone_number": user.phone_number,
                        "balance": user.balance,
                        "overdue_days": overdue_days,
                        "message": reminder_text,
                    }
                )
            except Exception as exc:  # noqa: BLE001 - continue reminding remaining customers
                logger.exception(
                    "Failed sending WhatsApp reminder to user_id=%s phone=%s",
                    user.id,
                    user.phone_number,
                )
                failed.append(
                    {
                        "user_id": user.id,
                        "name": user.name,
                        "phone_number": user.phone_number,
                        "error": str(exc),
                    }
                )

        return {
            "language": lang.value,
            "reminded": reminded,
            "skipped": skipped,
            "failed": failed,
        }

    return AgentTools(
        fetch_balance=fetch_balance,
        fetch_records=fetch_records,
        add_loan=add_loan,
        remove_loan=remove_loan,
        fuzzy_match=fuzzy_match,
        remind_user=remind_user,
    )


def execute_direct_intent(
    tools: AgentTools,
    *,
    intent: Intent,
    user_id: str,
    entities: ExtractedEntities,
) -> Any:
    """Execute a validated user-targeted intent directly (used after Add-New-User completes)."""
    if intent == Intent.ADD_LOAN:
        if entities.amount is None or entities.amount <= 0:
            raise ValueError("add_loan requires a positive amount.")
        return tools.add_loan(
            user_id=user_id,
            amount=entities.amount,
            reason=entities.reason,
            occurred_at=entities.occurred_at,
        )
    if intent == Intent.REMOVE_LOAN:
        if entities.amount is None or entities.amount <= 0:
            raise ValueError("remove_loan requires a positive amount.")
        return tools.remove_loan(
            user_id=user_id,
            amount=entities.amount,
            reason=entities.reason,
            occurred_at=entities.occurred_at,
        )
    if intent == Intent.FETCH_BALANCE:
        return tools.fetch_balance(user_id=user_id, fetch_all=False)
    if intent == Intent.FETCH_RECORDS:
        return tools.fetch_records(
            user_id=user_id,
            start_datetime=entities.start_datetime,
            end_datetime=entities.end_datetime,
        )
    if intent == Intent.REMIND_USER:
        return tools.remind_user(
            user_id=user_id,
            remind_all=False,
            min_overdue_days=entities.min_overdue_days,
        )
    if intent == Intent.FUZZY_MATCH:
        return [
            m.model_dump(mode="json") if isinstance(m, UserMatch) else m
            for m in tools.fuzzy_match(username=entities.user_query or "")
        ]
    raise ValueError(f"Unsupported direct intent execution: {intent}")


def _run_async_from_sync(
    coro: Awaitable[Any],
    *,
    get_event_loop: GetLoopFn | None,
    timeout: float,
) -> Any:
    """Bridge an async coroutine from a synchronous worker thread onto the main event loop."""
    loop = get_event_loop() if get_event_loop is not None else None
    if loop is not None and loop.is_running():
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            raise RuntimeError(
                "Cannot blockingly await coroutine on the active event loop; run tools in a worker thread."
            )
        future = asyncio.run_coroutine_threadsafe(coro, loop)  # type: ignore[arg-type]
        return future.result(timeout=timeout)
    return asyncio.run(coro)  # type: ignore[arg-type]
