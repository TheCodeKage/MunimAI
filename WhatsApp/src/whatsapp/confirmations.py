"""Pending confirmation tracking and deterministic poll/text response parsing."""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from whatsapp.exceptions import ConfirmationError, ConfirmationTimeoutError
from whatsapp.filters import extract_quoted_message_id
from whatsapp.models import (
    ConfirmationMode,
    ConfirmationResponse,
    ConfirmationSource,
    ConfirmOption,
    PendingConfirmation,
)

_AFFIRMATIVE_TOKENS = frozenset(
    {"yes", "y", "ok", "okay", "haan", "ha", "confirm", "approve", "approved", "👍", "✅"}
)
_MULTI_SUBMIT_TOKENS = _AFFIRMATIVE_TOKENS | frozenset(
    {"done", "submit", "finish", "finished", "go", "proceed"}
)
_ALL_TOKENS = frozenset({"all", "sab", "sabhi", "everything"})
_NEGATIVE_TOKENS = frozenset(
    {"no", "n", "nahi", "na", "nope", "cancel", "cancelled", "reject", "stop", "👎", "❌"}
)
_INDEX_RE = re.compile(r"^#?(\d+)[.)]?$")
_MULTI_INDEX_SEP_RE = re.compile(r"[\s,;]+")


def default_yes_no_options() -> tuple[ConfirmOption, ConfirmOption]:
    """Return standard deterministic Confirm / Cancel options."""
    return (
        ConfirmOption(id="confirm", label="Confirm", cancels=False),
        ConfirmOption(id="cancel", label="Cancel", cancels=True),
    )


def normalize_options(options: Sequence[ConfirmOption] | None) -> tuple[ConfirmOption, ...]:
    """Validate and normalize confirmation options (defaults to Confirm / Cancel)."""
    resolved = default_yes_no_options() if options is None else tuple(options)
    if len(resolved) < 2:
        raise ConfirmationError("Confirmations require at least 2 options")
    seen_ids: set[str] = set()
    seen_labels: set[str] = set()
    for opt in resolved:
        if not isinstance(opt, ConfirmOption):
            raise ConfirmationError(f"Expected ConfirmOption, got {type(opt).__name__}")
        if opt.id in seen_ids:
            raise ConfirmationError(f"Duplicate confirmation option id: {opt.id!r}")
        lowered_label = opt.label.casefold()
        if lowered_label in seen_labels:
            raise ConfirmationError(f"Duplicate confirmation option label: {opt.label!r}")
        seen_ids.add(opt.id)
        seen_labels.add(lowered_label)
    return resolved


def format_text_confirmation(
    prompt: str,
    options: Sequence[ConfirmOption],
    *,
    multi_select: bool = False,
) -> str:
    """Format a clear numbered self-chat confirmation prompt for text-reply fallback."""
    lines = [prompt.strip(), ""]
    for idx, option in enumerate(options, start=1):
        lines.append(f"{idx}. {option.label}")
    lines.append("")
    if multi_select:
        lines.append("Reply with option numbers (e.g. 1, 3), 'all', or 'cancel'.")
    else:
        lines.append("Reply with the option number (e.g. 1).")
    return "\n".join(lines)


def _extract_serialized(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    if isinstance(value, Mapping):
        serialized = value.get("_serialized")
        if isinstance(serialized, str) and serialized.strip():
            return serialized.strip()
    return None


def _extract_stanza_id(message_id: str | None) -> str | None:
    """Extract the unique stanza token from a WhatsApp key like ``true_<jid>_<stanza>[_out]``."""
    if not message_id:
        return None
    parts = message_id.split("_")
    if len(parts) >= 3 and "@" in parts[1] and parts[2]:
        return parts[2]
    return None


def _message_ids_match(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    sa, sb = _extract_stanza_id(a), _extract_stanza_id(b)
    return bool(sa and sb and sa == sb)


def _match_option_entry_index(
    chosen: Any,
    options: tuple[ConfirmOption, ...],
) -> int | None:
    if isinstance(chosen, Mapping):
        name = chosen.get("name")
        local_id = chosen.get("localId")
        if isinstance(name, str) and name.strip():
            target = name.strip().casefold()
            for idx, opt in enumerate(options):
                if opt.label.casefold() == target:
                    return idx
        if isinstance(local_id, int) and not isinstance(local_id, bool):
            if 0 <= local_id < len(options):
                return local_id
        return None

    if isinstance(chosen, str) and chosen.strip():
        target = chosen.strip().casefold()
        for idx, opt in enumerate(options):
            if opt.label.casefold() == target or opt.id.casefold() == target:
                return idx
        return None

    if isinstance(chosen, int) and not isinstance(chosen, bool):
        if 0 <= chosen < len(options):
            return chosen

    return None


def _match_option_index_from_poll(
    selected_options: Any,
    options: tuple[ConfirmOption, ...],
) -> int | None:
    """Resolve the selected option index from WA-JS ``chat.poll_response.selectedOptions``."""
    if not isinstance(selected_options, Sequence) or isinstance(selected_options, (str, bytes)):
        return None

    # WA-JS emits a sparse array indexed by localId (so JSON contains None holes).
    active_entries = [entry for entry in selected_options if entry is not None]
    if not active_entries:
        return None

    # For single-select polls there is 1 active entry; take the last if multiple were toggled.
    return _match_option_entry_index(active_entries[-1], options)


def _match_option_indices_from_poll(
    selected_options: Any,
    options: tuple[ConfirmOption, ...],
) -> tuple[int, ...]:
    """Resolve all active option indices from WA-JS ``chat.poll_response.selectedOptions``."""
    if not isinstance(selected_options, Sequence) or isinstance(selected_options, (str, bytes)):
        return ()

    matched: list[int] = []
    seen: set[int] = set()
    for entry in selected_options:
        if entry is None:
            continue
        idx = _match_option_entry_index(entry, options)
        if idx is not None and idx not in seen:
            seen.add(idx)
            matched.append(idx)
    matched.sort()
    return tuple(matched)


def _build_multi_response(
    pending: PendingConfirmation,
    chosen_indices: Sequence[int],
    *,
    approved: bool,
    source: ConfirmationSource,
    raw_message_id: str | None,
    responded_at: float,
) -> ConfirmationResponse:
    ordered = tuple(dict.fromkeys(chosen_indices))
    chosen_options = tuple(pending.options[i] for i in ordered)
    ids = tuple(opt.id for opt in chosen_options)
    labels = tuple(opt.label for opt in chosen_options)
    return ConfirmationResponse(
        confirmation_id=pending.confirmation_id,
        thread_id=pending.thread_id,
        approved=approved,
        selected_option_id=ids[0],
        selected_label=", ".join(labels),
        selected_index=ordered[0],
        selected_option_ids=ids,
        selected_labels=labels,
        selected_indices=ordered,
        source=source,
        raw_message_id=raw_message_id,
        responded_at=responded_at,
    )


def parse_poll_response(
    event: Mapping[str, Any],
    pending: PendingConfirmation,
) -> ConfirmationResponse | None:
    """Parse a WPP_Whatsapp ``onPollResponse`` event against *pending*."""
    if not isinstance(event, Mapping):
        return None

    parent_id = _extract_serialized(
        event.get("msgId") or event.get("parentMsgKey") or event.get("refId")
    )
    if not _message_ids_match(parent_id, pending.message_id):
        return None

    raw_ts = event.get("timestamp")
    if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool):
        responded_at = float(raw_ts) / 1000.0 if raw_ts > 1e12 else float(raw_ts)
    else:
        responded_at = time.time()

    if pending.multi_select:
        indices = _match_option_indices_from_poll(event.get("selectedOptions"), pending.options)
        if not indices:
            return None

        cancel_indices = [i for i in indices if pending.options[i].cancels]
        if cancel_indices:
            return _build_multi_response(
                pending,
                [cancel_indices[0]],
                approved=False,
                source="poll",
                raw_message_id=parent_id,
                responded_at=responded_at,
            )

        has_submit = any(pending.options[i].submits for i in indices)
        item_indices = [
            i
            for i in indices
            if not pending.options[i].cancels and not pending.options[i].submits
        ]
        if has_submit and item_indices:
            return _build_multi_response(
                pending,
                item_indices,
                approved=True,
                source="poll",
                raw_message_id=parent_id,
                responded_at=responded_at,
            )
        return None

    selected_idx = _match_option_index_from_poll(event.get("selectedOptions"), pending.options)
    if selected_idx is None:
        return None

    option = pending.options[selected_idx]
    return ConfirmationResponse(
        confirmation_id=pending.confirmation_id,
        thread_id=pending.thread_id,
        approved=not option.cancels,
        selected_option_id=option.id,
        selected_label=option.label,
        selected_index=selected_idx,
        source="poll",
        raw_message_id=parent_id,
        responded_at=responded_at,
    )


def parse_text_reply(
    body: str,
    pending: PendingConfirmation,
    *,
    selected_indices: Sequence[int] = (),
    raw_message_id: str | None = None,
    responded_at: float | None = None,
) -> ConfirmationResponse | None:
    """Deterministically match a self-chat text reply against *pending*'s options."""
    if not isinstance(body, str):
        return None
    cleaned = body.strip()
    if not cleaned:
        return None

    ts = time.time() if responded_at is None else responded_at
    lowered = cleaned.casefold()

    if pending.multi_select:
        prior_items = tuple(
            dict.fromkeys(
                i
                for i in selected_indices
                if 0 <= i < len(pending.options)
                and not pending.options[i].cancels
                and not pending.options[i].submits
            )
        )
        cancelling = [i for i, opt in enumerate(pending.options) if opt.cancels]
        submitting = [i for i, opt in enumerate(pending.options) if opt.submits]
        item_all = [
            i for i, opt in enumerate(pending.options) if not opt.cancels and not opt.submits
        ]

        # 1. Explicit cancel token or exact cancel option match
        if cancelling and (
            lowered in _NEGATIVE_TOKENS
            or any(
                lowered in {pending.options[i].label.casefold(), pending.options[i].id.casefold()}
                for i in cancelling
            )
        ):
            return _build_multi_response(
                pending,
                [cancelling[0]],
                approved=False,
                source="text",
                raw_message_id=raw_message_id,
                responded_at=ts,
            )

        # 2. Submit/confirm message to finalize options already ticked in the poll
        if lowered in _MULTI_SUBMIT_TOKENS or any(
            lowered in {pending.options[i].label.casefold(), pending.options[i].id.casefold()}
            for i in submitting
        ):
            if prior_items:
                return _build_multi_response(
                    pending,
                    prior_items,
                    approved=True,
                    source="text",
                    raw_message_id=raw_message_id,
                    responded_at=ts,
                )
            return None

        # 3. "all" / "sab" shortcut selects every item option
        if lowered in _ALL_TOKENS and item_all:
            return _build_multi_response(
                pending,
                item_all,
                approved=True,
                source="text",
                raw_message_id=raw_message_id,
                responded_at=ts,
            )

        # 4. One or more 1-based option numbers (e.g. "1, 3", "1 2", "#2")
        tokens = [tok for tok in _MULTI_INDEX_SEP_RE.split(cleaned) if tok]
        if tokens and all(_INDEX_RE.match(tok) for tok in tokens):
            parsed: list[int] = []
            valid = True
            for tok in tokens:
                m = _INDEX_RE.match(tok)
                assert m is not None
                idx = int(m.group(1)) - 1
                if not (0 <= idx < len(pending.options)):
                    valid = False
                    break
                if idx not in parsed:
                    parsed.append(idx)
            if valid and parsed:
                cancel_hits = [i for i in parsed if pending.options[i].cancels]
                if cancel_hits:
                    return _build_multi_response(
                        pending,
                        [cancel_hits[0]],
                        approved=False,
                        source="text",
                        raw_message_id=raw_message_id,
                        responded_at=ts,
                    )
                item_hits = [
                    i
                    for i in parsed
                    if not pending.options[i].cancels and not pending.options[i].submits
                ]
                if item_hits:
                    return _build_multi_response(
                        pending,
                        item_hits,
                        approved=True,
                        source="text",
                        raw_message_id=raw_message_id,
                        responded_at=ts,
                    )
                if any(pending.options[i].submits for i in parsed) and prior_items:
                    return _build_multi_response(
                        pending,
                        prior_items,
                        approved=True,
                        source="text",
                        raw_message_id=raw_message_id,
                        responded_at=ts,
                    )
                return None

        # 5. Exact item option label or id match
        for idx in item_all:
            opt = pending.options[idx]
            if lowered in {opt.label.casefold(), opt.id.casefold()}:
                return _build_multi_response(
                    pending,
                    [idx],
                    approved=True,
                    source="text",
                    raw_message_id=raw_message_id,
                    responded_at=ts,
                )

        return None

    selected_idx: int | None = None

    # 1. Exact 1-based numeric choice ("1", "2", "#1", "1.")
    match = _INDEX_RE.match(cleaned)
    if match:
        idx = int(match.group(1)) - 1
        if 0 <= idx < len(pending.options):
            selected_idx = idx

    # 2. Exact option label or id match (case-insensitive)
    if selected_idx is None:
        for idx, opt in enumerate(pending.options):
            if lowered in {opt.label.casefold(), opt.id.casefold()}:
                selected_idx = idx
                break

    # 3. Deterministic yes/no or cancel shortcuts
    if selected_idx is None:
        approving = [i for i, opt in enumerate(pending.options) if not opt.cancels]
        cancelling = [i for i, opt in enumerate(pending.options) if opt.cancels]

        if lowered in _NEGATIVE_TOKENS and len(cancelling) == 1:
            selected_idx = cancelling[0]
        elif lowered in _AFFIRMATIVE_TOKENS and len(approving) == 1 and len(cancelling) == 1:
            selected_idx = approving[0]

    if selected_idx is None:
        return None

    option = pending.options[selected_idx]
    return ConfirmationResponse(
        confirmation_id=pending.confirmation_id,
        thread_id=pending.thread_id,
        approved=not option.cancels,
        selected_option_id=option.id,
        selected_label=option.label,
        selected_index=selected_idx,
        source="text",
        raw_message_id=raw_message_id,
        responded_at=ts,
    )


class ConfirmationManager:
    """In-memory tracker for pending self-chat confirmations."""

    def __init__(self) -> None:
        self._by_id: dict[str, PendingConfirmation] = {}
        self._by_message_id: dict[str, str] = {}
        self._futures: dict[str, asyncio.Future[ConfirmationResponse]] = {}
        self._multi_selections: dict[str, tuple[int, ...]] = {}

    def _prune_expired(self, now: float | None = None) -> None:
        current = time.time() if now is None else now
        expired_ids = [
            cid
            for cid, item in self._by_id.items()
            if item.expires_at is not None and item.expires_at <= current
        ]
        for cid in expired_ids:
            item = self._by_id.pop(cid, None)
            if item and item.message_id:
                self._by_message_id.pop(item.message_id, None)
            self._multi_selections.pop(cid, None)
            future = self._futures.pop(cid, None)
            if future is not None and not future.done():
                future.set_exception(
                    ConfirmationTimeoutError(f"Confirmation {cid} timed out without a response")
                )

    @property
    def pending(self) -> tuple[PendingConfirmation, ...]:
        """All currently active (non-expired) pending confirmations, oldest first."""
        self._prune_expired()
        return tuple(self._by_id.values())

    def get(self, confirmation_id: str) -> PendingConfirmation | None:
        self._prune_expired()
        return self._by_id.get(confirmation_id)

    def get_multi_selection(self, confirmation_id: str) -> tuple[int, ...]:
        """Return currently toggled item option indices for a multi-select confirmation."""
        self._prune_expired()
        return self._multi_selections.get(confirmation_id, ())

    def register(
        self,
        *,
        prompt: str,
        options: Sequence[ConfirmOption],
        chat_id: str,
        mode: ConfirmationMode,
        message_id: str | None = None,
        thread_id: str | None = None,
        confirmation_id: str | None = None,
        timeout_seconds: float | None = None,
        multi_select: bool = False,
    ) -> PendingConfirmation:
        """Register a newly dispatched confirmation prompt."""
        self._prune_expired()
        normalized = normalize_options(options)
        cid = confirmation_id or f"conf_{uuid.uuid4().hex[:12]}"
        now = time.time()
        expires_at = (
            now + timeout_seconds if timeout_seconds is not None and timeout_seconds > 0 else None
        )
        pending = PendingConfirmation(
            confirmation_id=cid,
            prompt=prompt.strip(),
            options=normalized,
            chat_id=chat_id,
            mode=mode,
            created_at=now,
            thread_id=thread_id,
            message_id=message_id,
            expires_at=expires_at,
            multi_select=multi_select,
        )
        self._by_id[cid] = pending
        if message_id:
            self._by_message_id[message_id] = cid
        if multi_select:
            self._multi_selections[cid] = ()
        return pending

    def _complete(self, pending: PendingConfirmation, response: ConfirmationResponse) -> None:
        self._by_id.pop(pending.confirmation_id, None)
        if pending.message_id:
            self._by_message_id.pop(pending.message_id, None)
        self._multi_selections.pop(pending.confirmation_id, None)
        future = self._futures.pop(pending.confirmation_id, None)
        if future is not None and not future.done():
            future.set_result(response)

    def cancel(self, confirmation_id: str) -> bool:
        """Cancel and remove a pending confirmation."""
        item = self._by_id.pop(confirmation_id, None)
        if item is None:
            return False
        if item.message_id:
            self._by_message_id.pop(item.message_id, None)
        self._multi_selections.pop(confirmation_id, None)
        future = self._futures.pop(confirmation_id, None)
        if future is not None and not future.done():
            future.set_exception(ConfirmationError(f"Confirmation {confirmation_id} was cancelled"))
        return True

    def cancel_for_thread(self, thread_id: str) -> int:
        """Cancel all pending confirmations associated with *thread_id*."""
        matching = [cid for cid, item in self._by_id.items() if item.thread_id == thread_id]
        for cid in matching:
            self.cancel(cid)
        return len(matching)

    def clear(self) -> None:
        """Cancel all pending confirmations (e.g. on shutdown)."""
        for cid in list(self._by_id):
            self.cancel(cid)

    def resolve_from_poll(self, event: Mapping[str, Any]) -> ConfirmationResponse | None:
        """Attempt to resolve a pending confirmation from a ``onPollResponse`` event."""
        self._prune_expired()
        parent_id = _extract_serialized(
            event.get("msgId") or event.get("parentMsgKey") or event.get("refId")
        )
        if not parent_id:
            return None
        cid = self._by_message_id.get(parent_id)
        if cid is None:
            stanza = _extract_stanza_id(parent_id)
            if stanza:
                for candidate in self._by_id.values():
                    if _extract_stanza_id(candidate.message_id) == stanza:
                        cid = candidate.confirmation_id
                        break
        if cid is None:
            return None
        pending = self._by_id.get(cid)
        if pending is None:
            return None

        if pending.multi_select:
            indices = _match_option_indices_from_poll(event.get("selectedOptions"), pending.options)
            item_indices = tuple(
                i
                for i in indices
                if not pending.options[i].cancels and not pending.options[i].submits
            )
            self._multi_selections[pending.confirmation_id] = item_indices

        response = parse_poll_response(event, pending)
        if response is None:
            return None
        self._complete(pending, response)
        return response

    def resolve_from_text(self, message: Mapping[str, Any]) -> ConfirmationResponse | None:
        """Attempt to resolve a pending confirmation from a self-chat text message."""
        self._prune_expired()
        if not self._by_id:
            return None

        body = message.get("body")
        if not isinstance(body, str) or not body.strip():
            return None

        raw_msg_id = _extract_serialized(message.get("id"))
        quoted_id = extract_quoted_message_id(message)

        raw_ts = message.get("timestamp", message.get("t"))
        responded_at = (
            float(raw_ts)
            if isinstance(raw_ts, (int, float)) and not isinstance(raw_ts, bool)
            else None
        )

        # Prefer the explicitly quoted confirmation message if present.
        candidates: list[PendingConfirmation] = []
        matched_quoted: PendingConfirmation | None = None
        if quoted_id:
            cid = self._by_message_id.get(quoted_id)
            if cid is not None and cid in self._by_id:
                matched_quoted = self._by_id[cid]
            else:
                quoted_stanza = _extract_stanza_id(quoted_id) or (
                    quoted_id if "@" not in quoted_id else None
                )
                if quoted_stanza:
                    for item in self._by_id.values():
                        if _extract_stanza_id(item.message_id) == quoted_stanza:
                            matched_quoted = item
                            break
        if matched_quoted is not None:
            candidates.append(matched_quoted)
        else:
            # Otherwise match against the most recent pending confirmation first.
            candidates = list(reversed(self._by_id.values()))

        for pending in candidates:
            response = parse_text_reply(
                body,
                pending,
                selected_indices=self._multi_selections.get(pending.confirmation_id, ()),
                raw_message_id=raw_msg_id,
                responded_at=responded_at,
            )
            if response is not None:
                self._complete(pending, response)
                return response

        return None

    async def wait(
        self,
        confirmation_id: str,
        *,
        timeout: float | None = None,
    ) -> ConfirmationResponse:
        """Await the user's response for *confirmation_id*."""
        self._prune_expired()
        pending = self._by_id.get(confirmation_id)
        if pending is None:
            raise ConfirmationError(f"Unknown or already resolved confirmation: {confirmation_id}")

        loop = asyncio.get_running_loop()
        future = self._futures.get(confirmation_id)
        if future is None or future.done():
            future = loop.create_future()
            self._futures[confirmation_id] = future

        effective_timeout = timeout
        if effective_timeout is None and pending.expires_at is not None:
            effective_timeout = max(0.0, pending.expires_at - time.time())

        try:
            if effective_timeout is not None and effective_timeout > 0:
                return await asyncio.wait_for(asyncio.shield(future), timeout=effective_timeout)
            return await asyncio.shield(future)
        except TimeoutError as exc:
            self._by_id.pop(confirmation_id, None)
            if pending.message_id:
                self._by_message_id.pop(pending.message_id, None)
            self._multi_selections.pop(confirmation_id, None)
            self._futures.pop(confirmation_id, None)
            raise ConfirmationTimeoutError(
                f"Confirmation {confirmation_id} timed out after {effective_timeout}s"
            ) from exc
