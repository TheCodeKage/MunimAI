"""Deterministic business rules: legibility, fuzzy evaluation, sensitivity, and validation.

Keeping these rules pure and side-effect free guarantees that safety and
confirmation gates never depend on LLM behavior.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

from agent.config import GraphConfig
from agent.schemas import (
    ConfirmationDecision,
    ConfirmationRequest,
    ExtractedEntities,
    FuzzyMatchResult,
    Intent,
    SensitivityLevel,
    UserMatch,
)

logger = logging.getLogger(__name__)


def check_legibility(
    transcript: str | None,
    stt_confidence: float | None,
    config: GraphConfig,
) -> tuple[bool, str | None]:
    """Determine whether an STT transcript is legible enough to process."""
    cleaned = (transcript or "").strip()
    if len(cleaned) < config.min_transcript_chars:
        return True, "empty_or_too_short_transcript"
    if not any(ch.isalnum() for ch in cleaned):
        return True, "non_alphanumeric_transcript"
    if stt_confidence is None:
        return True, "missing_stt_confidence"
    if not (0.0 <= stt_confidence <= 1.0):
        return True, f"invalid_stt_confidence:{stt_confidence}"
    if stt_confidence < config.illegible_confidence_threshold:
        return True, (
            f"stt_confidence_below_threshold:"
            f"{stt_confidence:.2f}<{config.illegible_confidence_threshold:.2f}"
        )
    return False, None


def evaluate_fuzzy_match(
    query: str,
    raw_matches: Sequence[UserMatch | dict[str, Any]],
    config: GraphConfig,
) -> FuzzyMatchResult:
    """Sort candidate matches and flag uncertain/ambiguous resolutions."""
    sorted_matches = sorted(
        (m if isinstance(m, UserMatch) else UserMatch.model_validate(m) for m in raw_matches),
        key=lambda m: m.similarity,
        reverse=True,
    )

    if not sorted_matches:
        return FuzzyMatchResult(
            query=query,
            matches=[],
            selected=None,
            is_uncertain=True,
            uncertainty_reason="no_match_found",
        )

    top = sorted_matches[0]
    if (
        len(sorted_matches) >= 2
        and (top.similarity - sorted_matches[1].similarity) <= config.ambiguity_gap_threshold
    ):
        uncertainty_reason: str | None = "ambiguous_candidates"
    elif top.similarity < config.exact_match_threshold:
        uncertainty_reason = "low_similarity_match"
    else:
        uncertainty_reason = None

    return FuzzyMatchResult(
        query=query,
        matches=sorted_matches,
        selected=top,
        is_uncertain=uncertainty_reason is not None,
        uncertainty_reason=uncertainty_reason,
    )


def resolve_sensitivity(intent: Intent, entities: ExtractedEntities) -> SensitivityLevel:
    """Map an intent and its scope to ``LOW``, ``MEDIUM``, or ``HIGH`` sensitivity."""
    if intent in {Intent.ADD_LOAN, Intent.REMOVE_LOAN}:
        return SensitivityLevel.MEDIUM
    if intent == Intent.REMIND_USER:
        return SensitivityLevel.HIGH if entities.target_all else SensitivityLevel.MEDIUM
    return SensitivityLevel.LOW


def evaluate_confirmation_policy(
    intent: Intent,
    entities: ExtractedEntities,
    stt_confidence: float,
    fuzzy_match: FuzzyMatchResult | None,
    config: GraphConfig,
) -> tuple[SensitivityLevel, bool, list[str]]:
    """Return ``(sensitivity, needs_confirmation, reasons)`` for the current turn."""
    sensitivity = resolve_sensitivity(intent, entities)

    if sensitivity == SensitivityLevel.LOW:
        return sensitivity, False, []

    reasons: list[str] = []
    if sensitivity == SensitivityLevel.HIGH:
        reasons.append("high_sensitivity_intent")
    if stt_confidence < config.high_confidence_threshold:
        reasons.append("low_stt_confidence")
    if sensitivity == SensitivityLevel.MEDIUM and fuzzy_match is not None and fuzzy_match.is_uncertain:
        reasons.append(f"uncertain_fuzzy_match:{fuzzy_match.uncertainty_reason or 'fuzzy'}")

    return sensitivity, bool(reasons), reasons


def _require_resolved_user(
    entities: ExtractedEntities,
    fuzzy_match: FuzzyMatchResult | None,
    missing_query_message: str,
) -> str | None:
    if not entities.user_query:
        return missing_query_message
    if fuzzy_match is None or fuzzy_match.selected is None:
        return f"No matching user found for '{entities.user_query}'."
    return None


def validate_intent_entities(
    intent: Intent,
    entities: ExtractedEntities,
    fuzzy_match: FuzzyMatchResult | None,
) -> str | None:
    """Validate that required slots and user resolution succeeded before tool dispatch."""
    if intent == Intent.UNKNOWN:
        return (
            "I could not understand the requested action. Supported actions are: "
            "fetch balance, fetch records, add loan, remove loan, find user, and remind user."
        )

    if intent == Intent.FUZZY_MATCH:
        return None if entities.user_query else "Please specify a username to search for."

    if intent in {Intent.ADD_LOAN, Intent.REMOVE_LOAN}:
        action = intent.value.replace("_", " ")
        if entities.target_all:
            return f"Cannot perform '{intent.value}' for all users at once. Please specify one user."
        user_err = _require_resolved_user(
            entities, fuzzy_match, f"Please specify which user to '{action}' for."
        )
        if user_err:
            return user_err
        if entities.amount is None or entities.amount <= 0:
            return f"Please specify a valid positive amount for '{action}'."
        return None

    if intent == Intent.FETCH_BALANCE and not entities.target_all:
        return _require_resolved_user(
            entities, fuzzy_match, "Please specify a user or ask for all users' balances."
        )

    if intent == Intent.FETCH_RECORDS:
        if not entities.target_all:
            user_err = _require_resolved_user(
                entities, fuzzy_match, "Please specify which user's records you want to fetch."
            )
            if user_err:
                return user_err
        if (
            entities.start_datetime is not None
            and entities.end_datetime is not None
            and entities.start_datetime > entities.end_datetime
        ):
            return "The requested start datetime is after the end datetime."
        return None

    if intent == Intent.REMIND_USER and not entities.target_all:
        return _require_resolved_user(
            entities, fuzzy_match, "Please specify which user to remind, or ask to remind all users."
        )

    return None


def build_confirmation_request(
    intent: Intent,
    entities: ExtractedEntities,
    sensitivity: SensitivityLevel,
    reasons: list[str],
    fuzzy_match: FuzzyMatchResult | None,
    config: GraphConfig,
) -> ConfirmationRequest:
    """Build a structured confirmation payload and readable prompt for ``interrupt()``."""
    resolved = fuzzy_match.selected if fuzzy_match else None
    candidates = fuzzy_match.matches if fuzzy_match else []
    user_label = (
        f"{resolved.display_name} ({resolved.user_id})"
        if resolved is not None
        else (entities.user_query or "the user")
    )

    if intent in {Intent.ADD_LOAN, Intent.REMOVE_LOAN}:
        verb = "add a loan of" if intent == Intent.ADD_LOAN else "remove/settle a loan of"
        prep = "to" if intent == Intent.ADD_LOAN else "for"
        action_desc = f"{verb} {config.default_currency} {entities.amount:,.2f} {prep} {user_label}"
        if entities.reason:
            action_desc += f" (reason: '{entities.reason}')"
        if entities.occurred_at:
            action_desc += f" dated {entities.occurred_at.isoformat()}"
    elif intent == Intent.REMIND_USER and entities.target_all:
        action_desc = "check pending balances and send payment reminders to ALL users"
        if entities.min_overdue_days is not None:
            action_desc += f" overdue by at least {entities.min_overdue_days} days"
    elif intent == Intent.REMIND_USER:
        action_desc = f"check pending balance and send a payment reminder to {user_label}"
    else:
        action_desc = f"execute '{intent.value}'"

    prompt = f"Please confirm: do you want to {action_desc}?"
    if len(candidates) > 1 and fuzzy_match and fuzzy_match.is_uncertain:
        options = ", ".join(
            f"{m.display_name} ({m.user_id}, {m.similarity:.0%})" for m in candidates[:5]
        )
        prompt = f"{prompt} Closest user matches: {options}."

    return ConfirmationRequest(
        prompt=prompt,
        intent=intent,
        sensitivity=sensitivity,
        reasons=reasons,
        resolved_user=resolved,
        candidates=candidates,
        entities=entities,
    )


def parse_confirmation_decision(raw: Any) -> ConfirmationDecision:
    """Normalize a deterministic resume signal into :class:`ConfirmationDecision`.

    Accepts ``bool``, :class:`ConfirmationDecision`, or a ``dict`` matching
    :class:`ConfirmationDecision`. Any unexpected value is logged and defaults
    conservatively to ``approved=False`` so risky actions never run accidentally.
    """
    if isinstance(raw, ConfirmationDecision):
        return raw
    if isinstance(raw, bool):
        return ConfirmationDecision(approved=raw)
    if isinstance(raw, dict):
        return ConfirmationDecision.model_validate(raw)

    logger.warning(
        "Unsupported confirmation payload type %s; defaulting conservatively to rejected",
        type(raw).__name__,
    )
    return ConfirmationDecision(approved=False)
