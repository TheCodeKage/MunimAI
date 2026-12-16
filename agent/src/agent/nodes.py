"""LangGraph node factories for the MunimAI agent workflow.

Each node receives its dependencies via closure (no global state) and emits
structured stdlib ``logging`` events under ``agent.nodes``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from langgraph.types import interrupt
from pydantic import ValidationError

from agent.config import GraphConfig
from agent.llm import IntentExtractor, ResponseReporter
from agent.policies import (
    build_confirmation_request,
    check_legibility,
    evaluate_confirmation_policy,
    evaluate_fuzzy_match,
    parse_confirmation_decision,
    validate_intent_entities,
)
from agent.routing import NodeName
from agent.schemas import (
    ExtractedEntities,
    Intent,
    SessionStatus,
    ToolExecutionResult,
)
from agent.state import AgentState
from agent.tools import AgentTools, invoke_tool

logger = logging.getLogger(__name__)

NodeCallable = Callable[[AgentState], dict[str, Any]]


def create_nodes(
    *,
    tools: AgentTools,
    extractor: IntentExtractor,
    reporter: ResponseReporter,
    config: GraphConfig,
) -> dict[NodeName, NodeCallable]:
    """Create all bound LangGraph node callables keyed by :class:`NodeName`."""

    def confidence_check(state: AgentState) -> dict[str, Any]:
        sid = state.get("session_id")
        stt_confidence = state.get("stt_confidence")
        is_illegible, reason = check_legibility(
            transcript=state.get("transcript"),
            stt_confidence=stt_confidence,
            config=config,
        )
        if is_illegible:
            logger.warning(
                "confidence_check failed [session=%s stt_confidence=%s reason=%s]",
                sid,
                stt_confidence,
                reason,
            )
        else:
            logger.info(
                "confidence_check passed [session=%s stt_confidence=%.2f]",
                sid,
                stt_confidence,
            )
        return {
            "is_illegible": is_illegible,
            "illegibility_reason": reason,
            "status": SessionStatus.RUNNING,
            "discard_session": False,
        }

    def rerecord_request(state: AgentState) -> dict[str, Any]:
        logger.info(
            "rerecord_request discarding session [session=%s reason=%s]",
            state.get("session_id"),
            state.get("illegibility_reason"),
        )
        return {
            "status": SessionStatus.RERECORD,
            "discard_session": True,
            "response_text": (
                "Sorry, I could not hear your message clearly enough to process it. "
                "Please rerecord your voice note and send it again."
            ),
        }

    def extract_intent_entities(state: AgentState) -> dict[str, Any]:
        sid = state.get("session_id")
        reference_dt = state.get("reference_datetime") or datetime.now(tz=UTC)
        transcript = state.get("transcript", "")
        logger.debug("extract_intent_entities input [session=%s transcript=%r]", sid, transcript)

        started = time.perf_counter()
        try:
            extraction = extractor.extract(transcript=transcript, reference_datetime=reference_dt)
        except Exception as exc:
            logger.exception("extract_intent_entities failed [session=%s]", sid)
            return {
                "intent": Intent.UNKNOWN,
                "entities": ExtractedEntities(),
                "extraction_confidence": 0.0,
                "validation_error": f"Failed to understand the request: {exc}",
            }

        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "extract_intent_entities done [session=%s intent=%s target_all=%s user_query=%r "
            "ext_conf=%.2f elapsed_ms=%.1f]",
            sid,
            extraction.intent.value,
            extraction.entities.target_all,
            extraction.entities.user_query,
            extraction.extraction_confidence,
            elapsed_ms,
        )

        update: dict[str, Any] = {
            "intent": extraction.intent,
            "entities": extraction.entities,
            "extraction_confidence": extraction.extraction_confidence,
            "extraction_notes": extraction.notes,
        }
        if extraction.intent == Intent.UNKNOWN:
            update["validation_error"] = validate_intent_entities(
                Intent.UNKNOWN, extraction.entities, None
            )
        return update

    def fuzzy_match_entities(state: AgentState) -> dict[str, Any]:
        sid = state.get("session_id")
        entities = state.get("entities") or ExtractedEntities()
        query = entities.user_query or ""
        try:
            raw_matches = invoke_tool(tools.fuzzy_match, username=query)
            fuzzy_result = evaluate_fuzzy_match(query, raw_matches, config)
        except Exception as exc:
            logger.exception("fuzzy_match_entities failed [session=%s query=%r]", sid, query)
            return {
                "fuzzy_match": None,
                "validation_error": f"User lookup failed for '{query}': {exc}",
            }

        top = fuzzy_result.selected
        logger.info(
            "fuzzy_match_entities done [session=%s query=%r candidates=%d selected=%s "
            "similarity=%s uncertain=%s reason=%s]",
            sid,
            query,
            len(fuzzy_result.matches),
            top.user_id if top else None,
            f"{top.similarity:.2f}" if top else None,
            fuzzy_result.is_uncertain,
            fuzzy_result.uncertainty_reason,
        )
        return {"fuzzy_match": fuzzy_result}

    def assess_risk(state: AgentState) -> dict[str, Any]:
        if state.get("validation_error"):
            return {}

        sid = state.get("session_id")
        intent = state.get("intent", Intent.UNKNOWN)
        entities = state.get("entities") or ExtractedEntities()
        fuzzy_match = state.get("fuzzy_match")
        stt_confidence = state.get("stt_confidence", 0.0)

        validation_error = validate_intent_entities(intent, entities, fuzzy_match)
        sensitivity, needs_confirmation, reasons = evaluate_confirmation_policy(
            intent=intent,
            entities=entities,
            stt_confidence=stt_confidence,
            fuzzy_match=fuzzy_match,
            config=config,
        )

        if validation_error:
            logger.warning(
                "assess_risk validation failed [session=%s intent=%s error=%s]",
                sid,
                intent.value,
                validation_error,
            )
        else:
            logger.info(
                "assess_risk done [session=%s intent=%s sensitivity=%s confirm=%s reasons=%s]",
                sid,
                intent.value,
                sensitivity.value,
                needs_confirmation,
                reasons,
            )

        update: dict[str, Any] = {
            "sensitivity": sensitivity,
            "needs_confirmation": needs_confirmation,
            "confirmation_reasons": reasons,
            "validation_error": validation_error,
        }
        if validation_error is None and needs_confirmation:
            update["confirmation_request"] = build_confirmation_request(
                intent=intent,
                entities=entities,
                sensitivity=sensitivity,
                reasons=reasons,
                fuzzy_match=fuzzy_match,
                config=config,
            )
        return update

    def reconfirm(state: AgentState) -> dict[str, Any]:
        sid = state.get("session_id")
        request = state.get("confirmation_request")
        payload = request.model_dump(mode="json") if request is not None else {}

        logger.info(
            "reconfirm awaiting user decision [session=%s intent=%s reasons=%s]",
            sid,
            state.get("intent"),
            state.get("confirmation_reasons", []),
        )
        raw_decision = interrupt(payload)
        decision = parse_confirmation_decision(raw_decision)
        logger.info(
            "reconfirm resumed [session=%s approved=%s selected_user_id=%s has_overrides=%s]",
            sid,
            decision.approved,
            decision.selected_user_id,
            bool(decision.corrected_entities),
        )

        if not decision.approved:
            return {"confirmation_decision": decision}

        update: dict[str, Any] = {"confirmation_decision": decision}
        fuzzy_match = state.get("fuzzy_match")
        entities = state.get("entities") or ExtractedEntities()

        if decision.selected_user_id is not None and fuzzy_match is not None:
            chosen = next(
                (m for m in fuzzy_match.matches if m.user_id == decision.selected_user_id),
                None,
            )
            if chosen is None:
                update["validation_error"] = (
                    f"Selected user '{decision.selected_user_id}' is not among the matched candidates."
                )
                return update
            fuzzy_match = fuzzy_match.model_copy(
                update={"selected": chosen, "is_uncertain": False, "uncertainty_reason": None}
            )
            update["fuzzy_match"] = fuzzy_match

        if decision.corrected_entities:
            merged = {**entities.model_dump(), **decision.corrected_entities}
            try:
                entities = ExtractedEntities.model_validate(merged)
            except ValidationError as exc:
                update["validation_error"] = f"Invalid entity override during confirmation: {exc}"
                return update
            update["entities"] = entities

        validation_error = validate_intent_entities(
            state.get("intent", Intent.UNKNOWN), entities, fuzzy_match
        )
        if validation_error:
            update["validation_error"] = validation_error

        return update

    def handle_rejection(state: AgentState) -> dict[str, Any]:
        sid = state.get("session_id")
        validation_error = state.get("validation_error")
        if validation_error:
            logger.warning(
                "handle_rejection ending with validation error [session=%s error=%s]",
                sid,
                validation_error,
            )
            return {
                "status": SessionStatus.ERROR,
                "discard_session": False,
                "response_text": validation_error,
            }

        logger.info("handle_rejection user cancelled action [session=%s]", sid)
        return {
            "status": SessionStatus.CANCELLED,
            "discard_session": False,
            "response_text": "Okay, I cancelled that action. No changes were made.",
        }

    def execute_tool(state: AgentState) -> dict[str, Any]:
        sid = state.get("session_id")
        intent = state.get("intent", Intent.UNKNOWN)
        entities = state.get("entities") or ExtractedEntities()
        fuzzy_match = state.get("fuzzy_match")
        user_id = fuzzy_match.selected.user_id if (fuzzy_match and fuzzy_match.selected) else None

        started = time.perf_counter()
        try:
            data = _dispatch_tool(
                tools=tools,
                intent=intent,
                entities=entities,
                user_id=user_id,
                fuzzy_match=fuzzy_match,
            )
            result = ToolExecutionResult(intent=intent, success=True, data=data)
            logger.info(
                "execute_tool succeeded [session=%s intent=%s user_id=%s elapsed_ms=%.1f]",
                sid,
                intent.value,
                user_id,
                (time.perf_counter() - started) * 1000,
            )
        except Exception as exc:
            logger.exception(
                "execute_tool failed [session=%s intent=%s user_id=%s]",
                sid,
                intent.value,
                user_id,
            )
            result = ToolExecutionResult(intent=intent, success=False, error=str(exc))

        return {"tool_result": result}

    def report_result(state: AgentState) -> dict[str, Any]:
        sid = state.get("session_id")
        tool_result = state.get("tool_result")
        succeeded = tool_result is not None and tool_result.success
        status = SessionStatus.COMPLETED if succeeded else SessionStatus.ERROR

        try:
            response_text = reporter.format_response(state)
        except Exception as exc:
            logger.exception("report_result formatting failed [session=%s]", sid)
            if succeeded and tool_result is not None:
                response_text = (
                    f"Action '{tool_result.intent.value}' succeeded, "
                    f"but formatting the summary failed ({exc}). Raw result: {tool_result.data}"
                )
            else:
                error_detail = tool_result.error if tool_result else str(exc)
                response_text = f"Action failed: {error_detail}"

        logger.info("report_result done [session=%s status=%s]", sid, status.value)
        return {
            "status": status,
            "discard_session": False,
            "response_text": response_text,
        }

    return {
        NodeName.CONFIDENCE_CHECK: confidence_check,
        NodeName.RERECORD_REQUEST: rerecord_request,
        NodeName.EXTRACT_INTENT_ENTITIES: extract_intent_entities,
        NodeName.FUZZY_MATCH_ENTITIES: fuzzy_match_entities,
        NodeName.ASSESS_RISK: assess_risk,
        NodeName.RECONFIRM: reconfirm,
        NodeName.HANDLE_REJECTION: handle_rejection,
        NodeName.EXECUTE_TOOL: execute_tool,
        NodeName.REPORT_RESULT: report_result,
    }


def _dispatch_tool(
    *,
    tools: AgentTools,
    intent: Intent,
    entities: ExtractedEntities,
    user_id: str | None,
    fuzzy_match: Any,
) -> Any:
    """Deterministically route the validated intent to its injected tool."""
    if intent == Intent.FETCH_BALANCE:
        return invoke_tool(
            tools.fetch_balance,
            user_id=None if entities.target_all else user_id,
            fetch_all=entities.target_all,
        )

    if intent == Intent.FETCH_RECORDS:
        return invoke_tool(
            tools.fetch_records,
            user_id=None if entities.target_all else user_id,
            start_datetime=entities.start_datetime,
            end_datetime=entities.end_datetime,
        )

    if intent in {Intent.ADD_LOAN, Intent.REMOVE_LOAN}:
        if user_id is None or entities.amount is None:
            raise ValueError(
                f"{intent.value} requires both a resolved user_id and a positive amount."
            )
        tool_fn = tools.add_loan if intent == Intent.ADD_LOAN else tools.remove_loan
        return invoke_tool(
            tool_fn,
            user_id=user_id,
            amount=entities.amount,
            reason=entities.reason,
            occurred_at=entities.occurred_at,
        )

    if intent == Intent.FUZZY_MATCH:
        if fuzzy_match is not None:
            return [m.model_dump(mode="json") for m in fuzzy_match.matches]
        return invoke_tool(tools.fuzzy_match, username=entities.user_query or "")

    if intent == Intent.REMIND_USER:
        return invoke_tool(
            tools.remind_user,
            user_id=None if entities.target_all else user_id,
            remind_all=entities.target_all,
            min_overdue_days=entities.min_overdue_days,
        )

    raise ValueError(f"Unsupported intent for tool dispatch: {intent}")
