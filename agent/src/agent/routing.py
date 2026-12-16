"""Node identifiers and pure conditional-edge routers for the MunimAI graph."""

from __future__ import annotations

from enum import StrEnum

from agent.schemas import Intent
from agent.state import AgentState


class NodeName(StrEnum):
    """Canonical node names used when constructing the LangGraph workflow."""

    CONFIDENCE_CHECK = "confidence_check"
    RERECORD_REQUEST = "rerecord_request"
    EXTRACT_INTENT_ENTITIES = "extract_intent_entities"
    FUZZY_MATCH_ENTITIES = "fuzzy_match_entities"
    ASSESS_RISK = "assess_risk"
    RECONFIRM = "reconfirm"
    HANDLE_REJECTION = "handle_rejection"
    EXECUTE_TOOL = "execute_tool"
    REPORT_RESULT = "report_result"


def route_after_confidence_check(state: AgentState) -> str:
    """Route illegible transcripts to rerecord; legible ones to extraction."""
    if state.get("is_illegible", True):
        return NodeName.RERECORD_REQUEST
    return NodeName.EXTRACT_INTENT_ENTITIES


def route_after_extraction(state: AgentState) -> str:
    """Route to fuzzy-matching when a user query needs resolution, else risk assessment."""
    if state.get("validation_error") or state.get("intent") == Intent.UNKNOWN:
        return NodeName.HANDLE_REJECTION

    entities = state.get("entities")
    intent = state.get("intent")
    needs_user_lookup = (
        entities is not None
        and bool(entities.user_query)
        and (intent == Intent.FUZZY_MATCH or not entities.target_all)
    )
    if needs_user_lookup:
        return NodeName.FUZZY_MATCH_ENTITIES
    return NodeName.ASSESS_RISK


def route_after_risk_assessment(state: AgentState) -> str:
    """Route invalid requests to rejection, risky ones to reconfirm, safe ones to execution."""
    if state.get("validation_error"):
        return NodeName.HANDLE_REJECTION
    if state.get("needs_confirmation", False):
        return NodeName.RECONFIRM
    return NodeName.EXECUTE_TOOL


def route_after_reconfirm(state: AgentState) -> str:
    """Proceed to tool execution only when the user approved and state remains valid."""
    if state.get("validation_error"):
        return NodeName.HANDLE_REJECTION
    decision = state.get("confirmation_decision")
    if decision is not None and decision.approved:
        return NodeName.EXECUTE_TOOL
    return NodeName.HANDLE_REJECTION
