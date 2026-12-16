"""Graph construction for the MunimAI voice-assistant agent.

This module intentionally contains ONLY LangGraph topology/wiring logic.
Node implementations live in ``nodes.py``, routing predicates in ``routing.py``,
and deterministic policy rules in ``policies.py``.

Workflow:
    START
      -> confidence_check
           --[illegible]--> rerecord_request (discard session) -> END
           --[legible]----> extract_intent_entities
                              --[unknown/error]-------> handle_rejection -> END
                              --[user query present]--> fuzzy_match_entities -> assess_risk
                              --[all/no user query]---> assess_risk
      -> assess_risk
           --[validation error]------> handle_rejection -> END
           --[needs confirmation]----> reconfirm (interrupt)
                                         --[approved]--> execute_tool -> report_result -> END
                                         --[rejected]--> handle_rejection -> END
           --[safe to proceed]-------> execute_tool -> report_result -> END
"""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agent.config import GraphConfig
from agent.llm import (
    DeterministicResponseReporter,
    IntentExtractor,
    LLMIntentExtractor,
    LLMResponseReporter,
    ResponseReporter,
    load_chat_model,
)
from agent.nodes import create_nodes
from agent.routing import (
    NodeName,
    route_after_confidence_check,
    route_after_extraction,
    route_after_reconfirm,
    route_after_risk_assessment,
)
from agent.state import AgentState, create_checkpoint_serializer
from agent.tools import AgentTools

logger = logging.getLogger(__name__)


def build_graph(
    *,
    tools: AgentTools,
    llm: BaseChatModel | None = None,
    extractor: IntentExtractor | None = None,
    reporter: ResponseReporter | None = None,
    config: GraphConfig | None = None,
    config_path: Path | str | None = None,
    settings_path: Path | str | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    use_llm_reporter: bool | None = None,
) -> CompiledStateGraph:
    """Build and compile the MunimAI LangGraph workflow.

    When ``config_path`` / ``settings_path`` (or ``MUNIMAI_AGENT_CONFIG`` /
    ``MUNIMAI_CONFIG_DIR``) is provided, centralized TOML settings override
    ``config``; otherwise local ``config`` (or defaults) is used as-is.
    """
    tools.validate()
    resolved_config = GraphConfig.load(
        local=config,
        central_path=config_path,
        settings_path=settings_path,
    )

    resolved_llm = llm
    if (
        resolved_llm is None
        and extractor is None
        and resolved_config.llm.provider
        and resolved_config.llm.model
    ):
        resolved_llm = load_chat_model(
            resolved_config.llm.provider,
            resolved_config.llm.model,
        )

    resolved_extractor = extractor or (
        LLMIntentExtractor(resolved_llm) if resolved_llm is not None else None
    )
    if resolved_extractor is None:
        raise ValueError(
            "Provide 'llm', an explicit 'extractor', or [agent.llm] provider/model in config."
        )

    effective_llm_reporter = (
        use_llm_reporter
        if use_llm_reporter is not None
        else resolved_config.llm.use_llm_reporter
    )
    if reporter is not None:
        resolved_reporter: ResponseReporter = reporter
    elif resolved_llm is not None and effective_llm_reporter:
        resolved_reporter = LLMResponseReporter(resolved_llm)
    else:
        resolved_reporter = DeterministicResponseReporter(resolved_config)

    nodes = create_nodes(
        tools=tools,
        extractor=resolved_extractor,
        reporter=resolved_reporter,
        config=resolved_config,
    )

    builder = StateGraph(AgentState)
    for name, node_fn in nodes.items():
        builder.add_node(name, node_fn)

    builder.add_edge(START, NodeName.CONFIDENCE_CHECK)
    builder.add_conditional_edges(
        NodeName.CONFIDENCE_CHECK,
        route_after_confidence_check,
        {
            NodeName.RERECORD_REQUEST: NodeName.RERECORD_REQUEST,
            NodeName.EXTRACT_INTENT_ENTITIES: NodeName.EXTRACT_INTENT_ENTITIES,
        },
    )
    builder.add_edge(NodeName.RERECORD_REQUEST, END)

    builder.add_conditional_edges(
        NodeName.EXTRACT_INTENT_ENTITIES,
        route_after_extraction,
        {
            NodeName.FUZZY_MATCH_ENTITIES: NodeName.FUZZY_MATCH_ENTITIES,
            NodeName.ASSESS_RISK: NodeName.ASSESS_RISK,
            NodeName.HANDLE_REJECTION: NodeName.HANDLE_REJECTION,
        },
    )
    builder.add_edge(NodeName.FUZZY_MATCH_ENTITIES, NodeName.ASSESS_RISK)

    builder.add_conditional_edges(
        NodeName.ASSESS_RISK,
        route_after_risk_assessment,
        {
            NodeName.RECONFIRM: NodeName.RECONFIRM,
            NodeName.EXECUTE_TOOL: NodeName.EXECUTE_TOOL,
            NodeName.HANDLE_REJECTION: NodeName.HANDLE_REJECTION,
        },
    )
    builder.add_conditional_edges(
        NodeName.RECONFIRM,
        route_after_reconfirm,
        {
            NodeName.EXECUTE_TOOL: NodeName.EXECUTE_TOOL,
            NodeName.HANDLE_REJECTION: NodeName.HANDLE_REJECTION,
        },
    )

    builder.add_edge(NodeName.HANDLE_REJECTION, END)
    builder.add_edge(NodeName.EXECUTE_TOOL, NodeName.REPORT_RESULT)
    builder.add_edge(NodeName.REPORT_RESULT, END)

    resolved_checkpointer = (
        checkpointer
        if checkpointer is not None
        else InMemorySaver(serde=create_checkpoint_serializer())
    )
    logger.debug(
        "Compiled MunimAI graph [extractor=%s reporter=%s checkpointer=%s]",
        type(resolved_extractor).__name__,
        type(resolved_reporter).__name__,
        type(resolved_checkpointer).__name__,
    )
    return builder.compile(checkpointer=resolved_checkpointer)
