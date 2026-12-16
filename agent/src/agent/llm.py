"""Provider-agnostic LLM interfaces, provider SDK checks, and reporters."""

from __future__ import annotations

import importlib
import json
import logging
from datetime import datetime
from typing import Any, Protocol, runtime_checkable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from agent.config import GraphConfig
from agent.prompts import (
    EXTRACTION_SYSTEM_PROMPT,
    EXTRACTION_USER_TEMPLATE,
    REPORTING_SYSTEM_PROMPT,
    REPORTING_USER_TEMPLATE,
)
from agent.schemas import ExtractionResult, Intent
from agent.state import AgentState

logger = logging.getLogger(__name__)

# Logical provider name -> (python_module, class_name, pip_package)
PROVIDER_REGISTRY: dict[str, tuple[str, str, str]] = {
    "google_genai": ("langchain_google_genai", "ChatGoogleGenerativeAI", "langchain-google-genai"),
    "gemini": ("langchain_google_genai", "ChatGoogleGenerativeAI", "langchain-google-genai"),
    "openai": ("langchain_openai", "ChatOpenAI", "langchain-openai"),
    "anthropic": ("langchain_anthropic", "ChatAnthropic", "langchain-anthropic"),
    "groq": ("langchain_groq", "ChatGroq", "langchain-groq"),
    "ollama": ("langchain_ollama", "ChatOllama", "langchain-ollama"),
}


def ensure_provider_installed(provider: str) -> tuple[str, str]:
    """Verify that the LangChain SDK for ``provider`` is installed."""
    key = provider.strip().lower()
    if key not in PROVIDER_REGISTRY:
        supported = ", ".join(sorted(PROVIDER_REGISTRY))
        raise ValueError(
            f"Unsupported LLM provider '{provider}'. Supported providers: {supported}"
        )

    module_name, class_name, pip_package = PROVIDER_REGISTRY[key]
    try:
        importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"LLM provider '{provider}' requires package '{pip_package}' "
            f"(module '{module_name}'), which is not installed. "
            f"Install it with: uv add {pip_package}"
        ) from exc
    return module_name, class_name


def load_chat_model(provider: str, model: str, **kwargs: Any) -> BaseChatModel:
    """Instantiate a LangChain ``BaseChatModel`` after verifying its SDK is installed."""
    module_name, class_name = ensure_provider_installed(provider)
    logger.info("Loading chat model provider=%s model=%s", provider, model)
    model_cls = getattr(importlib.import_module(module_name), class_name)
    return model_cls(model=model, **kwargs)


@runtime_checkable
class IntentExtractor(Protocol):
    """Protocol for extracting intent and entities from a Roman-script transcript."""

    def extract(self, transcript: str, reference_datetime: datetime) -> ExtractionResult: ...


@runtime_checkable
class ResponseReporter(Protocol):
    """Protocol for turning executed graph state into a final user-facing message."""

    def format_response(self, state: AgentState) -> str: ...


class LLMIntentExtractor:
    """Structured-output intent & entity extractor backed by any ``BaseChatModel``."""

    def __init__(self, model: BaseChatModel) -> None:
        self._structured_model = model.with_structured_output(ExtractionResult)

    def extract(self, transcript: str, reference_datetime: datetime) -> ExtractionResult:
        logger.debug("Running LLM intent extraction (ref=%s)", reference_datetime.isoformat())
        messages = [
            SystemMessage(content=EXTRACTION_SYSTEM_PROMPT),
            HumanMessage(
                content=EXTRACTION_USER_TEMPLATE.format(
                    reference_datetime=reference_datetime.isoformat(),
                    transcript=transcript,
                )
            ),
        ]
        result = self._structured_model.invoke(messages)
        return result if isinstance(result, ExtractionResult) else ExtractionResult.model_validate(result)


class LLMResponseReporter:
    """Natural-language response generator grounded strictly in ``tool_result``."""

    def __init__(self, model: BaseChatModel) -> None:
        self._model = model

    def format_response(self, state: AgentState) -> str:
        tool_result = state.get("tool_result")
        fuzzy = state.get("fuzzy_match")
        resolved = fuzzy.selected.model_dump(mode="json") if (fuzzy and fuzzy.selected) else None
        entities = state.get("entities")

        logger.debug("Running LLM response reporter for intent=%s", state.get("intent"))
        messages = [
            SystemMessage(content=REPORTING_SYSTEM_PROMPT),
            HumanMessage(
                content=REPORTING_USER_TEMPLATE.format(
                    transcript=state.get("transcript", ""),
                    intent=state.get("intent", Intent.UNKNOWN).value,
                    resolved_user=_to_json(resolved),
                    entities=_to_json(entities.model_dump(mode="json") if entities else {}),
                    tool_success=tool_result.success if tool_result else False,
                    tool_data=_to_json(tool_result.data if tool_result else None),
                    tool_error=tool_result.error if tool_result else None,
                )
            ),
        ]
        ai_msg = self._model.invoke(messages)
        return str(getattr(ai_msg, "content", ai_msg)).strip()


class DeterministicResponseReporter:
    """Zero-LLM deterministic reporter that accurately summarizes tool outcomes."""

    def __init__(self, config: GraphConfig | None = None) -> None:
        self._config = config or GraphConfig()

    def format_response(self, state: AgentState) -> str:
        tool_result = state.get("tool_result")
        if tool_result is None:
            return "No action was executed."
        if not tool_result.success:
            return f"Action '{tool_result.intent.value}' failed: {tool_result.error or 'unknown error'}."

        intent = tool_result.intent
        data_text = _stringify(tool_result.data)
        entities = state.get("entities")
        fuzzy = state.get("fuzzy_match")
        user_label = (
            fuzzy.selected.display_name
            if (fuzzy and fuzzy.selected)
            else (entities.user_query if entities and entities.user_query else "user")
        )

        if intent == Intent.FETCH_BALANCE:
            subject = "all users" if (entities and entities.target_all) else user_label
            return f"Balance for {subject}: {data_text}"

        if intent == Intent.FETCH_RECORDS:
            return f"Records for {user_label}: {data_text}"

        if intent in {Intent.ADD_LOAN, Intent.REMOVE_LOAN}:
            verb = "Added" if intent == Intent.ADD_LOAN else "Removed"
            prep = "to" if intent == Intent.ADD_LOAN else "for"
            amount = (
                f"{self._config.default_currency} {entities.amount:,.2f}"
                if entities and entities.amount is not None
                else "the requested amount"
            )
            reason = f" (reason: {entities.reason})" if entities and entities.reason else ""
            return f"{verb} loan of {amount} {prep} {user_label}{reason}. Result: {data_text}"

        if intent == Intent.FUZZY_MATCH:
            if not tool_result.data:
                query = entities.user_query if entities else ""
                return f"No matching users found for '{query}'."
            return f"Matching users: {data_text}"

        if intent == Intent.REMIND_USER:
            scope = "all eligible users" if (entities and entities.target_all) else user_label
            return f"Reminder processed for {scope}: {data_text}"

        return f"Completed '{intent.value}': {data_text}"


def _to_json(value: Any) -> str:
    return json.dumps(value, default=str, ensure_ascii=False)


def _stringify(data: Any) -> str:
    return data if isinstance(data, str) else _to_json(data)
