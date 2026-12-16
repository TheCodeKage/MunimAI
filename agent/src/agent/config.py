"""Configuration models and centralized TOML loader for the MunimAI agent graph."""

from __future__ import annotations

import logging
import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)

ENV_CONFIG_DIR = "MUNIMAI_CONFIG_DIR"
ENV_AGENT_CONFIG = "MUNIMAI_AGENT_CONFIG"
ENV_SETTINGS_CONFIG = "MUNIMAI_SETTINGS_CONFIG"


class LLMConfig(BaseModel):
    """Optional LLM defaults configurable locally or via ``[agent.llm]`` in ``agent.toml``."""

    provider: str | None = Field(
        default=None,
        description="Logical provider name accepted by ``load_chat_model`` (e.g., 'gemini', 'openai').",
    )
    model: str | None = Field(
        default=None,
        description="Model identifier passed to the provider chat model.",
    )
    use_llm_reporter: bool = Field(
        default=True,
        description="Whether to format final responses with the LLM reporter instead of deterministic templates.",
    )


class GraphConfig(BaseModel):
    """Thresholds and runtime knobs governing deterministic graph decisions.

    All scores are normalized to ``[0.0, 1.0]``:
    - ``stt_confidence``: 0.0 = completely unintelligible, 1.0 = crystal clear.
    - ``UserMatch.similarity``: 0.0 = no similarity, 1.0 = exact username match.

    Centralized override precedence (lowest -> highest) when using :meth:`load`:
        1. Built-in defaults on :class:`GraphConfig`
        2. Local config passed by the caller (``local``)
        3. Centralized ``settings.toml`` (``[app].currency`` and optional ``[agent]``)
        4. Centralized ``agent.toml`` (``[agent]`` and ``[agent.llm]``)

    If no centralized config is provided (neither arguments nor ``MUNIMAI_*``
    environment variables), the local config works unchanged.
    """

    illegible_confidence_threshold: float = Field(
        default=0.4,
        ge=0.0,
        le=1.0,
        description=(
            "STT confidence strictly below this value is treated as illegible "
            "and triggers a rerecord request (discarding the session)."
        ),
    )
    high_confidence_threshold: float = Field(
        default=0.8,
        ge=0.0,
        le=1.0,
        description=(
            "STT confidence at or above this value counts as high confidence. "
            "Medium-sensitivity intents require confirmation below this value."
        ),
    )
    exact_match_threshold: float = Field(
        default=0.9,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum fuzzy-match similarity required to treat a username match "
            "as confident/exact. Matches below this are considered uncertain "
            "(fuzzy) and trigger confirmation on medium-sensitivity intents."
        ),
    )
    ambiguity_gap_threshold: float = Field(
        default=0.1,
        ge=0.0,
        le=1.0,
        description=(
            "If the top two fuzzy-match candidates have similarity scores within "
            "this gap of each other, the match is marked ambiguous/uncertain."
        ),
    )
    min_transcript_chars: int = Field(
        default=2,
        ge=1,
        description="Minimum non-whitespace characters required for a legible transcript.",
    )
    default_currency: str = Field(
        default="INR",
        description="Currency label/symbol used in confirmation prompts and default reports.",
    )
    llm: LLMConfig = Field(
        default_factory=LLMConfig,
        description="Optional LLM provider/model/reporter defaults.",
    )

    @model_validator(mode="after")
    def _validate_threshold_ordering(self) -> GraphConfig:
        if self.illegible_confidence_threshold > self.high_confidence_threshold:
            raise ValueError(
                "illegible_confidence_threshold must be <= high_confidence_threshold"
            )
        return self

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GraphConfig:
        """Construct a :class:`GraphConfig` from a mapping (top-level keys or ``[agent]`` table)."""
        section = _extract_agent_section(data)
        return cls.model_validate(section)

    @classmethod
    def from_toml(cls, path: Path | str) -> GraphConfig:
        """Load a :class:`GraphConfig` directly from a TOML file (e.g., ``config/agent.toml``)."""
        parsed = _read_toml(Path(path))
        return cls.from_dict(parsed)

    @classmethod
    def load(
        cls,
        *,
        local: GraphConfig | Mapping[str, Any] | None = None,
        central_path: Path | str | None = None,
        settings_path: Path | str | None = None,
    ) -> GraphConfig:
        """Resolve effective config where centralized TOML overrides local config if provided.

        Centralized paths are resolved from explicit arguments first, then from
        environment variables (``MUNIMAI_AGENT_CONFIG``, ``MUNIMAI_SETTINGS_CONFIG``,
        ``MUNIMAI_CONFIG_DIR``). If none are provided, ``local`` (or defaults) is used.
        """
        if isinstance(local, cls):
            merged = local.model_dump()
        elif isinstance(local, Mapping):
            merged = cls.from_dict(local).model_dump()
        else:
            merged = cls().model_dump()

        resolved_agent, resolved_settings = _resolve_central_paths(
            central_path=central_path,
            settings_path=settings_path,
        )

        applied_sources: list[str] = []

        if resolved_settings is not None:
            settings_data = _read_toml(resolved_settings)
            settings_overrides = _extract_settings_overrides(settings_data)
            _deep_merge(merged, settings_overrides)
            applied_sources.append(str(resolved_settings))

        if resolved_agent is not None:
            agent_data = _read_toml(resolved_agent)
            agent_overrides = _extract_agent_section(agent_data)
            _deep_merge(merged, agent_overrides)
            applied_sources.append(str(resolved_agent))

        if applied_sources:
            logger.info("Loaded centralized agent config overrides from %s", applied_sources)
        else:
            logger.debug("No centralized agent config provided; using local GraphConfig")

        return cls.model_validate(merged)


def _read_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _resolve_central_paths(
    *,
    central_path: Path | str | None,
    settings_path: Path | str | None,
) -> tuple[Path | None, Path | None]:
    config_dir_env = os.environ.get(ENV_CONFIG_DIR)
    agent_env = os.environ.get(ENV_AGENT_CONFIG)
    settings_env = os.environ.get(ENV_SETTINGS_CONFIG)

    resolved_agent: Path | None = None
    if central_path is not None:
        resolved_agent = Path(central_path)
    elif agent_env:
        resolved_agent = Path(agent_env)
    elif config_dir_env:
        candidate = Path(config_dir_env) / "agent.toml"
        if candidate.is_file():
            resolved_agent = candidate

    resolved_settings: Path | None = None
    if settings_path is not None:
        resolved_settings = Path(settings_path)
    elif settings_env:
        resolved_settings = Path(settings_env)
    elif config_dir_env:
        candidate = Path(config_dir_env) / "settings.toml"
        if candidate.is_file():
            resolved_settings = candidate
    elif resolved_agent is not None:
        sibling = resolved_agent.parent / "settings.toml"
        if sibling.is_file():
            resolved_settings = sibling

    return resolved_agent, resolved_settings


def _extract_agent_section(data: Mapping[str, Any]) -> dict[str, Any]:
    raw = data.get("agent")
    if isinstance(raw, Mapping):
        return dict(raw)
    return dict(data)


def _extract_settings_overrides(data: Mapping[str, Any]) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    app_section = data.get("app")
    if isinstance(app_section, Mapping) and "currency" in app_section:
        overrides["default_currency"] = app_section["currency"]
    agent_section = data.get("agent")
    if isinstance(agent_section, Mapping):
        _deep_merge(overrides, agent_section)
    return overrides


def _deep_merge(target: dict[str, Any], updates: Mapping[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, Mapping) and isinstance(target.get(key), dict):
            _deep_merge(target[key], value)
        else:
            target[key] = value
