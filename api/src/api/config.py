"""Centralized configuration loader powered by ``pydantic-settings`` (TOML + .env + env)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)


class ResponseLanguage(StrEnum):
    """Concrete output language used for predefined prompts and responses."""

    EN = "en"
    HINGLISH = "hinglish"


class LanguagePreference(StrEnum):
    """User-configurable language preference ('auto' matches spoken language)."""

    AUTO = "auto"
    EN = "en"
    HINGLISH = "hinglish"

    @classmethod
    def parse(cls, value: str | LanguagePreference) -> LanguagePreference:
        if isinstance(value, cls):
            return value
        cleaned = value.strip().lower().replace("_", "-")
        if cleaned in {"auto", "default", "detect"}:
            return cls.AUTO
        if cleaned in {"en", "eng", "english"}:
            return cls.EN
        if cleaned in {"hi", "hin", "hindi", "hinglish", "hi-en", "roman", "romanized"}:
            return cls.HINGLISH
        raise ValueError(
            f"Unsupported language preference {value!r}; expected 'auto', 'en', or 'hinglish'."
        )


class AppSectionSettings(BaseModel):
    """``[app]`` table inside ``config/settings.toml``."""

    name: str = "MunimAI"
    currency: str = "INR"
    currency_symbol: str = "₹"
    language: LanguagePreference = LanguagePreference.AUTO
    reminder_language: LanguagePreference = LanguagePreference.AUTO
    default_phone_region: str = "IN"

    @field_validator("language", "reminder_language", mode="before")
    @classmethod
    def _parse_language(cls, value: Any) -> LanguagePreference:
        return LanguagePreference.parse(value)


class ServerSettings(BaseModel):
    """``[server]`` table — Uvicorn HTTP binding configuration."""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)


class DatabaseSettings(BaseModel):
    """``[database]`` table — SQLAlchemy SQLite & LangGraph checkpoint configuration."""

    path: Path = Path("data/assistant.db")
    checkpoint_path: Path | None = Path("data/checkpoints.db")
    fuzzy_min_similarity: float = Field(default=0.45, ge=0.0, le=1.0)
    fuzzy_max_candidates: int = Field(default=5, ge=1, le=20)

    @field_validator("checkpoint_path", mode="before")
    @classmethod
    def _parse_nullable_path(cls, value: Any) -> Path | None:
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.lower() in {"none", "memory"}:
            return None
        return Path(text)


class WhatsAppSectionSettings(BaseModel):
    """``[whatsapp]`` table in ``config/settings.toml``."""

    enabled: bool = True


class LoggingSettings(BaseModel):
    """``[logging]`` table — structured logging across api, agent, stt, and whatsapp."""

    level: str = "INFO"
    log_file: Path | None = Path("data/logs/munim.log")
    max_bytes: int = Field(default=5_242_880, ge=1024)
    backup_count: int = Field(default=3, ge=0, le=20)
    agent_level: str = "INFO"
    stt_level: str = "INFO"
    whatsapp_level: str = "INFO"

    @field_validator("log_file", mode="before")
    @classmethod
    def _parse_nullable_log_file(cls, value: Any) -> Path | None:
        if value is None:
            return None
        text = str(value).strip()
        if not text or text.lower() == "none":
            return None
        return Path(text)

    @field_validator("level", "agent_level", "stt_level", "whatsapp_level", mode="before")
    @classmethod
    def _upper_level(cls, value: Any) -> str:
        return str(value).strip().upper()


class AppSettings(BaseSettings):
    """Top-level MunimAI configuration loaded from ``config/settings.toml``, ``.env``, and env vars.

    Precedence (highest -> lowest):
        1. Explicit constructor kwargs
        2. Environment variables (``MUNIMAI_*``, including nested ``MUNIMAI_DATABASE__PATH``)
        3. ``.env`` / ``agent/.env``
        4. ``config/settings.toml``
        5. Field defaults
    """

    model_config = SettingsConfigDict(
        env_prefix="MUNIMAI_",
        env_nested_delimiter="__",
        env_file=(".env", "agent/.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Top-level convenience fields (kept in sync with nested [app] / [whatsapp] TOML tables)
    name: str = "MunimAI"
    currency: str = "INR"
    currency_symbol: str = "₹"
    language: LanguagePreference = LanguagePreference.AUTO
    reminder_language: LanguagePreference = LanguagePreference.AUTO
    default_phone_region: str = "IN"
    whatsapp_enabled: bool = True

    # TOML section mirrors (populated automatically by TomlConfigSettingsSource)
    app: AppSectionSettings | None = None
    whatsapp: WhatsAppSectionSettings | None = None

    # Config file paths
    config_dir: Path = Path("config")
    settings_config_path: Path = Path("config/settings.toml")
    agent_config_path: Path = Path("config/agent.toml")
    stt_config_path: Path = Path("config/stt.toml")
    whatsapp_config_path: Path = Path("config/WhatsApp.toml")

    # Nested component sections
    server: ServerSettings = Field(default_factory=ServerSettings)
    database: DatabaseSettings = Field(default_factory=DatabaseSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)

    # Flat environment-variable shorthands (in addition to MUNIMAI_<SECTION>__<KEY>)
    db_path: Path | None = None
    checkpoint_db_path: str | None = None
    host: str | None = None
    port: int | None = None
    log_level: str | None = None
    log_file: str | None = None

    @field_validator("language", "reminder_language", mode="before")
    @classmethod
    def _parse_language(cls, value: Any) -> LanguagePreference:
        return LanguagePreference.parse(value)

    @model_validator(mode="after")
    def _reconcile_sections_and_shorthands(self) -> AppSettings:
        # Promote [app] TOML table values where flat fields weren't explicitly overridden
        if self.app is not None:
            if "name" not in self.model_fields_set:
                self.name = self.app.name
            if "currency" not in self.model_fields_set:
                self.currency = self.app.currency
            if "currency_symbol" not in self.model_fields_set:
                self.currency_symbol = self.app.currency_symbol
            if "language" not in self.model_fields_set:
                self.language = self.app.language
            if "reminder_language" not in self.model_fields_set:
                self.reminder_language = self.app.reminder_language
            if "default_phone_region" not in self.model_fields_set:
                self.default_phone_region = self.app.default_phone_region

        if self.whatsapp is not None and "whatsapp_enabled" not in self.model_fields_set:
            self.whatsapp_enabled = self.whatsapp.enabled

        # Apply flat env shorthands (e.g. MUNIMAI_DB_PATH, MUNIMAI_PORT, MUNIMAI_LOG_LEVEL)
        if self.db_path is not None:
            self.database.path = self.db_path
        if self.checkpoint_db_path is not None:
            self.database.checkpoint_path = DatabaseSettings._parse_nullable_path(
                self.checkpoint_db_path
            )
        if self.host is not None:
            self.server.host = self.host
        if self.port is not None:
            self.server.port = self.port
        if self.log_level is not None:
            self.logging.level = self.log_level.strip().upper()
        if self.log_file is not None:
            self.logging.log_file = LoggingSettings._parse_nullable_log_file(self.log_file)

        return self

    @classmethod
    def load(
        cls,
        *,
        settings_path: Path | str | None = None,
        config_dir: Path | str | None = None,
        dotenv_path: Path | str | None = None,
        env: Mapping[str, str] | None = None,
    ) -> AppSettings:
        """Load :class:`AppSettings` using ``pydantic-settings`` (TOML + ``.env`` + env vars)."""
        # Also populate os.environ (non-overriding) so downstream SDKs (e.g. Gemini) see API keys.
        if dotenv_path is not None:
            if Path(dotenv_path).is_file():
                load_dotenv(dotenv_path=dotenv_path, override=False)
        else:
            for candidate in (Path(".env"), Path("agent/.env")):
                if candidate.is_file():
                    load_dotenv(dotenv_path=candidate, override=False)

        environ = os.environ if env is None else env

        resolved_config_dir = Path(
            config_dir or environ.get("MUNIMAI_CONFIG_DIR") or "config"
        )
        resolved_settings_path = Path(
            settings_path
            or environ.get("MUNIMAI_SETTINGS_CONFIG")
            or (resolved_config_dir / "settings.toml")
        )
        resolved_agent_path = Path(
            environ.get("MUNIMAI_AGENT_CONFIG") or (resolved_config_dir / "agent.toml")
        )
        resolved_stt_path = Path(
            environ.get("MUNIMAI_STT_CONFIG") or (resolved_config_dir / "stt.toml")
        )
        resolved_whatsapp_path = Path(
            environ.get("MUNIMAI_WHATSAPP_CONFIG")
            or (resolved_config_dir / "WhatsApp.toml")
        )

        class _BoundAppSettings(cls):  # type: ignore[valid-type, misc]
            model_config = SettingsConfigDict(
                env_prefix="MUNIMAI_",
                env_nested_delimiter="__",
                env_file=dotenv_path if dotenv_path is not None else (".env", "agent/.env"),
                env_file_encoding="utf-8",
                toml_file=resolved_settings_path if resolved_settings_path.is_file() else None,
                extra="ignore",
            )

            @classmethod
            def settings_customise_sources(
                cls,
                settings_cls: type[BaseSettings],
                init_settings: PydanticBaseSettingsSource,
                env_settings: PydanticBaseSettingsSource,
                dotenv_settings: PydanticBaseSettingsSource,
                file_secret_settings: PydanticBaseSettingsSource,
            ) -> tuple[PydanticBaseSettingsSource, ...]:
                sources: list[PydanticBaseSettingsSource] = [
                    init_settings,
                    env_settings,
                    dotenv_settings,
                ]
                if resolved_settings_path.is_file():
                    sources.append(TomlConfigSettingsSource(settings_cls))
                sources.append(file_secret_settings)
                return tuple(sources)

        loaded = _BoundAppSettings(
            config_dir=resolved_config_dir,
            settings_config_path=resolved_settings_path,
            agent_config_path=resolved_agent_path,
            stt_config_path=resolved_stt_path,
            whatsapp_config_path=resolved_whatsapp_path,
        )
        # Return a plain AppSettings instance so callers see the exact canonical type.
        return cls.model_validate(loaded.model_dump())
