"""Configuration loading and validation for the MunimAI WhatsApp library (``pydantic-settings``)."""

from __future__ import annotations

import os
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    NoDecode,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from whatsapp.exceptions import WhatsAppConfigError

DEFAULT_WEBHOOK_URL = "http://127.0.0.1:8000/api/v1/voice-notes"
DEFAULT_AUDIO_DIR = Path("data/audio")
DEFAULT_TOKEN_DIR = Path("data/whatsapp_tokens")
DEFAULT_CONFIG_PATH = Path("config/WhatsApp.toml")
VALID_HTTP_METHODS = frozenset({"POST", "PUT", "PATCH"})
VALID_CONFIRMATION_MODES = frozenset({"poll", "text"})


def _parse_csv_tuple(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(part.strip() for part in value.split(",") if part.strip())
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(str(item).strip() for item in value if str(item).strip())
    raise ValueError(f"Expected comma-separated string or list, got {type(value).__name__}")


class _EnvMappingSettingsSource(PydanticBaseSettingsSource):
    """Settings source reading ``WHATSAPP_*`` keys from an explicit mapping (or ``os.environ``)."""

    def __init__(
        self,
        settings_cls: type[BaseSettings],
        environ: Mapping[str, str],
    ) -> None:
        super().__init__(settings_cls)
        self._environ = dict(environ)

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        return None, field_name, False

    def __call__(self) -> dict[str, Any]:
        env_map = {
            "WHATSAPP_WEBHOOK_URL": "webhook_url",
            "WHATSAPP_WEBHOOK_METHOD": "webhook_method",
            "WHATSAPP_WEBHOOK_TIMEOUT": "webhook_timeout_seconds",
            "WHATSAPP_WEBHOOK_TIMEOUT_SECONDS": "webhook_timeout_seconds",
            "WHATSAPP_WEBHOOK_MAX_RETRIES": "webhook_max_retries",
            "WHATSAPP_WEBHOOK_RETRY_BACKOFF": "webhook_retry_backoff_seconds",
            "WHATSAPP_WEBHOOK_RETRY_BACKOFF_SECONDS": "webhook_retry_backoff_seconds",
            "WHATSAPP_WEBHOOK_TOKEN": "webhook_token",
            "WHATSAPP_AUDIO_DIR": "audio_dir",
            "WHATSAPP_SESSION_NAME": "session_name",
            "WHATSAPP_TOKEN_DIR": "token_dir",
            "WHATSAPP_BROWSER": "browser",
            "WHATSAPP_CHANNEL": "channel",
            "WHATSAPP_MAX_AUDIO_BYTES": "max_audio_bytes",
            "WHATSAPP_MAX_SEEN_MESSAGES": "max_seen_messages",
            "WHATSAPP_SELF_CHAT_IDS": "self_chat_ids",
            "WHATSAPP_CONFIRMATION_MODE": "confirmation_mode",
            "WHATSAPP_CONFIRMATION_TIMEOUT": "confirmation_timeout_seconds",
            "WHATSAPP_CONFIRMATION_TIMEOUT_SECONDS": "confirmation_timeout_seconds",
            "WHATSAPP_HEADLESS": "headless",
            "WHATSAPP_LOG_QR": "log_qr",
            "WHATSAPP_WAIT_FOR_LOGIN": "wait_for_login",
            "WHATSAPP_INCLUDE_AUDIO_FILES": "include_audio_files",
            "WHATSAPP_DEDUPLICATE_MESSAGES": "deduplicate_messages",
            "WHATSAPP_ALLOW_GROUP_MESSAGES": "allow_group_messages",
            "WHATSAPP_ALLOW_BROADCAST_MESSAGES": "allow_broadcast_messages",
        }
        nullable_keys = {"WHATSAPP_WEBHOOK_URL", "WHATSAPP_CHANNEL"}

        values: dict[str, Any] = {}
        for env_key, field_name in env_map.items():
            if env_key not in self._environ:
                continue
            raw = self._environ[env_key]
            stripped = raw.strip() if isinstance(raw, str) else raw
            if env_key in nullable_keys:
                values[field_name] = stripped or None
            elif stripped != "":
                values[field_name] = stripped
        return values


class WhatsAppConfig(BaseSettings):
    """Runtime configuration for :class:`WhatsAppClient` and optional webhook adapter."""

    model_config = SettingsConfigDict(
        frozen=True,
        extra="ignore",
        validate_default=True,
    )

    # Storage & session
    audio_dir: Path = DEFAULT_AUDIO_DIR
    session_name: str = "munim-ai"
    token_dir: Path = DEFAULT_TOKEN_DIR

    # Browser / WPP_Whatsapp runtime
    headless: bool = False
    log_qr: bool = True
    browser: str = "chromium"
    channel: str | None = "chrome"
    wait_for_login: bool = True

    # Self voice-note filtering
    max_audio_bytes: int = Field(default=25 * 1024 * 1024, gt=0)
    include_audio_files: bool = False
    self_chat_ids: Annotated[tuple[str, ...], NoDecode] = ()
    deduplicate_messages: bool = True
    max_seen_messages: int = Field(default=2048, ge=1)

    # Self-chat confirmations & outbound contact messaging
    confirmation_mode: str = "poll"
    confirmation_timeout_seconds: float = Field(default=300.0, ge=0.0)
    allow_group_messages: bool = False
    allow_broadcast_messages: bool = False

    # Optional webhook forwarding (used by WhatsAppVoiceNoteListener / CLI adapter)
    webhook_url: str | None = DEFAULT_WEBHOOK_URL
    webhook_method: str = "POST"
    webhook_timeout_seconds: float = Field(default=30.0, gt=0.0)
    webhook_max_retries: int = Field(default=3, ge=0)
    webhook_retry_backoff_seconds: float = Field(default=1.0, ge=0.0)
    webhook_headers: dict[str, str] = Field(default_factory=dict)
    webhook_token: str | None = Field(default=None, exclude=True)

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as exc:
            raise WhatsAppConfigError(str(exc)) from exc

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Direct WhatsAppConfig(...) uses explicit kwargs + defaults; use load()/from_env() for env/TOML.
        return (init_settings,)

    @field_validator("webhook_url", mode="before")
    @classmethod
    def _validate_webhook_url(cls, value: Any) -> str | None:
        if value is None:
            return None
        url = str(value).strip()
        if not url:
            return None
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(f"webhook_url must be a valid http(s) URL, got {value!r}")
        return url

    @field_validator("webhook_method", mode="before")
    @classmethod
    def _validate_webhook_method(cls, value: Any) -> str:
        method = str(value).strip().upper()
        if method not in VALID_HTTP_METHODS:
            raise ValueError(
                f"webhook_method must be one of {sorted(VALID_HTTP_METHODS)}, got {value!r}"
            )
        return method

    @field_validator("confirmation_mode", mode="before")
    @classmethod
    def _validate_confirmation_mode(cls, value: Any) -> str:
        mode = str(value).strip().lower()
        if mode not in VALID_CONFIRMATION_MODES:
            raise ValueError(
                f"confirmation_mode must be one of {sorted(VALID_CONFIRMATION_MODES)}, got {value!r}"
            )
        return mode

    @field_validator("session_name", mode="before")
    @classmethod
    def _validate_session_name(cls, value: Any) -> str:
        text = str(value).strip() if value is not None else ""
        if not text:
            raise ValueError("session_name must be non-empty")
        return text

    @field_validator("channel", mode="before")
    @classmethod
    def _validate_channel(cls, value: Any) -> str | None:
        if value is None:
            return None
        text = str(value).strip()
        return text or None

    @field_validator("self_chat_ids", mode="before")
    @classmethod
    def _validate_self_chat_ids(cls, value: Any) -> tuple[str, ...]:
        return _parse_csv_tuple(value)

    @field_validator("webhook_headers", mode="before")
    @classmethod
    def _validate_webhook_headers(cls, value: Any) -> dict[str, str]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("webhook_headers must be a mapping")
        return {str(k): str(v) for k, v in value.items()}

    @model_validator(mode="after")
    def _apply_webhook_token_header(self) -> WhatsAppConfig:
        if self.webhook_token and "Authorization" not in self.webhook_headers:
            merged = {**self.webhook_headers, "Authorization": f"Bearer {self.webhook_token}"}
            object.__setattr__(self, "webhook_headers", merged)
        return self

    def with_overrides(self, **overrides: Any) -> WhatsAppConfig:
        """Return a validated copy of this config with *overrides* applied."""
        merged = {**self.model_dump(), **overrides}
        return WhatsAppConfig(**merged)

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> WhatsAppConfig:
        """Construct config from a plain dictionary (e.g., parsed TOML section)."""
        filtered = {
            key: value
            for key, value in data.items()
            if value is not None or key in {"webhook_url", "channel"}
        }
        return cls(**filtered)

    @classmethod
    def from_toml(
        cls,
        path: Path | str,
        *,
        section: str = "whatsapp",
    ) -> WhatsAppConfig:
        """Load configuration from a TOML file (defaults to the ``[whatsapp]`` table)."""
        toml_path = Path(path)
        if not toml_path.is_file():
            raise WhatsAppConfigError(f"TOML configuration file not found: {toml_path}")
        try:
            parsed = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as exc:
            raise WhatsAppConfigError(f"Invalid TOML in {toml_path}: {exc}") from exc

        table = parsed.get(section, parsed) if section else parsed
        if not isinstance(table, Mapping):
            raise WhatsAppConfigError(f"Section [{section}] in {toml_path} must be a table")
        return cls.from_mapping(table)

    @classmethod
    def from_env(
        cls,
        base: WhatsAppConfig | None = None,
        *,
        environ: Mapping[str, str] | None = None,
        dotenv_path: Path | str | None = None,
    ) -> WhatsAppConfig:
        """Overlay ``WHATSAPP_*`` environment variables (and optional ``.env``) onto *base*."""
        cfg = base or cls()
        merged_env: dict[str, str] = {}
        if dotenv_path is not None:
            env_file = Path(dotenv_path)
            if env_file.is_file():
                dotenv_source = DotEnvSettingsSource(
                    cls,
                    env_file=env_file,
                    env_file_encoding="utf-8",
                    case_sensitive=True,
                )
                for key, val in dotenv_source.env_vars.items():
                    if val is not None:
                        merged_env[key.upper()] = str(val)
        merged_env.update(os.environ if environ is None else environ)

        env_updates = _EnvMappingSettingsSource(cls, merged_env)()
        if not env_updates:
            return cfg
        return cfg.with_overrides(**env_updates)

    @classmethod
    def load(
        cls,
        config_path: Path | str | None = DEFAULT_CONFIG_PATH,
        *,
        dotenv_path: Path | str | None = Path(".env"),
        environ: Mapping[str, str] | None = None,
    ) -> WhatsAppConfig:
        """Load from TOML (if present), then overlay ``.env`` and environment variables."""
        base = cls()
        if config_path is not None:
            path = Path(config_path)
            if path.is_file():
                base = cls.from_toml(path)
        return cls.from_env(base, environ=environ, dotenv_path=dotenv_path)
