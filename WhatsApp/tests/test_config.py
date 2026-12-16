"""Tests for configuration loading, environment overlays, validation, and CLI args."""

from __future__ import annotations

from pathlib import Path

import pytest
from whatsapp.cli import build_parser, resolve_config
from whatsapp.config import DEFAULT_AUDIO_DIR, DEFAULT_WEBHOOK_URL, WhatsAppConfig
from whatsapp.exceptions import WhatsAppConfigError


def test_default_config_values() -> None:
    cfg = WhatsAppConfig()
    assert cfg.webhook_url == DEFAULT_WEBHOOK_URL
    assert cfg.webhook_method == "POST"
    assert cfg.audio_dir == DEFAULT_AUDIO_DIR
    assert cfg.include_audio_files is False
    assert cfg.deduplicate_messages is True
    assert cfg.confirmation_mode == "poll"
    assert cfg.confirmation_timeout_seconds == 300.0
    assert cfg.allow_group_messages is False
    assert cfg.allow_broadcast_messages is False


def test_webhook_url_can_be_disabled() -> None:
    assert WhatsAppConfig(webhook_url=None).webhook_url is None
    assert WhatsAppConfig(webhook_url="").webhook_url is None
    cfg = WhatsAppConfig.from_env(environ={"WHATSAPP_WEBHOOK_URL": ""})
    assert cfg.webhook_url is None


def test_from_toml_loads_whatsapp_section(tmp_path: Path) -> None:
    toml_file = tmp_path / "settings.toml"
    toml_file.write_text(
        """
[whatsapp]
webhook_url = "https://api.example.com/hooks/audio"
webhook_method = "put"
webhook_timeout_seconds = 12.5
webhook_max_retries = 5
audio_dir = "custom/audio"
session_name = "test-session"
headless = true
include_audio_files = true
self_chat_ids = ["919876543210@c.us", "123456@lid"]

[whatsapp.webhook_headers]
X-API-Key = "secret-123"
""",
        encoding="utf-8",
    )

    cfg = WhatsAppConfig.from_toml(toml_file)
    assert cfg.webhook_url == "https://api.example.com/hooks/audio"
    assert cfg.webhook_method == "PUT"
    assert cfg.webhook_timeout_seconds == 12.5
    assert cfg.webhook_max_retries == 5
    assert cfg.audio_dir == Path("custom/audio")
    assert cfg.session_name == "test-session"
    assert cfg.headless is True
    assert cfg.include_audio_files is True
    assert cfg.self_chat_ids == ("919876543210@c.us", "123456@lid")
    assert cfg.webhook_headers == {"X-API-Key": "secret-123"}


def test_load_overlays_dotenv_and_env(tmp_path: Path) -> None:
    toml_file = tmp_path / "settings.toml"
    toml_file.write_text(
        '[whatsapp]\nwebhook_url = "http://toml.local/hook"\naudio_dir = "toml/audio"\n',
        encoding="utf-8",
    )
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        'WHATSAPP_WEBHOOK_URL="http://dotenv.local/hook"\n'
        "WHATSAPP_AUDIO_DIR=dotenv/audio\n"
        "WHATSAPP_WEBHOOK_TOKEN=tok-abc\n",
        encoding="utf-8",
    )

    cfg = WhatsAppConfig.load(
        toml_file,
        dotenv_path=dotenv_file,
        environ={
            "WHATSAPP_WEBHOOK_URL": "http://env.local/hook",
            "WHATSAPP_INCLUDE_AUDIO_FILES": "true",
            "WHATSAPP_SELF_CHAT_IDS": "911111111111@c.us, 222222@lid",
        },
    )
    assert cfg.webhook_url == "http://env.local/hook"
    assert cfg.audio_dir == Path("dotenv/audio")
    assert cfg.webhook_headers["Authorization"] == "Bearer tok-abc"
    assert cfg.include_audio_files is True
    assert cfg.self_chat_ids == ("911111111111@c.us", "222222@lid")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"webhook_url": "ftp://invalid.example.com/hook"},
        {"webhook_url": "not-a-url"},
        {"webhook_method": "DELETE"},
        {"webhook_timeout_seconds": 0},
        {"webhook_max_retries": -1},
        {"max_audio_bytes": 0},
        {"session_name": "   "},
    ],
)
def test_invalid_config_raises(kwargs: dict[str, object]) -> None:
    with pytest.raises(WhatsAppConfigError):
        WhatsAppConfig(**kwargs)  # type: ignore[arg-type]


def test_cli_resolve_config_overrides(tmp_path: Path) -> None:
    toml_file = tmp_path / "settings.toml"
    toml_file.write_text(
        '[whatsapp]\nwebhook_url = "http://toml.local/hook"\naudio_dir = "data/audio"\n',
        encoding="utf-8",
    )
    parser = build_parser()
    args = parser.parse_args(
        [
            "--config",
            str(toml_file),
            "--env-file",
            str(tmp_path / "missing.env"),
            "--webhook-url",
            "http://cli.local/ingest",
            "--audio-dir",
            str(tmp_path / "audio_out"),
            "--headless",
            "--include-audio-files",
            "--self-chat-id",
            "919876543210@c.us",
        ]
    )
    cfg = resolve_config(args)
    assert cfg.webhook_url == "http://cli.local/ingest"
    assert cfg.audio_dir == tmp_path / "audio_out"
    assert cfg.headless is True
    assert cfg.include_audio_files is True
    assert cfg.self_chat_ids == ("919876543210@c.us",)
