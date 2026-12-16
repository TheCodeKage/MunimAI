"""Unit tests for ``pydantic-settings`` configuration loading in ``api.config``."""

from __future__ import annotations

from pathlib import Path

from api.config import AppSettings, LanguagePreference


def test_app_settings_loads_toml_and_env_overrides(tmp_path: Path, monkeypatch) -> None:
    toml_file = tmp_path / "settings.toml"
    toml_file.write_text(
        """
[app]
name = "MunimTest"
currency = "INR"
currency_symbol = "₹"
language = "hinglish"
default_phone_region = "IN"

[server]
host = "0.0.0.0"
port = 9001

[database]
path = "data/custom.db"
checkpoint_path = "none"

[whatsapp]
enabled = false

[logging]
level = "debug"
log_file = "none"
""",
        encoding="utf-8",
    )

    monkeypatch.setenv("MUNIMAI_PORT", "9999")
    monkeypatch.setenv("MUNIMAI_DATABASE__FUZZY_MAX_CANDIDATES", "7")

    settings = AppSettings.load(settings_path=toml_file, dotenv_path=tmp_path / "missing.env")
    assert settings.name == "MunimTest"
    assert settings.language == LanguagePreference.HINGLISH
    assert settings.whatsapp_enabled is False
    assert settings.server.host == "0.0.0.0"
    assert settings.server.port == 9999  # env override wins over TOML
    assert settings.database.path == Path("data/custom.db")
    assert settings.database.checkpoint_path is None
    assert settings.database.fuzzy_max_candidates == 7  # nested env override
    assert settings.logging.level == "DEBUG"
    assert settings.logging.log_file is None
