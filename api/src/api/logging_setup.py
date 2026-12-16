"""Structured logging setup for api, agent, stt, and whatsapp namespaces."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler

from api.config import LoggingSettings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
_MANAGED_HANDLER_ATTR = "_munim_managed_handler"


def _resolve_level(level_name: str) -> int:
    value = getattr(logging, level_name.strip().upper(), None)
    return value if isinstance(value, int) else logging.INFO


def configure_logging(settings: LoggingSettings | None = None) -> None:
    """Configure console + optional rotating UTF-8 file logging for all MunimAI libraries."""
    cfg = settings or LoggingSettings()
    root = logging.getLogger()

    # Remove previously attached MunimAI handlers so repeated create_app() calls stay clean.
    for handler in list(root.handlers):
        if getattr(handler, _MANAGED_HANDLER_ATTR, False):
            root.removeHandler(handler)
            handler.close()

    formatter = logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # Ensure Windows console doesn't crash on ₹ or Devanagari characters.
    stream = sys.stdout
    reconfigure = getattr(stream, "reconfigure", None)
    if callable(reconfigure):
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    console_handler = logging.StreamHandler(stream)
    console_handler.setFormatter(formatter)
    setattr(console_handler, _MANAGED_HANDLER_ATTR, True)
    root.addHandler(console_handler)

    if cfg.log_file is not None:
        cfg.log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            cfg.log_file,
            maxBytes=cfg.max_bytes,
            backupCount=cfg.backup_count,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        setattr(file_handler, _MANAGED_HANDLER_ATTR, True)
        root.addHandler(file_handler)

    root_level = _resolve_level(cfg.level)
    root.setLevel(root_level)

    logging.getLogger("api").setLevel(root_level)
    logging.getLogger("agent").setLevel(_resolve_level(cfg.agent_level))
    logging.getLogger("stt").setLevel(_resolve_level(cfg.stt_level))
    logging.getLogger("whatsapp").setLevel(_resolve_level(cfg.whatsapp_level))
