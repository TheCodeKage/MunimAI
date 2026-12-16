"""FastAPI application factory and lifespan wiring for MunimAI."""

from __future__ import annotations

import asyncio
import logging
import sqlite3
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from langchain_core.language_models.chat_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver

from agent import (
    AgentRunner,
    IntentExtractor,
    build_graph,
    create_checkpoint_serializer,
)
from stt import AnySTTProvider
from whatsapp import WhatsAppClient, WhatsAppConfig

from api.config import AppSettings
from api.database import LedgerDatabase
from api.logging_setup import configure_logging
from api.routes import (
    assistant_router,
    health_router,
    transactions_router,
    users_router,
)
from api.services import MunimOrchestrator
from api.stt_provider import create_stt_engine
from api.tools import build_agent_tools

logger = logging.getLogger(__name__)


def _create_checkpointer(
    settings: AppSettings,
    explicit_checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> tuple[BaseCheckpointSaver[Any], sqlite3.Connection | None]:
    if explicit_checkpointer is not None:
        return explicit_checkpointer, None

    serde = create_checkpoint_serializer()
    checkpoint_path = settings.database.checkpoint_path
    if checkpoint_path is None or str(checkpoint_path) == ":memory:":
        return InMemorySaver(serde=serde), None

    try:
        from langgraph.checkpoint.sqlite import SqliteSaver
    except ImportError:
        logger.warning(
            "langgraph-checkpoint-sqlite not installed; falling back to InMemorySaver"
        )
        return InMemorySaver(serde=serde), None

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(checkpoint_path), check_same_thread=False)
    saver = SqliteSaver(conn, serde=serde)
    saver.setup()
    logger.info("Initialized persistent LangGraph SqliteSaver at %s", checkpoint_path)
    return saver, conn


def create_app(
    *,
    settings: AppSettings | None = None,
    db: LedgerDatabase | None = None,
    stt_provider: AnySTTProvider | None = None,
    llm: BaseChatModel | None = None,
    extractor: IntentExtractor | None = None,
    whatsapp_client: WhatsAppClient | None = None,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> FastAPI:
    """Build and configure the MunimAI FastAPI application.

    All core dependencies (DB, STT provider, LLM/extractor, WhatsApp client,
    checkpointer) are injectable for clean testing and flexible deployment.
    """
    resolved_settings = settings or AppSettings.load()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved_settings.logging)
        logger.info("Starting %s FastAPI wrapper...", resolved_settings.name)

        main_loop = asyncio.get_running_loop()
        owns_db = db is None
        ledger_db = db or LedgerDatabase(
            resolved_settings.database.path,
            default_phone_region=resolved_settings.default_phone_region,
        )

        stt_engine, stt_default_options = create_stt_engine(
            resolved_settings.stt_config_path,
            provider=stt_provider,
        )

        wa_client: WhatsAppClient | None = whatsapp_client
        owns_wa = whatsapp_client is None and resolved_settings.whatsapp_enabled
        if wa_client is None and resolved_settings.whatsapp_enabled:
            wa_config = WhatsAppConfig.load(
                resolved_settings.whatsapp_config_path
                if resolved_settings.whatsapp_config_path.is_file()
                else None
            )
            wa_client = WhatsAppClient(wa_config)

        async def _send_whatsapp_contact_message(to: str, text: str) -> Any:
            if wa_client is None or not wa_client.is_running:
                raise RuntimeError("WhatsApp client is not connected.")
            return await wa_client.send_message(to, text)

        tools = build_agent_tools(
            db=ledger_db,
            settings=resolved_settings,
            send_whatsapp_message=_send_whatsapp_contact_message if wa_client is not None else None,
            get_event_loop=lambda: main_loop,
        )

        resolved_checkpointer, checkpoint_conn = _create_checkpointer(
            resolved_settings,
            explicit_checkpointer=checkpointer,
        )

        agent_cfg_path = (
            resolved_settings.agent_config_path
            if resolved_settings.agent_config_path.is_file()
            else None
        )
        settings_cfg_path = (
            resolved_settings.settings_config_path
            if resolved_settings.settings_config_path.is_file()
            else None
        )

        graph = build_graph(
            tools=tools,
            llm=llm,
            extractor=extractor,
            config_path=agent_cfg_path,
            settings_path=settings_cfg_path,
            checkpointer=resolved_checkpointer,
            use_llm_reporter=False,  # api/messages.py renders predefined English/Hinglish prompts
        )
        runner = AgentRunner(graph)

        orchestrator = MunimOrchestrator(
            settings=resolved_settings,
            db=ledger_db,
            stt_engine=stt_engine,
            stt_default_options=stt_default_options,
            runner=runner,
            tools=tools,
            whatsapp=wa_client,
        )

        wa_unsubs: list[Any] = []
        if wa_client is not None:
            wa_unsubs.append(wa_client.on_voice_note(orchestrator.handle_whatsapp_voice_note))
            wa_unsubs.append(wa_client.on_confirmation(orchestrator.handle_whatsapp_confirmation))
            wa_unsubs.append(wa_client.on_text_message(orchestrator.handle_whatsapp_text_message))
            wa_unsubs.append(
                wa_client.on_error(
                    lambda exc, raw: logger.error(
                        "WhatsApp event error: %s (event_type=%s)", exc, type(raw).__name__
                    )
                )
            )
            if not wa_client.is_running:
                try:
                    await wa_client.start()
                except Exception:
                    logger.exception("Failed to start WhatsApp client during startup")
                    if owns_wa:
                        raise

        app.state.settings = resolved_settings
        app.state.db = ledger_db
        app.state.stt_engine = stt_engine
        app.state.tools = tools
        app.state.runner = runner
        app.state.whatsapp = wa_client
        app.state.orchestrator = orchestrator

        logger.info(
            "%s startup complete (db=%s, stt=%s, whatsapp_connected=%s, lang=%s)",
            resolved_settings.name,
            ledger_db.db_path,
            getattr(stt_engine.provider, "name", "unknown"),
            bool(wa_client is not None and wa_client.is_running),
            orchestrator.language_preference.value,
        )

        try:
            yield
        finally:
            logger.info("Shutting down %s...", resolved_settings.name)
            for unsub in wa_unsubs:
                try:
                    unsub()
                except Exception:  # noqa: BLE001
                    pass
            if wa_client is not None and owns_wa and wa_client.is_running:
                try:
                    await wa_client.stop()
                except Exception:  # noqa: BLE001
                    logger.exception("Error while stopping WhatsApp client")
            if checkpoint_conn is not None:
                try:
                    checkpoint_conn.close()
                except Exception:  # noqa: BLE001
                    logger.exception("Error while closing checkpoint SQLite connection")
            if owns_db:
                try:
                    ledger_db.close()
                except Exception:  # noqa: BLE001
                    logger.exception("Error while closing ledger SQLite database")
            logger.info("%s shutdown complete.", resolved_settings.name)

    app = FastAPI(
        title=resolved_settings.name,
        version="0.1.0",
        description="Voice-first ledger (khata) assistant connecting WhatsApp, STT, LangGraph agent, and SQLite.",
        lifespan=lifespan,
    )
    app.include_router(health_router)
    app.include_router(users_router)
    app.include_router(transactions_router)
    app.include_router(assistant_router)
    return app


app = create_app()
