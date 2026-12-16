"""Health, status, and runtime language-preference routes."""

from __future__ import annotations

from fastapi import APIRouter, Request

from api.schemas.workflow import (
    HealthResponse,
    LanguageSettingRequest,
    LanguageSettingResponse,
)

router = APIRouter(tags=["health & settings"])


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    db = request.app.state.db
    orchestrator = request.app.state.orchestrator
    whatsapp = request.app.state.whatsapp
    stt_engine = request.app.state.stt_engine

    wa_connected = bool(whatsapp is not None and whatsapp.is_running)
    status = "ok" if (not settings.whatsapp_enabled or wa_connected) else "degraded"

    return HealthResponse(
        status=status,
        app_name=settings.name,
        database_path=db.db_path,
        user_count=len(db.list_users()),
        language_preference=orchestrator.language_preference,
        reminder_language_preference=orchestrator.reminder_language_preference,
        stt_provider=getattr(stt_engine.provider, "name", "unknown"),
        whatsapp_enabled=settings.whatsapp_enabled,
        whatsapp_connected=wa_connected,
        pending_sessions=len(orchestrator.list_pending_sessions()),
    )


@router.get("/api/v1/settings/language", response_model=LanguageSettingResponse)
def get_language_setting(request: Request) -> LanguageSettingResponse:
    orchestrator = request.app.state.orchestrator
    pref = orchestrator.language_preference
    rem_pref = orchestrator.reminder_language_preference
    return LanguageSettingResponse(
        language=pref,
        reminder_language=rem_pref,
        message=(
            f"Reply language: '{pref.value}', reminder language: '{rem_pref.value}'."
        ),
    )


@router.patch("/api/v1/settings/language", response_model=LanguageSettingResponse)
def update_language_setting(
    payload: LanguageSettingRequest,
    request: Request,
) -> LanguageSettingResponse:
    orchestrator = request.app.state.orchestrator
    messages: list[str] = []
    if payload.language is not None:
        _, msg = orchestrator.set_language_preference(payload.language)
        messages.append(msg)
    if payload.reminder_language is not None:
        _, msg = orchestrator.set_reminder_language_preference(payload.reminder_language)
        messages.append(msg)
    return LanguageSettingResponse(
        language=orchestrator.language_preference,
        reminder_language=orchestrator.reminder_language_preference,
        message=" ".join(messages)
        if messages
        else "No language changes were requested.",
    )
