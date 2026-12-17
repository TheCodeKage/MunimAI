"""Voice note, text turn, confirmation, and pending-session routes."""

from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status

from stt import AudioPayload, AudioPreprocessingError, ProviderError, STTError

from api.schemas.workflow import (
    ConfirmationSubmitRequest,
    PendingSessionDTO,
    PhoneReplyRequest,
    TextTurnRequest,
    TurnOutcomeDTO,
    VoiceNotePathRequest,
)
from api.services import is_audio_path_allowed

router = APIRouter(prefix="/api/v1", tags=["assistant"])


@router.post("/voice-notes", response_model=TurnOutcomeDTO)
async def process_voice_note_path(
    payload: VoiceNotePathRequest,
    request: Request,
) -> TurnOutcomeDTO:
    """Process a voice note stored on disk (also compatible with ``munim-whatsapp`` webhook)."""
    audio_path = Path(payload.audio_path)
    if not is_audio_path_allowed(audio_path):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Audio file not found: {payload.audio_path}",
        )

    orchestrator = request.app.state.orchestrator
    try:
        return await orchestrator.process_audio_turn(
            audio=audio_path,
            thread_id=payload.thread_id,
            quoted_message_id=payload.message_id,
            reference_datetime=payload.reference_datetime,
        )
    except AudioPreprocessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except STTError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/voice-notes/upload", response_model=TurnOutcomeDTO)
async def upload_voice_note(
    request: Request,
    audio: UploadFile = File(...),
    thread_id: str | None = Form(default=None),
) -> TurnOutcomeDTO:
    """Upload an audio file (OGG/Opus, WAV, MP3, M4A) and process it through STT + Agent."""
    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded audio file is empty.",
        )

    payload = AudioPayload(
        data=raw_bytes,
        filename=audio.filename,
        mime_type=audio.content_type,
    )
    orchestrator = request.app.state.orchestrator
    try:
        return await orchestrator.process_audio_turn(
            audio=payload,
            thread_id=thread_id,
        )
    except AudioPreprocessingError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ProviderError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except STTError as exc:
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/turns/text", response_model=TurnOutcomeDTO)
async def run_text_turn(
    payload: TextTurnRequest,
    request: Request,
) -> TurnOutcomeDTO:
    """Run a pre-transcribed English or Hinglish text command directly through the agent."""
    orchestrator = request.app.state.orchestrator
    return await orchestrator.process_text_turn(
        transcript=payload.transcript,
        stt_confidence=payload.stt_confidence,
        thread_id=payload.thread_id,
        language=payload.language_override,
        reference_datetime=payload.reference_datetime,
    )


@router.post("/confirmations/{thread_id}", response_model=TurnOutcomeDTO)
async def submit_confirmation(
    thread_id: str,
    payload: ConfirmationSubmitRequest,
    request: Request,
) -> TurnOutcomeDTO:
    """Resolve a pending confirmation or Add-New-User offer for ``thread_id``."""
    orchestrator = request.app.state.orchestrator
    try:
        return await orchestrator.submit_confirmation(
            thread_id=thread_id,
            approved=payload.approved,
            selected_option_id=payload.selected_option_id,
            selected_option_ids=payload.selected_option_ids,
            selected_user_id=payload.selected_user_id,
            corrected_entities=payload.corrected_entities,
            phone_number=payload.phone_number,
            skip_phone=payload.skip_phone,
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc


@router.post("/confirmations/{thread_id}/phone", response_model=TurnOutcomeDTO)
async def submit_phone_reply(
    thread_id: str,
    payload: PhoneReplyRequest,
    request: Request,
) -> TurnOutcomeDTO:
    """Submit a phone number, 'skip', or 'cancel' while a session is in ``awaiting_phone`` state."""
    orchestrator = request.app.state.orchestrator
    try:
        return await orchestrator.submit_phone_reply(thread_id=thread_id, text=payload.text)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


@router.post("/threads/{thread_id}/undo", response_model=TurnOutcomeDTO)
async def request_undo_thread(
    thread_id: str,
    request: Request,
) -> TurnOutcomeDTO:
    """Request confirmation to cleanly undo all ledger transactions recorded by ``thread_id``."""
    orchestrator = request.app.state.orchestrator
    return await orchestrator.request_undo_thread(thread_id)


@router.get("/sessions/pending", response_model=list[PendingSessionDTO])
def list_pending_sessions(request: Request) -> list[PendingSessionDTO]:
    orchestrator = request.app.state.orchestrator
    return orchestrator.list_pending_sessions()
