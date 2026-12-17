"""Core orchestration service connecting WhatsApp, STT, AgentRunner, and SQLite ledger."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from agent import (
    AgentRunner,
    AgentTools,
    ConfirmationDecision,
    ExtractedEntities,
    Intent,
    SessionStatus,
    TurnResponse,
)
from stt import AudioInput, STTEngine, STTError, TranscriptionOptions
from whatsapp import (
    ConfirmationResponse,
    ConfirmOption,
    SelfTextMessage,
    SentMessage,
    StoredVoiceNote,
    WhatsAppClient,
    WhatsAppContact,
)

from api.config import AppSettings, LanguagePreference, ResponseLanguage
from api.database import DuplicatePhoneError, LedgerDatabase, normalize_phone_number
from api.messages import (
    format_amount,
    render_add_contact_option_label,
    render_add_user_offer_prompt,
    render_add_user_option_label,
    render_ask_phone_prompt,
    render_cancel_label,
    render_cancelled,
    render_command_usage,
    render_confirm_label,
    render_confirmation_prompt,
    render_delete_confirm_prompt,
    render_disambiguate_command_prompt,
    render_error,
    render_help_menu,
    render_import_contacts_summary,
    render_invalid_phone_prompt,
    render_language_updated,
    render_no_customer_match,
    render_phone_updated,
    render_reminder_language_updated,
    render_rerecord,
    render_settings_summary,
    render_tool_outcome,
    render_turn_result,
    render_undo_completed,
    render_undo_confirm_label,
    render_undo_confirm_prompt,
    render_undo_nothing_to_undo,
    render_undo_usage_prompt,
    render_user_created,
    render_user_deleted,
    render_user_renamed,
    render_users_list,
    resolve_response_language,
)
from api.schemas.workflow import ConfirmationOptionDTO, PendingSessionDTO, TurnOutcomeDTO
from api.stt_provider import build_dynamic_stt_prompt
from api.tools import (
    current_reminder_language,
    current_thread_id,
    current_turn_language,
    execute_direct_intent,
)

logger = logging.getLogger(__name__)

_LANGUAGE_SETTING_KEY = "language_preference"
_REMINDER_LANGUAGE_SETTING_KEY = "reminder_language_preference"
_SKIP_TOKENS = frozenset({"skip", "none", "na", "n/a", "-", "chhodo", "chodo", "baad mein"})
_CLEAR_PHONE_TOKENS = frozenset({"clear", "none", "remove", "delete", "-"})
_CANCEL_TOKENS = frozenset({"cancel", "stop", "abort", "no", "nahi", "na", "band karo"})
_LANG_CMD_RE = re.compile(
    r"^/?(?:lang|language|bhasha)\s+(auto|default|en|eng|english|hi|hindi|hinglish)$",
    re.IGNORECASE,
)
_REMINDER_LANG_CMD_RE = re.compile(
    r"^/?(?:reminderlang|remlang|reminder[-_\s]lang)\s+(auto|default|en|eng|english|hi|hindi|hinglish)$",
    re.IGNORECASE,
)
_HELP_CMD_RE = re.compile(r"^/?(?:help|commands)$", re.IGNORECASE)
_SETTINGS_CMD_RE = re.compile(r"^/(?:settings|status)$", re.IGNORECASE)
_USERS_CMD_RE = re.compile(r"^/(?:users|customers)$", re.IGNORECASE)
_ADD_USER_CMD_RE = re.compile(r"^/(?:add|adduser)\b(.*)$", re.IGNORECASE)
_PHONE_CMD_RE = re.compile(r"^/(?:phone|editphone)\b(.*)$", re.IGNORECASE)
_RENAME_CMD_RE = re.compile(r"^/rename\b(.*)$", re.IGNORECASE)
_DELETE_USER_CMD_RE = re.compile(r"^/(?:delete|deluser|removeuser)\b(.*)$", re.IGNORECASE)
_IMPORT_CONTACTS_CMD_RE = re.compile(r"^/importcontacts\b(.*)$", re.IGNORECASE)
_UNDO_CMD_RE = re.compile(r"^/?undo$", re.IGNORECASE)


@dataclass
class _PendingSession:
    thread_id: str
    kind: Literal["agent_confirmation", "add_user_offer", "awaiting_phone", "command_confirmation"]
    language: ResponseLanguage
    intent: Intent | None = None
    entities: ExtractedEntities | None = None
    proposed_name: str | None = None
    quoted_message_id: str | None = None
    has_agent_interrupt: bool = False
    contact_suggestions: dict[str, WhatsAppContact] = field(default_factory=dict)
    command_action: Literal["delete_user", "update_phone", "rename_user", "undo_thread"] | None = (
        None
    )
    command_payload: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


class MunimOrchestrator:
    """Coordinates STT transcription, agent turns, confirmations, new-user onboarding, and WhatsApp."""

    def __init__(
        self,
        *,
        settings: AppSettings,
        db: LedgerDatabase,
        stt_engine: STTEngine,
        stt_default_options: TranscriptionOptions,
        runner: AgentRunner,
        tools: AgentTools,
        whatsapp: WhatsAppClient | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.stt_engine = stt_engine
        self.stt_default_options = stt_default_options
        self.runner = runner
        self.tools = tools
        self.whatsapp = whatsapp

        # Load persisted language preferences if previously updated by the user.
        saved_lang = db.get_setting(_LANGUAGE_SETTING_KEY)
        if saved_lang:
            try:
                self._language_preference = LanguagePreference.parse(saved_lang)
            except ValueError:
                self._language_preference = settings.language
        else:
            self._language_preference = settings.language

        saved_rem_lang = db.get_setting(_REMINDER_LANGUAGE_SETTING_KEY)
        if saved_rem_lang:
            try:
                self._reminder_language_preference = LanguagePreference.parse(saved_rem_lang)
            except ValueError:
                self._reminder_language_preference = settings.reminder_language
        else:
            self._reminder_language_preference = settings.reminder_language

        self._pending_sessions: dict[str, _PendingSession] = {}
        self._active_phone_thread_id: str | None = None

    # ------------------------------------------------------------------
    # Language preference management
    # ------------------------------------------------------------------

    @property
    def language_preference(self) -> LanguagePreference:
        return self._language_preference

    @property
    def reminder_language_preference(self) -> LanguagePreference:
        return self._reminder_language_preference

    def _resolve_reminder_language(self, reply_lang: ResponseLanguage) -> ResponseLanguage:
        if self._reminder_language_preference == LanguagePreference.EN:
            return ResponseLanguage.EN
        if self._reminder_language_preference == LanguagePreference.HINGLISH:
            return ResponseLanguage.HINGLISH
        return reply_lang

    def _current_command_language(self) -> ResponseLanguage:
        return (
            ResponseLanguage.EN
            if self._language_preference == LanguagePreference.EN
            else ResponseLanguage.HINGLISH
        )

    def set_language_preference(self, preference: LanguagePreference) -> tuple[LanguagePreference, str]:
        self._language_preference = preference
        self.db.set_setting(_LANGUAGE_SETTING_KEY, preference.value)
        ack_lang = (
            ResponseLanguage.EN
            if preference == LanguagePreference.EN
            else ResponseLanguage.HINGLISH
        )
        msg = render_language_updated(preference, ack_lang)
        logger.info("Updated reply language preference to %s", preference.value)
        return preference, msg

    def set_reminder_language_preference(
        self,
        preference: LanguagePreference,
    ) -> tuple[LanguagePreference, str]:
        self._reminder_language_preference = preference
        self.db.set_setting(_REMINDER_LANGUAGE_SETTING_KEY, preference.value)
        ack_lang = (
            ResponseLanguage.EN
            if preference == LanguagePreference.EN
            else self._current_command_language()
        )
        msg = render_reminder_language_updated(preference, ack_lang)
        logger.info("Updated reminder language preference to %s", preference.value)
        return preference, msg

    def list_pending_sessions(self) -> list[PendingSessionDTO]:
        return [
            PendingSessionDTO(
                thread_id=s.thread_id,
                kind=s.kind,
                language=s.language,
                intent=s.intent.value if s.intent else None,
                proposed_name=s.proposed_name,
                created_at=s.created_at,
            )
            for s in self._pending_sessions.values()
        ]

    # ------------------------------------------------------------------
    # WhatsApp event callbacks (robust, error-isolated)
    # ------------------------------------------------------------------

    async def handle_whatsapp_voice_note(self, note: StoredVoiceNote) -> TurnOutcomeDTO | None:
        """Process an incoming WhatsApp self-chat voice note end-to-end."""
        thread_id = f"wa_{note.message_id}" if note.message_id else f"wa_{uuid4().hex[:12]}"
        await self._record_thread_message(thread_id, note.message_id)
        logger.info(
            "Received WhatsApp voice note [thread=%s file=%s size=%d mime=%s]",
            thread_id,
            note.filename,
            note.size_bytes,
            note.mimetype,
        )
        fallback_lang = resolve_response_language(self._language_preference)

        try:
            outcome = await self.process_audio_turn(
                audio=note.audio_path,
                thread_id=thread_id,
                quoted_message_id=note.message_id,
            )
        except STTError as exc:
            logger.exception("STT failed [thread=%s stage=stt]: %s", thread_id, exc)
            await self._safe_send_to_self(
                render_error("stt", None, fallback_lang),
                quoted_message_id=note.message_id,
            )
            return None
        except Exception as exc:  # noqa: BLE001 - isolate WhatsApp listener from unexpected errors
            logger.exception("Voice note pipeline failed [thread=%s]: %s", thread_id, exc)
            await self._safe_send_to_self(
                render_error("internal", None, fallback_lang),
                quoted_message_id=note.message_id,
            )
            return None

        await self._dispatch_outcome_to_whatsapp(outcome, quoted_message_id=note.message_id)
        return outcome

    async def handle_whatsapp_confirmation(
        self,
        response: ConfirmationResponse,
    ) -> TurnOutcomeDTO | None:
        """Process a WhatsApp self-chat confirmation poll vote or numbered text reply."""
        thread_id = response.thread_id
        if not thread_id:
            logger.warning(
                "Ignoring WhatsApp confirmation %s with no thread_id", response.confirmation_id
            )
            return None

        logger.info(
            "Received WhatsApp confirmation [thread=%s approved=%s option_id=%s source=%s]",
            thread_id,
            response.approved,
            response.selected_option_id,
            response.source,
        )
        await self._record_thread_message(thread_id, response.raw_message_id)
        session = self._pending_sessions.get(thread_id)
        quoted_id = session.quoted_message_id if session else response.raw_message_id
        fallback_lang = (
            session.language
            if session
            else resolve_response_language(self._language_preference)
        )

        try:
            outcome = await self.submit_confirmation(
                thread_id=thread_id,
                approved=response.approved,
                selected_option_id=response.selected_option_id,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("Confirmation handling failed [thread=%s]: %s", thread_id, exc)
            await self._safe_send_to_self(
                render_error("internal", str(exc), fallback_lang),
                quoted_message_id=quoted_id,
            )
            return None

        await self._dispatch_outcome_to_whatsapp(outcome, quoted_message_id=quoted_id)
        return outcome

    async def handle_whatsapp_text_message(
        self,
        message: SelfTextMessage,
    ) -> TurnOutcomeDTO | None:
        """Process self-chat text messages not consumed by a confirmation (undo / commands / phone input)."""
        text = message.text.strip()
        if not text:
            return None

        # 0. Swipe-right 'undo' reply to cleanly revert a thread's transactions (with confirmation)
        if _UNDO_CMD_RE.match(text):
            undo_outcome = await self.request_undo_by_message(
                quoted_message_id=message.quoted_message_id,
                reply_message_id=message.message_id,
            )
            await self._dispatch_outcome_to_whatsapp(
                undo_outcome,
                quoted_message_id=message.message_id,
            )
            return undo_outcome

        # 1. Settings & customer management commands (/help, /users, /add, /phone, /rename, /delete, /lang, /reminderlang, /importcontacts)
        cmd_outcome = await self._try_handle_self_command(
            text,
            quoted_message_id=message.message_id,
        )
        if cmd_outcome is not None:
            await self._dispatch_outcome_to_whatsapp(
                cmd_outcome,
                quoted_message_id=message.message_id,
            )
            return cmd_outcome

        # 2. Active phone number capture for the Add-New-User onboarding flow
        thread_id = self._find_awaiting_phone_thread()
        if thread_id is None:
            logger.debug("Ignoring self-chat text with no active phone prompt: %r", text)
            return None

        await self._record_thread_message(thread_id, message.message_id)
        session = self._pending_sessions.get(thread_id)
        fallback_lang = (
            session.language
            if session
            else resolve_response_language(self._language_preference)
        )
        try:
            outcome = await self.submit_phone_reply(thread_id=thread_id, text=text)
        except Exception as exc:  # noqa: BLE001
            logger.exception("Phone reply handling failed [thread=%s]: %s", thread_id, exc)
            await self._safe_send_to_self(
                render_error("internal", str(exc), fallback_lang),
                quoted_message_id=message.message_id,
            )
            return None

        await self._dispatch_outcome_to_whatsapp(outcome, quoted_message_id=message.message_id)
        return outcome

    # ------------------------------------------------------------------
    # Self-chat settings & customer management commands (with fuzzy match)
    # ------------------------------------------------------------------

    async def _try_handle_self_command(
        self,
        text: str,
        *,
        quoted_message_id: str | None = None,
    ) -> TurnOutcomeDTO | None:
        cmd_lang = self._current_command_language()
        thread_id = f"cmd_{uuid4().hex[:10]}"

        if _HELP_CMD_RE.match(text):
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="completed",
                response_text=render_help_menu(cmd_lang),
                language=cmd_lang,
            )

        if _SETTINGS_CMD_RE.match(text):
            users = await asyncio.to_thread(self.db.list_users)
            total_pending = round(sum(u.balance for u in users if u.balance > 0), 2)
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="completed",
                response_text=render_settings_summary(
                    reply_pref=self._language_preference,
                    reminder_pref=self._reminder_language_preference,
                    user_count=len(users),
                    total_pending=total_pending,
                    lang=cmd_lang,
                    currency_symbol=self.settings.currency_symbol,
                ),
                language=cmd_lang,
            )

        if _USERS_CMD_RE.match(text):
            users = await asyncio.to_thread(self.db.list_users)
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="completed",
                response_text=render_users_list(
                    [u.to_dict() for u in users],
                    cmd_lang,
                    currency_symbol=self.settings.currency_symbol,
                ),
                language=cmd_lang,
            )

        if lang_match := _LANG_CMD_RE.match(text):
            pref = LanguagePreference.parse(lang_match.group(1))
            _, reply = self.set_language_preference(pref)
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="completed",
                response_text=reply,
                language=self._current_command_language(),
            )

        if rem_lang_match := _REMINDER_LANG_CMD_RE.match(text):
            pref = LanguagePreference.parse(rem_lang_match.group(1))
            _, reply = self.set_reminder_language_preference(pref)
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="completed",
                response_text=reply,
                language=cmd_lang,
            )

        if add_match := _ADD_USER_CMD_RE.match(text):
            return await self._cmd_add_user(
                add_match.group(1).strip(),
                thread_id=thread_id,
                lang=cmd_lang,
                quoted_message_id=quoted_message_id,
            )

        if phone_match := _PHONE_CMD_RE.match(text):
            return await self._cmd_update_phone(
                phone_match.group(1).strip(),
                thread_id=thread_id,
                lang=cmd_lang,
                quoted_message_id=quoted_message_id,
            )

        if rename_match := _RENAME_CMD_RE.match(text):
            return await self._cmd_rename_user(
                rename_match.group(1).strip(),
                thread_id=thread_id,
                lang=cmd_lang,
                quoted_message_id=quoted_message_id,
            )

        if delete_match := _DELETE_USER_CMD_RE.match(text):
            return await self._cmd_delete_user(
                delete_match.group(1).strip(),
                thread_id=thread_id,
                lang=cmd_lang,
                quoted_message_id=quoted_message_id,
            )

        if import_match := _IMPORT_CONTACTS_CMD_RE.match(text):
            return await self._cmd_import_contacts(
                import_match.group(1).strip(),
                thread_id=thread_id,
                lang=cmd_lang,
            )

        return None

    async def _cmd_add_user(
        self,
        args_text: str,
        *,
        thread_id: str,
        lang: ResponseLanguage,
        quoted_message_id: str | None,
    ) -> TurnOutcomeDTO:
        if not args_text:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_command_usage("add", lang),
                language=lang,
            )

        parts = args_text.split()
        phone_number: str | None = None
        name = args_text
        if len(parts) >= 2:
            tail = parts[-1]
            if sum(ch.isdigit() for ch in tail) >= 7:
                try:
                    phone_number = normalize_phone_number(
                        tail, default_region=self.settings.default_phone_region
                    )
                    name = " ".join(parts[:-1]).strip()
                except ValueError:
                    phone_number = None

        if not name:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_command_usage("add", lang),
                language=lang,
            )

        if phone_number is not None:
            try:
                user = await asyncio.to_thread(
                    self.db.create_user,
                    name=name,
                    phone_number=phone_number,
                )
            except DuplicatePhoneError:
                existing = await asyncio.to_thread(self.db.get_user_by_phone, phone_number)
                msg = (
                    f"Phone {phone_number} is already saved for {existing.name}."
                    if (existing and lang == ResponseLanguage.EN)
                    else f"Phone {phone_number} pehle se {existing.name if existing else 'kisi aur'} ke liye save hai."
                )
                return TurnOutcomeDTO(
                    thread_id=thread_id,
                    status="error",
                    response_text=msg,
                    language=lang,
                )
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="completed",
                response_text=render_user_created(user.name, user.phone_number, lang),
                language=lang,
                data={"created_user": user.to_dict()},
            )

        # No phone provided: check WhatsApp contacts first; if matches exist offer 1-tap poll, else ask phone
        contacts = await self._find_contact_suggestions(name, limit=2)
        if contacts:
            options: list[ConfirmationOptionDTO] = []
            contact_suggestions: dict[str, WhatsAppContact] = {}
            for idx, contact in enumerate(contacts):
                opt_id = f"add_contact:{idx}"
                contact_suggestions[opt_id] = contact
                options.append(
                    ConfirmationOptionDTO(
                        id=opt_id,
                        label=render_add_contact_option_label(
                            contact.name, contact.phone_number, lang
                        ),
                        cancels=False,
                    )
                )
            options.append(
                ConfirmationOptionDTO(
                    id="add_new_user",
                    label=render_add_user_option_label(name, lang),
                    cancels=False,
                )
            )
            options.append(
                ConfirmationOptionDTO(
                    id="cancel",
                    label=render_cancel_label(lang),
                    cancels=True,
                )
            )
            self._pending_sessions[thread_id] = _PendingSession(
                thread_id=thread_id,
                kind="add_user_offer",
                language=lang,
                intent=None,
                entities=ExtractedEntities(user_query=name),
                proposed_name=name,
                quoted_message_id=quoted_message_id,
                contact_suggestions=contact_suggestions,
            )
            prompt = (
                f"Add '{name}' as a new customer — pick a matching WhatsApp contact or enter manually:"
                if lang == ResponseLanguage.EN
                else f"'{name}' ko naye customer ke roop mein add karein — WhatsApp contact chunein ya manually add karein:"
            )
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="needs_confirmation",
                response_text=prompt,
                language=lang,
                options=options,
                proposed_new_user_name=name,
            )

        self._pending_sessions[thread_id] = _PendingSession(
            thread_id=thread_id,
            kind="awaiting_phone",
            language=lang,
            intent=None,
            entities=ExtractedEntities(user_query=name),
            proposed_name=name,
            quoted_message_id=quoted_message_id,
        )
        self._active_phone_thread_id = thread_id
        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="awaiting_phone",
            response_text=render_ask_phone_prompt(name, lang),
            language=lang,
            proposed_new_user_name=name,
        )

    async def _cmd_update_phone(
        self,
        args_text: str,
        *,
        thread_id: str,
        lang: ResponseLanguage,
        quoted_message_id: str | None,
    ) -> TurnOutcomeDTO:
        parts = args_text.split()
        if len(parts) < 2:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_command_usage("phone", lang),
                language=lang,
            )

        raw_phone = parts[-1].strip()
        name_query = " ".join(parts[:-1]).strip()
        if raw_phone.casefold() in _CLEAR_PHONE_TOKENS:
            new_phone: str | None = None
            detail_label = "empty (cleared)" if lang == ResponseLanguage.EN else "khali (clear)"
        else:
            try:
                new_phone = normalize_phone_number(
                    raw_phone, default_region=self.settings.default_phone_region
                )
            except ValueError:
                return TurnOutcomeDTO(
                    thread_id=thread_id,
                    status="error",
                    response_text=render_invalid_phone_prompt(name_query, lang),
                    language=lang,
                )
            detail_label = new_phone or ""

        matches = await asyncio.to_thread(
            self.db.fuzzy_search_users,
            name_query,
            min_similarity=self.settings.database.fuzzy_min_similarity,
            limit=self.settings.database.fuzzy_max_candidates,
        )
        if not matches:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_no_customer_match(name_query, lang),
                language=lang,
            )

        if self._is_confident_single_match(matches):
            return await self._apply_phone_update(
                thread_id=thread_id,
                user_id=matches[0].user_id,
                new_phone=new_phone,
                lang=lang,
            )

        options = [
            ConfirmationOptionDTO(
                id=f"user:{m.user_id}",
                label=f"{m.display_name} ({m.similarity:.0%})",
                cancels=False,
            )
            for m in matches[:4]
        ]
        options.append(
            ConfirmationOptionDTO(id="cancel", label=render_cancel_label(lang), cancels=True)
        )
        self._pending_sessions[thread_id] = _PendingSession(
            thread_id=thread_id,
            kind="command_confirmation",
            language=lang,
            proposed_name=name_query,
            quoted_message_id=quoted_message_id,
            command_action="update_phone",
            command_payload={"new_phone": new_phone},
        )
        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="needs_confirmation",
            response_text=render_disambiguate_command_prompt(
                "update_phone", name_query, detail_label, lang
            ),
            language=lang,
            options=options,
        )

    async def _cmd_rename_user(
        self,
        args_text: str,
        *,
        thread_id: str,
        lang: ResponseLanguage,
        quoted_message_id: str | None,
    ) -> TurnOutcomeDTO:
        sep_match = re.split(r"\s*(?:->|=>)\s*|\s+to\s+", args_text, maxsplit=1, flags=re.IGNORECASE)
        if len(sep_match) != 2 or not sep_match[0].strip() or not sep_match[1].strip():
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_command_usage("rename", lang),
                language=lang,
            )

        old_query, new_name = sep_match[0].strip(), sep_match[1].strip()
        matches = await asyncio.to_thread(
            self.db.fuzzy_search_users,
            old_query,
            min_similarity=self.settings.database.fuzzy_min_similarity,
            limit=self.settings.database.fuzzy_max_candidates,
        )
        if not matches:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_no_customer_match(old_query, lang),
                language=lang,
            )

        if self._is_confident_single_match(matches):
            return await self._apply_rename(
                thread_id=thread_id,
                user_id=matches[0].user_id,
                new_name=new_name,
                lang=lang,
            )

        options = [
            ConfirmationOptionDTO(
                id=f"user:{m.user_id}",
                label=f"{m.display_name} ({m.similarity:.0%})",
                cancels=False,
            )
            for m in matches[:4]
        ]
        options.append(
            ConfirmationOptionDTO(id="cancel", label=render_cancel_label(lang), cancels=True)
        )
        self._pending_sessions[thread_id] = _PendingSession(
            thread_id=thread_id,
            kind="command_confirmation",
            language=lang,
            proposed_name=old_query,
            quoted_message_id=quoted_message_id,
            command_action="rename_user",
            command_payload={"new_name": new_name},
        )
        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="needs_confirmation",
            response_text=render_disambiguate_command_prompt(
                "rename_user", old_query, new_name, lang
            ),
            language=lang,
            options=options,
        )

    async def _cmd_delete_user(
        self,
        name_query: str,
        *,
        thread_id: str,
        lang: ResponseLanguage,
        quoted_message_id: str | None,
    ) -> TurnOutcomeDTO:
        if not name_query:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_command_usage("delete", lang),
                language=lang,
            )

        matches = await asyncio.to_thread(
            self.db.fuzzy_search_users,
            name_query,
            min_similarity=self.settings.database.fuzzy_min_similarity,
            limit=self.settings.database.fuzzy_max_candidates,
        )
        if not matches:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_no_customer_match(name_query, lang),
                language=lang,
            )

        # Always require explicit confirmation before deleting a customer
        display_matches = [matches[0]] if self._is_confident_single_match(matches) else matches[:4]
        options: list[ConfirmationOptionDTO] = []
        for m in display_matches:
            bal = float((m.metadata or {}).get("balance", 0.0))
            bal_short = format_amount(bal, self.settings.currency_symbol)
            if len(display_matches) == 1:
                label = (
                    f"Delete {m.display_name}"
                    if lang == ResponseLanguage.EN
                    else f"Haan, {m.display_name} delete karein"
                )
            else:
                label = f"{m.display_name} ({bal_short}, {m.similarity:.0%})"
            options.append(ConfirmationOptionDTO(id=f"user:{m.user_id}", label=label, cancels=False))
        options.append(
            ConfirmationOptionDTO(id="cancel", label=render_cancel_label(lang), cancels=True)
        )

        self._pending_sessions[thread_id] = _PendingSession(
            thread_id=thread_id,
            kind="command_confirmation",
            language=lang,
            proposed_name=name_query,
            quoted_message_id=quoted_message_id,
            command_action="delete_user",
        )
        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="needs_confirmation",
            response_text=render_delete_confirm_prompt(
                display_matches,
                lang,
                currency_symbol=self.settings.currency_symbol,
            ),
            language=lang,
            options=options,
        )

    async def _cmd_import_contacts(
        self,
        query: str,
        *,
        thread_id: str,
        lang: ResponseLanguage,
    ) -> TurnOutcomeDTO:
        if self.whatsapp is None or not self.whatsapp.is_running:
            msg = (
                "WhatsApp client is not connected."
                if lang == ResponseLanguage.EN
                else "WhatsApp client connected nahi hai."
            )
            return TurnOutcomeDTO(thread_id=thread_id, status="error", response_text=msg, language=lang)

        contacts = (
            await self.whatsapp.search_contacts(query, limit=200)
            if query
            else await self.whatsapp.list_contacts()
        )
        imported = 0
        skipped_existing = 0
        skipped_no_phone = 0
        for contact in contacts:
            if not query and not contact.is_my_contact:
                continue
            if not contact.phone_number:
                skipped_no_phone += 1
                continue
            try:
                await asyncio.to_thread(
                    self.db.create_user,
                    name=contact.name,
                    phone_number=contact.phone_number,
                )
                imported += 1
            except DuplicatePhoneError:
                skipped_existing += 1
            except ValueError:
                skipped_no_phone += 1

        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="completed",
            response_text=render_import_contacts_summary(
                imported, skipped_existing, skipped_no_phone, lang
            ),
            language=lang,
            data={
                "imported": imported,
                "skipped_existing": skipped_existing,
                "skipped_no_phone": skipped_no_phone,
            },
        )

    @staticmethod
    def _is_confident_single_match(matches: list[Any]) -> bool:
        if not matches:
            return False
        top = matches[0]
        if len(matches) == 1:
            return float(top.similarity) >= 0.85
        second = matches[1]
        return float(top.similarity) >= 0.90 and (float(top.similarity) - float(second.similarity)) > 0.10

    async def _apply_phone_update(
        self,
        *,
        thread_id: str,
        user_id: str,
        new_phone: str | None,
        lang: ResponseLanguage,
    ) -> TurnOutcomeDTO:
        try:
            updated = await asyncio.to_thread(
                self.db.update_user,
                user_id,
                phone_number=new_phone,
            )
        except DuplicatePhoneError:
            existing = await asyncio.to_thread(self.db.get_user_by_phone, new_phone or "")
            msg = (
                f"Phone {new_phone} is already assigned to {existing.name}."
                if (existing and lang == ResponseLanguage.EN)
                else f"Phone {new_phone} pehle se {existing.name if existing else 'kisi aur'} ke liye save hai."
            )
            return TurnOutcomeDTO(thread_id=thread_id, status="error", response_text=msg, language=lang)
        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="completed",
            response_text=render_phone_updated(updated.name, updated.phone_number, lang),
            language=lang,
            data={"user": updated.to_dict()},
        )

    async def _apply_rename(
        self,
        *,
        thread_id: str,
        user_id: str,
        new_name: str,
        lang: ResponseLanguage,
    ) -> TurnOutcomeDTO:
        existing = await asyncio.to_thread(self.db.get_user, user_id)
        old_name = existing.name if existing else user_id
        updated = await asyncio.to_thread(self.db.update_user, user_id, name=new_name)
        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="completed",
            response_text=render_user_renamed(old_name, updated.name, lang),
            language=lang,
            data={"user": updated.to_dict()},
        )

    async def _apply_delete(
        self,
        *,
        thread_id: str,
        user_id: str,
        lang: ResponseLanguage,
    ) -> TurnOutcomeDTO:
        existing = await asyncio.to_thread(self.db.get_user, user_id)
        if existing is None:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_no_customer_match(user_id, lang),
                language=lang,
            )
        await asyncio.to_thread(self.db.delete_user, user_id)
        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="completed",
            response_text=render_user_deleted(existing.name, lang),
            language=lang,
            data={"deleted_user": existing.to_dict()},
        )

    # ------------------------------------------------------------------
    # Thread Undo workflow (swipe-right 'undo' / HTTP with confirmation)
    # ------------------------------------------------------------------

    async def request_undo_by_message(
        self,
        *,
        quoted_message_id: str | None,
        reply_message_id: str | None = None,
    ) -> TurnOutcomeDTO:
        """Resolve a quoted WhatsApp message to its thread and request undo confirmation."""
        lang = self._current_command_language()
        undo_thread_id = f"undo_{uuid4().hex[:10]}"

        if not quoted_message_id or not quoted_message_id.strip():
            return TurnOutcomeDTO(
                thread_id=undo_thread_id,
                status="error",
                response_text=render_undo_usage_prompt(lang),
                language=lang,
            )

        target_thread_id = await asyncio.to_thread(
            self.db.resolve_thread_by_message_id,
            quoted_message_id,
        )
        if not target_thread_id:
            return TurnOutcomeDTO(
                thread_id=undo_thread_id,
                status="error",
                response_text=render_undo_nothing_to_undo(lang),
                language=lang,
            )

        return await self.request_undo_thread(
            target_thread_id,
            quoted_message_id=reply_message_id,
            language=lang,
        )

    async def request_undo_thread(
        self,
        target_thread_id: str,
        *,
        quoted_message_id: str | None = None,
        language: ResponseLanguage | None = None,
    ) -> TurnOutcomeDTO:
        """Prepare a confirmation prompt to cleanly undo all ledger transactions of ``target_thread_id``."""
        lang = language or self._current_command_language()
        undo_thread_id = f"undo_{uuid4().hex[:10]}"

        txs = await asyncio.to_thread(self.db.get_transactions_for_thread, target_thread_id)
        if not txs:
            pending = self._pending_sessions.get(target_thread_id)
            if pending is not None:
                await self._close_agent_interrupt_if_needed(pending)
                if self.whatsapp is not None and callable(
                    getattr(self.whatsapp, "cancel_confirmations_for_thread", None)
                ):
                    self.whatsapp.cancel_confirmations_for_thread(target_thread_id)
                self._clear_session(target_thread_id)
                await asyncio.to_thread(self.db.delete_thread_messages, target_thread_id)
                await self._delete_checkpoint_thread(target_thread_id)
                return TurnOutcomeDTO(
                    thread_id=undo_thread_id,
                    status="cancelled",
                    response_text=render_cancelled(lang),
                    language=lang,
                )
            return TurnOutcomeDTO(
                thread_id=undo_thread_id,
                status="error",
                response_text=render_undo_nothing_to_undo(lang),
                language=lang,
            )

        options = [
            ConfirmationOptionDTO(
                id="confirm",
                label=render_undo_confirm_label(lang),
                cancels=False,
            ),
            ConfirmationOptionDTO(
                id="cancel",
                label=render_cancel_label(lang),
                cancels=True,
            ),
        ]
        self._pending_sessions[undo_thread_id] = _PendingSession(
            thread_id=undo_thread_id,
            kind="command_confirmation",
            language=lang,
            quoted_message_id=quoted_message_id,
            command_action="undo_thread",
            command_payload={"target_thread_id": target_thread_id},
        )
        return TurnOutcomeDTO(
            thread_id=undo_thread_id,
            status="needs_confirmation",
            response_text=render_undo_confirm_prompt(
                txs,
                lang,
                currency_symbol=self.settings.currency_symbol,
            ),
            language=lang,
            options=options,
            data={
                "target_thread_id": target_thread_id,
                "transactions": [tx.to_dict() for tx in txs],
            },
        )

    async def _apply_undo_thread(
        self,
        *,
        thread_id: str,
        target_thread_id: str,
        lang: ResponseLanguage,
    ) -> TurnOutcomeDTO:
        result = await asyncio.to_thread(
            self.db.undo_thread,
            target_thread_id,
            delete_thread_messages=True,
        )
        if not result.reverted_transactions:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_undo_nothing_to_undo(lang),
                language=lang,
            )
        await self._delete_checkpoint_thread(target_thread_id)
        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="completed",
            response_text=render_undo_completed(
                result.reverted_transactions,
                result.updated_users,
                lang,
                currency_symbol=self.settings.currency_symbol,
            ),
            language=lang,
            data=result.to_dict(),
        )

    async def _delete_checkpoint_thread(self, thread_id: str) -> None:
        checkpointer = getattr(self.runner.graph, "checkpointer", None)
        delete_fn = getattr(checkpointer, "delete_thread", None)
        if not callable(delete_fn):
            return
        try:
            await asyncio.to_thread(delete_fn, thread_id)
        except Exception as exc:  # noqa: BLE001 - best-effort checkpoint purge
            logger.debug("Could not delete LangGraph checkpoint for thread %s: %s", thread_id, exc)

    @staticmethod
    def _is_trackable_thread(thread_id: str | None) -> bool:
        if not thread_id:
            return False
        return not thread_id.startswith(("cmd_", "undo_"))

    async def _record_thread_message(
        self,
        thread_id: str | None,
        message_id: str | None,
    ) -> None:
        if not message_id or not self._is_trackable_thread(thread_id):
            return
        try:
            await asyncio.to_thread(
                self.db.register_thread_message,
                thread_id=thread_id,
                message_id=message_id,
            )
        except Exception as exc:  # noqa: BLE001 - never break turn delivery on tracking error
            logger.debug(
                "Could not record thread message mapping [thread=%s msg=%s]: %s",
                thread_id,
                message_id,
                exc,
            )

    # ------------------------------------------------------------------
    # Core turn entrypoints (shared by WhatsApp & HTTP routes)
    # ------------------------------------------------------------------

    async def process_audio_turn(
        self,
        *,
        audio: AudioInput,
        thread_id: str | None = None,
        quoted_message_id: str | None = None,
        reference_datetime: datetime | None = None,
    ) -> TurnOutcomeDTO:
        """Transcribe audio via ``STTEngine`` and run an agent turn."""
        resolved_thread = thread_id or f"turn_{uuid4().hex[:12]}"
        started = time.perf_counter()

        customer_names = [u.name for u in self.db.list_users()]
        dynamic_prompt = build_dynamic_stt_prompt(self.stt_default_options.prompt, customer_names)
        stt_options = TranscriptionOptions(
            language_hint=self.stt_default_options.language_hint,
            prefer_roman_output=self.stt_default_options.prefer_roman_output,
            prompt=dynamic_prompt,
            include_timestamps=self.stt_default_options.include_timestamps,
            min_confidence=self.stt_default_options.min_confidence,
            extra=dict(self.stt_default_options.extra),
        )

        logger.info("Running STT [thread=%s stage=stt]", resolved_thread)
        stt_result = await self.stt_engine.atranscribe(audio, options=stt_options)
        stt_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "STT done [thread=%s stage=stt provider=%s lang=%s style=%s conf=%.2f elapsed_ms=%.1f]",
            resolved_thread,
            stt_result.provider_name,
            stt_result.detected_language.value,
            stt_result.output_style.value,
            stt_result.confidence,
            stt_ms,
        )

        lang = resolve_response_language(
            self._language_preference,
            output_style=stt_result.output_style,
            detected_language=stt_result.detected_language,
            transcript=stt_result.text,
        )

        return await self.process_text_turn(
            transcript=stt_result.text,
            stt_confidence=stt_result.confidence,
            thread_id=resolved_thread,
            language=lang,
            quoted_message_id=quoted_message_id,
            reference_datetime=reference_datetime,
        )

    async def process_text_turn(
        self,
        *,
        transcript: str,
        stt_confidence: float = 1.0,
        thread_id: str | None = None,
        language: ResponseLanguage | None = None,
        quoted_message_id: str | None = None,
        reference_datetime: datetime | None = None,
    ) -> TurnOutcomeDTO:
        """Run a Roman-script transcript through ``AgentRunner`` and apply MunimAI policies."""
        resolved_thread = thread_id or f"turn_{uuid4().hex[:12]}"
        lang = language or resolve_response_language(
            self._language_preference,
            transcript=transcript,
        )

        logger.info(
            "Running agent turn [thread=%s stage=agent lang=%s conf=%.2f]",
            resolved_thread,
            lang.value,
            stt_confidence,
        )
        token = current_turn_language.set(lang)
        rem_token = current_reminder_language.set(self._resolve_reminder_language(lang))
        tid_token = current_thread_id.set(resolved_thread)
        try:
            turn = await asyncio.to_thread(
                self.runner.start_turn,
                transcript=transcript,
                stt_confidence=stt_confidence,
                thread_id=resolved_thread,
                reference_datetime=reference_datetime,
            )
        finally:
            current_thread_id.reset(tid_token)
            current_reminder_language.reset(rem_token)
            current_turn_language.reset(token)

        return await self._interpret_agent_turn(
            turn,
            lang=lang,
            transcript=transcript,
            stt_confidence=stt_confidence,
            quoted_message_id=quoted_message_id,
        )

    async def submit_confirmation(
        self,
        *,
        thread_id: str,
        approved: bool = True,
        selected_option_id: str | None = None,
        selected_user_id: str | None = None,
        corrected_entities: dict[str, Any] | None = None,
        phone_number: str | None = None,
        skip_phone: bool = False,
    ) -> TurnOutcomeDTO:
        """Handle a confirmation response (from WhatsApp or HTTP) for a suspended ``thread_id``."""
        session = self._pending_sessions.get(thread_id)
        if session is None:
            raise KeyError(f"No pending confirmation session found for thread '{thread_id}'.")

        lang = session.language
        option_id = (selected_option_id or "").strip()

        # 1. Cancellation
        if not approved or option_id == "cancel":
            await self._close_agent_interrupt_if_needed(session)
            self._clear_session(thread_id)
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="cancelled",
                response_text=render_cancelled(lang),
                language=lang,
                intent=session.intent.value if session.intent else None,
            )

        # 1.5 Self-chat command confirmations (/delete, /phone, /rename disambiguation, undo)
        if session.kind == "command_confirmation":
            self._clear_session(thread_id)
            if session.command_action == "undo_thread":
                target_tid = str(session.command_payload.get("target_thread_id", "")).strip()
                if not target_tid:
                    return TurnOutcomeDTO(
                        thread_id=thread_id,
                        status="error",
                        response_text=render_undo_nothing_to_undo(lang),
                        language=lang,
                    )
                return await self._apply_undo_thread(
                    thread_id=thread_id,
                    target_thread_id=target_tid,
                    lang=lang,
                )

            resolved_uid = (
                option_id.removeprefix("user:")
                if option_id.startswith("user:")
                else selected_user_id
            )
            if not resolved_uid:
                return TurnOutcomeDTO(
                    thread_id=thread_id,
                    status="cancelled",
                    response_text=render_cancelled(lang),
                    language=lang,
                )
            if session.command_action == "delete_user":
                return await self._apply_delete(thread_id=thread_id, user_id=resolved_uid, lang=lang)
            if session.command_action == "update_phone":
                return await self._apply_phone_update(
                    thread_id=thread_id,
                    user_id=resolved_uid,
                    new_phone=session.command_payload.get("new_phone"),
                    lang=lang,
                )
            if session.command_action == "rename_user":
                return await self._apply_rename(
                    thread_id=thread_id,
                    user_id=resolved_uid,
                    new_name=str(session.command_payload.get("new_name", "")),
                    lang=lang,
                )
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=render_error("internal", "unknown command action", lang),
                language=lang,
            )

        # 2. One-tap add from matching WhatsApp contact
        if option_id.startswith("add_contact:"):
            contact = session.contact_suggestions.get(option_id)
            if contact is None:
                raise ValueError(f"Unknown contact suggestion option: {option_id!r}")
            await self._close_agent_interrupt_if_needed(session)
            return await self._complete_add_user_and_execute(
                session=session,
                name=contact.name,
                phone_number=contact.phone_number,
            )

        # 3. User chose to add a brand new customer
        if option_id == "add_new_user" or session.kind == "add_user_offer":
            await self._close_agent_interrupt_if_needed(session)
            proposed = session.proposed_name or (
                session.entities.user_query if session.entities else None
            ) or "New Customer"

            # Allow immediate completion over HTTP when phone_number or skip_phone is passed
            if skip_phone or (phone_number is not None and phone_number.strip()):
                cleaned_phone = (
                    None
                    if skip_phone
                    else normalize_phone_number(
                        phone_number, default_region=self.settings.default_phone_region
                    )
                )
                return await self._complete_add_user_and_execute(
                    session=session,
                    name=proposed,
                    phone_number=cleaned_phone,
                )

            session.kind = "awaiting_phone"
            session.has_agent_interrupt = False
            session.proposed_name = proposed
            self._active_phone_thread_id = thread_id
            logger.info(
                "Transitioned session to awaiting_phone [thread=%s proposed_name=%r]",
                thread_id,
                proposed,
            )
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="awaiting_phone",
                response_text=render_ask_phone_prompt(proposed, lang),
                language=lang,
                intent=session.intent.value if session.intent else None,
                proposed_new_user_name=proposed,
            )

        # 4. Standard agent confirmation or disambiguation selection
        resolved_user_id = selected_user_id
        if option_id.startswith("user:"):
            resolved_user_id = option_id.removeprefix("user:")

        decision = ConfirmationDecision(
            approved=True,
            selected_user_id=resolved_user_id,
            corrected_entities=corrected_entities,
        )

        token = current_turn_language.set(lang)
        rem_token = current_reminder_language.set(self._resolve_reminder_language(lang))
        tid_token = current_thread_id.set(thread_id)
        try:
            final_turn = await asyncio.to_thread(
                self.runner.resume_turn,
                thread_id=thread_id,
                decision=decision,
            )
        finally:
            current_thread_id.reset(tid_token)
            current_reminder_language.reset(rem_token)
            current_turn_language.reset(token)

        self._clear_session(thread_id)
        return await self._interpret_agent_turn(
            final_turn,
            lang=lang,
            transcript=None,
            stt_confidence=None,
            quoted_message_id=session.quoted_message_id,
        )

    async def submit_phone_reply(
        self,
        *,
        thread_id: str,
        text: str,
    ) -> TurnOutcomeDTO:
        """Process a user's phone-number reply ('+91...', 'skip', or 'cancel') for Add-New-User."""
        session = self._pending_sessions.get(thread_id)
        if session is None or session.kind != "awaiting_phone":
            raise KeyError(f"No session awaiting phone input for thread '{thread_id}'.")

        lang = session.language
        cleaned = text.strip()
        lowered = cleaned.casefold()
        proposed_name = session.proposed_name or "New Customer"

        if lowered in _CANCEL_TOKENS:
            self._clear_session(thread_id)
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="cancelled",
                response_text=render_cancelled(lang),
                language=lang,
                intent=session.intent.value if session.intent else None,
            )

        if lowered in _SKIP_TOKENS:
            return await self._complete_add_user_and_execute(
                session=session,
                name=proposed_name,
                phone_number=None,
            )

        try:
            normalized_phone = normalize_phone_number(
                cleaned, default_region=self.settings.default_phone_region
            )
        except ValueError:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="awaiting_phone",
                response_text=render_invalid_phone_prompt(proposed_name, lang),
                language=lang,
                intent=session.intent.value if session.intent else None,
                proposed_new_user_name=proposed_name,
            )

        if not normalized_phone:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="awaiting_phone",
                response_text=render_invalid_phone_prompt(proposed_name, lang),
                language=lang,
                intent=session.intent.value if session.intent else None,
                proposed_new_user_name=proposed_name,
            )

        return await self._complete_add_user_and_execute(
            session=session,
            name=proposed_name,
            phone_number=normalized_phone,
        )

    # ------------------------------------------------------------------
    # Internal decision & rendering helpers
    # ------------------------------------------------------------------

    async def _interpret_agent_turn(
        self,
        turn: TurnResponse,
        *,
        lang: ResponseLanguage,
        transcript: str | None,
        stt_confidence: float | None,
        quoted_message_id: str | None,
    ) -> TurnOutcomeDTO:
        # Case A: Illegible audio -> rerecord
        if turn.status == SessionStatus.RERECORD:
            return TurnOutcomeDTO(
                thread_id=turn.thread_id,
                status="rerecord",
                response_text=render_rerecord(lang),
                language=lang,
                discard_session=True,
                transcript=transcript,
                stt_confidence=stt_confidence,
            )

        # Case B: No fuzzy match found -> offer to add a new customer (with optional WhatsApp contact suggestions)
        if self._should_offer_add_new_user_on_no_match(turn):
            assert turn.entities is not None and turn.entities.user_query
            proposed_name = turn.entities.user_query.strip()
            return await self._create_add_user_offer(
                thread_id=turn.thread_id,
                proposed_name=proposed_name,
                intent=turn.intent,
                entities=turn.entities,
                lang=lang,
                transcript=transcript,
                stt_confidence=stt_confidence,
                quoted_message_id=quoted_message_id,
            )

        # Case C: Agent paused for confirmation (sensitivity / low STT conf / uncertain fuzzy match)
        if turn.status == SessionStatus.NEEDS_CONFIRMATION and turn.confirmation is not None:
            confirmation = turn.confirmation
            prompt = render_confirmation_prompt(
                confirmation,
                lang,
                currency_symbol=self.settings.currency_symbol,
            )
            uncertain_fuzzy = any(
                r.startswith("uncertain_fuzzy_match") for r in confirmation.reasons
            )
            is_write_intent = confirmation.intent in {Intent.ADD_LOAN, Intent.REMOVE_LOAN}

            options: list[ConfirmationOptionDTO] = []
            contact_suggestions: dict[str, WhatsAppContact] = {}

            if uncertain_fuzzy and confirmation.candidates:
                for cand in confirmation.candidates[:4]:
                    options.append(
                        ConfirmationOptionDTO(
                            id=f"user:{cand.user_id}",
                            label=f"{cand.display_name} ({cand.similarity:.0%})",
                            cancels=False,
                        )
                    )
                if is_write_intent and confirmation.entities.user_query:
                    proposed = confirmation.entities.user_query.strip()
                    contacts = await self._find_contact_suggestions(proposed, limit=1)
                    for idx, contact in enumerate(contacts):
                        opt_id = f"add_contact:{idx}"
                        contact_suggestions[opt_id] = contact
                        options.append(
                            ConfirmationOptionDTO(
                                id=opt_id,
                                label=render_add_contact_option_label(
                                    contact.name, contact.phone_number, lang
                                ),
                                cancels=False,
                            )
                        )
                    options.append(
                        ConfirmationOptionDTO(
                            id="add_new_user",
                            label=render_add_user_option_label(proposed, lang),
                            cancels=False,
                        )
                    )
                options.append(
                    ConfirmationOptionDTO(
                        id="cancel",
                        label=render_cancel_label(lang),
                        cancels=True,
                    )
                )
            else:
                options = [
                    ConfirmationOptionDTO(
                        id="confirm",
                        label=render_confirm_label(lang),
                        cancels=False,
                    ),
                    ConfirmationOptionDTO(
                        id="cancel",
                        label=render_cancel_label(lang),
                        cancels=True,
                    ),
                ]

            self._pending_sessions[turn.thread_id] = _PendingSession(
                thread_id=turn.thread_id,
                kind="agent_confirmation",
                language=lang,
                intent=confirmation.intent,
                entities=confirmation.entities,
                proposed_name=confirmation.entities.user_query,
                quoted_message_id=quoted_message_id,
                has_agent_interrupt=True,
                contact_suggestions=contact_suggestions,
            )

            return TurnOutcomeDTO(
                thread_id=turn.thread_id,
                status="needs_confirmation",
                response_text=prompt,
                language=lang,
                transcript=transcript,
                stt_confidence=stt_confidence,
                intent=confirmation.intent.value,
                sensitivity=confirmation.sensitivity.value,
                options=options,
                proposed_new_user_name=(
                    confirmation.entities.user_query
                    if (uncertain_fuzzy and is_write_intent)
                    else None
                ),
            )

        # Case D: Terminal result (COMPLETED / CANCELLED / ERROR)
        rendered = render_turn_result(
            turn,
            lang,
            currency_symbol=self.settings.currency_symbol,
        )
        status_map: dict[SessionStatus, Literal["completed", "cancelled", "error"]] = {
            SessionStatus.COMPLETED: "completed",
            SessionStatus.CANCELLED: "cancelled",
            SessionStatus.ERROR: "error",
        }
        return TurnOutcomeDTO(
            thread_id=turn.thread_id,
            status=status_map.get(turn.status, "completed"),
            response_text=rendered,
            language=lang,
            discard_session=turn.discard_session,
            transcript=transcript,
            stt_confidence=stt_confidence,
            intent=turn.intent.value if turn.intent else None,
            sensitivity=turn.sensitivity.value if turn.sensitivity else None,
            data=turn.tool_result.data if turn.tool_result else None,
        )

    @staticmethod
    def _should_offer_add_new_user_on_no_match(turn: TurnResponse) -> bool:
        if turn.entities is None or not turn.entities.user_query:
            return False
        if turn.fuzzy_match is None:
            return False
        if turn.fuzzy_match.uncertainty_reason != "no_match_found":
            return False
        if turn.status == SessionStatus.ERROR:
            return True
        if (
            turn.status == SessionStatus.COMPLETED
            and turn.intent == Intent.FUZZY_MATCH
            and not turn.fuzzy_match.matches
        ):
            return True
        return False

    async def _create_add_user_offer(
        self,
        *,
        thread_id: str,
        proposed_name: str,
        intent: Intent | None,
        entities: ExtractedEntities,
        lang: ResponseLanguage,
        transcript: str | None,
        stt_confidence: float | None,
        quoted_message_id: str | None,
    ) -> TurnOutcomeDTO:
        prompt = render_add_user_offer_prompt(
            proposed_name,
            intent,
            entities,
            lang,
            currency_symbol=self.settings.currency_symbol,
        )
        options: list[ConfirmationOptionDTO] = []
        contact_suggestions: dict[str, WhatsAppContact] = {}

        contacts = await self._find_contact_suggestions(proposed_name, limit=2)
        for idx, contact in enumerate(contacts):
            opt_id = f"add_contact:{idx}"
            contact_suggestions[opt_id] = contact
            options.append(
                ConfirmationOptionDTO(
                    id=opt_id,
                    label=render_add_contact_option_label(
                        contact.name, contact.phone_number, lang
                    ),
                    cancels=False,
                )
            )

        options.append(
            ConfirmationOptionDTO(
                id="add_new_user",
                label=render_add_user_option_label(proposed_name, lang),
                cancels=False,
            )
        )
        options.append(
            ConfirmationOptionDTO(
                id="cancel",
                label=render_cancel_label(lang),
                cancels=True,
            )
        )

        self._pending_sessions[thread_id] = _PendingSession(
            thread_id=thread_id,
            kind="add_user_offer",
            language=lang,
            intent=intent,
            entities=entities,
            proposed_name=proposed_name,
            quoted_message_id=quoted_message_id,
            has_agent_interrupt=False,
            contact_suggestions=contact_suggestions,
        )

        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="needs_confirmation",
            response_text=prompt,
            language=lang,
            transcript=transcript,
            stt_confidence=stt_confidence,
            intent=intent.value if intent else None,
            options=options,
            proposed_new_user_name=proposed_name,
        )

    async def _complete_add_user_and_execute(
        self,
        *,
        session: _PendingSession,
        name: str,
        phone_number: str | None,
    ) -> TurnOutcomeDTO:
        lang = session.language
        thread_id = session.thread_id
        self._clear_session(thread_id)

        try:
            user = await asyncio.to_thread(
                self.db.create_user,
                name=name,
                phone_number=phone_number,
            )
            created_banner = render_user_created(user.name, user.phone_number, lang)
        except DuplicatePhoneError:
            existing = await asyncio.to_thread(self.db.get_user_by_phone, phone_number or "")
            if existing is None:
                return TurnOutcomeDTO(
                    thread_id=thread_id,
                    status="error",
                    response_text=render_error("db", "duplicate phone number", lang),
                    language=lang,
                    intent=session.intent.value if session.intent else None,
                )
            user = existing
            created_banner = (
                f"Found existing customer {user.name} with phone {user.phone_number}."
                if lang == ResponseLanguage.EN
                else f"Is phone number ({user.phone_number}) se customer {user.name} pehle se maujood hain."
            )

        intent = session.intent
        entities = session.entities or ExtractedEntities(user_query=user.name)

        # If the original intent was standalone fuzzy_match or missing a required amount, stop after creation.
        if intent is None or intent in {Intent.UNKNOWN, Intent.FUZZY_MATCH}:
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="completed",
                response_text=created_banner,
                language=lang,
                intent=intent.value if intent else None,
                data={"created_user": user.to_dict()},
            )

        if intent in {Intent.ADD_LOAN, Intent.REMOVE_LOAN} and (
            entities.amount is None or entities.amount <= 0
        ):
            extra = (
                "Please mention the amount if you'd like to record a transaction."
                if lang == ResponseLanguage.EN
                else "Transaction record karne ke liye kripya amount batayein."
            )
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="completed",
                response_text=f"{created_banner}\n{extra}",
                language=lang,
                intent=intent.value,
                data={"created_user": user.to_dict()},
            )

        # Execute the original deferred intent directly on the newly created user
        token = current_turn_language.set(lang)
        rem_token = current_reminder_language.set(self._resolve_reminder_language(lang))
        tid_token = current_thread_id.set(thread_id)
        try:
            tool_data = await asyncio.to_thread(
                execute_direct_intent,
                self.tools,
                intent=intent,
                user_id=user.id,
                entities=entities,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception(
                "Deferred intent execution failed after creating user [thread=%s user_id=%s intent=%s]",
                thread_id,
                user.id,
                intent.value,
            )
            return TurnOutcomeDTO(
                thread_id=thread_id,
                status="error",
                response_text=f"{created_banner}\n{render_error('tool', str(exc), lang)}",
                language=lang,
                intent=intent.value,
                data={"created_user": user.to_dict()},
            )
        finally:
            current_thread_id.reset(tid_token)
            current_reminder_language.reset(rem_token)
            current_turn_language.reset(token)

        outcome_text = render_tool_outcome(
            intent,
            tool_data,
            entities=entities,
            user_name=user.name,
            lang=lang,
            currency_symbol=self.settings.currency_symbol,
        )
        return TurnOutcomeDTO(
            thread_id=thread_id,
            status="completed",
            response_text=f"{created_banner}\n{outcome_text}",
            language=lang,
            intent=intent.value,
            data={"created_user": user.to_dict(), "result": tool_data},
        )

    async def _find_contact_suggestions(
        self,
        query: str,
        *,
        limit: int = 2,
    ) -> list[WhatsAppContact]:
        if self.whatsapp is None or not self.whatsapp.is_running:
            return []
        try:
            matches = await self.whatsapp.search_contacts(query, limit=limit)
        except Exception as exc:  # noqa: BLE001 - best-effort helper
            logger.debug("WhatsApp contact search failed for %r: %s", query, exc)
            return []

        # Filter out contacts whose phone number is already registered in our ledger
        filtered: list[WhatsAppContact] = []
        for contact in matches:
            if contact.phone_number:
                try:
                    existing = self.db.get_user_by_phone(contact.phone_number)
                except ValueError:
                    existing = None
                if existing is not None:
                    continue
            filtered.append(contact)
        return filtered[:limit]

    async def _close_agent_interrupt_if_needed(self, session: _PendingSession) -> None:
        if not session.has_agent_interrupt:
            return
        try:
            await asyncio.to_thread(
                self.runner.resume_turn,
                thread_id=session.thread_id,
                decision=ConfirmationDecision(approved=False),
            )
        except Exception as exc:  # noqa: BLE001 - best-effort checkpoint cleanup
            logger.debug(
                "Could not close interrupted agent thread %s: %s", session.thread_id, exc
            )
        finally:
            session.has_agent_interrupt = False

    def _clear_session(self, thread_id: str) -> None:
        self._pending_sessions.pop(thread_id, None)
        if self._active_phone_thread_id == thread_id:
            self._active_phone_thread_id = self._find_awaiting_phone_thread()

    def _find_awaiting_phone_thread(self) -> str | None:
        if (
            self._active_phone_thread_id
            and self._active_phone_thread_id in self._pending_sessions
            and self._pending_sessions[self._active_phone_thread_id].kind == "awaiting_phone"
        ):
            return self._active_phone_thread_id
        for tid, session in reversed(list(self._pending_sessions.items())):
            if session.kind == "awaiting_phone":
                return tid
        return None

    async def _dispatch_outcome_to_whatsapp(
        self,
        outcome: TurnOutcomeDTO,
        *,
        quoted_message_id: str | None = None,
    ) -> None:
        if self.whatsapp is None or not self.whatsapp.is_running:
            return

        if outcome.status == "needs_confirmation" and outcome.options:
            wa_options = [
                ConfirmOption(id=opt.id, label=opt.label, cancels=opt.cancels)
                for opt in outcome.options
            ]
            try:
                pending = await self.whatsapp.request_confirmation(
                    prompt=outcome.response_text,
                    options=wa_options,
                    thread_id=outcome.thread_id,
                    quoted_message_id=quoted_message_id,
                )
                await self._record_thread_message(outcome.thread_id, pending.message_id)
            except Exception:
                logger.exception(
                    "Failed sending WhatsApp confirmation [thread=%s stage=whatsapp]",
                    outcome.thread_id,
                )
            return

        sent = await self._safe_send_to_self(
            outcome.response_text,
            quoted_message_id=quoted_message_id,
        )
        if sent is not None:
            await self._record_thread_message(outcome.thread_id, sent.message_id)

    async def _safe_send_to_self(
        self,
        text: str,
        *,
        quoted_message_id: str | None = None,
    ) -> SentMessage | None:
        if self.whatsapp is None or not self.whatsapp.is_running:
            return None
        try:
            return await self.whatsapp.send_to_self(text, quoted_message_id=quoted_message_id)
        except Exception:
            logger.exception("Failed sending WhatsApp self-chat message [stage=whatsapp]")
            return None


def is_audio_path_allowed(path: Path) -> bool:
    """Validate that a referenced audio file exists on disk and is a regular file."""
    return path.is_file()
