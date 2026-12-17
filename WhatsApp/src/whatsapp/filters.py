"""Pure message-filtering helpers for identifying WhatsApp voice notes to self."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from collections.abc import Set as AbstractSet
from typing import Any

_NON_DIRECT_SUFFIXES = ("@g.us", "@broadcast", "@newsletter")
_DIGITS_ONLY_RE = re.compile(r"^\+?\d{6,20}$")


def normalize_jid(value: Any) -> str | None:
    """Normalize a WhatsApp JID/WID string or serialized dict to canonical form.

    Strips multi-device suffixes (e.g. ``919876543210:12@c.us`` -> ``919876543210@c.us``)
    and converts bare phone numbers (``919876543210``) to ``919876543210@c.us``.
    """
    raw: str | None = None
    if isinstance(value, str):
        raw = value.strip()
    elif isinstance(value, Mapping):
        serialized = value.get("_serialized")
        if isinstance(serialized, str) and serialized.strip():
            raw = serialized.strip()
        else:
            user = value.get("user")
            server = value.get("server")
            if isinstance(user, str) and isinstance(server, str) and user.strip() and server.strip():
                raw = f"{user.strip()}@{server.strip()}"
            else:
                for nested_key in ("wid", "id"):
                    nested = value.get(nested_key)
                    if nested is not None and nested is not value:
                        candidate = normalize_jid(nested)
                        if candidate:
                            return candidate

    if not raw:
        return None

    if "@" not in raw:
        cleaned = raw.lstrip("+")
        if _DIGITS_ONLY_RE.match(raw):
            return f"{cleaned}@c.us"
        return raw.lower()

    user_part, _, domain_part = raw.partition("@")
    user_part = user_part.strip()
    domain_part = domain_part.strip().lower()
    if not user_part or not domain_part:
        return None

    if ":" in user_part:
        user_part = user_part.split(":", 1)[0]

    return f"{user_part}@{domain_part}"


def extract_message_id(message: Mapping[str, Any]) -> str | None:
    """Extract the serialized message ID string from a WPP_Whatsapp message dict."""
    raw_id = message.get("id")
    if isinstance(raw_id, str) and raw_id.strip():
        return raw_id.strip()
    if isinstance(raw_id, Mapping):
        serialized = raw_id.get("_serialized")
        if isinstance(serialized, str) and serialized.strip():
            return serialized.strip()
    return None


def extract_quoted_message_id(message: Mapping[str, Any]) -> str | None:
    """Extract the quoted (replied-to) message ID or stanza token from a WPP_Whatsapp message."""
    raw_quoted = message.get("quotedMsgId")
    if isinstance(raw_quoted, str) and raw_quoted.strip():
        return raw_quoted.strip()
    if isinstance(raw_quoted, Mapping):
        serialized = raw_quoted.get("_serialized")
        if isinstance(serialized, str) and serialized.strip():
            return serialized.strip()
        nested = extract_message_id(raw_quoted)
        if nested:
            return nested

    quoted_msg = message.get("quotedMsg")
    if isinstance(quoted_msg, Mapping):
        nested = extract_message_id(quoted_msg)
        if nested:
            return nested

    for key in ("quotedStanzaID", "quotedStanzaId"):
        stanza = message.get(key)
        if isinstance(stanza, str) and stanza.strip():
            return stanza.strip()

    data_block = message.get("_data")
    if isinstance(data_block, Mapping):
        for key in ("quotedMsgId", "quotedStanzaID", "quotedStanzaId"):
            val = data_block.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
            if isinstance(val, Mapping):
                serialized = val.get("_serialized")
                if isinstance(serialized, str) and serialized.strip():
                    return serialized.strip()

    return None


def extract_self_ids(
    *,
    wid: Any = None,
    host_device: Any = None,
    pn_lid_entry: Any = None,
    configured: Iterable[str] = (),
) -> frozenset[str]:
    """Collect all canonical JIDs (``@c.us`` and ``@lid``) belonging to the logged-in account."""
    found: set[str] = set()

    def _add(candidate: Any) -> None:
        jid = normalize_jid(candidate)
        if jid and "@" in jid and not jid.endswith(_NON_DIRECT_SUFFIXES):
            found.add(jid)

    _add(wid)

    if isinstance(host_device, Mapping):
        for key in ("id", "wid", "lid", "me", "phone"):
            if key in host_device:
                _add(host_device[key])
    else:
        _add(host_device)

    if isinstance(pn_lid_entry, Mapping):
        for key in ("lid", "phoneNumber", "pn", "wid", "id"):
            if key in pn_lid_entry:
                _add(pn_lid_entry[key])

    for item in configured:
        _add(item)

    return frozenset(found)


def _is_from_me(message: Mapping[str, Any]) -> bool:
    for key in ("fromMe", "isSentByMe"):
        val = message.get(key)
        if isinstance(val, bool):
            return val
    raw_id = message.get("id")
    if isinstance(raw_id, Mapping) and isinstance(raw_id.get("fromMe"), bool):
        return raw_id["fromMe"]
    msg_id = extract_message_id(message)
    return bool(msg_id and msg_id.startswith("true_"))


def is_voice_note(
    message: Mapping[str, Any],
    *,
    include_audio_files: bool = False,
) -> bool:
    """Return True if *message* is a WhatsApp voice note (``ptt``) or optionally an audio file."""
    if not isinstance(message, Mapping):
        return False

    msg_type = message.get("type")
    normalized_type = msg_type.strip().lower() if isinstance(msg_type, str) else ""

    accepted = {"ptt", "audio"} if include_audio_files else {"ptt"}
    if normalized_type in accepted:
        return True

    if include_audio_files and not normalized_type:
        mimetype = message.get("mimetype")
        if isinstance(mimetype, str) and mimetype.strip().lower().startswith("audio/"):
            return True

    return False


def is_self_message(
    message: Mapping[str, Any],
    *,
    self_ids: AbstractSet[str] = frozenset(),
) -> bool:
    """Return True iff *message* was sent by the logged-in user to their own self-chat."""
    if not isinstance(message, Mapping):
        return False

    if (
        message.get("isGroupMsg") is True
        or message.get("isNotification") is True
        or message.get("isStatusV3") is True
        or message.get("isBroadcast") is True
    ):
        return False

    if not _is_from_me(message):
        return False

    from_id = normalize_jid(message.get("from"))
    to_id = normalize_jid(message.get("to"))
    chat_id = normalize_jid(message.get("chatId"))

    for candidate in (from_id, to_id, chat_id):
        if candidate and candidate.endswith(_NON_DIRECT_SUFFIXES):
            return False

    targets = [jid for jid in (to_id, chat_id) if jid]
    if not targets:
        return False

    normalized_self = frozenset(
        jid for item in self_ids if (jid := normalize_jid(item)) is not None
    )

    if normalized_self:
        # Reject immediately if any @c.us target belongs to a different phone number.
        for target in targets:
            if target.endswith("@c.us") and target not in normalized_self:
                return False

        if any(target in normalized_self for target in targets):
            return True

        # Fallback when LID mapping wasn't resolved: identical @lid sender & recipient.
        return bool(from_id and to_id and from_id == to_id)

    # No self_ids supplied: require sender and destination to match directly.
    if from_id is None:
        return False
    if to_id is not None:
        return from_id == to_id
    return from_id == chat_id


def is_self_voice_note(
    message: Mapping[str, Any],
    *,
    self_ids: AbstractSet[str] = frozenset(),
    include_audio_files: bool = False,
) -> bool:
    """Return True iff *message* is a voice note sent to self."""
    return is_self_message(message, self_ids=self_ids) and is_voice_note(
        message, include_audio_files=include_audio_files
    )
