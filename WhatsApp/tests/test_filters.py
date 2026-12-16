"""Tests for self-chat and voice-note message filtering."""

from __future__ import annotations

from whatsapp.filters import (
    extract_self_ids,
    is_self_message,
    is_self_voice_note,
    is_voice_note,
    normalize_jid,
)


def test_normalize_jid_variants() -> None:
    assert normalize_jid("919876543210@c.us") == "919876543210@c.us"
    assert normalize_jid("919876543210:14@c.us") == "919876543210@c.us"
    assert normalize_jid("1234567890:0@LID") == "1234567890@lid"
    assert normalize_jid({"_serialized": "919876543210:2@c.us"}) == "919876543210@c.us"
    assert normalize_jid({"user": "919876543210", "server": "c.us"}) == "919876543210@c.us"
    assert normalize_jid("+919876543210") == "919876543210@c.us"
    assert normalize_jid("") is None
    assert normalize_jid(None) is None


def test_extract_self_ids_collects_pn_and_lid() -> None:
    ids = extract_self_ids(
        wid="919876543210:3@c.us",
        host_device={"wid": {"_serialized": "919876543210@c.us"}, "lid": "555666777@lid"},
        pn_lid_entry={"id": "1", "phoneNumber": "919876543210@c.us", "lid": "555666777@lid"},
        configured=["919876543210"],
    )
    assert ids == frozenset({"919876543210@c.us", "555666777@lid"})


def test_self_voice_note_standard_c_us() -> None:
    msg = {
        "id": "true_919876543210@c.us_3EB01234",
        "from": "919876543210@c.us",
        "to": "919876543210@c.us",
        "chatId": "919876543210@c.us",
        "fromMe": True,
        "type": "ptt",
        "mimetype": "audio/ogg; codecs=opus",
        "isGroupMsg": False,
    }
    assert is_self_voice_note(msg, self_ids={"919876543210@c.us"}) is True
    # Also works without pre-resolved self_ids when from == to
    assert is_self_voice_note(msg) is True


def test_self_voice_note_across_pn_and_lid() -> None:
    msg = {
        "id": "true_555666777@lid_3EB09999",
        "from": "919876543210:12@c.us",
        "to": "555666777@lid",
        "chatId": "555666777@lid",
        "fromMe": True,
        "type": "ptt",
        "isGroupMsg": False,
    }
    assert is_self_voice_note(msg, self_ids={"919876543210@c.us", "555666777@lid"}) is True


def test_rejects_incoming_voice_note_from_other_person() -> None:
    msg = {
        "id": "false_911111111111@c.us_3EB05555",
        "from": "911111111111@c.us",
        "to": "919876543210@c.us",
        "chatId": "911111111111@c.us",
        "fromMe": False,
        "type": "ptt",
        "isGroupMsg": False,
    }
    assert is_self_message(msg, self_ids={"919876543210@c.us"}) is False
    assert is_self_voice_note(msg, self_ids={"919876543210@c.us"}) is False


def test_rejects_outgoing_voice_note_to_friend() -> None:
    msg = {
        "id": "true_911111111111@c.us_3EB06666",
        "from": "919876543210@c.us",
        "to": "911111111111@c.us",
        "chatId": "911111111111@c.us",
        "fromMe": True,
        "type": "ptt",
        "isGroupMsg": False,
    }
    assert is_self_message(msg, self_ids={"919876543210@c.us"}) is False
    assert is_self_message(msg) is False


def test_rejects_group_status_and_notification_messages() -> None:
    self_ids = {"919876543210@c.us"}
    group_msg = {
        "id": "true_123456@g.us_ABC",
        "from": "919876543210@c.us",
        "to": "123456@g.us",
        "chatId": "123456@g.us",
        "fromMe": True,
        "type": "ptt",
        "isGroupMsg": True,
    }
    status_msg = {
        "id": "true_status@broadcast_ABC",
        "from": "919876543210@c.us",
        "to": "status@broadcast",
        "chatId": "status@broadcast",
        "fromMe": True,
        "type": "ptt",
        "isStatusV3": True,
    }
    notification_msg = {
        "id": "true_919876543210@c.us_NOTIF",
        "from": "919876543210@c.us",
        "to": "919876543210@c.us",
        "fromMe": True,
        "type": "ptt",
        "isNotification": True,
    }
    assert is_self_voice_note(group_msg, self_ids=self_ids) is False
    assert is_self_voice_note(status_msg, self_ids=self_ids) is False
    assert is_self_voice_note(notification_msg, self_ids=self_ids) is False


def test_voice_note_type_vs_audio_attachment() -> None:
    ptt_msg = {"type": "ptt", "mimetype": "audio/ogg; codecs=opus"}
    audio_msg = {"type": "audio", "mimetype": "audio/mpeg"}
    text_msg = {"type": "chat", "body": "hello"}

    assert is_voice_note(ptt_msg, include_audio_files=False) is True
    assert is_voice_note(audio_msg, include_audio_files=False) is False
    assert is_voice_note(audio_msg, include_audio_files=True) is True
    assert is_voice_note(text_msg, include_audio_files=True) is False
