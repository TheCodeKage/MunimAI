"""HTTP route integration tests for the MunimAI FastAPI app."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from stt import Language
from whatsapp import WhatsAppContact

from api.database import LedgerDatabase
from api.main import create_app

from conftest import (
    FakeExtractor,
    FakeSTTProvider,
    FakeWhatsAppClient,
    default_rule_extractor,
    make_test_settings,
)


def _make_client(
    tmp_path: Path,
    *,
    contacts: list[WhatsAppContact] | None = None,
) -> tuple[TestClient, FakeWhatsAppClient]:
    settings = make_test_settings(tmp_path, whatsapp_enabled=False)
    db = LedgerDatabase(settings.database.path)
    wa = FakeWhatsAppClient(contacts=contacts or [])
    app = create_app(
        settings=settings,
        db=db,
        stt_provider=FakeSTTProvider(
            text="Ramesh add 250 loan",
            confidence=0.95,
            language=Language.ENGLISH,
        ),
        extractor=FakeExtractor(default_rule_extractor),
        whatsapp_client=wa,
    )
    return TestClient(app), wa


def test_health_language_and_user_transaction_crud(tmp_path: Path) -> None:
    client, _ = _make_client(tmp_path)
    with client:
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert body["language_preference"] == "auto"

        # Update language preference
        lang_resp = client.patch("/api/v1/settings/language", json={"language": "en"})
        assert lang_resp.status_code == 200
        assert lang_resp.json()["language"] == "en"

        # Create customer
        u_resp = client.post(
            "/api/v1/users",
            json={"name": "Ramesh", "phone_number": "+919876543210"},
        )
        assert u_resp.status_code == 201
        user_id = u_resp.json()["user_id"]

        # Duplicate phone -> 409
        dup_resp = client.post(
            "/api/v1/users",
            json={"name": "Other", "phone_number": "+919876543210"},
        )
        assert dup_resp.status_code == 409

        # Add loan & repayment
        loan_resp = client.post(
            "/api/v1/transactions/loan",
            json={"user_id": user_id, "amount": 500, "reason": "sugar"},
        )
        assert loan_resp.status_code == 201
        assert loan_resp.json()["user"]["balance"] == 500.0

        rep_resp = client.post(
            "/api/v1/transactions/repayment",
            json={"user_id": user_id, "amount": 200, "reason": "upi"},
        )
        assert rep_resp.status_code == 201
        assert rep_resp.json()["user"]["balance"] == 300.0

        # Search & records
        search = client.get("/api/v1/users/search", params={"q": "ramsh"})
        assert search.status_code == 200
        assert search.json()[0]["user_id"] == user_id

        recs = client.get(f"/api/v1/users/{user_id}/records")
        assert recs.status_code == 200
        assert recs.json()["count"] == 2


def test_whatsapp_contact_import_and_voice_upload_and_add_user_http_flow(tmp_path: Path) -> None:
    contacts = [
        WhatsAppContact(
            contact_id="919111122222@c.us",
            name="Amit Patel",
            phone_number="+919111122222",
            is_my_contact=True,
        ),
        WhatsAppContact(
            contact_id="919333344444@c.us",
            name="Unsaved Stranger",
            phone_number="+919333344444",
            is_my_contact=False,
        ),
    ]
    client, _ = _make_client(tmp_path, contacts=contacts)
    with client:
        # List & import WhatsApp contacts
        listed = client.get("/api/v1/users/whatsapp-contacts", params={"q": "amit"})
        assert listed.status_code == 200
        assert listed.json()[0]["name"] == "Amit Patel"

        imp = client.post("/api/v1/users/import-contacts", json={"only_my_contacts": True})
        assert imp.status_code == 200
        assert len(imp.json()["imported"]) == 1
        assert imp.json()["imported"][0]["name"] == "Amit Patel"

        # Upload voice note for unknown "Ramesh" -> triggers Add-New-User confirmation
        upload = client.post(
            "/api/v1/voice-notes/upload",
            files={"audio": ("note.ogg", b"OggS" + b"\x00" * 40, "audio/ogg")},
            data={"thread_id": "http-thread-1"},
        )
        assert upload.status_code == 200
        payload = upload.json()
        assert payload["status"] == "needs_confirmation"
        assert payload["proposed_new_user_name"] == "Ramesh"

        pending = client.get("/api/v1/sessions/pending")
        assert pending.status_code == 200
        assert len(pending.json()) == 1

        # Confirm Add-New-User with direct phone number over HTTP
        confirm = client.post(
            "/api/v1/confirmations/http-thread-1",
            json={
                "approved": True,
                "selected_option_id": "add_new_user",
                "phone_number": "+919876500000",
            },
        )
        assert confirm.status_code == 200
        done = confirm.json()
        assert done["status"] == "completed"
        assert "Added new customer Ramesh" in done["response_text"]
        assert "₹250" in done["response_text"]

        # Request undo via HTTP -> requires confirmation -> confirm -> hard-deletes ₹250 while keeping Ramesh
        undo_req = client.post("/api/v1/threads/http-thread-1/undo")
        assert undo_req.status_code == 200
        undo_body = undo_req.json()
        assert undo_body["status"] == "needs_confirmation"
        undo_tid = undo_body["thread_id"]

        undo_confirm = client.post(
            f"/api/v1/confirmations/{undo_tid}",
            json={"approved": True, "selected_option_id": "confirm"},
        )
        assert undo_confirm.status_code == 200
        assert undo_confirm.json()["status"] == "completed"
        assert "Undo" in undo_confirm.json()["response_text"]
        assert "₹250" in undo_confirm.json()["response_text"]

        users_after = client.get("/api/v1/users").json()["users"]
        ramesh = next(u for u in users_after if u["name"] == "Ramesh")
        assert ramesh["balance"] == 0.0
        recs_after = client.get(f"/api/v1/users/{ramesh['user_id']}/records").json()
        assert recs_after["count"] == 0
