"""Unit tests for predefined English & Hinglish prompt/response generation."""

from __future__ import annotations

from agent import (
    ConfirmationRequest,
    ExtractedEntities,
    Intent,
    SensitivityLevel,
    UserMatch,
)
from stt import Language, OutputStyle

from api.config import LanguagePreference, ResponseLanguage
from api.messages import (
    format_amount,
    render_add_user_offer_prompt,
    render_confirmation_prompt,
    render_customer_reminder,
    render_tool_outcome,
    resolve_response_language,
)


def test_resolve_response_language_auto_and_manual_override() -> None:
    assert (
        resolve_response_language(
            LanguagePreference.AUTO, output_style=OutputStyle.PURE_ENGLISH
        )
        == ResponseLanguage.EN
    )
    assert (
        resolve_response_language(
            LanguagePreference.AUTO, output_style=OutputStyle.HINGLISH
        )
        == ResponseLanguage.HINGLISH
    )
    assert (
        resolve_response_language(
            LanguagePreference.AUTO, detected_language=Language.HINDI
        )
        == ResponseLanguage.HINGLISH
    )
    # Manual override wins over spoken language
    assert (
        resolve_response_language(
            LanguagePreference.EN, output_style=OutputStyle.HINGLISH
        )
        == ResponseLanguage.EN
    )
    assert (
        resolve_response_language(
            LanguagePreference.HINGLISH, output_style=OutputStyle.PURE_ENGLISH
        )
        == ResponseLanguage.HINGLISH
    )
    # Text-only classification fallback
    assert (
        resolve_response_language(
            LanguagePreference.AUTO, transcript="Add 500 rupees to Ramesh's tab"
        )
        == ResponseLanguage.EN
    )
    assert (
        resolve_response_language(
            LanguagePreference.AUTO, transcript="Ramesh ke khate mein 500 udhaar likh do"
        )
        == ResponseLanguage.HINGLISH
    )


def test_confirmation_prompts_bilingual() -> None:
    req = ConfirmationRequest(
        prompt="fallback",
        intent=Intent.ADD_LOAN,
        sensitivity=SensitivityLevel.MEDIUM,
        reasons=["low_stt_confidence"],
        resolved_user=UserMatch(user_id="u1", display_name="Ramesh", similarity=0.98),
        entities=ExtractedEntities(user_query="Ramesh", amount=500.0, reason="ration"),
    )
    en_prompt = render_confirmation_prompt(req, ResponseLanguage.EN)
    hi_prompt = render_confirmation_prompt(req, ResponseLanguage.HINGLISH)

    assert "Please confirm:" in en_prompt
    assert "₹500" in en_prompt
    assert "Ramesh" in en_prompt

    assert "Confirm karein:" in hi_prompt
    assert "udhaar" in hi_prompt
    assert "₹500" in hi_prompt


def test_tool_outcome_and_customer_reminder_bilingual() -> None:
    assert format_amount(500.0) == "₹500"
    assert format_amount(500.5) == "₹500.50"

    loan_data = {"name": "Ramesh", "amount": 500.0, "new_balance": 1200.0, "reason": "ration"}
    assert "Added ₹500 loan to Ramesh" in render_tool_outcome(
        Intent.ADD_LOAN,
        loan_data,
        entities=ExtractedEntities(user_query="Ramesh", amount=500.0),
        user_name="Ramesh",
        lang=ResponseLanguage.EN,
    )
    assert "udhaar add ho gaya" in render_tool_outcome(
        Intent.ADD_LOAN,
        loan_data,
        entities=ExtractedEntities(user_query="Ramesh", amount=500.0),
        user_name="Ramesh",
        lang=ResponseLanguage.HINGLISH,
    )

    rem_en = render_customer_reminder("Ramesh", 750.0, ResponseLanguage.EN)
    rem_hi = render_customer_reminder("Ramesh", 750.0, ResponseLanguage.HINGLISH)
    assert "Hello Ramesh" in rem_en and "₹750" in rem_en
    assert "Namaste Ramesh" in rem_hi and "₹750" in rem_hi

    offer_en = render_add_user_offer_prompt(
        "Vikram", Intent.ADD_LOAN, ExtractedEntities(user_query="Vikram", amount=300), ResponseLanguage.EN
    )
    offer_hi = render_add_user_offer_prompt(
        "Vikram",
        Intent.ADD_LOAN,
        ExtractedEntities(user_query="Vikram", amount=300),
        ResponseLanguage.HINGLISH,
    )
    assert "No customer found matching 'Vikram'" in offer_en
    assert "koi customer nahi mila" in offer_hi
