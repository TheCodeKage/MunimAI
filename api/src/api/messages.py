"""Predefined bilingual (English / Hinglish) prompts, confirmations, and final responses."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

from agent import (
    ConfirmationRequest,
    ExtractedEntities,
    Intent,
    SessionStatus,
    TurnResponse,
)
from stt import Language, OutputStyle, classify_language_and_style

from api.config import LanguagePreference, ResponseLanguage


def resolve_response_language(
    preference: LanguagePreference,
    *,
    output_style: OutputStyle | None = None,
    detected_language: Language | None = None,
    transcript: str | None = None,
) -> ResponseLanguage:
    """Determine concrete response language (English vs Hinglish).

    Respects manual user override when ``preference`` is ``en`` or ``hinglish``;
    otherwise matches the spoken/typed language (English -> ``en``, else ``hinglish``).
    """
    if preference == LanguagePreference.EN:
        return ResponseLanguage.EN
    if preference == LanguagePreference.HINGLISH:
        return ResponseLanguage.HINGLISH

    if output_style is not None:
        return (
            ResponseLanguage.EN
            if output_style == OutputStyle.PURE_ENGLISH
            else ResponseLanguage.HINGLISH
        )
    if detected_language is not None and detected_language != Language.UNKNOWN:
        return (
            ResponseLanguage.EN
            if detected_language == Language.ENGLISH
            else ResponseLanguage.HINGLISH
        )
    if transcript and transcript.strip():
        _, style = classify_language_and_style(
            raw_text=transcript,
            roman_text=transcript,
            provider_language=None,
        )
        return (
            ResponseLanguage.EN
            if style == OutputStyle.PURE_ENGLISH
            else ResponseLanguage.HINGLISH
        )
    return ResponseLanguage.HINGLISH


def format_amount(amount: float, currency_symbol: str = "₹") -> str:
    """Format a monetary amount cleanly (e.g. ``₹500`` or ``₹500.50``)."""
    rounded = round(float(amount), 2)
    if rounded.is_integer():
        return f"{currency_symbol}{int(rounded):,}"
    return f"{currency_symbol}{rounded:,.2f}"


def format_datetime(value: datetime | str | None) -> str:
    """Format a datetime or ISO string concisely for WhatsApp messages."""
    if value is None:
        return ""
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value)
        except ValueError:
            return value
    else:
        dt = value
    return dt.strftime("%d %b %Y, %I:%M %p")


# ----------------------------------------------------------------------
# Short labels & status replies
# ----------------------------------------------------------------------


def render_confirm_label(lang: ResponseLanguage) -> str:
    return "Confirm" if lang == ResponseLanguage.EN else "Haan, Confirm"


def render_cancel_label(lang: ResponseLanguage) -> str:
    return "Cancel" if lang == ResponseLanguage.EN else "Cancel karein"


def render_undo_confirm_label(lang: ResponseLanguage) -> str:
    return "Yes, Undo" if lang == ResponseLanguage.EN else "Haan, Undo karein"


def render_confirm_import_label(lang: ResponseLanguage) -> str:
    return (
        "Confirm & Import Selected"
        if lang == ResponseLanguage.EN
        else "Haan, Chune hue import karein"
    )


def render_confirm_delete_label(lang: ResponseLanguage) -> str:
    return (
        "Confirm & Delete Selected"
        if lang == ResponseLanguage.EN
        else "Haan, Chune hue delete karein"
    )


def render_multi_select_empty_hint(lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return (
            "Please select at least one option in the poll first "
            "(or reply with option numbers like '1, 2', 'all', or 'cancel')."
        )
    return (
        "Kripya pehle poll mein kam se kam ek option chunein "
        "(ya numbers bhejein jaise '1, 2', 'all', ya 'cancel' likhein)."
    )


def render_add_user_option_label(proposed_name: str, lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return f"Add new customer '{proposed_name}'"
    return f"Naya customer add karein: '{proposed_name}'"


def render_add_contact_option_label(
    contact_name: str,
    phone_number: str | None,
    lang: ResponseLanguage,
) -> str:
    phone_part = f" ({phone_number})" if phone_number else ""
    if lang == ResponseLanguage.EN:
        return f"Add contact: {contact_name}{phone_part}"
    return f"Contact se add karein: {contact_name}{phone_part}"


def render_rerecord(lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return (
            "Sorry, I could not hear your voice note clearly. "
            "Please rerecord it and send it again."
        )
    return (
        "Maaf kijiye, aapka voice note saaf sunai nahi diya. "
        "Kripya dobara record karke bhejiye."
    )


def render_cancelled(lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return "Okay, cancelled. No changes were made."
    return "Theek hai, action cancel kar diya gaya hai. Koi badlav nahi hua."


def render_language_updated(preference: LanguagePreference, lang: ResponseLanguage) -> str:
    if preference == LanguagePreference.AUTO:
        if lang == ResponseLanguage.EN:
            return "Reply language set to Auto (matches your spoken language: English or Hinglish)."
        return "Reply language Auto par set ho gayi hai (jawab aapki boli hui bhasha mein aayega: English ya Hinglish)."
    if preference == LanguagePreference.EN:
        return "Reply language set to English."
    return "Reply language Hinglish par set ho gayi hai."


def render_reminder_language_updated(
    preference: LanguagePreference,
    lang: ResponseLanguage,
) -> str:
    if preference == LanguagePreference.AUTO:
        if lang == ResponseLanguage.EN:
            return "Customer reminder language set to Auto (matches your reply language)."
        return "Customer reminder language Auto par set ho gayi hai (aapke reply language ke hisaab se jayega)."
    if preference == LanguagePreference.EN:
        if lang == ResponseLanguage.EN:
            return "Customer reminder language set to English. Outgoing reminders will always be in English."
        return "Customer reminder language English par set ho gayi hai. Ab sabhi reminders English mein jayenge."
    if lang == ResponseLanguage.EN:
        return "Customer reminder language set to Hinglish. Outgoing reminders will always be in Hinglish."
    return "Customer reminder language Hinglish par set ho gayi hai. Ab sabhi reminders Hinglish mein jayenge."


def render_help_menu(lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return (
            "MunimAI Commands:\n"
            "- /help — Show this command list\n"
            "- /settings — View current language & ledger summary\n"
            "- /users — List all customers with balance & phone\n"
            "- /add <name> [phone] — Add a new customer (or pick from WhatsApp contacts)\n"
            "- /phone <name> <phone|clear> — Update or clear a customer's phone (fuzzy match)\n"
            "- /rename <old name> -> <new name> — Rename a customer (fuzzy match)\n"
            "- /delete <name> — Delete a customer with confirmation (fuzzy match)\n"
            "- /importcontacts [query] — Import saved WhatsApp contacts\n"
            "- /lang <auto|en|hinglish> — Set your reply language\n"
            "- /reminderlang <auto|en|hinglish> — Set outgoing customer reminder language\n"
            "- Reply 'undo' to any transaction message — Revert that thread's balance & ledger entry (with confirmation)"
        )
    return (
        "MunimAI Commands:\n"
        "- /help — Sabhi commands dekhein\n"
        "- /settings — Current language aur khate ka summary dekhein\n"
        "- /users — Sabhi customers ka balance aur phone dekhein\n"
        "- /add <naam> [phone] — Naya customer add karein (ya WhatsApp contact se chunein)\n"
        "- /phone <naam> <phone|clear> — Customer ka phone number update/clear karein (fuzzy match)\n"
        "- /rename <purana naam> -> <naya naam> — Customer ka naam badlein (fuzzy match)\n"
        "- /delete <naam> — Customer delete karein confirmation ke saath (fuzzy match)\n"
        "- /importcontacts [query] — Saved WhatsApp contacts import karein\n"
        "- /lang <auto|en|hinglish> — Apna reply language set karein\n"
        "- /reminderlang <auto|en|hinglish> — Customers ke reminder ka language set karein\n"
        "- Kisi bhi transaction message par swipe-reply karke 'undo' likhein — Us thread ka balance aur entry hata dein (confirmation ke saath)"
    )


def render_settings_summary(
    *,
    reply_pref: LanguagePreference,
    reminder_pref: LanguagePreference,
    user_count: int,
    total_pending: float,
    lang: ResponseLanguage,
    currency_symbol: str = "₹",
) -> str:
    pending_str = format_amount(total_pending, currency_symbol)
    if lang == ResponseLanguage.EN:
        return (
            "MunimAI Settings & Status:\n"
            f"- Reply language: {reply_pref.value}\n"
            f"- Reminder language: {reminder_pref.value}\n"
            f"- Customers: {user_count}\n"
            f"- Total pending balance: {pending_str}"
        )
    return (
        "MunimAI Settings & Status:\n"
        f"- Reply language: {reply_pref.value}\n"
        f"- Reminder language: {reminder_pref.value}\n"
        f"- Kul customers: {user_count}\n"
        f"- Kul baki balance: {pending_str}"
    )


def render_users_list(
    users: Sequence[Mapping[str, Any]],
    lang: ResponseLanguage,
    *,
    currency_symbol: str = "₹",
) -> str:
    if not users:
        return (
            "No customers in your ledger yet. Use /add <name> [phone] to add one."
            if lang == ResponseLanguage.EN
            else "Abhi khate mein koi customer nahi hai. Add karne ke liye /add <naam> [phone] likhein."
        )
    total_due = sum(float(u.get("balance", 0.0)) for u in users if float(u.get("balance", 0.0)) > 0)
    header = (
        f"Customers ({len(users)}, Total Pending: {format_amount(total_due, currency_symbol)}):"
        if lang == ResponseLanguage.EN
        else f"Customers ({len(users)}, Kul Baki: {format_amount(total_due, currency_symbol)}):"
    )
    lines = [header]
    for u in users:
        name = str(u.get("name", "Unknown"))
        bal_str = _format_balance_status(float(u.get("balance", 0.0)), lang, currency_symbol)
        phone = u.get("phone_number")
        phone_part = f" | {phone}" if phone else ""
        lines.append(f"- {name}: {bal_str}{phone_part}")
    return "\n".join(lines)


def render_no_customer_match(query: str, lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return f"No customer found matching '{query}'."
    return f"'{query}' se milta hua koi customer nahi mila."


def render_phone_updated(
    name: str,
    phone_number: str | None,
    lang: ResponseLanguage,
) -> str:
    if phone_number:
        if lang == ResponseLanguage.EN:
            return f"Updated {name}'s phone number to {phone_number}."
        return f"{name} ka phone number {phone_number} par update ho gaya hai."
    if lang == ResponseLanguage.EN:
        return f"Cleared {name}'s phone number."
    return f"{name} ka phone number hata diya gaya hai."


def render_user_renamed(old_name: str, new_name: str, lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return f"Renamed customer '{old_name}' to '{new_name}'."
    return f"Customer '{old_name}' ka naam badalkar '{new_name}' kar diya gaya hai."


def render_user_deleted(name: str, lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return f"Deleted customer '{name}' and their transaction history."
    return f"Customer '{name}' aur unka poora hisaab delete kar diya gaya hai."


def render_users_deleted(names: Sequence[str], lang: ResponseLanguage) -> str:
    if len(names) == 1:
        return render_user_deleted(names[0], lang)
    joined = ", ".join(names)
    if lang == ResponseLanguage.EN:
        return f"Deleted {len(names)} customers and their transaction histories: {joined}."
    return f"{len(names)} customers aur unka poora hisaab delete kar diya gaya hai: {joined}."


def render_delete_confirm_prompt(
    candidates: Sequence[Any],
    lang: ResponseLanguage,
    *,
    currency_symbol: str = "₹",
    total_matches: int | None = None,
) -> str:
    if len(candidates) == 1:
        cand = candidates[0]
        bal = float((cand.metadata or {}).get("balance") or 0.0)
        bal_str = _format_balance_status(bal, lang, currency_symbol)
        if lang == ResponseLanguage.EN:
            return (
                f"Confirm delete: Permanently delete '{cand.display_name}' "
                f"(balance: {bal_str}) and all their transactions?"
            )
        return (
            f"Delete confirm karein: Kya '{cand.display_name}' (balance: {bal_str}) "
            "aur unke sabhi transactions hamesha ke liye delete karein?"
        )
    cap_en = (
        f" (showing top {len(candidates)} of {total_matches})"
        if total_matches is not None and total_matches > len(candidates)
        else ""
    )
    cap_hi = (
        f" (top {len(candidates)} of {total_matches} dikhaye gaye hain)"
        if total_matches is not None and total_matches > len(candidates)
        else ""
    )
    if lang == ResponseLanguage.EN:
        return (
            f"Multiple customers matched{cap_en}. Select the ones to permanently delete, "
            f"then tap '{render_confirm_delete_label(lang)}' (or reply 'confirm' / 'done'):"
        )
    return (
        f"Kai customers mile hain{cap_hi}. Jinhe hamesha ke liye delete karna hai unhe chunein, "
        f"phir '{render_confirm_delete_label(lang)}' par tap karein (ya 'confirm' / 'done' bhejein):"
    )


def render_disambiguate_command_prompt(
    action: str,
    query: str,
    detail: str,
    lang: ResponseLanguage,
) -> str:
    if action == "update_phone":
        if lang == ResponseLanguage.EN:
            return f"Multiple/uncertain matches for '{query}'. Which customer's phone should be set to {detail}?"
        return f"'{query}' ke liye sahi customer chunein jinka phone {detail} set karna hai:"
    if action == "rename_user":
        if lang == ResponseLanguage.EN:
            return f"Multiple/uncertain matches for '{query}'. Which customer should be renamed to '{detail}'?"
        return f"'{query}' ke liye sahi customer chunein jinka naam '{detail}' karna hai:"
    if lang == ResponseLanguage.EN:
        return f"Select the customer matching '{query}':"
    return f"'{query}' ke liye customer chunein:"


def render_no_contact_match(query: str, lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return f"No WhatsApp contacts found matching '{query}'."
    return f"'{query}' se milta hua koi WhatsApp contact nahi mila."


def render_import_contacts_confirm_prompt(
    query: str,
    *,
    total_matches: int,
    shown_count: int,
    lang: ResponseLanguage,
) -> str:
    cap_en = f" (showing top {shown_count} of {total_matches})" if total_matches > shown_count else ""
    cap_hi = (
        f" (top {shown_count} of {total_matches} dikhaye gaye hain)"
        if total_matches > shown_count
        else ""
    )
    if lang == ResponseLanguage.EN:
        return (
            f"Multiple WhatsApp contacts matched '{query}'{cap_en}. "
            f"Select the ones to import, then tap '{render_confirm_import_label(lang)}' "
            "(or reply 'confirm' / 'done'):"
        )
    return (
        f"'{query}' se kai WhatsApp contacts mile hain{cap_hi}. "
        f"Jinhe import karna hai unhe chunein, phir '{render_confirm_import_label(lang)}' "
        "par tap karein (ya 'confirm' / 'done' bhejein):"
    )


def render_import_contacts_summary(
    imported_count: int,
    skipped_existing: int,
    skipped_no_phone: int,
    lang: ResponseLanguage,
    *,
    imported_names: Sequence[str] | None = None,
) -> str:
    names_suffix = ""
    if imported_names:
        joined = ", ".join(imported_names)
        names_suffix = f"\nAdded: {joined}" if lang == ResponseLanguage.EN else f"\nAdd hue: {joined}"
    if lang == ResponseLanguage.EN:
        return (
            f"WhatsApp contacts import complete: {imported_count} added, "
            f"{skipped_existing} already existed, {skipped_no_phone} skipped (no phone)."
            f"{names_suffix}"
        )
    return (
        f"WhatsApp contacts import complete: {imported_count} naye add hue, "
        f"{skipped_existing} pehle se the, {skipped_no_phone} skip hue (bina phone)."
        f"{names_suffix}"
    )


def render_undo_usage_prompt(lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return (
            "To undo a transaction, swipe right (reply directly) on any message from that thread "
            "and send 'undo'."
        )
    return (
        "Kisi transaction ko undo karne ke liye us thread ke kisi bhi message par swipe-reply "
        "karke 'undo' bhejein."
    )


def render_undo_nothing_to_undo(lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return "No undoable transaction or balance update was found for that message."
    return "Is message ke liye koi undo karne layak transaction ya balance update nahi mila."


def _format_undo_tx_summary(
    tx: Any,
    lang: ResponseLanguage,
    currency_symbol: str,
) -> str:
    delta = float(tx.amount_delta)
    amt = format_amount(abs(delta), currency_symbol)
    reason_part = f" ({tx.reason})" if getattr(tx, "reason", None) else ""
    name = getattr(tx, "user_name", None) or getattr(tx, "user_id", "Customer")
    if delta > 0:
        if lang == ResponseLanguage.EN:
            return f"{amt} loan added to {name}{reason_part}"
        return f"{name} ke khate mein add kiya gaya {amt} udhaar{reason_part}"
    if lang == ResponseLanguage.EN:
        return f"{amt} payment recorded from {name}{reason_part}"
    return f"{name} ke khate se jama kiya gaya {amt}{reason_part}"


def render_undo_confirm_prompt(
    transactions: Sequence[Any],
    lang: ResponseLanguage,
    *,
    currency_symbol: str = "₹",
) -> str:
    if len(transactions) == 1:
        summary = _format_undo_tx_summary(transactions[0], lang, currency_symbol)
        if lang == ResponseLanguage.EN:
            return (
                f"Confirm undo: Permanently remove {summary} and revert the balance?"
            )
        return (
            f"Undo confirm karein: Kya {summary} ko hamesha ke liye hata dein "
            "aur balance wapas pehle jaisa kar dein?"
        )

    lines = [
        (
            f"Confirm undo: Permanently remove these {len(transactions)} transactions and revert balances?"
            if lang == ResponseLanguage.EN
            else f"Undo confirm karein: Kya in {len(transactions)} transactions ko hamesha ke liye hata dein aur balance wapas kar dein?"
        )
    ]
    for tx in transactions:
        lines.append(f"- {_format_undo_tx_summary(tx, lang, currency_symbol)}")
    return "\n".join(lines)


def render_undo_completed(
    reverted_transactions: Sequence[Any],
    updated_users: Sequence[Any],
    lang: ResponseLanguage,
    *,
    currency_symbol: str = "₹",
) -> str:
    if len(reverted_transactions) == 1 and len(updated_users) == 1:
        summary = _format_undo_tx_summary(reverted_transactions[0], lang, currency_symbol)
        user = updated_users[0]
        bal_str = _format_balance_status(float(user.balance), lang, currency_symbol)
        if lang == ResponseLanguage.EN:
            return f"Undone: Removed {summary}. {user.name}'s balance is now {bal_str}."
        return f"Undo ho gaya: {summary} hata diya gaya hai. {user.name} ka balance ab {bal_str} hai."

    lines = [
        (
            f"Undone: Removed {len(reverted_transactions)} transaction(s)."
            if lang == ResponseLanguage.EN
            else f"Undo ho gaya: {len(reverted_transactions)} transaction(s) hata diye gaye hain."
        )
    ]
    for user in updated_users:
        bal_str = _format_balance_status(float(user.balance), lang, currency_symbol)
        if lang == ResponseLanguage.EN:
            lines.append(f"- {user.name}: {bal_str}")
        else:
            lines.append(f"- {user.name}: {bal_str}")
    return "\n".join(lines)


def render_command_usage(command: str, lang: ResponseLanguage) -> str:
    usages = {
        "add": ("Usage: /add <name> [phone]", "Use karein: /add <naam> [phone]"),
        "phone": (
            "Usage: /phone <name> <phone|clear>",
            "Use karein: /phone <naam> <phone|clear>",
        ),
        "rename": (
            "Usage: /rename <old name> -> <new name>",
            "Use karein: /rename <purana naam> -> <naya naam>",
        ),
        "delete": ("Usage: /delete <name>", "Use karein: /delete <naam>"),
    }
    en_msg, hi_msg = usages.get(
        command,
        ("Type /help to see all commands.", "Sabhi commands dekhne ke liye /help likhein."),
    )
    return en_msg if lang == ResponseLanguage.EN else hi_msg


def render_error(stage: str, detail: str | None, lang: ResponseLanguage) -> str:
    if stage == "stt":
        if lang == ResponseLanguage.EN:
            return "Sorry, I couldn't process that audio file. Please try sending the voice note again."
        return "Maaf kijiye, yeh audio process nahi ho paaya. Kripya voice note dobara bhejiye."
    if stage == "unknown_intent":
        if lang == ResponseLanguage.EN:
            return (
                "I couldn't understand that request. You can ask me to check balances, "
                "view records, add/remove a loan, search a customer, or send payment reminders."
            )
        return (
            "Yeh samajh nahi aaya. Aap mujhse balance check, hisaab/records dekhna, "
            "udhaar add/kam karna, customer dhundhna, ya reminder bhejna bol sakte hain."
        )
    if lang == ResponseLanguage.EN:
        suffix = f" ({detail})" if detail else ""
        return f"Sorry, something went wrong while processing your request{suffix}."
    suffix = f" ({detail})" if detail else ""
    return f"Maaf kijiye, request process karte samay error aa gaya{suffix}."


# ----------------------------------------------------------------------
# Confirmation prompts
# ----------------------------------------------------------------------


def render_confirmation_prompt(
    confirmation: ConfirmationRequest,
    lang: ResponseLanguage,
    *,
    currency_symbol: str = "₹",
) -> str:
    """Render a predefined English or Hinglish confirmation prompt for ``confirmation``."""
    intent = confirmation.intent
    entities = confirmation.entities
    user_label = (
        confirmation.resolved_user.display_name
        if confirmation.resolved_user is not None
        else (entities.user_query or ("the customer" if lang == ResponseLanguage.EN else "customer"))
    )
    is_disambiguating = (
        len(confirmation.candidates) > 1
        and any(r.startswith("uncertain_fuzzy_match") for r in confirmation.reasons)
    )

    if intent == Intent.ADD_LOAN:
        amt = format_amount(entities.amount or 0.0, currency_symbol)
        if lang == ResponseLanguage.EN:
            reason_part = f" for '{entities.reason}'" if entities.reason else ""
            date_part = f" on {format_datetime(entities.occurred_at)}" if entities.occurred_at else ""
            if is_disambiguating:
                return f"Which customer should I add a {amt} loan to{reason_part}{date_part}?"
            return f"Please confirm: Add a loan of {amt} to {user_label}{reason_part}{date_part}?"
        reason_part = f" ({entities.reason} ke liye)" if entities.reason else ""
        date_part = f" [{format_datetime(entities.occurred_at)}]" if entities.occurred_at else ""
        if is_disambiguating:
            return f"Kis customer ke khate mein {amt} udhaar add karna hai{reason_part}{date_part}?"
        return f"Confirm karein: Kya {user_label} ke khate mein {amt} udhaar add karein{reason_part}{date_part}?"

    if intent == Intent.REMOVE_LOAN:
        amt = format_amount(entities.amount or 0.0, currency_symbol)
        if lang == ResponseLanguage.EN:
            reason_part = f" ({entities.reason})" if entities.reason else ""
            date_part = f" on {format_datetime(entities.occurred_at)}" if entities.occurred_at else ""
            if is_disambiguating:
                return f"Which customer paid/settled {amt}{reason_part}{date_part}?"
            return f"Please confirm: Record payment/settlement of {amt} from {user_label}{reason_part}{date_part}?"
        reason_part = f" ({entities.reason})" if entities.reason else ""
        date_part = f" [{format_datetime(entities.occurred_at)}]" if entities.occurred_at else ""
        if is_disambiguating:
            return f"Kis customer ke khate se {amt} jama/kam karne hain{reason_part}{date_part}?"
        return f"Confirm karein: Kya {user_label} ke khate se {amt} jama/kam karein{reason_part}{date_part}?"

    if intent == Intent.REMIND_USER:
        if entities.target_all:
            if lang == ResponseLanguage.EN:
                overdue = (
                    f" overdue by at least {entities.min_overdue_days} days"
                    if entities.min_overdue_days is not None
                    else ""
                )
                return f"Please confirm: Send payment reminders to ALL customers with a pending balance{overdue}?"
            overdue = (
                f" (kam se kam {entities.min_overdue_days} din se pending)"
                if entities.min_overdue_days is not None
                else ""
            )
            return f"Confirm karein: Kya sabhi pending balance wale customers ko payment reminder bhejein{overdue}?"

        if lang == ResponseLanguage.EN:
            if is_disambiguating:
                return "Which customer would you like to send a payment reminder to?"
            return f"Please confirm: Send a payment reminder to {user_label}?"
        if is_disambiguating:
            return "Kis customer ko payment reminder bhejna hai?"
        return f"Confirm karein: Kya {user_label} ko payment reminder bhejein?"

    if lang == ResponseLanguage.EN:
        return f"Please confirm: Do you want to proceed with '{intent.value}'?"
    return f"Confirm karein: Kya aap '{intent.value}' action proceed karna chahte hain?"


# ----------------------------------------------------------------------
# Add-new-user onboarding prompts
# ----------------------------------------------------------------------


def render_add_user_offer_prompt(
    proposed_name: str,
    intent: Intent | None,
    entities: ExtractedEntities | None,
    lang: ResponseLanguage,
    *,
    currency_symbol: str = "₹",
) -> str:
    """Prompt shown when fuzzy match returns no candidates for ``proposed_name``."""
    action_hint = ""
    if entities and entities.amount and intent == Intent.ADD_LOAN:
        amt = format_amount(entities.amount, currency_symbol)
        action_hint = (
            f" and add a {amt} loan"
            if lang == ResponseLanguage.EN
            else f" aur unke khate mein {amt} udhaar add karein"
        )
    elif entities and entities.amount and intent == Intent.REMOVE_LOAN:
        amt = format_amount(entities.amount, currency_symbol)
        action_hint = (
            f" and record a {amt} payment"
            if lang == ResponseLanguage.EN
            else f" aur {amt} jama record karein"
        )

    if lang == ResponseLanguage.EN:
        return (
            f"No customer found matching '{proposed_name}'. "
            f"Would you like to add '{proposed_name}' as a new customer{action_hint}?"
        )
    return (
        f"'{proposed_name}' naam ka koi customer nahi mila. "
        f"Kya aap '{proposed_name}' ko naye customer ke roop mein add karna chahte hain{action_hint}?"
    )


def render_ask_phone_prompt(proposed_name: str, lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return (
            f"Please reply with {proposed_name}'s phone number (e.g. +919876543210), "
            "reply 'skip' to add without a phone number, or reply 'cancel' to stop."
        )
    return (
        f"Kripya {proposed_name} ka phone number bhejiye (jaise +919876543210), "
        "bina number ke add karne ke liye 'skip' likhein, ya 'cancel' likhein."
    )


def render_invalid_phone_prompt(proposed_name: str, lang: ResponseLanguage) -> str:
    if lang == ResponseLanguage.EN:
        return (
            f"That doesn't look like a valid phone number for {proposed_name}. "
            "Please send 7-15 digits (e.g. +919876543210), 'skip', or 'cancel'."
        )
    return (
        f"Yeh {proposed_name} ke liye valid phone number nahi lag raha. "
        "Kripya 7-15 digits ka number bhejiye (jaise +919876543210), 'skip', ya 'cancel' likhein."
    )


def render_user_created(
    name: str,
    phone_number: str | None,
    lang: ResponseLanguage,
) -> str:
    if lang == ResponseLanguage.EN:
        phone_part = f" ({phone_number})" if phone_number else " (no phone number)"
        return f"Added new customer {name}{phone_part}."
    phone_part = f" ({phone_number})" if phone_number else " (bina phone number ke)"
    return f"Naya customer add ho gaya: {name}{phone_part}."


# ----------------------------------------------------------------------
# Outbound customer payment reminder message
# ----------------------------------------------------------------------


def render_customer_reminder(
    customer_name: str,
    balance: float,
    lang: ResponseLanguage,
    *,
    currency_symbol: str = "₹",
) -> str:
    amt = format_amount(balance, currency_symbol)
    if lang == ResponseLanguage.EN:
        return (
            f"Hello {customer_name}, this is a polite reminder that your pending balance is {amt}. "
            "Please settle it at your convenience. Thank you!"
        )
    return (
        f"Namaste {customer_name}, yeh ek reminder hai ki aapka {amt} ka balance pending hai. "
        "Kripya suvidha anusar payment kar dein. Dhanyavaad!"
    )


# ----------------------------------------------------------------------
# Final turn & tool result responses
# ----------------------------------------------------------------------


def render_turn_result(
    turn: TurnResponse,
    lang: ResponseLanguage,
    *,
    currency_symbol: str = "₹",
) -> str:
    """Render any :class:`agent.TurnResponse` using predefined English/Hinglish templates."""
    if turn.status == SessionStatus.RERECORD:
        return render_rerecord(lang)
    if turn.status == SessionStatus.CANCELLED:
        return render_cancelled(lang)
    if turn.status == SessionStatus.NEEDS_CONFIRMATION and turn.confirmation is not None:
        return render_confirmation_prompt(
            turn.confirmation, lang, currency_symbol=currency_symbol
        )
    if turn.status == SessionStatus.ERROR:
        if turn.intent == Intent.UNKNOWN:
            return render_error("unknown_intent", None, lang)
        detail = turn.validation_error or (
            turn.tool_result.error if turn.tool_result and turn.tool_result.error else turn.response_text
        )
        return _render_validation_or_tool_error(turn.intent, detail, lang)

    if turn.tool_result is None:
        return render_error("internal", None, lang)

    if not turn.tool_result.success:
        return _render_validation_or_tool_error(turn.intent, turn.tool_result.error, lang)

    user_name = (
        turn.fuzzy_match.selected.display_name
        if (turn.fuzzy_match and turn.fuzzy_match.selected)
        else (turn.entities.user_query if turn.entities else None)
    )
    return render_tool_outcome(
        turn.tool_result.intent,
        turn.tool_result.data,
        entities=turn.entities,
        user_name=user_name,
        lang=lang,
        currency_symbol=currency_symbol,
    )


def _render_validation_or_tool_error(
    intent: Intent | None,
    detail: str | None,
    lang: ResponseLanguage,
) -> str:
    lowered = (detail or "").lower()
    if "valid positive amount" in lowered:
        if lang == ResponseLanguage.EN:
            return "Please mention a valid positive amount for this transaction."
        return "Kripya is transaction ke liye sahi amount batayein."
    if "start datetime is after the end datetime" in lowered:
        if lang == ResponseLanguage.EN:
            return "The start date/time cannot be after the end date/time. Please try again."
        return "Start date/time, end date/time ke baad nahi ho sakta. Kripya dobara batayein."
    if "specify which user" in lowered or "specify a user" in lowered or "specify a username" in lowered:
        if lang == ResponseLanguage.EN:
            return "Please mention the customer's name so I know whose account to use."
        return "Kripya customer ka naam batayein taaki sahi khata mil sake."
    if "cannot perform" in lowered and "all users" in lowered:
        if lang == ResponseLanguage.EN:
            return "Adding or removing a loan can only be done for one customer at a time."
        return "Udhaar add ya kam ek samay par sirf ek customer ke liye kiya ja sakta hai."
    return render_error("tool", detail, lang)


def render_tool_outcome(
    intent: Intent,
    data: Any,
    *,
    entities: ExtractedEntities | None,
    user_name: str | None,
    lang: ResponseLanguage,
    currency_symbol: str = "₹",
) -> str:
    """Format structured tool execution output into clean English or Hinglish text."""
    if intent == Intent.FETCH_BALANCE:
        return _render_fetch_balance(data, user_name=user_name, lang=lang, currency_symbol=currency_symbol)
    if intent == Intent.FETCH_RECORDS:
        return _render_fetch_records(data, user_name=user_name, lang=lang, currency_symbol=currency_symbol)
    if intent == Intent.ADD_LOAN:
        return _render_loan_change(
            data,
            is_add=True,
            entities=entities,
            user_name=user_name,
            lang=lang,
            currency_symbol=currency_symbol,
        )
    if intent == Intent.REMOVE_LOAN:
        return _render_loan_change(
            data,
            is_add=False,
            entities=entities,
            user_name=user_name,
            lang=lang,
            currency_symbol=currency_symbol,
        )
    if intent == Intent.FUZZY_MATCH:
        return _render_fuzzy_match(
            data,
            query=entities.user_query if entities else (user_name or ""),
            lang=lang,
            currency_symbol=currency_symbol,
        )
    if intent == Intent.REMIND_USER:
        return _render_remind_user(data, lang=lang, currency_symbol=currency_symbol)
    return str(data)


def _format_balance_status(balance: float, lang: ResponseLanguage, currency_symbol: str) -> str:
    if balance > 0:
        amt = format_amount(balance, currency_symbol)
        return f"{amt} due" if lang == ResponseLanguage.EN else f"{amt} baki (udhaar)"
    if balance < 0:
        amt = format_amount(abs(balance), currency_symbol)
        return f"{amt} credit/advance" if lang == ResponseLanguage.EN else f"{amt} jama (advance)"
    amt = format_amount(0, currency_symbol)
    return f"{amt} (settled)" if lang == ResponseLanguage.EN else f"{amt} (hisaab barabar)"


def _render_fetch_balance(
    data: Any,
    *,
    user_name: str | None,
    lang: ResponseLanguage,
    currency_symbol: str,
) -> str:
    if isinstance(data, Mapping) and data.get("scope") == "all":
        users: Sequence[Mapping[str, Any]] = data.get("users") or []
        if not users:
            return (
                "No customers found in your ledger yet."
                if lang == ResponseLanguage.EN
                else "Abhi aapke khate mein koi customer nahi hai."
            )
        total_due = float(data.get("total_pending", 0.0))
        header = (
            f"Customer Balances (Total Pending: {format_amount(total_due, currency_symbol)}):"
            if lang == ResponseLanguage.EN
            else f"Sabhi Customers ka Balance (Kul Baki: {format_amount(total_due, currency_symbol)}):"
        )
        lines = [header]
        for entry in users:
            bal = float(entry.get("balance", 0.0))
            status = _format_balance_status(bal, lang, currency_symbol)
            lines.append(f"- {entry.get('name', 'Unknown')}: {status}")
        return "\n".join(lines)

    if isinstance(data, Mapping):
        name = str(data.get("name") or user_name or "Customer")
        bal = float(data.get("balance", 0.0))
        status = _format_balance_status(bal, lang, currency_symbol)
        if lang == ResponseLanguage.EN:
            return f"{name}'s current balance is {status}."
        return f"{name} ka current balance {status} hai."

    return str(data)


def _render_fetch_records(
    data: Any,
    *,
    user_name: str | None,
    lang: ResponseLanguage,
    currency_symbol: str,
) -> str:
    records: Sequence[Mapping[str, Any]] = (
        data.get("records", []) if isinstance(data, Mapping) else (data if isinstance(data, list) else [])
    )
    subject = (
        data.get("user_name")
        if isinstance(data, Mapping) and data.get("user_name")
        else user_name
    )
    if not records:
        if subject:
            return (
                f"No transactions found for {subject} in this period."
                if lang == ResponseLanguage.EN
                else f"{subject} ke liye is samay mein koi transaction nahi mila."
            )
        return (
            "No transactions found in this period."
            if lang == ResponseLanguage.EN
            else "Is samay mein koi transaction nahi mila."
        )

    if subject:
        header = (
            f"Records for {subject} ({len(records)}):"
            if lang == ResponseLanguage.EN
            else f"{subject} ka hisaab ({len(records)} entries):"
        )
    else:
        header = (
            f"Recent Transactions ({len(records)}):"
            if lang == ResponseLanguage.EN
            else f"Haal ke Transactions ({len(records)} entries):"
        )

    lines = [header]
    for rec in records[:20]:
        delta = float(rec.get("amount_delta", 0.0))
        sign = "+" if delta > 0 else "-"
        amt = format_amount(abs(delta), currency_symbol)
        kind = (
            ("Loan" if delta > 0 else "Paid")
            if lang == ResponseLanguage.EN
            else ("Udhaar" if delta > 0 else "Jama")
        )
        who = "" if subject else f"{rec.get('user_name', '')}: "
        reason = f" ({rec['reason']})" if rec.get("reason") else ""
        when = format_datetime(rec.get("occurred_at"))
        lines.append(f"- {who}{sign}{amt} [{kind}]{reason} — {when}")

    if len(records) > 20:
        extra = len(records) - 20
        lines.append(
            f"...and {extra} more."
            if lang == ResponseLanguage.EN
            else f"...aur {extra} entries hain."
        )
    return "\n".join(lines)


def _render_loan_change(
    data: Any,
    *,
    is_add: bool,
    entities: ExtractedEntities | None,
    user_name: str | None,
    lang: ResponseLanguage,
    currency_symbol: str,
) -> str:
    if isinstance(data, Mapping):
        name = str(data.get("name") or user_name or "Customer")
        amount = float(data.get("amount", entities.amount if entities and entities.amount else 0.0))
        new_balance = float(data.get("new_balance", 0.0))
        reason = data.get("reason") or (entities.reason if entities else None)
    else:
        name = user_name or "Customer"
        amount = float(entities.amount if entities and entities.amount else 0.0)
        new_balance = 0.0
        reason = entities.reason if entities else None

    amt_str = format_amount(amount, currency_symbol)
    bal_str = _format_balance_status(new_balance, lang, currency_symbol)
    reason_part = f" ({reason})" if reason else ""

    if is_add:
        if lang == ResponseLanguage.EN:
            return f"Added {amt_str} loan to {name}{reason_part}. Updated balance: {bal_str}."
        return f"{name} ke khate mein {amt_str} udhaar add ho gaya{reason_part}. Naya balance: {bal_str}."

    if lang == ResponseLanguage.EN:
        return f"Recorded {amt_str} payment from {name}{reason_part}. Updated balance: {bal_str}."
    return f"{name} ke khate se {amt_str} jama/kam ho gaya{reason_part}. Naya balance: {bal_str}."


def _render_fuzzy_match(
    data: Any,
    *,
    query: str,
    lang: ResponseLanguage,
    currency_symbol: str,
) -> str:
    matches: Sequence[Mapping[str, Any]] = data if isinstance(data, Sequence) and not isinstance(data, str) else []
    if not matches:
        if lang == ResponseLanguage.EN:
            return f"No customers found matching '{query}'."
        return f"'{query}' se milta hua koi customer nahi mila."

    header = (
        f"Matching customers for '{query}':"
        if lang == ResponseLanguage.EN
        else f"'{query}' se milte customers:"
    )
    lines = [header]
    for item in matches:
        name = item.get("display_name") or item.get("name") or "Unknown"
        meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
        phone = meta.get("phone_number")
        bal = meta.get("balance")
        sim = item.get("similarity")
        extras: list[str] = []
        if bal is not None:
            extras.append(_format_balance_status(float(bal), lang, currency_symbol))
        if phone:
            extras.append(str(phone))
        if isinstance(sim, (int, float)):
            extras.append(f"{sim:.0%}")
        suffix = f" ({', '.join(extras)})" if extras else ""
        lines.append(f"- {name}{suffix}")
    return "\n".join(lines)


def _render_remind_user(
    data: Any,
    *,
    lang: ResponseLanguage,
    currency_symbol: str,
) -> str:
    if not isinstance(data, Mapping):
        return str(data)

    reminded: Sequence[Mapping[str, Any]] = data.get("reminded") or []
    skipped: Sequence[Mapping[str, Any]] = data.get("skipped") or []
    failed: Sequence[Mapping[str, Any]] = data.get("failed") or []

    lines: list[str] = []
    if reminded:
        header = (
            f"Sent payment reminder to {len(reminded)} customer(s):"
            if lang == ResponseLanguage.EN
            else f"{len(reminded)} customer(s) ko payment reminder bhej diya gaya:"
        )
        lines.append(header)
        for item in reminded:
            amt = format_amount(float(item.get("balance", 0.0)), currency_symbol)
            lines.append(f"- {item.get('name')} ({amt})")
    else:
        lines.append(
            "No payment reminders were sent."
            if lang == ResponseLanguage.EN
            else "Kisi ko payment reminder nahi bheja gaya."
        )

    if skipped:
        reason_labels_en = {
            "no_pending_balance": "no pending balance",
            "missing_phone_number": "no phone number saved",
            "not_overdue_yet": "not overdue yet",
        }
        reason_labels_hi = {
            "no_pending_balance": "koi balance pending nahi",
            "missing_phone_number": "phone number save nahi hai",
            "not_overdue_yet": "abhi overdue nahi hua",
        }
        labels = reason_labels_en if lang == ResponseLanguage.EN else reason_labels_hi
        skip_header = "Skipped:" if lang == ResponseLanguage.EN else "Skip kiye gaye:"
        lines.append(skip_header)
        for item in skipped:
            reason_code = str(item.get("reason", ""))
            reason_text = labels.get(reason_code, reason_code)
            lines.append(f"- {item.get('name')}: {reason_text}")

    if failed:
        fail_header = (
            "Failed to send:" if lang == ResponseLanguage.EN else "Bhejne mein fail hue:"
        )
        lines.append(fail_header)
        for item in failed:
            lines.append(f"- {item.get('name')}: {item.get('error', 'send error')}")

    return "\n".join(lines)
