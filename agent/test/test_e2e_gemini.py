"""Barebones end-to-end tests against the live Gemini API.

Covers English, Romanized Hindi, and Hinglish transcripts across all 6 intents,
sensitivity levels, confirmation pause/resume, tool dispatch, outputs, and logs.

Requires ``GEMINI_API_KEY`` or ``GOOGLE_API_KEY`` (from the environment or root
``.env`` file). Override the model with ``GEMINI_TEST_MODEL`` if desired.
"""

from __future__ import annotations

import os
import unittest
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from agent import (
    AgentRunner,
    AgentTools,
    Intent,
    SensitivityLevel,
    SessionStatus,
    UserMatch,
    build_graph,
    load_chat_model,
)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_REFERENCE_DT = datetime(2026, 12, 16, 10, 0, tzinfo=UTC)

# Minimal lookup table to exercise exact, uncertain, and ambiguous fuzzy matches.
_DIRECTORY: dict[str, list[UserMatch]] = {
    "ramesh": [UserMatch(user_id="u_ramesh", display_name="Ramesh", similarity=0.98)],
    "suresh": [UserMatch(user_id="u_suresh", display_name="Suresh Patel", similarity=0.78)],
    "amit": [
        UserMatch(user_id="u_amit_1", display_name="Amit Kumar", similarity=0.92),
        UserMatch(user_id="u_amit_2", display_name="Amit Verma", similarity=0.89),
    ],
}


def _load_dotenv_if_present() -> None:
    """Populate missing env vars from MunimAI/.env (or MUNIMAI_ENV_FILE) without extra deps."""
    repo_root = Path(__file__).resolve().parents[2]
    candidates = [repo_root / ".env", repo_root / "agent" / ".env"]
    custom = os.environ.get("MUNIMAI_ENV_FILE")
    if custom:
        candidates.insert(0, Path(custom))
    for env_path in candidates:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


def _has_gemini_api_key() -> bool:
    _load_dotenv_if_present()
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


def _make_barebones_tools() -> tuple[AgentTools, list[tuple[str, dict[str, Any]]]]:
    """Create ultra-minimal recording stubs for the 6 injected tools."""
    calls: list[tuple[str, dict[str, Any]]] = []

    def _fuzzy_match(*, username: str) -> list[UserMatch]:
        calls.append(("fuzzy_match", {"username": username}))
        key = username.strip().lower()
        for name, matches in _DIRECTORY.items():
            if name in key or key in name:
                return list(matches)
        return []

    def _fetch_balance(*, user_id: str | None = None, fetch_all: bool = False) -> dict[str, Any]:
        calls.append(("fetch_balance", {"user_id": user_id, "fetch_all": fetch_all}))
        return {"user_id": user_id, "fetch_all": fetch_all, "balance": 1250.0}

    def _fetch_records(
        *,
        user_id: str | None = None,
        start_datetime: datetime | None = None,
        end_datetime: datetime | None = None,
    ) -> list[dict[str, Any]]:
        calls.append(
            (
                "fetch_records",
                {
                    "user_id": user_id,
                    "start_datetime": start_datetime,
                    "end_datetime": end_datetime,
                },
            )
        )
        return [{"user_id": user_id, "amount": 500.0, "type": "add_loan"}]

    def _add_loan(
        *,
        user_id: str,
        amount: float,
        reason: str | None = None,
        occurred_at: datetime | None = None,
    ) -> dict[str, Any]:
        calls.append(
            (
                "add_loan",
                {
                    "user_id": user_id,
                    "amount": amount,
                    "reason": reason,
                    "occurred_at": occurred_at,
                },
            )
        )
        return {"user_id": user_id, "added": amount, "status": "ok"}

    def _remove_loan(
        *,
        user_id: str,
        amount: float,
        reason: str | None = None,
        occurred_at: datetime | None = None,
    ) -> dict[str, Any]:
        calls.append(
            (
                "remove_loan",
                {
                    "user_id": user_id,
                    "amount": amount,
                    "reason": reason,
                    "occurred_at": occurred_at,
                },
            )
        )
        return {"user_id": user_id, "removed": amount, "status": "ok"}

    def _remind_user(
        *,
        user_id: str | None = None,
        remind_all: bool = False,
        min_overdue_days: int | None = None,
    ) -> dict[str, Any]:
        calls.append(
            (
                "remind_user",
                {
                    "user_id": user_id,
                    "remind_all": remind_all,
                    "min_overdue_days": min_overdue_days,
                },
            )
        )
        return {"user_id": user_id, "remind_all": remind_all, "reminded": True, "days_pending": 12}

    return (
        AgentTools(
            fetch_balance=_fetch_balance,
            fetch_records=_fetch_records,
            add_loan=_add_loan,
            remove_loan=_remove_loan,
            fuzzy_match=_fuzzy_match,
            remind_user=_remind_user,
        ),
        calls,
    )


@unittest.skipUnless(
    _has_gemini_api_key(),
    "Set GEMINI_API_KEY or GOOGLE_API_KEY (or add to MunimAI/.env) to run live Gemini E2E tests.",
)
class TestGeminiEndToEnd(unittest.TestCase):
    """Live E2E tests exercising the full graph with Gemini across EN / Hindi / Hinglish."""

    @classmethod
    def setUpClass(cls) -> None:
        _load_dotenv_if_present()
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        model_name = os.environ.get("GEMINI_TEST_MODEL", DEFAULT_GEMINI_MODEL)
        cls.llm = load_chat_model("gemini", model_name, api_key=api_key)

    def _make_runner(
        self,
        *,
        use_llm_reporter: bool = False,
    ) -> tuple[AgentRunner, list[tuple[str, dict[str, Any]]]]:
        tools, calls = _make_barebones_tools()
        graph = build_graph(tools=tools, llm=self.llm, use_llm_reporter=use_llm_reporter)
        return AgentRunner(graph), calls

    def test_english_fetch_balance_low_sensitivity_proceeds_on_fuzzy_match(self) -> None:
        runner, calls = self._make_runner()

        with self.assertLogs("agent", level="INFO") as logs:
            res = runner.start_turn(
                transcript="What is Suresh's current balance?",
                stt_confidence=0.55,
                reference_datetime=_REFERENCE_DT,
                thread_id="e2e-en-balance",
            )

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        self.assertEqual(res.intent, Intent.FETCH_BALANCE)
        self.assertEqual(res.sensitivity, SensitivityLevel.LOW)
        self.assertEqual([name for name, _ in calls], ["fuzzy_match", "fetch_balance"])
        self.assertEqual(calls[1][1], {"user_id": "u_suresh", "fetch_all": False})
        self.assertIn("1250", res.response_text)
        joined_logs = "\n".join(logs.output)
        self.assertIn("confidence_check passed", joined_logs)
        self.assertIn("extract_intent_entities done", joined_logs)
        self.assertIn("execute_tool succeeded", joined_logs)

    def test_romanized_hindi_add_loan_high_conf_exact_match_auto_executes(self) -> None:
        runner, calls = self._make_runner()

        with self.assertLogs("agent", level="INFO") as logs:
            res = runner.start_turn(
                transcript="Ramesh ke khaate mein paanch sau rupaye udhaar likh do chai ke liye",
                stt_confidence=0.95,
                reference_datetime=_REFERENCE_DT,
                thread_id="e2e-hi-add-loan",
            )

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        self.assertEqual(res.intent, Intent.ADD_LOAN)
        self.assertEqual(res.sensitivity, SensitivityLevel.MEDIUM)
        self.assertEqual([name for name, _ in calls], ["fuzzy_match", "add_loan"])
        self.assertEqual(calls[1][1]["user_id"], "u_ramesh")
        self.assertEqual(calls[1][1]["amount"], 500.0)
        self.assertTrue(calls[1][1]["reason"])
        self.assertIn("500", res.response_text)
        self.assertIn("execute_tool succeeded", "\n".join(logs.output))

    def test_hinglish_remove_loan_low_conf_confirms_then_executes(self) -> None:
        runner, calls = self._make_runner()

        with self.assertLogs("agent", level="INFO") as pause_logs:
            paused = runner.start_turn(
                transcript="Ramesh ne 300 rupees wapas kar diye cash mein",
                stt_confidence=0.65,
                reference_datetime=_REFERENCE_DT,
                thread_id="e2e-hinglish-remove-loan",
            )

        self.assertEqual(paused.status, SessionStatus.NEEDS_CONFIRMATION)
        self.assertEqual(paused.intent, Intent.REMOVE_LOAN)
        self.assertEqual(paused.sensitivity, SensitivityLevel.MEDIUM)
        assert paused.confirmation is not None
        self.assertIn("low_stt_confidence", paused.confirmation.reasons)
        self.assertEqual([name for name, _ in calls], ["fuzzy_match"])
        self.assertIn("reconfirm awaiting user decision", "\n".join(pause_logs.output))

        with self.assertLogs("agent", level="INFO") as resume_logs:
            resumed = runner.resume_turn(thread_id="e2e-hinglish-remove-loan", decision=True)

        self.assertEqual(resumed.status, SessionStatus.COMPLETED)
        self.assertEqual([name for name, _ in calls], ["fuzzy_match", "remove_loan"])
        self.assertEqual(calls[1][1]["user_id"], "u_ramesh")
        self.assertEqual(calls[1][1]["amount"], 300.0)
        self.assertIn("300", resumed.response_text)
        joined = "\n".join(resume_logs.output)
        self.assertIn("reconfirm resumed", joined)
        self.assertIn("execute_tool succeeded", joined)

    def test_hinglish_fetch_records_extracts_datetime_period(self) -> None:
        runner, calls = self._make_runner()

        with self.assertLogs("agent", level="INFO") as logs:
            res = runner.start_turn(
                transcript="Ramesh ka last 7 days ka hisaab dikhao",
                stt_confidence=0.90,
                reference_datetime=_REFERENCE_DT,
                thread_id="e2e-hinglish-records",
            )

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        self.assertEqual(res.intent, Intent.FETCH_RECORDS)
        self.assertEqual([name for name, _ in calls], ["fuzzy_match", "fetch_records"])
        self.assertEqual(calls[1][1]["user_id"], "u_ramesh")
        self.assertIsNotNone(calls[1][1]["start_datetime"])
        self.assertIn("Ramesh", res.response_text)
        self.assertIn("execute_tool succeeded", "\n".join(logs.output))

    def test_romanized_hindi_fuzzy_match_standalone_lookup(self) -> None:
        runner, calls = self._make_runner()

        with self.assertLogs("agent", level="INFO") as logs:
            res = runner.start_turn(
                transcript="Ramesh naam ke user ko dhundho",
                stt_confidence=0.90,
                reference_datetime=_REFERENCE_DT,
                thread_id="e2e-hi-fuzzy",
            )

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        self.assertEqual(res.intent, Intent.FUZZY_MATCH)
        self.assertEqual(res.sensitivity, SensitivityLevel.LOW)
        # Reuses fuzzy_match_entities result without calling the tool a second time.
        self.assertEqual([name for name, _ in calls], ["fuzzy_match"])
        self.assertIn("Ramesh", res.response_text)
        self.assertIn("execute_tool succeeded", "\n".join(logs.output))

    def test_hinglish_remind_single_ambiguous_user_rejected(self) -> None:
        runner, calls = self._make_runner()

        paused = runner.start_turn(
            transcript="Amit ko payment reminder bhej do",
            stt_confidence=0.95,
            reference_datetime=_REFERENCE_DT,
            thread_id="e2e-hinglish-remind-one",
        )

        self.assertEqual(paused.status, SessionStatus.NEEDS_CONFIRMATION)
        self.assertEqual(paused.intent, Intent.REMIND_USER)
        self.assertEqual(paused.sensitivity, SensitivityLevel.MEDIUM)
        assert paused.confirmation is not None
        self.assertIn("uncertain_fuzzy_match:ambiguous_candidates", paused.confirmation.reasons)
        self.assertEqual([name for name, _ in calls], ["fuzzy_match"])

        with self.assertLogs("agent", level="INFO") as reject_logs:
            resumed = runner.resume_turn(thread_id="e2e-hinglish-remind-one", decision=False)

        self.assertEqual(resumed.status, SessionStatus.CANCELLED)
        self.assertEqual([name for name, _ in calls], ["fuzzy_match"])
        self.assertIn("handle_rejection user cancelled action", "\n".join(reject_logs.output))

    def test_romanized_hindi_remind_all_high_sensitivity_with_llm_reporter(self) -> None:
        runner, calls = self._make_runner(use_llm_reporter=True)

        paused = runner.start_turn(
            transcript="Sabko paise wapas karne ki yaad dila do",
            stt_confidence=0.99,
            reference_datetime=_REFERENCE_DT,
            thread_id="e2e-hi-remind-all",
        )

        self.assertEqual(paused.status, SessionStatus.NEEDS_CONFIRMATION)
        self.assertEqual(paused.intent, Intent.REMIND_USER)
        self.assertEqual(paused.sensitivity, SensitivityLevel.HIGH)
        assert paused.confirmation is not None
        self.assertIn("high_sensitivity_intent", paused.confirmation.reasons)
        self.assertEqual(calls, [])

        with self.assertLogs("agent", level="INFO") as resume_logs:
            resumed = runner.resume_turn(thread_id="e2e-hi-remind-all", decision=True)

        self.assertEqual(resumed.status, SessionStatus.COMPLETED)
        self.assertEqual([name for name, _ in calls], ["remind_user"])
        self.assertTrue(calls[0][1]["remind_all"])
        self.assertIsNone(calls[0][1]["user_id"])
        self.assertTrue(resumed.response_text.strip())
        self.assertIn("report_result done", "\n".join(resume_logs.output))

    def test_english_illegible_audio_discards_session_before_llm(self) -> None:
        runner, calls = self._make_runner()

        with self.assertLogs("agent", level="WARNING") as logs:
            res = runner.start_turn(
                transcript="Add 500 loan to Ramesh",
                stt_confidence=0.20,
                reference_datetime=_REFERENCE_DT,
                thread_id="e2e-en-illegible",
            )

        self.assertEqual(res.status, SessionStatus.RERECORD)
        self.assertTrue(res.discard_session)
        self.assertEqual(calls, [])
        self.assertIn("confidence_check failed", "\n".join(logs.output))


if __name__ == "__main__":
    unittest.main()
