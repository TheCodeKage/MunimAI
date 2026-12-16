"""End-to-end and policy unit tests for the MunimAI agent graph."""

from __future__ import annotations

import unittest
from datetime import UTC, datetime
from typing import Any

from langchain_core.tools import tool

from agent import (
    AgentRunner,
    AgentTools,
    ConfirmationDecision,
    ExtractedEntities,
    ExtractionResult,
    GraphConfig,
    Intent,
    SensitivityLevel,
    SessionStatus,
    UserMatch,
    build_graph,
    ensure_provider_installed,
)


class StubExtractor:
    """Deterministic test double implementing ``IntentExtractor``."""

    def __init__(self, result: ExtractionResult) -> None:
        self._result = result
        self.calls: list[tuple[str, datetime]] = []

    def extract(self, transcript: str, reference_datetime: datetime) -> ExtractionResult:
        self.calls.append((transcript, reference_datetime))
        return self._result


class RecordingTools:
    """In-memory mock implementation of the 6 injected domain tools."""

    def __init__(
        self,
        *,
        matches_by_query: dict[str, list[UserMatch]] | None = None,
        fail_tool: str | None = None,
    ) -> None:
        self.matches_by_query = matches_by_query or {}
        self.fail_tool = fail_tool
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def _record(self, name: str, **kwargs: Any) -> None:
        self.calls.append((name, kwargs))
        if self.fail_tool == name:
            raise RuntimeError(f"Simulated failure in {name}")

    def fetch_balance(self, *, user_id: str | None = None, fetch_all: bool = False) -> Any:
        self._record("fetch_balance", user_id=user_id, fetch_all=fetch_all)
        if fetch_all:
            return [{"user_id": "u1", "balance": 500.0}, {"user_id": "u2", "balance": 1200.0}]
        return {"user_id": user_id, "balance": 500.0}

    def fetch_records(
        self,
        *,
        user_id: str | None = None,
        start_datetime: datetime | None = None,
        end_datetime: datetime | None = None,
    ) -> Any:
        self._record(
            "fetch_records",
            user_id=user_id,
            start_datetime=start_datetime,
            end_datetime=end_datetime,
        )
        return [{"user_id": user_id, "amount": 500.0, "type": "loan"}]

    def add_loan(
        self,
        *,
        user_id: str,
        amount: float,
        reason: str | None = None,
        occurred_at: datetime | None = None,
    ) -> Any:
        self._record(
            "add_loan",
            user_id=user_id,
            amount=amount,
            reason=reason,
            occurred_at=occurred_at,
        )
        return {"user_id": user_id, "added": amount, "new_balance": 1000.0}

    def remove_loan(
        self,
        *,
        user_id: str,
        amount: float,
        reason: str | None = None,
        occurred_at: datetime | None = None,
    ) -> Any:
        self._record(
            "remove_loan",
            user_id=user_id,
            amount=amount,
            reason=reason,
            occurred_at=occurred_at,
        )
        return {"user_id": user_id, "removed": amount, "new_balance": 0.0}

    def fuzzy_match(self, *, username: str) -> list[UserMatch]:
        self._record("fuzzy_match", username=username)
        return list(self.matches_by_query.get(username.lower(), []))

    def remind_user(
        self,
        *,
        user_id: str | None = None,
        remind_all: bool = False,
        min_overdue_days: int | None = None,
    ) -> Any:
        self._record(
            "remind_user",
            user_id=user_id,
            remind_all=remind_all,
            min_overdue_days=min_overdue_days,
        )
        if remind_all:
            return {"reminded_users": ["u1", "u2"], "count": 2}
        return {"user_id": user_id, "pending_balance": 500.0, "days_pending": 14, "reminded": True}

    def as_agent_tools(self) -> AgentTools:
        return AgentTools(
            fetch_balance=self.fetch_balance,
            fetch_records=self.fetch_records,
            add_loan=self.add_loan,
            remove_loan=self.remove_loan,
            fuzzy_match=self.fuzzy_match,
            remind_user=self.remind_user,
        )


def _make_runner(
    extraction: ExtractionResult,
    matches_by_query: dict[str, list[UserMatch]] | None = None,
    config: GraphConfig | None = None,
    fail_tool: str | None = None,
) -> tuple[AgentRunner, RecordingTools, StubExtractor]:
    recorder = RecordingTools(matches_by_query=matches_by_query, fail_tool=fail_tool)
    extractor = StubExtractor(extraction)
    graph = build_graph(
        tools=recorder.as_agent_tools(),
        extractor=extractor,
        config=config or GraphConfig(),
    )
    return AgentRunner(graph), recorder, extractor


class TestMunimAIGraph(unittest.TestCase):
    def test_illegible_low_confidence_discards_session(self) -> None:
        extraction = ExtractionResult(intent=Intent.FETCH_BALANCE)
        runner, recorder, extractor = _make_runner(extraction)

        res = runner.start_turn(transcript="ramesh balance", stt_confidence=0.25)

        self.assertEqual(res.status, SessionStatus.RERECORD)
        self.assertTrue(res.discard_session)
        self.assertEqual(len(extractor.calls), 0)
        self.assertEqual(len(recorder.calls), 0)

    def test_illegible_empty_transcript_discards_session(self) -> None:
        extraction = ExtractionResult(intent=Intent.FETCH_BALANCE)
        runner, _, extractor = _make_runner(extraction)

        res = runner.start_turn(transcript="   ...", stt_confidence=0.99)

        self.assertEqual(res.status, SessionStatus.RERECORD)
        self.assertTrue(res.discard_session)
        self.assertEqual(len(extractor.calls), 0)

    def test_low_sensitivity_fetch_balance_proceeds_on_low_confidence_and_fuzzy_match(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.FETCH_BALANCE,
            entities=ExtractedEntities(user_query="Rames", target_all=False),
        )
        matches = {
            "rames": [
                UserMatch(user_id="u1", display_name="Ramesh Kumar", similarity=0.72),
                UserMatch(user_id="u2", display_name="Ramesh Sharma", similarity=0.69),
            ]
        }
        runner, recorder, _ = _make_runner(extraction, matches_by_query=matches)

        res = runner.start_turn(transcript="Rames ka baaki kitna hai", stt_confidence=0.55)

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        self.assertEqual(res.sensitivity, SensitivityLevel.LOW)
        self.assertIsNone(res.confirmation)
        self.assertEqual(
            [name for name, _ in recorder.calls],
            ["fuzzy_match", "fetch_balance"],
        )
        self.assertEqual(recorder.calls[1][1], {"user_id": "u1", "fetch_all": False})

    def test_low_sensitivity_fetch_balance_all_skips_fuzzy_match(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.FETCH_BALANCE,
            entities=ExtractedEntities(target_all=True),
        )
        runner, recorder, _ = _make_runner(extraction)

        res = runner.start_turn(transcript="sabka balance batao", stt_confidence=0.5)

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        self.assertEqual([name for name, _ in recorder.calls], ["fetch_balance"])
        self.assertEqual(recorder.calls[0][1], {"user_id": None, "fetch_all": True})

    def test_low_sensitivity_fetch_records_with_datetime_window(self) -> None:
        start = datetime(2026, 12, 1, tzinfo=UTC)
        end = datetime(2026, 12, 15, tzinfo=UTC)
        extraction = ExtractionResult(
            intent=Intent.FETCH_RECORDS,
            entities=ExtractedEntities(
                user_query="Suresh",
                start_datetime=start,
                end_datetime=end,
            ),
        )
        matches = {"suresh": [UserMatch(user_id="u3", display_name="Suresh", similarity=0.75)]}
        runner, recorder, _ = _make_runner(extraction, matches_by_query=matches)

        res = runner.start_turn(transcript="Suresh ka hisaab dikhao", stt_confidence=0.5)

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        self.assertEqual(
            recorder.calls[1],
            ("fetch_records", {"user_id": "u3", "start_datetime": start, "end_datetime": end}),
        )

    def test_low_sensitivity_fuzzy_match_standalone_reuses_lookup(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.FUZZY_MATCH,
            entities=ExtractedEntities(user_query="Ramesh"),
        )
        matches = {
            "ramesh": [UserMatch(user_id="u1", display_name="Ramesh Kumar", similarity=0.85)]
        }
        runner, recorder, _ = _make_runner(extraction, matches_by_query=matches)

        res = runner.start_turn(transcript="Ramesh ko dhundho", stt_confidence=0.6)

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        self.assertEqual([name for name, _ in recorder.calls], ["fuzzy_match"])
        assert res.tool_result is not None
        self.assertTrue(res.tool_result.success)
        self.assertEqual(len(res.tool_result.data), 1)

    def test_medium_sensitivity_add_loan_high_confidence_exact_match_proceeds_directly(self) -> None:
        when = datetime(2026, 12, 16, 10, 0, tzinfo=UTC)
        extraction = ExtractionResult(
            intent=Intent.ADD_LOAN,
            entities=ExtractedEntities(
                user_query="Ramesh",
                amount=500.0,
                reason="groceries",
                occurred_at=when,
            ),
        )
        matches = {
            "ramesh": [UserMatch(user_id="u1", display_name="Ramesh", similarity=0.98)]
        }
        runner, recorder, _ = _make_runner(extraction, matches_by_query=matches)

        res = runner.start_turn(
            transcript="Ramesh ke khate mein 500 udhaar likh de",
            stt_confidence=0.95,
        )

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        self.assertEqual(res.sensitivity, SensitivityLevel.MEDIUM)
        self.assertEqual([name for name, _ in recorder.calls], ["fuzzy_match", "add_loan"])
        self.assertEqual(
            recorder.calls[1][1],
            {"user_id": "u1", "amount": 500.0, "reason": "groceries", "occurred_at": when},
        )

    def test_medium_sensitivity_add_loan_low_confidence_confirms_then_approves(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.ADD_LOAN,
            entities=ExtractedEntities(user_query="Ramesh", amount=500.0),
        )
        matches = {
            "ramesh": [UserMatch(user_id="u1", display_name="Ramesh", similarity=1.0)]
        }
        runner, recorder, _ = _make_runner(extraction, matches_by_query=matches)

        paused = runner.start_turn(
            transcript="Ramesh 500 udhaar",
            stt_confidence=0.65,
            thread_id="thread-low-conf",
        )

        self.assertEqual(paused.status, SessionStatus.NEEDS_CONFIRMATION)
        self.assertIsNotNone(paused.confirmation)
        assert paused.confirmation is not None
        self.assertIn("low_stt_confidence", paused.confirmation.reasons)
        self.assertEqual([name for name, _ in recorder.calls], ["fuzzy_match"])

        resumed = runner.resume_turn(thread_id="thread-low-conf", decision=True)

        self.assertEqual(resumed.status, SessionStatus.COMPLETED)
        self.assertEqual([name for name, _ in recorder.calls], ["fuzzy_match", "add_loan"])

    def test_medium_sensitivity_remove_loan_ambiguous_fuzzy_match_disambiguation(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.REMOVE_LOAN,
            entities=ExtractedEntities(user_query="Ramesh", amount=300.0, reason="cash"),
        )
        matches = {
            "ramesh": [
                UserMatch(user_id="u1", display_name="Ramesh Kumar", similarity=0.95),
                UserMatch(user_id="u2", display_name="Ramesh Sharma", similarity=0.91),
            ]
        }
        runner, recorder, _ = _make_runner(extraction, matches_by_query=matches)

        paused = runner.start_turn(
            transcript="Ramesh ne 300 wapas kiye",
            stt_confidence=0.95,
            thread_id="thread-ambig",
        )

        self.assertEqual(paused.status, SessionStatus.NEEDS_CONFIRMATION)
        assert paused.confirmation is not None
        self.assertIn("uncertain_fuzzy_match:ambiguous_candidates", paused.confirmation.reasons)

        resumed = runner.resume_turn(
            thread_id="thread-ambig",
            decision=ConfirmationDecision(
                approved=True,
                selected_user_id="u2",
                corrected_entities={"amount": 350.0},
            ),
        )

        self.assertEqual(resumed.status, SessionStatus.COMPLETED)
        self.assertEqual(
            recorder.calls[1],
            (
                "remove_loan",
                {"user_id": "u2", "amount": 350.0, "reason": "cash", "occurred_at": None},
            ),
        )

    def test_medium_sensitivity_remind_single_rejected_does_not_call_tool(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.REMIND_USER,
            entities=ExtractedEntities(user_query="Rames", target_all=False),
        )
        matches = {
            "rames": [UserMatch(user_id="u1", display_name="Ramesh", similarity=0.78)]
        }
        runner, recorder, _ = _make_runner(extraction, matches_by_query=matches)

        paused = runner.start_turn(
            transcript="Rames ko yaad dila do",
            stt_confidence=0.95,
            thread_id="thread-reject",
        )
        self.assertEqual(paused.status, SessionStatus.NEEDS_CONFIRMATION)

        resumed = runner.resume_turn(thread_id="thread-reject", decision=False)

        self.assertEqual(resumed.status, SessionStatus.CANCELLED)
        self.assertEqual([name for name, _ in recorder.calls], ["fuzzy_match"])

    def test_high_sensitivity_remind_all_always_confirms_even_on_high_confidence(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.REMIND_USER,
            entities=ExtractedEntities(target_all=True, min_overdue_days=7),
        )
        runner, recorder, _ = _make_runner(extraction)

        paused = runner.start_turn(
            transcript="sabko payment reminder bhej do",
            stt_confidence=0.99,
            thread_id="thread-remind-all",
        )

        self.assertEqual(paused.status, SessionStatus.NEEDS_CONFIRMATION)
        self.assertEqual(paused.sensitivity, SensitivityLevel.HIGH)
        assert paused.confirmation is not None
        self.assertIn("high_sensitivity_intent", paused.confirmation.reasons)
        self.assertEqual(len(recorder.calls), 0)

        resumed = runner.resume_turn(thread_id="thread-remind-all", decision=True)

        self.assertEqual(resumed.status, SessionStatus.COMPLETED)
        self.assertEqual(
            recorder.calls,
            [("remind_user", {"user_id": None, "remind_all": True, "min_overdue_days": 7})],
        )

    def test_missing_amount_returns_validation_error_without_calling_tool(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.ADD_LOAN,
            entities=ExtractedEntities(user_query="Ramesh", amount=None),
        )
        matches = {"ramesh": [UserMatch(user_id="u1", display_name="Ramesh", similarity=1.0)]}
        runner, recorder, _ = _make_runner(extraction, matches_by_query=matches)

        res = runner.start_turn(transcript="Ramesh ka udhaar likh de", stt_confidence=0.95)

        self.assertEqual(res.status, SessionStatus.ERROR)
        self.assertIn("amount", res.response_text.lower())
        self.assertEqual([name for name, _ in recorder.calls], ["fuzzy_match"])

    def test_tool_exception_is_captured_cleanly(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.FETCH_BALANCE,
            entities=ExtractedEntities(target_all=True),
        )
        runner, _, _ = _make_runner(extraction, fail_tool="fetch_balance")

        res = runner.start_turn(transcript="all balances", stt_confidence=0.95)

        self.assertEqual(res.status, SessionStatus.ERROR)
        assert res.tool_result is not None
        self.assertFalse(res.tool_result.success)
        self.assertIn("Simulated failure", res.tool_result.error or "")

    def test_langchain_base_tool_injection_supported(self) -> None:
        @tool
        def lc_fetch_balance(user_id: str | None = None, fetch_all: bool = False) -> dict[str, Any]:
            """Fetch balance via LangChain BaseTool."""
            return {"user_id": user_id, "fetch_all": fetch_all, "balance": 750.0}

        recorder = RecordingTools()
        tools = AgentTools(
            fetch_balance=lc_fetch_balance,
            fetch_records=recorder.fetch_records,
            add_loan=recorder.add_loan,
            remove_loan=recorder.remove_loan,
            fuzzy_match=recorder.fuzzy_match,
            remind_user=recorder.remind_user,
        )
        extraction = ExtractionResult(
            intent=Intent.FETCH_BALANCE,
            entities=ExtractedEntities(target_all=True),
        )
        graph = build_graph(tools=tools, extractor=StubExtractor(extraction))
        runner = AgentRunner(graph)

        res = runner.start_turn(transcript="sabka balance", stt_confidence=0.9)

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        assert res.tool_result is not None
        self.assertEqual(res.tool_result.data, {"user_id": None, "fetch_all": True, "balance": 750.0})

    def test_provider_sdk_check_raises_clear_errors(self) -> None:
        with self.assertRaises(ImportError) as ctx:
            ensure_provider_installed("openai")
        self.assertIn("langchain-openai", str(ctx.exception))

        with self.assertRaises(ValueError):
            ensure_provider_installed("nonexistent_provider")

    def test_observability_emits_lifecycle_logs(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.ADD_LOAN,
            entities=ExtractedEntities(user_query="Ramesh", amount=500.0),
        )
        matches = {"ramesh": [UserMatch(user_id="u1", display_name="Ramesh", similarity=0.98)]}
        runner, _, _ = _make_runner(extraction, matches_by_query=matches)

        with self.assertLogs("agent", level="INFO") as captured:
            res = runner.start_turn(
                transcript="Ramesh 500 udhaar",
                stt_confidence=0.95,
                thread_id="thread-log-test",
            )

        self.assertEqual(res.status, SessionStatus.COMPLETED)
        joined = "\n".join(captured.output)
        self.assertIn("start_turn [thread=thread-log-test", joined)
        self.assertIn("confidence_check passed", joined)
        self.assertIn("extract_intent_entities done", joined)
        self.assertIn("fuzzy_match_entities done", joined)
        self.assertIn("assess_risk done", joined)
        self.assertIn("execute_tool succeeded", joined)
        self.assertIn("start_turn finished", joined)

    def test_observability_logs_warning_on_invalid_confirmation_payload(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.REMIND_USER,
            entities=ExtractedEntities(target_all=True),
        )
        runner, _, _ = _make_runner(extraction)
        runner.start_turn(transcript="remind all", stt_confidence=0.99, thread_id="thread-warn")

        with self.assertLogs("agent", level="WARNING") as captured:
            res = runner.resume_turn(thread_id="thread-warn", decision="unexpected_string")  # type: ignore[arg-type]

        self.assertEqual(res.status, SessionStatus.CANCELLED)
        self.assertTrue(
            any("Unsupported confirmation payload type" in line for line in captured.output)
        )


if __name__ == "__main__":
    unittest.main()
