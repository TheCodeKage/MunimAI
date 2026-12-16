"""Tests for local vs. centralized TOML configuration loading and overrides."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent.config import ENV_AGENT_CONFIG, ENV_CONFIG_DIR, ENV_SETTINGS_CONFIG
from test_graph import RecordingTools, StubExtractor

from agent import (
    AgentRunner,
    ExtractedEntities,
    ExtractionResult,
    GraphConfig,
    Intent,
    LLMConfig,
    SessionStatus,
    UserMatch,
    build_graph,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]


class TestCentralizedConfig(unittest.TestCase):
    def _clean_env(self) -> dict[str, str]:
        env = dict(os.environ)
        for key in (ENV_CONFIG_DIR, ENV_AGENT_CONFIG, ENV_SETTINGS_CONFIG):
            env.pop(key, None)
        return env

    def test_local_config_works_when_no_central_config_provided(self) -> None:
        local = GraphConfig(
            high_confidence_threshold=0.85,
            default_currency="USD",
            llm=LLMConfig(provider="openai", model="gpt-4o-mini", use_llm_reporter=False),
        )
        with patch.dict(os.environ, self._clean_env(), clear=True):
            resolved = GraphConfig.load(local=local)

        self.assertEqual(resolved, local)

    def test_central_agent_toml_partially_overrides_local_config(self) -> None:
        local = GraphConfig(
            illegible_confidence_threshold=0.35,
            high_confidence_threshold=0.75,
            default_currency="USD",
            llm=LLMConfig(provider="openai", model="gpt-4o-mini", use_llm_reporter=True),
        )
        with tempfile.TemporaryDirectory() as tmp:
            agent_toml = Path(tmp) / "agent.toml"
            agent_toml.write_text(
                '[agent]\nhigh_confidence_threshold = 0.92\n\n[agent.llm]\nuse_llm_reporter = false\n',
                encoding="utf-8",
            )
            with patch.dict(os.environ, self._clean_env(), clear=True):
                resolved = GraphConfig.load(local=local, central_path=agent_toml)

        # Overridden by central agent.toml
        self.assertEqual(resolved.high_confidence_threshold, 0.92)
        self.assertFalse(resolved.llm.use_llm_reporter)
        # Preserved from local config
        self.assertEqual(resolved.illegible_confidence_threshold, 0.35)
        self.assertEqual(resolved.default_currency, "USD")
        self.assertEqual(resolved.llm.provider, "openai")
        self.assertEqual(resolved.llm.model, "gpt-4o-mini")

    def test_settings_toml_and_agent_toml_precedence(self) -> None:
        local = GraphConfig(default_currency="USD", high_confidence_threshold=0.7)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "settings.toml").write_text(
                '[app]\ncurrency = "EUR"\n',
                encoding="utf-8",
            )
            agent_toml = tmp_dir / "agent.toml"
            agent_toml.write_text(
                "[agent]\nhigh_confidence_threshold = 0.9\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, self._clean_env(), clear=True):
                resolved = GraphConfig.load(local=local, central_path=agent_toml)

        # Sibling settings.toml overrode local default_currency; agent.toml overrode threshold
        self.assertEqual(resolved.default_currency, "EUR")
        self.assertEqual(resolved.high_confidence_threshold, 0.9)

        # When agent.toml also specifies default_currency, agent.toml wins over settings.toml
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            (tmp_dir / "settings.toml").write_text('[app]\ncurrency = "EUR"\n', encoding="utf-8")
            agent_toml = tmp_dir / "agent.toml"
            agent_toml.write_text('[agent]\ndefault_currency = "INR"\n', encoding="utf-8")
            with patch.dict(os.environ, self._clean_env(), clear=True):
                resolved2 = GraphConfig.load(local=local, central_path=agent_toml)

        self.assertEqual(resolved2.default_currency, "INR")

    def test_env_config_dir_overrides_local_config_in_build_graph(self) -> None:
        extraction = ExtractionResult(
            intent=Intent.ADD_LOAN,
            entities=ExtractedEntities(user_query="Ramesh", amount=500.0),
        )
        matches = {"ramesh": [UserMatch(user_id="u1", display_name="Ramesh", similarity=0.98)]}
        local_cfg = GraphConfig(high_confidence_threshold=0.6)

        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "agent.toml").write_text(
                "[agent]\nhigh_confidence_threshold = 0.95\n",
                encoding="utf-8",
            )
            env = self._clean_env()
            env[ENV_CONFIG_DIR] = tmp
            with patch.dict(os.environ, env, clear=True):
                recorder = RecordingTools(matches_by_query=matches)
                graph = build_graph(
                    tools=recorder.as_agent_tools(),
                    extractor=StubExtractor(extraction),
                    config=local_cfg,
                )
                runner = AgentRunner(graph)
                # 0.85 would auto-execute under local (0.6), but central (0.95) forces confirmation
                turn = runner.start_turn(
                    transcript="Ramesh 500 udhaar",
                    stt_confidence=0.85,
                    thread_id="cfg-override-test",
                )

        self.assertEqual(turn.status, SessionStatus.NEEDS_CONFIRMATION)
        assert turn.confirmation is not None
        self.assertIn("low_stt_confidence", turn.confirmation.reasons)

    def test_missing_explicit_central_path_raises(self) -> None:
        with (
            patch.dict(os.environ, self._clean_env(), clear=True),
            self.assertRaises(FileNotFoundError),
        ):
            GraphConfig.load(central_path="nonexistent/agent.toml")

    def test_workspace_central_config_files_load_cleanly(self) -> None:
        config_dir = _REPO_ROOT / "config"
        with patch.dict(os.environ, self._clean_env(), clear=True):
            cfg = GraphConfig.load(
                central_path=config_dir / "agent.toml",
                settings_path=config_dir / "settings.toml",
            )
        self.assertEqual(cfg.default_currency, "INR")
        self.assertEqual(cfg.llm.provider, "gemini")
        self.assertEqual(cfg.llm.model, "gemini-3.5-flash-lite")
        self.assertFalse(cfg.llm.use_llm_reporter)


if __name__ == "__main__":
    unittest.main()
