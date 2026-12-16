"""Command-line entry point for running the MunimAI WhatsApp voice-note listener."""

from __future__ import annotations

import argparse
import asyncio
import logging
import signal
from collections.abc import Sequence
from pathlib import Path

from whatsapp.config import DEFAULT_CONFIG_PATH, WhatsAppConfig
from whatsapp.listener import WhatsAppVoiceNoteListener


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="munim-whatsapp",
        description=(
            "Listen for WhatsApp voice notes sent to self, save them in the audio directory, "
            "and POST their file location to a configurable URL."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to TOML settings file (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=Path(".env"),
        help="Path to .env file for environment overrides (default: .env)",
    )
    parser.add_argument(
        "--webhook-url",
        dest="webhook_url",
        help="Override the target URL that receives the stored audio location.",
    )
    parser.add_argument(
        "--audio-dir",
        type=Path,
        dest="audio_dir",
        help="Override the directory where voice notes are saved (default: data/audio).",
    )
    parser.add_argument(
        "--session",
        dest="session_name",
        help="Override the WPP_Whatsapp session name.",
    )
    parser.add_argument(
        "--token-dir",
        type=Path,
        dest="token_dir",
        help="Override the directory where browser session tokens are stored.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        default=None,
        help="Run the WhatsApp Web browser headlessly.",
    )
    parser.add_argument(
        "--include-audio-files",
        action="store_true",
        default=None,
        help="Also store standard audio attachments (type='audio') in addition to voice notes ('ptt').",
    )
    parser.add_argument(
        "--self-chat-id",
        action="append",
        dest="self_chat_ids",
        help="Explicit self WhatsApp JID or phone number (may be repeated).",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"),
        help="Logging verbosity (default: INFO).",
    )
    return parser


def resolve_config(args: argparse.Namespace) -> WhatsAppConfig:
    config = WhatsAppConfig.load(
        config_path=args.config,
        dotenv_path=args.env_file,
    )
    overrides: dict[str, object] = {}
    if args.webhook_url:
        overrides["webhook_url"] = args.webhook_url
    if args.audio_dir is not None:
        overrides["audio_dir"] = args.audio_dir
    if args.session_name:
        overrides["session_name"] = args.session_name
    if args.token_dir is not None:
        overrides["token_dir"] = args.token_dir
    if args.headless is not None:
        overrides["headless"] = args.headless
    if args.include_audio_files is not None:
        overrides["include_audio_files"] = args.include_audio_files
    if args.self_chat_ids:
        overrides["self_chat_ids"] = tuple(config.self_chat_ids) + tuple(args.self_chat_ids)
    return config.with_overrides(**overrides) if overrides else config


async def _run_listener(config: WhatsAppConfig) -> None:
    listener = WhatsAppVoiceNoteListener(config)
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, lambda: asyncio.create_task(listener.stop()))
        except NotImplementedError:
            # Windows ProactorEventLoop does not implement add_signal_handler;
            # KeyboardInterrupt is caught in main().
            pass

    await listener.run_forever()


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    )

    config = resolve_config(args)
    try:
        asyncio.run(_run_listener(config))
    except KeyboardInterrupt:
        logging.getLogger("whatsapp.cli").info("Interrupted by user, shutting down.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
