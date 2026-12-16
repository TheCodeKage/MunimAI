"""CLI entrypoint for running the MunimAI FastAPI server (always ``workers=1``)."""

from __future__ import annotations

import argparse

import uvicorn

from api.config import AppSettings


def main(argv: list[str] | None = None) -> None:
    settings = AppSettings.load()
    parser = argparse.ArgumentParser(description="Run the MunimAI FastAPI orchestration server.")
    parser.add_argument("--host", default=settings.server.host, help="Bind host address.")
    parser.add_argument("--port", type=int, default=settings.server.port, help="Bind TCP port.")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for local development (recommend MUNIMAI_WHATSAPP_ENABLED=false).",
    )
    args = parser.parse_args(argv)

    # Always workers=1 because WPP_Whatsapp holds an exclusive lock on the Chrome token profile.
    uvicorn.run(
        "api.main:app",
        host=args.host,
        port=args.port,
        workers=1,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
