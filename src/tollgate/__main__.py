"""`python -m tollgate`: run the gateway with the config at $TOLLGATE_CONFIG (default ./config.yaml)."""

from __future__ import annotations

import logging
import os

import uvicorn

from tollgate.app import create_app
from tollgate.config import load_settings


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    settings = load_settings(os.environ.get("TOLLGATE_CONFIG", "config.yaml"))
    uvicorn.run(
        create_app(settings),
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8080")),
        log_level=os.environ.get("LOG_LEVEL", "info").lower(),
        access_log=False,
    )


if __name__ == "__main__":
    main()
