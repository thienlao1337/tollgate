"""`python -m tollgate`: run the gateway with the config at $TOLLGATE_CONFIG (default ./config.yaml)."""

from __future__ import annotations

import logging
import os

import uvicorn

from tollgate.app import create_app
from tollgate.config import load_settings


def _env(name: str, default: str) -> str:
    """The variable's value, or the default when it is unset or empty."""
    return os.environ.get(name, "").strip() or default


def main() -> None:
    # `logging` only knows upper-case names and uvicorn only lower-case ones;
    # LOG_LEVEL=info and LOG_LEVEL=INFO must both work.
    log_level = _env("LOG_LEVEL", "info")
    logging.basicConfig(level=log_level.upper(), format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = load_settings(_env("TOLLGATE_CONFIG", "config.yaml"))
    uvicorn.run(
        create_app(settings),
        host=_env("HOST", "0.0.0.0"),
        port=int(_env("PORT", "8080")),
        log_level=log_level.lower(),
        access_log=False,
    )


if __name__ == "__main__":
    main()
