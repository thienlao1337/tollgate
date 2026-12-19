"""`python -m tollgate` reads its settings from the environment."""

from __future__ import annotations

import logging

import pytest

import tollgate.__main__ as entry


@pytest.fixture
def captured(monkeypatch):
    calls: dict[str, object] = {}
    monkeypatch.setattr(entry, "load_settings", lambda path: calls.setdefault("config", path))
    monkeypatch.setattr(entry, "create_app", lambda settings: "app")
    monkeypatch.setattr(entry.uvicorn, "run", lambda app, **kwargs: calls.update(kwargs))
    monkeypatch.setattr(logging, "basicConfig", lambda **kwargs: calls.setdefault("logging", kwargs))
    return calls


@pytest.mark.parametrize("level", ["info", "INFO", "Warning"])
def test_log_level_in_any_case(monkeypatch, captured, level):
    monkeypatch.setenv("LOG_LEVEL", level)
    entry.main()
    assert captured["logging"]["level"] == level.upper()
    assert captured["log_level"] == level.lower()


def test_empty_variables_use_defaults(monkeypatch, captured):
    for name in ("LOG_LEVEL", "PORT", "HOST", "TOLLGATE_CONFIG"):
        monkeypatch.setenv(name, "")
    entry.main()
    assert captured["port"] == 8080
    assert captured["host"] == "0.0.0.0"
    assert captured["config"] == "config.yaml"
    assert captured["log_level"] == "info"
