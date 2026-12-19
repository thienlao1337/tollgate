"""tollgate-keygen: the snippet it prints must be a working config entry."""

import hashlib
import sys

import pytest
import yaml

from tollgate import keys
from tollgate.config import KeyConfig


def run_keygen(monkeypatch, capsys, *argv: str) -> tuple[str, dict]:
    monkeypatch.setattr(sys, "argv", ["tollgate-keygen", *argv])
    keys.main()
    out = capsys.readouterr().out
    key = out.split("API key (shown once, give it to the client): ")[1].split()[0]
    snippet = out.split("Add to the 'keys' list in your config:\n")[1]
    entry = yaml.safe_load(snippet)[0]
    return key, entry


def test_new_key_matches_its_hash():
    key, digest = keys.new_key()
    assert key.startswith("tg-") and len(key) > 40
    assert keys.new_key()[0] != key
    assert hashlib.sha256(key.encode()).hexdigest() == digest


@pytest.mark.parametrize("name", ["mobile-app", "ops: prod", "#team", 'o\'brien "quoted"'])
def test_printed_snippet_is_a_valid_key_entry(monkeypatch, capsys, name):
    key, entry = run_keygen(monkeypatch, capsys, name, "--rpm", "120", "--daily-budget-usd", "2.5")
    config = KeyConfig.model_validate(entry)
    assert config.name == name
    assert config.rpm == 120
    assert config.daily_budget_usd == 2.5
    assert config.key_sha256 == hashlib.sha256(key.encode()).hexdigest()


def test_budget_is_optional(monkeypatch, capsys):
    _key, entry = run_keygen(monkeypatch, capsys, "batch")
    assert "daily_budget_usd" not in entry
    assert KeyConfig.model_validate(entry).rpm == 60
