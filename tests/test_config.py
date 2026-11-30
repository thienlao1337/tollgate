from pathlib import Path

import pytest
from pydantic import ValidationError

from tollgate.config import load_settings

ROOT = Path(__file__).resolve().parent.parent

MINIMAL = """
redis_url: ${REDIS_URL:-redis://localhost:6379/0}
providers:
  openai: { type: openai, base_url: "https://api.openai.com/v1", api_key: "${OPENAI_API_KEY:-}" }
routes:
  fast: { targets: [{ provider: openai, model: m }] }
keys:
  - { name: a, key_sha256: "%s", rpm: "${RPM:-60}" }
""" % ("a" * 64)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_empty_default_stays_an_empty_string(tmp_path):
    settings = load_settings(write(tmp_path, MINIMAL), env={})
    assert settings.providers["openai"].api_key == ""
    assert settings.redis_url == "redis://localhost:6379/0"
    assert settings.keys[0].rpm == 60


def test_env_values_with_yaml_special_characters_are_kept_verbatim(tmp_path):
    secret = "sk-abc: #not-a-comment"
    settings = load_settings(write(tmp_path, MINIMAL), env={"OPENAI_API_KEY": secret, "RPM": "5"})
    assert settings.providers["openai"].api_key == secret
    assert settings.keys[0].rpm == 5


def test_missing_variable_without_default_is_an_error(tmp_path):
    with pytest.raises(ValueError, match="NOPE"):
        load_settings(write(tmp_path, MINIMAL.replace("${OPENAI_API_KEY:-}", "${NOPE}")), env={})


def test_references_are_validated(tmp_path):
    bad = MINIMAL.replace("provider: openai, model: m", "provider: missing, model: m")
    with pytest.raises(ValidationError, match="unknown provider"):
        load_settings(write(tmp_path, bad), env={})
    with pytest.raises(ValidationError, match="SHA-256"):
        load_settings(write(tmp_path, MINIMAL.replace("a" * 64, "not-a-hash")), env={})


@pytest.mark.parametrize("name", ["config.example.yaml", "deploy/config.demo.yaml"])
def test_shipped_configs_load_without_any_environment(name):
    settings = load_settings(ROOT / name, env={})
    assert settings.routes and settings.keys


def test_unquoted_numeric_digest_gets_a_helpful_error(tmp_path):
    with pytest.raises(ValidationError, match="quotes"):
        load_settings(write(tmp_path, MINIMAL.replace('"%s"' % ("a" * 64), "1" * 64)), env={})
