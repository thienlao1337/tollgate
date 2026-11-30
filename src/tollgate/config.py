"""Gateway configuration, loaded from a YAML file.

`${VAR}` and `${VAR:-default}` inside the file are replaced with environment variables, so
provider secrets never have to be written into the config itself.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

_ENV_PATTERN = re.compile(r"\$\{([A-Z0-9_]+)(?::-([^}]*))?\}")


class ProviderConfig(BaseModel):
    type: Literal["openai", "anthropic", "mock"]
    base_url: str = ""
    api_key: str = ""
    timeout_s: float = 60.0
    # mock provider only: simulated latency and failures for demos and failure drills
    latency_ms: int = Field(default=0, ge=0)
    latency_jitter_ms: int = Field(default=0, ge=0)
    fail_with_status: int | None = None
    fail_rate: float = Field(default=0.0, ge=0, le=1)  # share of calls that fail with HTTP 503


class Target(BaseModel):
    provider: str
    model: str


class RouteConfig(BaseModel):
    targets: Annotated[list[Target], Field(min_length=1)]
    default_max_tokens: int = 1024


class Price(BaseModel):
    """USD per one million tokens."""

    input: float = Field(ge=0)
    output: float = Field(ge=0)


class KeyConfig(BaseModel):
    name: str
    key_sha256: str
    rpm: int = Field(default=60, gt=0)
    daily_budget_usd: float | None = Field(default=None, gt=0)
    routes: list[str] | None = None  # None = every route

    @field_validator("key_sha256", mode="before")
    @classmethod
    def _not_a_number(cls, value: Any) -> Any:
        if isinstance(value, int):
            raise ValueError("key_sha256 was read as a number: put the digest in quotes in the YAML file")
        return value

    @field_validator("key_sha256")
    @classmethod
    def _hex_digest(cls, value: str) -> str:
        value = value.strip().lower()
        if not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("key_sha256 must be a 64-character hex SHA-256 digest (see tollgate-keygen)")
        return value


class CacheConfig(BaseModel):
    enabled: bool = True
    ttl_s: int = Field(default=3600, gt=0)
    # False: each API key sees only its own cached responses.
    shared_between_keys: bool = False


class RetryConfig(BaseModel):
    attempts_per_target: int = Field(default=2, ge=1)
    base_delay_s: float = Field(default=0.25, ge=0)
    max_delay_s: float = Field(default=4.0, ge=0)


class BreakerConfig(BaseModel):
    failure_threshold: int = Field(default=5, ge=1)
    cooldown_s: float = Field(default=30.0, ge=0)


class Settings(BaseModel):
    redis_url: str = "redis://localhost:6379/0"
    providers: dict[str, ProviderConfig]
    routes: dict[str, RouteConfig]
    keys: list[KeyConfig]
    prices: dict[str, Price] = {}
    cache: CacheConfig = CacheConfig()
    retry: RetryConfig = RetryConfig()
    breaker: BreakerConfig = BreakerConfig()

    @model_validator(mode="after")
    def _references_exist(self) -> Settings:
        for route_name, route in self.routes.items():
            for target in route.targets:
                if target.provider not in self.providers:
                    raise ValueError(f"route '{route_name}' uses unknown provider '{target.provider}'")
        names = [k.name for k in self.keys]
        if len(names) != len(set(names)):
            raise ValueError("API key names must be unique")
        for key in self.keys:
            for route_name in key.routes or []:
                if route_name not in self.routes:
                    raise ValueError(f"key '{key.name}' allows unknown route '{route_name}'")
        return self


def _expand_env(value: Any, env: dict[str, str]) -> Any:
    """Substitute ${VAR} references inside string values, after YAML parsing.

    Substituting into the raw text instead would let an empty variable turn `api_key: ${KEY:-}`
    into a YAML null, and a value containing ':' or '#' change the document's structure.
    """
    if isinstance(value, dict):
        return {k: _expand_env(v, env) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env(v, env) for v in value]
    if not isinstance(value, str):
        return value

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in env:
            return env[name]
        if default is not None:
            return default
        raise ValueError(f"environment variable {name} is not set and has no default")

    return _ENV_PATTERN.sub(replace, value)


def load_settings(path: str | Path, env: dict[str, str] | None = None) -> Settings:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return Settings.model_validate(_expand_env(raw, dict(os.environ) if env is None else env))
