"""Environment-backed configuration for ARC inference and memory services."""
from __future__ import annotations

import math
import os
from dataclasses import dataclass
from collections.abc import Mapping


def _positive_int(env: Mapping[str, str], key: str, default: int, *, maximum: int | None = None) -> int:
    raw = env.get(key)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be a positive integer, got {raw!r}") from exc
    if value <= 0 or (maximum is not None and value > maximum):
        bound = f" and <= {maximum}" if maximum is not None else ""
        raise ValueError(f"{key} must be > 0{bound}")
    return value


def _positive_float(env: Mapping[str, str], key: str, default: float) -> float:
    raw = env.get(key)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{key} must be a positive number, got {raw!r}") from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a finite number greater than zero")
    return value


@dataclass(frozen=True, slots=True)
class ClientConfig:
    """Connection settings for both independently hosted ARC services.

    Explicit constructor arguments take precedence over this configuration.
    Environment variables:
      ARC_RUNTIME_URL / ARC_INFERENCE_URL
      ARC_RUNTIME_API_KEY / ARC_INFERENCE_API_KEY
      ARC_RUNTIME_TIMEOUT
      ARC_MEMORY_URL / ARC_MEMORY_BASE_URL
      ARC_MEMORY_API_TOKEN
      ARC_MEMORY_TIMEOUT
      ARC_SESSION_DB_PATH
      ARC_FILE_MAX_BYTES
    """

    runtime_url: str = "http://127.0.0.1:7842"
    runtime_api_key: str | None = None
    runtime_timeout: float = 120.0
    memory_url: str = "http://127.0.0.1:7843"
    memory_api_token: str | None = None
    memory_timeout: float = 10.0
    session_db_path: str = "~/.arc/sessions.sqlite3"
    file_max_bytes: int = 20 * 1024 * 1024

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "ClientConfig":
        values = os.environ if env is None else env
        return cls(
            runtime_url=(
                values.get("ARC_RUNTIME_URL")
                or values.get("ARC_INFERENCE_URL")
                or "http://127.0.0.1:7842"
            ),
            runtime_api_key=(
                values.get("ARC_RUNTIME_API_KEY")
                or values.get("ARC_INFERENCE_API_KEY")
                or None
            ),
            runtime_timeout=_positive_float(values, "ARC_RUNTIME_TIMEOUT", 120.0),
            memory_url=(
                values.get("ARC_MEMORY_URL")
                or values.get("ARC_MEMORY_BASE_URL")
                or "http://127.0.0.1:7843"
            ),
            memory_api_token=values.get("ARC_MEMORY_API_TOKEN") or None,
            memory_timeout=_positive_float(values, "ARC_MEMORY_TIMEOUT", 10.0),
            session_db_path=values.get("ARC_SESSION_DB_PATH", "~/.arc/sessions.sqlite3"),
            file_max_bytes=_positive_int(values, "ARC_FILE_MAX_BYTES", 20 * 1024 * 1024,
                                         maximum=20 * 1024 * 1024),
        )
