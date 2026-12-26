"""Conversion of SDK values to JSON-compatible RPC payloads."""
from __future__ import annotations

import base64
import dataclasses
import enum
from collections.abc import Mapping
from typing import Any


def to_jsonable(value: Any, *, _depth: int = 0) -> Any:
    """Convert common SDK result types to JSON values without leaking internals."""
    if _depth > 40:
        raise ValueError("RPC result nesting exceeds 40 levels")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, enum.Enum):
        return to_jsonable(value.value, _depth=_depth + 1)
    if isinstance(value, bytes):
        return {
            "$type": "bytes",
            "encoding": "base64",
            "data": base64.b64encode(value).decode("ascii"),
        }
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return to_jsonable(dataclasses.asdict(value), _depth=_depth + 1)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        try:
            return to_jsonable(model_dump(mode="json"), _depth=_depth + 1)
        except TypeError:
            return to_jsonable(model_dump(), _depth=_depth + 1)
    if isinstance(value, Mapping):
        return {
            str(key): to_jsonable(item, _depth=_depth + 1)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [to_jsonable(item, _depth=_depth + 1) for item in value]
    fields = getattr(value, "__dict__", None)
    if isinstance(fields, dict):
        public = {
            key: item for key, item in fields.items()
            if isinstance(key, str) and not key.startswith("_") and not callable(item)
        }
        if public:
            return to_jsonable(public, _depth=_depth + 1)
    return str(value)
