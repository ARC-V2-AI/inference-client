"""JSON-RPC 2.0 message helpers for the ARC stdio bridge.

The transport uses one UTF-8 JSON object per line (JSONL). stdout is reserved
for protocol frames; diagnostics belong on stderr.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

JSONRPC_VERSION = "2.0"
PROTOCOL_NAME = "arc-inference-rpc"
PROTOCOL_VERSION = "1.0.0"
# Audio payloads are base64 encoded across JSONL and may reach 20 MiB raw.
MAX_MESSAGE_BYTES = 32 * 1024 * 1024


class RpcFault(Exception):
    """An expected JSON-RPC error that can safely be returned to the caller."""

    def __init__(self, code: int, message: str, data: Any | None = None) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = message
        self.data = data

    def as_object(self, request_id: str | int | None) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            error["data"] = self.data
        return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "error": error}


def parse_message(line: str) -> dict[str, Any]:
    """Parse and validate a JSON-RPC message received from the transport."""
    try:
        value = json.loads(line)
    except json.JSONDecodeError as exc:
        raise RpcFault(-32700, "Parse error", {"detail": str(exc)}) from exc

    if not isinstance(value, dict) or value.get("jsonrpc") != JSONRPC_VERSION:
        raise RpcFault(-32600, "Invalid Request", {"detail": "Expected a JSON-RPC 2.0 object"})

    if "method" in value:
        if not isinstance(value.get("method"), str) or not value["method"]:
            raise RpcFault(-32600, "Invalid Request", {"detail": "method must be a non-empty string"})
        params = value.get("params", {})
        if not isinstance(params, (dict, list)):
            raise RpcFault(-32600, "Invalid Request", {"detail": "params must be an object or array"})
    elif "id" in value and ("result" in value or "error" in value):
        if "error" in value and not isinstance(value["error"], dict):
            raise RpcFault(-32600, "Invalid Request", {"detail": "error must be an object"})
    else:
        raise RpcFault(-32600, "Invalid Request", {"detail": "Expected request or response message"})

    if "id" in value and value["id"] is not None and not isinstance(value["id"], (str, int)):
        raise RpcFault(-32600, "Invalid Request", {"detail": "id must be a string, integer, or null"})
    return value


def encode_message(value: Mapping[str, Any]) -> str:
    """Encode a single compact JSONL frame."""
    try:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
    except (TypeError, ValueError) as exc:
        raise RpcFault(-32603, "Failed to serialize RPC message", {"detail": str(exc)}) from exc


def success_response(request_id: str | int | None, result: Any) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": request_id, "result": result}


def error_response(
    request_id: str | int | None,
    code: int,
    message: str,
    data: Any | None = None,
) -> dict[str, Any]:
    return RpcFault(code, message, data).as_object(request_id)
