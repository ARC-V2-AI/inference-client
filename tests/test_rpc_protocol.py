from __future__ import annotations

import json

import pytest

from arc_v2_inference_client.rpc.protocol import (
    PROTOCOL_VERSION,
    RpcFault,
    encode_message,
    parse_message,
    success_response,
)


def test_jsonl_round_trip() -> None:
    original = {
        "jsonrpc": "2.0", "id": "request-1", "method": "system.ping",
        "params": {"hello": "world"},
    }
    assert parse_message(encode_message(original)) == original


def test_parse_rejects_invalid_json() -> None:
    with pytest.raises(RpcFault) as error:
        parse_message("{not-json}\n")
    assert error.value.code == -32700


def test_parse_rejects_non_json_rpc_message() -> None:
    with pytest.raises(RpcFault) as error:
        parse_message(json.dumps({"method": "system.ping"}))
    assert error.value.code == -32600


def test_response_and_protocol_version_are_stable() -> None:
    assert PROTOCOL_VERSION.startswith("1.")
    assert success_response("42", {"ok": True}) == {
        "jsonrpc": "2.0", "id": "42", "result": {"ok": True}
    }
