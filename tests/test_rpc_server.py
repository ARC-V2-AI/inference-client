from __future__ import annotations

import asyncio
import io
import json
from typing import Any

from arc_v2_inference_client.rpc.server import RpcServer


class FakeAgent:
    def __init__(self, *, tools: list[Any], event_callback: Any, **options: Any) -> None:
        self.tools = {item.name: item for item in tools}
        self.available_tool_names = tuple(self.tools)
        self.memory_enabled = bool(options.get("memory", False))
        self.session_id = options.get("session_id")
        self.event_callback = event_callback
        self.options = options

    async def initialize(self) -> "FakeAgent":
        return self

    async def aflush_events(self) -> None:
        return None

    async def areset(self) -> None:
        return None

    def set_available_tools(self, names: list[str]) -> None:
        unknown = set(names).difference(self.tools)
        if unknown:
            raise ValueError(f"unknown tools: {unknown}")
        self.available_tool_names = tuple(names)


class FakeSessions:
    async def list(self, **kwargs: Any) -> list[Any]:
        return []


class FakeClient:
    def __init__(self) -> None:
        self.sessions = FakeSessions()
        self.memory = object()
        self.runtime = object()

    def agent(self, **kwargs: Any) -> FakeAgent:
        return FakeAgent(**kwargs)

    async def aclose(self) -> None:
        return None


def test_handshake_and_ping_dispatch() -> None:
    async def run() -> None:
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=io.StringIO())
        handshake = await server._dispatch("rpc.handshake", {}, "1")
        ping = await server._dispatch("system.ping", {}, "2")
        assert handshake["protocol"] == "arc-inference-rpc"
        assert handshake["protocol_version"].startswith("1.")
        assert "agent.stream" in handshake["capabilities"]
        assert ping == {"ok": True}

    asyncio.run(run())


def test_create_agent_registers_host_tool_proxy() -> None:
    async def run() -> None:
        output = io.StringIO()
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=output)
        created = await server._create_agent({
            "options": {"instructions": "Use tools", "memory": True},
            "tools": [{
                "name": "host_echo",
                "description": "Echo through the TypeScript host",
                "parameters": {
                    "type": "object",
                    "properties": {"value": {"type": "string"}},
                    "required": ["value"],
                },
            }],
        })
        assert created["memory_enabled"] is True
        assert "host_echo" in created["registered_tools"]

        agent = server._agents[created["agent_id"]].agent
        tool = agent.tools["host_echo"]
        task = asyncio.create_task(tool.aexecute('{"value":"hello"}'))
        await asyncio.sleep(0)
        request = json.loads(output.getvalue().splitlines()[0])
        assert request["method"] == "host.tool.execute"
        assert request["params"]["arguments"] == {"value": "hello"}
        server._resolve_host_response({
            "jsonrpc": "2.0", "id": request["id"], "result": "hello from host"
        })
        assert await task == "hello from host"

    asyncio.run(run())


def test_unknown_rpc_method_is_reported() -> None:
    async def run() -> None:
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=io.StringIO())
        try:
            await server._dispatch("does.not.exist", {}, "1")
        except Exception as exc:
            assert "Method not found" in str(exc)
        else:
            raise AssertionError("unknown method should fail")

    asyncio.run(run())


def test_builtin_tool_names_cannot_be_overridden() -> None:
    async def run() -> None:
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=io.StringIO())
        try:
            await server._create_agent({
                "options": {},
                "tools": [{
                    "name": "memory",
                    "description": "Override ARC Memory",
                    "parameters": {"type": "object", "properties": {}},
                }],
            })
        except Exception as exc:
            assert "reserved" in str(exc)
        else:
            raise AssertionError("the built-in memory tool must not be overridden")

    asyncio.run(run())
