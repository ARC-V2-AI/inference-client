from __future__ import annotations

import asyncio
import io
import json
from dataclasses import dataclass
from typing import Any

import arc_v2_inference_client.rpc.server as rpc_server
from arc_v2_inference_client.rpc.server import RpcServer
from arc_v2_inference_client.tools import ensure_tool


class FakeNotes:
    def __init__(self) -> None:
        self.items: dict[str, dict[str, Any]] = {}

    def add(self, content: str, **kwargs: Any) -> dict[str, Any]:
        note = {"id": "note-1", "content": content, **kwargs}
        self.items[note["id"]] = note
        return note

    def update(self, note_id: str, **kwargs: Any) -> dict[str, Any]:
        self.items[note_id].update(kwargs)
        return self.items[note_id]

    def get(self, note_id: str) -> dict[str, Any]:
        return self.items[note_id]

    def search(self, query: str = "", **kwargs: Any) -> list[dict[str, Any]]:
        return [item for item in self.items.values() if query in item["content"]]

    def clear(self, note_id: str | None = None) -> int:
        if note_id:
            return int(self.items.pop(note_id, None) is not None)
        count = len(self.items)
        self.items.clear()
        return count


class FakeContext:
    id = "context-1"
    client_id = "client-1"
    session_id = None
    released = False

    async def status(self) -> dict[str, Any]:
        return {"status": "active"}

    async def suspend(self) -> dict[str, Any]:
        return {"status": "suspended"}

    async def resume(self) -> dict[str, Any]:
        return {"status": "active"}

    async def release(self) -> dict[str, Any]:
        self.released = True
        return {"released": True}


@dataclass
class FakeStreamEvent:
    type: str
    text: str


class FakeAgent:
    def __init__(self, *, tools: list[Any], event_callback: Any, **options: Any) -> None:
        self.notes = FakeNotes()
        self.runtime_context = None
        self.tools = {item.name: item for item in tools}
        self.available_tool_names = tuple(self.tools)
        self.memory_enabled = bool(options.get("memory", False))
        self.memory_namespace = options.get("memory_namespace", "default")
        self.session_id = options.get("session_id")
        self.title = options.get("title", "New conversation")
        self.warning = None
        self._messages: list[dict[str, Any]] = []
        self.attachments: list[dict[str, Any]] = []
        self.last_request_id = None
        self.event_callback = event_callback
        self.options = options
        self.last_result = None

    @property
    def messages(self) -> list[dict[str, Any]]:
        return list(self._messages)

    def add_attachment_reference(self, reference: dict[str, Any]) -> None:
        self.attachments.append(dict(reference))

    async def compact(self, **kwargs: Any) -> dict[str, Any]:
        return {"compacted": True, **kwargs}

    async def run(self, prompt: str, **kwargs: Any) -> dict[str, Any]:
        self._messages.append({"role": "user", "content": prompt})
        self.last_result = {"text": f"answer: {prompt}"}
        return self.last_result

    async def stream(self, prompt: str, **kwargs: Any):
        yield FakeStreamEvent("text", f"stream: {prompt}")
        self.last_result = {"text": f"stream: {prompt}"}

    async def initialize(self) -> "FakeAgent":
        return self

    async def aflush_events(self) -> None:
        return None

    async def areset(self) -> None:
        self.runtime_context = None

    async def create_runtime_context(self) -> FakeContext:
        self.runtime_context = FakeContext()
        return self.runtime_context

    def add_tools(self, tools: list[Any]) -> None:
        for item in tools:
            spec = ensure_tool(item)
            self.tools[spec.name] = spec

    def set_available_tools(self, names: list[str]) -> None:
        unknown = set(names).difference(self.tools)
        if unknown:
            raise ValueError(f"unknown tools: {unknown}")
        self.available_tool_names = tuple(name for name in self.tools if name in set(names))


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



def test_agent_notes_and_runtime_context_methods() -> None:
    async def run() -> None:
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=io.StringIO())
        created = await server._create_agent({"options": {}, "tools": []})
        agent_id = created["agent_id"]

        note = await server._dispatch(
            "agent.notes.add", {"agent_id": agent_id, "content": "keep the API stable"}, "1"
        )
        assert note["content"] == "keep the API stable"
        matches = await server._dispatch(
            "agent.notes.search", {"agent_id": agent_id, "query": "API"}, "2"
        )
        assert len(matches) == 1

        context = await server._dispatch("agent.context.create", {"agent_id": agent_id}, "3")
        assert context["context_id"] == "context-1"
        assert await server._dispatch("agent.context.status", {"agent_id": agent_id}, "4") == {
            "status": "active"
        }
        await server._dispatch("agent.context.suspend", {"agent_id": agent_id}, "5")
        await server._dispatch("agent.context.resume", {"agent_id": agent_id}, "6")
        await server._dispatch("agent.context.release", {"agent_id": agent_id}, "7")
        try:
            await server._dispatch("agent.context.status", {"agent_id": agent_id}, "8")
        except Exception as exc:
            assert "no active Runtime context" in str(exc)
        else:
            raise AssertionError("released Runtime context should no longer be accessible")

    asyncio.run(run())



def test_read_frame_rejects_oversized_input_without_consuming_next_frame(monkeypatch: Any) -> None:
    async def run() -> None:
        monkeypatch.setattr(rpc_server, "MAX_MESSAGE_BYTES", 8)
        server = RpcServer(
            client=FakeClient(),
            input_stream=io.StringIO("123456789\n{}\n"),
            output_stream=io.StringIO(),
        )
        assert await server._read_frame() is None
        assert await server._read_frame() == "{}\n"

    asyncio.run(run())



def test_agent_chat_and_stream_dispatch() -> None:
    async def run() -> None:
        output = io.StringIO()
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=output)
        created = await server._create_agent({"options": {}, "tools": []})
        agent_id = created["agent_id"]

        result = await server._dispatch_agent(
            "agent.chat",
            {"agent_id": agent_id, "prompt": "hello", "options": {}},
            "chat-1",
        )
        assert result == {"text": "answer: hello"}

        stream_result = await server._dispatch_agent(
            "agent.stream",
            {"agent_id": agent_id, "prompt": "world", "options": {}},
            "stream-1",
        )
        assert stream_result == {"text": "stream: world"}
        frames = [json.loads(line) for line in output.getvalue().splitlines()]
        stream_frames = [frame for frame in frames if frame.get("method") == "rpc.event"]
        assert len(stream_frames) == 1
        assert stream_frames[0]["params"]["request_id"] == "stream-1"
        assert stream_frames[0]["params"]["event"]["text"] == "stream: world"

    asyncio.run(run())



def test_agent_info_compaction_and_attachment_methods() -> None:
    async def run() -> None:
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=io.StringIO())
        created = await server._create_agent({"options": {}, "tools": []})
        agent_id = created["agent_id"]

        info = await server._dispatch_agent("agent.info", {"agent_id": agent_id}, "1")
        assert info["agent_id"] == agent_id
        assert info["message_count"] == 0

        compacted = await server._dispatch_agent(
            "agent.compact",
            {"agent_id": agent_id, "keep_recent_turns": 3},
            "2",
        )
        assert compacted == {"compacted": True, "keep_recent_turns": 3, "max_summary_tokens": 512}

        attached = await server._dispatch_agent(
            "agent.attachment.add_reference",
            {"agent_id": agent_id, "reference": {"uri": "arc://asset/1"}},
            "3",
        )
        assert attached == {"attached": True, "attachment_count": 1}

    asyncio.run(run())


def test_native_capabilities_can_be_toggled_without_recreating_agent() -> None:
    async def run() -> None:
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=io.StringIO())
        created = await server._create_agent({
            "options": {},
            "tools": [{
                "name": "host_echo",
                "description": "Host callback remains registered",
                "parameters": {"type": "object", "properties": {}},
            }],
        })
        agent_id = created["agent_id"]
        entry = server._agents[agent_id]
        original_agent = entry.agent

        state = await server._dispatch(
            "agent.capabilities.enable",
            {"agent_id": agent_id, "names": ["memory"]},
            "1",
        )
        assert state["capabilities"]["memory"]["enabled"] is True
        assert entry.agent is original_agent
        assert "memory" in entry.agent.available_tool_names
        assert "host_echo" in entry.agent.available_tool_names

        state = await server._dispatch(
            "agent.capabilities.disable",
            {"agent_id": agent_id, "names": ["memory"]},
            "2",
        )
        assert state["capabilities"]["memory"]["enabled"] is False
        assert "memory" not in entry.agent.available_tool_names
        assert "host_echo" in entry.agent.available_tool_names

        state = await server._dispatch(
            "agent.capabilities.enable",
            {"agent_id": agent_id, "names": ["memory"]},
            "3",
        )
        assert state["capabilities"]["memory"]["enabled"] is True
        assert entry.agent is original_agent

    asyncio.run(run())


def test_workspace_capability_requires_root_at_agent_creation() -> None:
    async def run() -> None:
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=io.StringIO())
        try:
            await server._create_agent({
                "options": {},
                "capabilities": {"files": True},
                "tools": [],
            })
        except Exception as exc:
            assert "workspace.root" in str(exc)
        else:
            raise AssertionError("workspace capabilities must require workspace.root")

    asyncio.run(run())


def test_legacy_tools_set_keeps_its_response_shape_with_capability_registry() -> None:
    async def run() -> None:
        server = RpcServer(client=FakeClient(), input_stream=io.StringIO(), output_stream=io.StringIO())
        created = await server._create_agent({"options": {}, "tools": []})
        result = await server._dispatch(
            "agent.tools.set",
            {"agent_id": created["agent_id"], "names": ["notes"]},
            "1",
        )
        assert result == {"available": ["notes"]}

    asyncio.run(run())

