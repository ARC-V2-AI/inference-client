from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import threading

import httpx
import pytest

from arc_v2_inference_client import (
    Agent,
    AsyncInferenceClient,
    AsyncSessionStore,
    ClientConfig,
    InferenceClient,
    RuntimeEvent,
    SessionStore,
    tool,
)
from arc_v2_inference_client.notes import AgentNotes
from arc_v2_inference_client.python_tools import _Interpreter
from arc_v2_inference_client.tools import ensure_tool


def _config(tmp_path):
    return ClientConfig(
        session_db_path=str(tmp_path / "sessions.sqlite3"),
        file_max_bytes=1024 * 1024,
    )


def test_sqlite_session_store_persists_versioned_state_and_assets(tmp_path):
    store = SessionStore(tmp_path / "sessions.sqlite3")
    created = store.create(
        {"messages": [{"role": "user", "content": "hello"}]},
        title="Conversation",
    )
    assert created.state["schema_version"] == 1

    saved = store.save(created.id, {
        "schema_version": 1,
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "world"},
        ],
        "notes": {"notes": []},
    })
    reopened = SessionStore(tmp_path / "sessions.sqlite3")
    assert reopened.open(created.id)["messages"][-1]["content"] == "world"
    assert reopened.get(created.id).title == "Conversation"
    assert reopened.search("world")[0].id == created.id

    asset = reopened.archive_blob(b"binary asset", suffix=".bin")
    assert reopened.read_blob(asset) == b"binary asset"
    assert reopened.rename(created.id, "Renamed").title == "Renamed"
    assert reopened.delete(created.id)
    assert reopened.get(created.id) is None


@pytest.mark.asyncio
async def test_async_session_store_resume_and_asset_helpers(tmp_path):
    store = AsyncSessionStore(tmp_path / "async-resume.sqlite3")
    record = await store.create({"messages": [{"role": "user", "content": "async"}]})
    assert (await store.resume(record.id))["messages"][0]["content"] == "async"
    asset = await store.archive_blob(b"async asset", suffix=".bin")
    assert await store.read_blob(asset) == b"async asset"


@pytest.mark.asyncio
async def test_async_session_store_is_awaitable(tmp_path):
    store = AsyncSessionStore(tmp_path / "async.sqlite3")
    record = await store.create({"messages": []}, title="Async")
    assert (await store.open(record.id))["messages"] == []
    assert (await store.get(record.id)).title == "Async"
    assert await store.delete(record.id)


def test_notes_crud_search_and_deterministic_reminder():
    notes = AgentNotes(reminder_interval=2)
    item = notes.add("remember the API constraint", tags=["runtime"], priority=2)
    assert notes.search("api", tags=["runtime"])[0].id == item.id
    assert notes.reminder_due() is False
    assert notes.reminder_due() is True
    assert notes.update(item.id, content="updated constraint").content == "updated constraint"
    assert notes.get(item.id).content == "updated constraint"
    assert notes.clear(item.id) == 1
    assert notes.search() == []


def test_runtime_event_parses_runtime_event_hub_schema():
    event = RuntimeEvent.from_dict({
        "event_id": "req-1:4",
        "request_id": "req-1",
        "sequence": 4,
        "event_type": "request_completed",
        "timestamp": "2026-12-20T12:00:00+00:00",
        "stage": "generation",
        "status": "completed",
        "message": "done",
        "details": {"completion_tokens": 12},
        "client_id": "client-1",
        "session_id": "session-1",
    })
    assert event.type == "request_completed"
    assert event.event_id == "req-1:4"
    assert event.correlation == {"client_id": "client-1", "session_id": "session-1"}
    assert event.details["completion_tokens"] == 12


@pytest.mark.asyncio
async def test_restricted_interpreter_runs_tools_and_allowlisted_math():
    @tool
    def multiply(x: int, y: int) -> int:
        return x * y

    interpreter = _Interpreter({"multiply": ensure_tool(multiply)})
    result = await interpreter.run(
        "import math\nbase = math.sqrt(81)\n"
        "answer = tools.multiply(x=int(base), y=2)\nanswer"
    )
    assert result == 18
    assert len(interpreter.calls) == 1
    assert interpreter.calls[0].name == "multiply"
    assert interpreter.calls[0].success is True


@pytest.mark.asyncio
async def test_restricted_interpreter_rejects_unregistered_tools_and_unsafe_calls():
    interpreter = _Interpreter({})
    with pytest.raises(Exception):
        await interpreter.run("tools.delete_all()")
    with pytest.raises(Exception):
        await interpreter.run("open('/etc/passwd').read()")
    with pytest.raises(Exception):
        await interpreter.run("import os")


def test_file_api_detects_binary_and_preserves_original(tmp_path):
    payload = b"%PDF-1.4\x00test document"
    source = tmp_path / "report.pdf"
    source.write_bytes(payload)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        body = json.loads(request.content)
        assert base64.b64decode(body["file_base64"]) == payload
        return httpx.Response(200, json={
            "content": "Extracted PDF text",
            "content_type": "text",
            "detected_type": "pdf",
            "source_sha256": hashlib.sha256(payload).hexdigest(),
            "source_size_bytes": len(payload),
            "supported": True,
            "partial": False,
            "warnings": [],
            "modality_metadata": {"pages": 1},
        })

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        result = client.files.read(source)
    assert result.detected_kind == "pdf"
    assert result.text == "Extracted PDF text"
    assert result.request_id
    assert seen[0].headers["X-ARC-Request-ID"] == result.request_id
    assert source.read_bytes() == payload


def test_runtime_context_uses_owner_headers_and_delta_messages(tmp_path):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/runtime/contexts"):
            return httpx.Response(200, json={"context_id": "ctx-" + "a" * 32})
        if request.url.path.endswith("/chat/completions"):
            body = json.loads(request.content)
            assert body["messages"] == [{"role": "user", "content": "continue"}]
            return httpx.Response(200, json={
                "id": "chat-1", "choices": [{"message": {"role": "assistant", "content": "ok"},
                                                "finish_reason": "stop"}],
                "usage": {},
            })
        return httpx.Response(200, json={"status": "ok"})

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        context = client.contexts.create(
            [{"role": "system", "content": "trusted prompt"}],
            client_id="client-test",
            session_id="session-test",
        )
        result = context.chat([{"role": "user", "content": "continue"}])
    chat_request = next(item for item in seen if item.url.path.endswith("/chat/completions"))
    assert chat_request.headers["X-ARC-Client-ID"] == "client-test"
    assert chat_request.headers["X-ARC-Context-ID"] == context.id
    assert chat_request.headers["X-ARC-Session-ID"] == "session-test"
    assert result.text == "ok"


def test_agent_state_contains_notes_and_can_be_saved(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "chat-1",
            "choices": [{"message": {"role": "assistant", "content": "hello"},
                         "finish_reason": "stop"}],
            "usage": {},
        })

    events = []
    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = Agent(client, instructions="Be useful.", event_callback=events.append)
        note = agent.notes.add("keep the request bounded")
        result = agent.run("Hello")
        state = agent.export_state()
        assert state["schema_version"] == 1
        assert state["notes"]["notes"][0]["id"] == note.id
        assert result.text == "hello"
        agent.flush_events()
        assert any(item.type == "user_message_submitted" for item in events)
        assert any(item.type == "runtime_request_submitted" for item in events)
        saved = agent.save(title="Persisted")
        reopened = client.agent(instructions="Be useful.")
        reopened.open_session(saved.id)
        assert reopened.messages[-1]["content"] == "hello"
        assert reopened.notes.get(note.id).content == "keep the request bounded"


@pytest.mark.asyncio
async def test_async_agent_constructor_and_file_resource_have_sync_parity(tmp_path):
    payload = b"small async file"
    source = tmp_path / "note.txt"
    source.write_bytes(payload)

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["content"] == payload.decode()
        return httpx.Response(200, json={
            "content": body["content"], "content_type": "text",
            "detected_type": "text", "source_sha256": hashlib.sha256(payload).hexdigest(),
            "source_size_bytes": len(payload), "supported": True, "partial": False,
            "warnings": [], "modality_metadata": {},
        })

    async def runtime_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "chat-1",
            "choices": [{"message": {"role": "assistant", "content": "async"},
                         "finish_reason": "stop"}],
            "usage": {},
        })

    async with AsyncInferenceClient(
        config=_config(tmp_path),
        transport=httpx.MockTransport(runtime_handler),
    ) as client:
        agent = client.agent(instructions="Async agent", memory=False)
        assert "notes" in agent.tools
        result = await agent.run("hello")
        assert result.text == "async"

    # Isolated AsyncFileResource test uses the same client transport contract.
    async with AsyncInferenceClient(
        config=_config(tmp_path),
        transport=httpx.MockTransport(handler),
    ) as client:
        result = await client.files.read(source)
    assert result.text == payload.decode()
    assert result.request_id


def test_agent_run_python_validates_executes_and_returns_structured_audit(tmp_path):
    from arc_v2_inference_client import PythonAgentRunResult

    @tool
    def add(a: int, b: int) -> int:
        return a + b

    program = "result = tools.add(a=2, b=3)\nresult"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/runtime/tool-code/validate"):
            body = json.loads(request.content)
            assert "add" in body["tools"]
            return httpx.Response(200, json={
                "valid": True, "source": body["source"],
                "repairs": [], "diagnostics": [],
            })
        body = json.loads(request.content)
        assert "messages" in body
        if not any(
            item.get("role") == "assistant"
            for item in body["messages"]
        ):
            return httpx.Response(200, json={
                "id": "program-1",
                "choices": [{"message": {"role": "assistant", "content": f"```python\n{program}\n```"},
                             "finish_reason": "stop"}],
                "usage": {},
            })
        return httpx.Response(200, json={
            "id": "answer-1",
            "choices": [{"message": {"role": "assistant", "content": "The result is 5."},
                         "finish_reason": "stop"}],
            "usage": {},
        })

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = client.agent(instructions="Be concise.", tools=[add])
        result = agent.run_python("Calculate 2 + 3.", max_output_tokens=128)
    assert isinstance(result, PythonAgentRunResult)
    assert result.execution.result == 5
    assert result.answer.text == "The result is 5."
    assert result.execution.calls[0].name == "add"
    assert result.execution.calls[0].success is True
    assert any(event.get("name") == "add" for event in agent.tool_events)


def test_file_api_routes_images_through_runtime_multimodal_chat(tmp_path):
    payload = b"\x89PNG\r\n\x1a\nminimal-png"
    source = tmp_path / "diagram.png"
    source.write_bytes(payload)
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/runtime/capabilities"):
            return httpx.Response(200, json={
                "capabilities": {
                    "input_modalities": ["text", "image"],
                    "native_input_modalities": ["text", "image"],
                    "fallback_input_modalities": [],
                },
                "moonshine_configured": False,
            })
        body = json.loads(request.content)
        parts = body["messages"][0]["content"]
        assert parts[1]["type"] == "image_url"
        assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,")
        return httpx.Response(200, json={
            "id": "media-1", "model": "vision-model",
            "choices": [{"message": {"role": "assistant", "content": "A diagram."},
                         "finish_reason": "stop"}],
            "usage": {},
        })

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        result = client.files.read(source)
    assert result.detected_kind == "image"
    assert result.text == "A diagram."
    assert result.metadata["route"] == "chat/completions"
    chat_request = next(item for item in seen if item.url.path.endswith("/chat/completions"))
    assert chat_request.headers["X-ARC-Request-ID"] == result.request_id
    assert source.read_bytes() == payload


def test_runtime_event_stream_replays_typed_events(tmp_path):
    event = {
        "event_id": "req-1:2", "request_id": "req-1", "sequence": 2,
        "event_type": "request_completed", "stage": "generation",
        "status": "completed", "message": "done",
        "details": {"completion_tokens": 9}, "client_id": "client-1",
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/runtime/events")
        assert request.url.params["request_id"] == "req-1"
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content=("data: " + json.dumps(event) + "\n\n").encode())

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        events = list(client.events.stream("req-1"))
    assert len(events) == 1
    assert events[0].type == "request_completed"
    assert events[0].details["completion_tokens"] == 9


def test_session_store_resume_and_extension_validation(tmp_path):
    store = SessionStore(tmp_path / "resume.sqlite3")
    record = store.create({"messages": [{"role": "user", "content": "resume me"}]})
    assert store.resume(record.id)["messages"][0]["content"] == "resume me"

    asset = store.archive_blob(b"payload", suffix=".json")
    assert store.read_blob(asset) == b"payload"
    unsafe = store.archive_blob(b"payload", suffix="/../../outside")
    assert unsafe["uri"].endswith(".bin")
    with pytest.raises(ValueError):
        store.read_blob({"uri": "../outside"})


def test_audio_signature_detection_uses_audio_kind(tmp_path):
    from arc_v2_inference_client.files import _media_kind

    audio = b"ID3" + b"\x00" * 24
    assert _media_kind(tmp_path / "unknown.bin", audio, "application/octet-stream") == "audio"
    png = b"\x89PNG\r\n\x1a\n"
    assert _media_kind(tmp_path / "unknown.bin", png, "application/octet-stream") == "image"


def test_compaction_validates_and_versions_task_summary(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context/inspect"):
            return httpx.Response(200, json={
                "prompt_tokens": 10, "context_window": 4096,
                "remaining_tokens": 4000, "fits": True,
            })
        return httpx.Response(200, json={})

    summary = {
        "goal": "Finish the ARC project",
        "constraints": ["Keep public APIs stable"],
        "important_facts": ["Runtime snapshots are temporary"],
        "decisions": ["Client owns transcript"],
        "completed_tasks": ["Created session model"],
        "open_tasks": ["Finish documentation"],
        "next_action": "Run integration tests",
    }
    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = client.agent(instructions="Be concise.", compaction_enabled=False)
        agent.restore_state({
            "schema_version": 1,
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Old turn one"},
                {"role": "assistant", "content": "Answer one"},
                {"role": "user", "content": "Old turn two"},
                {"role": "assistant", "content": "Answer two"},
                {"role": "user", "content": "Recent turn"},
            ],
        })
        result = agent.compact(summary=summary, keep_recent_turns=1)
    assert result["compacted"] is True
    assert agent.summary == summary
    assert len(agent.summary_versions) == 1
    assert agent.export_state()["summary_versions"][0]["summary"] == summary


def test_restored_agent_does_not_duplicate_memory_identity(tmp_path):
    identity_calls = 0

    def runtime_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "chat-1",
            "choices": [{"message": {"role": "assistant", "content": "ready"},
                         "finish_reason": "stop"}],
            "usage": {},
        })

    def memory_handler(request: httpx.Request) -> httpx.Response:
        nonlocal identity_calls
        if request.url.path.endswith("/v1/memory/identity"):
            identity_calls += 1
            return httpx.Response(200, json={
                "identity": "ARC assistant", "directives": "Protect core rules",
            })
        if request.url.path.endswith("/v1/memory/retrieve"):
            return httpx.Response(200, json={"results": [], "count": 0})
        return httpx.Response(200, json={})

    with InferenceClient(
        config=_config(tmp_path),
        transport=httpx.MockTransport(runtime_handler),
        memory_transport=httpx.MockTransport(memory_handler),
    ) as client:
        first = client.agent(instructions="You are ARC.", memory=True)
        first.initialize()
        state = first.export_state()

        restored = client.agent(instructions="You are ARC.", memory=True)
        restored.restore_state(state)
        restored.initialize()

    system_messages = [
        item for item in restored.messages if item.get("role") == "system"
    ]
    assert identity_calls == 1
    assert len(system_messages) == 1
    system_content = system_messages[0]["content"]
    assert "You are ARC." in system_content
    assert "Trusted ARC identity and core directives:" in system_content
    assert "ARC assistant" in system_content
    assert "Protect core rules" in system_content


def test_restore_state_coalesces_legacy_system_messages(tmp_path):
    with InferenceClient(config=_config(tmp_path)) as client:
        agent = client.agent(instructions="You are ARC.", memory=False)
        agent.restore_state({
            "schema_version": 1,
            "messages": [
                {"role": "system", "content": "You are ARC."},
                {"role": "user", "content": "Earlier request"},
                {"role": "system", "content": "Trusted legacy context"},
                {"role": "assistant", "content": "Earlier response"},
            ],
        })

    messages = agent.messages
    assert [message["role"] for message in messages] == [
        "system", "user", "assistant"
    ]
    assert "You are ARC." in messages[0]["content"]
    assert "Trusted legacy context" in messages[0]["content"]


@pytest.mark.asyncio
async def test_async_agent_memory_context_uses_one_leading_system_message(tmp_path):
    def runtime_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={
            "id": "chat-async",
            "choices": [{
                "message": {"role": "assistant", "content": "ready"},
                "finish_reason": "stop",
            }],
            "usage": {},
        })

    def memory_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/memory/identity"):
            return httpx.Response(200, json={
                "identity": "ARC async assistant",
                "directives": "Keep instructions together",
            })
        return httpx.Response(200, json={"results": [], "count": 0})

    async with AsyncInferenceClient(
        config=_config(tmp_path),
        transport=httpx.MockTransport(runtime_handler),
        memory_transport=httpx.MockTransport(memory_handler),
    ) as client:
        agent = client.agent(instructions="You are async ARC.", memory=True)
        await agent.initialize()
        system_messages = [
            item for item in agent.messages if item.get("role") == "system"
        ]

    assert len(system_messages) == 1
    content = system_messages[0]["content"]
    assert "You are async ARC." in content
    assert "Trusted ARC identity and core directives:" in content
    assert "ARC async assistant" in content
    assert "Keep instructions together" in content


def test_stream_recovers_from_incomplete_native_tool_call(tmp_path):
    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        if request.url.path.endswith("/chat/completions"):
            request_count += 1
        if request_count == 1:
            chunks = [
                {"choices": [{"index": 0, "delta": {"role": "assistant"}}]},
                {"choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "length",
                    "warning": "tool_call_incomplete: parser stopped in 'xml_param_value'",
                }]},
            ]
            body = "".join("data: " + json.dumps(item) + "\n\n" for item in chunks)
            body += "data: [DONE]\n\n"
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())
        body = (
            "data: " + json.dumps({
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": "The task is complete."},
                    "finish_reason": None,
                }]
            }) + "\n\n"
            + "data: " + json.dumps({
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            }) + "\n\n"
            + "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())

    events = []
    incomplete_event_received = threading.Event()
    recovery_event_received = threading.Event()

    def on_agent_event(event):
        events.append(event)
        if event.type == "tool_call_incomplete":
            incomplete_event_received.set()
        elif event.type == "tool_call_recovery_started":
            recovery_event_received.set()
    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = client.agent(
            instructions="You are ARC.",
            context_limit=16_384,
            max_tool_call_tokens=4_096,
            event_callback=on_agent_event,
        )
        yielded = list(agent.stream("Create a website.", trace=True))

    assert request_count == 2
    assert agent.last_result is not None
    assert agent.last_result.text == "The task is complete."
    assert incomplete_event_received.wait(timeout=1.0)
    assert recovery_event_received.wait(timeout=1.0)
    assert any(event.type == "tool_call_incomplete" for event in events)
    assert any(event.type == "tool_call_recovery_started" for event in events)
    assert "not executed" in agent.messages[-2]["content"].lower()


def test_incomplete_native_tool_call_is_not_returned_as_success(tmp_path):
    request_count = 0
    recovery_messages = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        if request.url.path.endswith("/chat/completions"):
            request_count += 1
        if request_count == 2 and request.url.path.endswith("/chat/completions"):
            recovery_messages.extend(json.loads(request.content.decode()).get("messages", []))
        if request_count == 1 and request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={
                "id": "chat-incomplete",
                "choices": [{
                    "message": {"role": "assistant", "content": None},
                    "finish_reason": "length",
                    "warning": "tool_call_incomplete: parser stopped in 'xml_param_value'",
                }],
                "usage": {},
            })
        return httpx.Response(200, json={
            "id": "chat-recovered",
            "choices": [{
                "message": {"role": "assistant", "content": "Recovered."},
                "finish_reason": "stop",
            }],
            "usage": {},
        })

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = client.agent(
            instructions="You are ARC.",
            context_limit=16_384,
            max_tool_call_tokens=4_096,
        )
        result = agent.run("Create a website.")

    assert request_count == 2
    assert result.text == "Recovered."
    assert any(
        message.get("role") == "user"
        and "not executed" in str(message.get("content", "")).lower()
        for message in recovery_messages
    )


def test_tool_returning_ok_false_is_reported_as_failure(tmp_path):
    from arc_v2_inference_client.agent import _tool_result_outcome

    assert _tool_result_outcome('{"ok": false, "denied": true, "message": "blocked"}') == (
        False, "blocked"
    )
    assert _tool_result_outcome('{"ok": true}') == (True, None)
    assert _tool_result_outcome("plain text result") == (True, None)


def test_runtime_event_stream_flushes_final_event_without_blank_terminator(tmp_path):
    event = {
        "event_id": "req-final:1", "request_id": "req-final", "sequence": 1,
        "event_type": "request_completed", "stage": "generation",
        "status": "completed", "message": "done", "details": {},
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=("data: " + json.dumps(event)).encode(),
        )

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        events = list(client.events.stream("req-final"))
    assert len(events) == 1
    assert events[0].type == "request_completed"



def test_compaction_summary_parser_accepts_markdown_fenced_json():
    from arc_v2_inference_client.agent import _extract_json_object

    fenced = chr(10).join([
        "```json",
        '{"goal":"Fix Tetris","constraints":[],"important_facts":[],"decisions":[],"completed_tasks":[],"open_tasks":[],"next_action":"Run the game"}',
        "```",
    ])
    parsed = _extract_json_object(fenced)
    assert parsed["goal"] == "Fix Tetris"
    assert parsed["next_action"] == "Run the game"


def test_compaction_summary_parser_extracts_json_from_preamble():
    from arc_v2_inference_client.agent import _extract_json_object

    parsed = _extract_json_object(
        'Summary follows: {"goal":"Repair the game","next_action":"Test it"}'
    )
    assert parsed == {"goal": "Repair the game", "next_action": "Test it"}


def test_compaction_summary_parser_rejects_truncated_json():
    from arc_v2_inference_client.agent import _extract_json_object

    with pytest.raises(ValueError, match="complete JSON object"):
        _extract_json_object(chr(10).join(["```json", '{"goal":"Fix the game","constraints":[']))


def test_deterministic_compaction_fallback_preserves_recent_user_context():
    from arc_v2_inference_client.agent import _fallback_summary

    summary = _fallback_summary(
        [
            {"role": "user", "content": "Earlier task"},
            {"role": "assistant", "content": "Earlier answer"},
            {"role": "user", "content": "Fix the Tetris controls and test them."},
        ],
        "JSON output was truncated",
    )
    assert summary["goal"] == "Fix the Tetris controls and test them."
    assert summary["summary_source"] == "deterministic_fallback"
    assert any("Earlier answer" in item for item in summary["important_facts"])
    assert "missing details" in summary["next_action"]


def test_compact_uses_deterministic_fallback_when_model_json_is_invalid(tmp_path):
    summary_response = chr(10).join(["```json", '{"goal":"Fix Tetris","constraints":['])

    def runtime_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/v1/chat/completions"):
            return httpx.Response(200, json={
                "id": "chat-summary",
                "choices": [{
                    "message": {"role": "assistant", "content": summary_response},
                    "finish_reason": "length",
                }],
                "usage": {"prompt_tokens": 100, "completion_tokens": 32, "total_tokens": 132},
            })
        if request.url.path.endswith("/v1/context/inspect"):
            return httpx.Response(200, json={
                "prompt_tokens": 100,
                "context_window": 4096,
                "remaining_tokens": 3000,
                "fits": True,
            })
        return httpx.Response(200, json={})

    with InferenceClient(
        config=_config(tmp_path),
        transport=httpx.MockTransport(runtime_handler),
    ) as client:
        events = []
        agent = client.agent(
            instructions="Be concise.",
            compaction_enabled=False,
            event_callback=events.append,
        )
        agent.restore_state({
            "schema_version": 1,
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Earlier game specification"},
                {"role": "assistant", "content": "Earlier code review findings"},
                {"role": "user", "content": "Fix the Tetris controls and add scoring."},
                {"role": "assistant", "content": "I will inspect the project first."},
                {"role": "user", "content": "Make the game playable and verify it."},
            ],
        })
        result = agent.compact(keep_recent_turns=1, max_summary_tokens=512)
        agent.flush_events()

    assert result["compacted"] is True
    assert "context_compaction_summary_started" in [event.type for event in events]
    assert "context_compaction_fallback" in [event.type for event in events]
    assert "context_compaction_completed" in [event.type for event in events]
    assert agent.summary is not None
    assert agent.summary["summary_source"] == "deterministic_fallback"
    assert "Fix the Tetris controls" in agent.summary["goal"]
    assert agent.context_warning is not None



def test_agent_context_preflight_includes_tool_call_budget_and_schemas(tmp_path):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context/inspect"):
            captured.update(json.loads(request.content))
            return httpx.Response(200, json={
                "prompt_tokens": 100, "max_output_tokens": 2048,
                "context_window": 8192, "remaining_tokens": 6000, "fits": True,
            })
        return httpx.Response(200, json={})

    @tool
    def inspect_file(path: str) -> str:
        return path

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = client.agent(
            tools=[inspect_file], max_output_tokens=512,
            max_tool_call_tokens=2048, reasoning_effort="medium",
            compaction_enabled=False,
        )
        check = client.context.check(agent.messages, **agent._context_check_kwargs())

    assert captured["max_tool_call_tokens"] == 2048
    assert captured["reasoning_effort"] == "medium"
    assert captured["tools"][0]["function"]["name"] == "inspect_file"
    assert captured["tool_choice"] == "auto"
    assert check.fits is True


def test_create_runtime_context_seeds_full_transcript_and_clears_pending(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/runtime/contexts"):
            calls.append(json.loads(request.content))
            return httpx.Response(200, json={"context_id": "ctx-main"})
        return httpx.Response(200, json={})

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = client.agent(instructions="Main instructions.")
        agent._pending_context_messages = [{"role": "user", "content": "pending"}]
        context = agent.create_runtime_context()

    assert context.id == "ctx-main"
    assert calls[0]["messages"][0]["content"] == "Main instructions."
    assert agent._pending_context_messages == []


@pytest.mark.asyncio
async def test_async_context_check_kwargs_include_tools_and_token_budget(tmp_path):
    captured = {}

    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context/inspect"):
            captured.update(json.loads(request.content))
            return httpx.Response(200, json={
                "prompt_tokens": 100, "max_output_tokens": 2048,
                "context_window": 8192, "remaining_tokens": 6000, "fits": True,
            })
        return httpx.Response(200, json={})

    @tool
    def inspect_file(path: str) -> str:
        return path

    async with AsyncInferenceClient(
        config=_config(tmp_path), transport=httpx.MockTransport(handler)
    ) as client:
        agent = client.agent(
            tools=[inspect_file], max_output_tokens=512,
            max_tool_call_tokens=2048, reasoning_effort="high",
            compaction_enabled=False,
        )
        check = await client.context.check(
            agent.messages, **agent._context_check_kwargs()
        )
    assert captured["max_tool_call_tokens"] == 2048
    assert captured["reasoning_effort"] == "high"
    assert captured["tools"][0]["function"]["name"] == "inspect_file"
    assert check.fits is True



def test_run_subagent_snapshots_and_restores_parent_runtime_context(tmp_path):
    captured = []
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST" and path.endswith("/runtime/contexts"):
            context_id = "ctx-main" if not any(item[0] == "create" for item in calls) else "ctx-child"
            calls.append(("create", context_id, json.loads(request.content)))
            return httpx.Response(200, json={"context_id": context_id})
        if path.endswith("/runtime/contexts/ctx-main/suspend"):
            calls.append(("suspend-main",))
            return httpx.Response(200, json={
                "context_id": "ctx-main", "status": "suspended",
                "snapshot_available": True, "snapshot_bytes": 4096,
                "snapshot_bytes_in_use": 4096,
            })
        if path.endswith("/runtime/contexts/ctx-main/resume"):
            calls.append(("resume-main",))
            return httpx.Response(200, json={
                "restored": True, "reconstructed": False,
                "context": {"context_id": "ctx-main", "status": "active"},
            })
        if path.endswith("/runtime/contexts/ctx-child") and request.method == "GET":
            return httpx.Response(200, json={
                "context_id": "ctx-child", "status": "active",
                "snapshot_available": False,
            })
        if path.endswith("/runtime/contexts/ctx-child") and request.method == "DELETE":
            return httpx.Response(200, json={"released": True})
        if path.endswith("/context/inspect"):
            body = json.loads(request.content)
            captured.append(body)
            return httpx.Response(200, json={
                "prompt_tokens": 64,
                "max_output_tokens": body.get("max_tool_call_tokens", 512),
                "context_window": body.get("context_limit", 8192),
                "remaining_tokens": 7000,
                "fits": True,
            })
        if path.endswith("/chat/completions"):
            assert request.headers.get("X-ARC-Context-ID") == "ctx-child"
            return httpx.Response(200, json={
                "id": "subagent-response",
                "choices": [{
                    "message": {"role": "assistant", "content": "review complete"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 64, "completion_tokens": 24, "total_tokens": 88},
            })
        return httpx.Response(200, json={})

    with InferenceClient(
        config=_config(tmp_path), transport=httpx.MockTransport(handler)
    ) as client:
        events = []
        main = client.agent(
            instructions="Main instructions.",
            max_output_tokens=1024,
            max_tool_call_tokens=3072,
            context_limit=16_384,
            subagent_context_limit=8192,
            subagent_max_tool_call_tokens=1024,
            compaction_enabled=True,
            event_callback=events.append,
        )
        main_context = main.create_runtime_context()
        report = main.run_subagent("Inspect the context transition.", instructions="Child instructions.")
        main.flush_events()

    assert report["findings"] == "review complete"
    assert report["runtime_handoff"]["parent_suspend"]["snapshot_available"] is True
    assert report["runtime_handoff"]["parent_suspend"]["snapshot_bytes"] == 4096
    assert report["runtime_handoff"]["parent_resume"]["restored"] is True
    assert report["runtime_handoff"]["parent_resume"]["reconstructed"] is False
    assert report["runtime_handoff"]["child_release"]["released"] is True
    assert any(item[0] == "suspend-main" for item in calls)
    assert any(item[0] == "resume-main" for item in calls)
    assert captured[0]["max_tool_call_tokens"] == 1024
    assert captured[0]["context_limit"] == 8192
    assert any(event.type == "subagent_parent_context_suspended" for event in events)
    assert any(event.type == "subagent_parent_context_resumed" for event in events)
    assert main.runtime_context.id == main_context.id



def test_agent_preflight_uses_per_turn_tool_and_reasoning_overrides(tmp_path):
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context/inspect"):
            captured.update(json.loads(request.content))
            return httpx.Response(200, json={
                "prompt_tokens": 64,
                "max_output_tokens": 2304,
                "context_window": 8192,
                "remaining_tokens": 5800,
                "fits": True,
            })
        return httpx.Response(200, json={})

    @tool
    def inspect_file(path: str) -> str:
        return path

    with InferenceClient(
        config=_config(tmp_path), transport=httpx.MockTransport(handler)
    ) as client:
        agent = client.agent(
            tools=[inspect_file],
            max_output_tokens=512,
            max_tool_call_tokens=1024,
            reasoning_effort="low",
            compaction_enabled=True,
        )
        agent._preflight_context({
            "max_output_tokens": 768,
            "max_tool_call_tokens": 2048,
            "context_limit": 8192,
            "reasoning_effort": "high",
        })

    assert captured["max_output_tokens"] == 768
    assert captured["max_tool_call_tokens"] == 2048
    assert captured["reasoning_effort"] == "high"
    assert captured["tools"][0]["function"]["name"] == "inspect_file"


def test_agent_reset_releases_the_retained_runtime_context(tmp_path):
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path.endswith("/runtime/contexts"):
            return httpx.Response(200, json={"context_id": "ctx-reset"})
        if request.method == "DELETE" and request.url.path.endswith("/runtime/contexts/ctx-reset"):
            calls.append("released")
            return httpx.Response(200, json={"released": True})
        return httpx.Response(200, json={"status": "active"})

    with InferenceClient(
        config=_config(tmp_path), transport=httpx.MockTransport(handler)
    ) as client:
        agent = client.agent(instructions="Keep the task safe.")
        agent.create_runtime_context()
        agent.reset()

    assert calls == ["released"]
    assert agent.runtime_context is None
    assert agent.messages == [{"role": "system", "content": "Keep the task safe."}]



def test_large_native_tool_arguments_are_archived_after_execution_before_next_request(tmp_path):
    payload = "<style>\n" + ("body { color: rebeccapurple; }\n" * 700) + "</style>"
    observed = {"executed": None, "retained": None, "requests": 0}

    @tool
    def write_file(path: str, content: str) -> dict:
        observed["executed"] = content
        return {"ok": True, "path": path, "characters_written": len(content)}

    def handler(request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={})
        observed["requests"] += 1
        body = json.loads(request.content)
        if observed["requests"] == 1:
            return httpx.Response(200, json={
                "id": "tool-request",
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "call-write",
                            "type": "function",
                            "function": {
                                "name": "write_file",
                                "arguments": json.dumps({"path": "site.css", "content": payload}),
                            },
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {},
            })
        retained_call = next(
            call for message in body["messages"] if message.get("role") == "assistant"
            for call in message.get("tool_calls", [])
        )
        observed["retained"] = json.loads(retained_call["function"]["arguments"])
        return httpx.Response(200, json={
            "id": "final",
            "choices": [{
                "message": {"role": "assistant", "content": "The file was written."},
                "finish_reason": "stop",
            }],
            "usage": {},
        })

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = client.agent(
            instructions="Use the provided tools.",
            tools=[write_file],
            memory=False,
            enable_notes=False,
            compaction_enabled=False,
        )
        result = agent.run("Write the stylesheet.")

    assert result.text == "The file was written."
    assert observed["requests"] == 2
    assert observed["executed"] == payload
    assert observed["retained"]["path"] == "site.css"
    assert "[ARC compacted" in observed["retained"]["content"]
    assert len(observed["retained"]["content"]) < 500
    assert agent.messages[-3]["role"] == "assistant"


def test_agent_run_python_falls_back_to_native_tools_for_plain_text_response(tmp_path):
    chat_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            chat_requests.append(json.loads(request.content))
            if len(chat_requests) == 1:
                return httpx.Response(200, json={
                    "id": "program-generation",
                    "choices": [{
                        "message": {"role": "assistant", "content": "👋 Hi! How can I help?"},
                        "finish_reason": "stop",
                    }],
                    "usage": {},
                })
            return httpx.Response(200, json={
                "id": "native-answer",
                "choices": [{
                    "message": {"role": "assistant", "content": "Hello! Ready when you are."},
                    "finish_reason": "stop",
                }],
                "usage": {},
            })
        return httpx.Response(200, json={})

    with InferenceClient(
        config=_config(tmp_path),
        transport=httpx.MockTransport(handler),
    ) as client:
        agent = client.agent(instructions="Be useful.", tools=[])
        result = agent.run_python("Say hello.", max_output_tokens=128)

    assert result.program.source == "pass"
    assert result.execution.validation["fallback_to_native"] is True
    assert result.execution.calls == ()
    assert result.answer.text == "Hello! Ready when you are."
    assert len(chat_requests) == 2
    assert all("tool-code/validate" not in str(item) for item in chat_requests)
    assert any(event.get("type") == "python_program_fallback_to_native" for event in agent.tool_events)



def test_audio_transcription_forwards_selected_language_and_architecture(tmp_path):
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={
            "text": "Qwen, llama.cpp und Python.", "language": "de",
            "provider": "moonshine", "sample_rate": 16000, "duration_s": 1.0,
        })

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        result = client.audio.transcribe(
            b"fake wav bytes", language="de", architecture="small-streaming"
        )
    assert result.text == "Qwen, llama.cpp und Python."
    assert seen[0]["language"] == "de"
    assert seen[0]["architecture"] == "small-streaming"



def test_active_task_compaction_keeps_tool_call_pairs_and_latest_cycle():
    from arc_v2_inference_client.agent import _active_tool_compaction_plan

    messages = [
        {"role": "system", "content": "System instructions"},
        {"role": "user", "content": "Build a website and verify it."},
        {"role": "assistant", "tool_calls": [
            {"id": "call-1", "type": "function", "function": {
                "name": "write_file", "arguments": '{"path":"index.html"}'
            }}
        ]},
        {"role": "tool", "tool_call_id": "call-1", "name": "write_file", "content": "index.html created"},
        {"role": "assistant", "tool_calls": [
            {"id": "call-2", "type": "function", "function": {
                "name": "write_file", "arguments": '{"path":"styles.css"}'
            }}
        ]},
        {"role": "tool", "tool_call_id": "call-2", "name": "write_file", "content": "styles.css created"},
        {"role": "assistant", "tool_calls": [
            {"id": "call-3", "type": "function", "function": {
                "name": "run_command", "arguments": '{"command":"npm test"}'
            }}
        ]},
        {"role": "tool", "tool_call_id": "call-3", "name": "run_command", "content": "tests passed"},
    ]
    plan = _active_tool_compaction_plan(
        messages,
        {"active_task": {
            "goal": "Build a website and verify it.",
            "completed_steps": ["write_file · index.html · success", "write_file · styles.css · success"],
            "open_tasks": ["Capture a browser screenshot"],
            "next_action": "Start the browser and inspect the page.",
        }},
        [
            {"name": "write_file", "arguments": {"path": "index.html"}, "success": True},
            {"name": "write_file", "arguments": {"path": "styles.css"}, "success": True},
        ],
        keep_recent_cycles=1,
    )

    assert plan is not None
    retained = plan["messages"]
    assert retained[0]["role"] == "system"
    assert any(item.get("role") == "user" and "Build a website" in item.get("content", "") for item in retained)
    assistant_calls = [
        call["id"]
        for item in retained if item.get("role") == "assistant"
        for call in item.get("tool_calls", [])
    ]
    tool_results = [item.get("tool_call_id") for item in retained if item.get("role") == "tool"]
    assert assistant_calls == ["call-3"]
    assert tool_results == ["call-3"]
    assert "Capture a browser screenshot" in plan["summary"]["open_tasks"]
    assert plan["summary"]["summary_source"] == "deterministic_active_task_checkpoint"


def test_adaptive_context_output_budget_reserves_room_for_large_tool_prompts():
    from types import SimpleNamespace
    from arc_v2_inference_client.agent import _adapt_context_output_budget

    check = SimpleNamespace(
        prompt_tokens=11_135,
        context_window=16_384,
        max_output_tokens=8_960,
        safety_margin_tokens=128,
    )
    request = {"max_output_tokens": 2_048, "max_tool_call_tokens": 8_192}
    adjusted = _adapt_context_output_budget(check, request, request, has_tools=True)

    assert adjusted is not None
    assert request["max_tool_call_tokens"] == 4_097
    assert adjusted["effective_tokens"] + adjusted["reasoning_tokens"] + adjusted["headroom_tokens"] <= adjusted["available_tokens"]


def test_agent_reset_releases_context_and_clears_task_scoped_state(tmp_path):
    class FakeContext:
        id = "ctx-reset-new-session"
        client_id = "client-reset"
        released = False

        def release(self):
            self.released = True
            return {"released": True}

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))) as client:
        agent = client.agent(instructions="Keep the task safe.")
        context = FakeContext()
        agent.attach_runtime_context(context)
        old_client_id = agent.client_id
        agent.task_state["active_task"] = {"goal": "Old task"}
        agent.summary = {"goal": "Old task"}
        agent.notes.add("Old task checkpoint", tags=["arc-active-task"], priority=9)
        agent.tool_events.append({"name": "write_file", "success": True})

        agent.reset()

    assert context.released is True
    assert agent.runtime_context is None
    assert agent.client_id != old_client_id
    assert agent.task_state == {}
    assert agent.summary is None
    assert agent.notes.serialize()["notes"] == []
    assert agent.tool_events == []



def test_agent_rechecks_context_before_each_tool_loop_iteration(tmp_path):
    calls = []
    preflights = []

    @tool
    def record_step(name: str) -> str:
        calls.append(name)
        return f"completed {name}"

    def handler(request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={})
        index = sum(1 for item in calls if item.startswith("model-request"))
        # Count model requests independently from tool execution.
        body = json.loads(request.content)
        request_index = len([item for item in calls if item.startswith("request-")])
        calls.append(f"request-{request_index + 1}")
        model_turn = request_index + 1
        if model_turn <= 2:
            name = f"step-{model_turn}"
            return httpx.Response(200, json={
                "id": f"tool-{model_turn}",
                "choices": [{
                    "message": {
                        "role": "assistant", "content": None,
                        "tool_calls": [{
                            "id": f"call-{model_turn}", "type": "function",
                            "function": {
                                "name": "record_step",
                                "arguments": json.dumps({"name": name}),
                            },
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {},
            })
        return httpx.Response(200, json={
            "id": "final",
            "choices": [{
                "message": {"role": "assistant", "content": "Task completed."},
                "finish_reason": "stop",
            }],
            "usage": {},
        })

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = client.agent(
            instructions="Use the provided tool.",
            tools=[record_step],
            memory=False,
            enable_notes=True,
            max_iterations=4,
        )
        def observed_preflight(params=None):
            preflights.append(len(agent.messages))
            return False

        agent._preflight_context = observed_preflight
        result = agent.run("Complete two independent steps and verify them.")

    assert result.text == "Task completed."
    assert calls.count("request-1") == 1
    assert calls.count("request-2") == 1
    assert calls.count("request-3") == 1
    assert calls.count("step-1") == 1
    assert calls.count("step-2") == 1
    assert len(preflights) == 3  # once before the request, then after each tool cycle
    active = agent.task_state["active_task"]
    assert active["status"] == "completed"
    assert len(active["completed_steps"]) == 2


def test_open_session_releases_persisted_runtime_context(tmp_path):
    requests = []
    context_id = "ctx-" + ("a" * 32)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(200, json={"released": True})

    class StoredSession:
        def open(self, session_id):
            return {
                "schema_version": 1,
                "session_id": session_id,
                "messages": [
                    {"role": "system", "content": "Keep the task safe."},
                    {"role": "user", "content": "Previous session"},
                ],
                "runtime_context": {
                    "context_id": context_id,
                    "client_id": "client-from-previous-process",
                    "session_id": session_id,
                },
            }

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(handler)) as client:
        agent = client.agent(instructions="Keep the task safe.", memory=False)
        agent.session_store = StoredSession()
        agent.open_session("previous-session")

    assert len(requests) == 1
    assert requests[0].method == "DELETE"
    assert requests[0].url.path.endswith(f"/runtime/contexts/{context_id}")
    assert requests[0].headers["X-ARC-Client-ID"] == "client-from-previous-process"
    assert agent.runtime_context is None



def test_preflight_compacts_a_long_single_user_turn_and_keeps_recent_tool_cycle(tmp_path):
    checks = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/context/inspect"):
            checks.append(json.loads(request.content))
            if len(checks) == 1:
                return httpx.Response(200, json={
                    "prompt_tokens": 3600, "max_output_tokens": 1024,
                    "safety_margin_tokens": 64, "context_window": 4096,
                    "remaining_tokens": 0, "fits": False,
                })
            if len(checks) == 2:
                return httpx.Response(200, json={
                    "prompt_tokens": 3600, "max_output_tokens": 256,
                    "safety_margin_tokens": 64, "context_window": 4096,
                    "remaining_tokens": 176, "fits": True,
                })
            if len(checks) == 3:
                return httpx.Response(200, json={
                    "prompt_tokens": 4000, "max_output_tokens": 256,
                    "safety_margin_tokens": 64, "context_window": 4096,
                    "remaining_tokens": 0, "fits": False,
                })
            return httpx.Response(200, json={
                "prompt_tokens": 1700, "max_output_tokens": 256,
                "safety_margin_tokens": 64, "context_window": 4096,
                "remaining_tokens": 2064, "fits": True,
            })
        return httpx.Response(200, json={
            "id": "unused-summary",
            "choices": [{
                "message": {"role": "assistant", "content": "{}"},
                "finish_reason": "stop",
            }],
            "usage": {},
        })

    with InferenceClient(
        config=_config(tmp_path), transport=httpx.MockTransport(handler)
    ) as client:
        agent = client.agent(
            instructions="Build and verify the requested website.",
            memory=False,
            enable_notes=True,
            context_limit=4096,
            max_tool_call_tokens=1024,
            compaction_enabled=True,
            compaction_threshold=0.70,
            compaction_recent_turns=4,
        )
        agent._messages.extend([
            {"role": "user", "content": "Build a responsive website and verify it."},
            {"role": "assistant", "tool_calls": [
                {"id": "cycle-1", "type": "function", "function": {
                    "name": "write_file", "arguments": '{"path":"index.html"}'
                }}
            ]},
            {"role": "tool", "tool_call_id": "cycle-1", "name": "write_file", "content": "index.html created"},
            {"role": "assistant", "tool_calls": [
                {"id": "cycle-2", "type": "function", "function": {
                    "name": "write_file", "arguments": '{"path":"styles.css"}'
                }}
            ]},
            {"role": "tool", "tool_call_id": "cycle-2", "name": "write_file", "content": "styles.css created"},
            {"role": "assistant", "tool_calls": [
                {"id": "cycle-3", "type": "function", "function": {
                    "name": "run_command", "arguments": '{"command":"npm test"}'
                }}
            ]},
            {"role": "tool", "tool_call_id": "cycle-3", "name": "run_command", "content": "tests passed"},
        ])
        agent.task_state["active_task"] = {
            "goal": "Build a responsive website and verify it.",
            "status": "running",
            "completed_steps": ["Created index.html", "Created styles.css"],
            "open_tasks": ["Capture a browser screenshot"],
            "next_action": "Start the browser and inspect the page.",
        }
        agent.tool_events.extend([
            {"name": "write_file", "arguments": {"path": "index.html"}, "success": True},
            {"name": "write_file", "arguments": {"path": "styles.css"}, "success": True},
        ])

        reseeded = agent._preflight_context({"max_tool_call_tokens": 1024, "context_limit": 4096})

    assert reseeded is False  # no retained Runtime context was attached
    assert len(checks) == 4  # original, adjusted reserve, then two compaction candidates
    assert agent.summary is not None
    assert agent.summary["summary_source"] == "deterministic_active_task_checkpoint"
    calls = [
        call["id"]
        for message in agent.messages if message.get("role") == "assistant"
        for call in message.get("tool_calls", [])
    ]
    tool_ids = [message.get("tool_call_id") for message in agent.messages if message.get("role") == "tool"]
    assert calls == ["cycle-3"]
    assert tool_ids == ["cycle-3"]
    assert "Capture a browser screenshot" in agent.summary["open_tasks"]
    assert agent.archived_transcripts
    assert agent.notes.search("", tags=["arc-active-task"], limit=1)


def test_compaction_falls_back_when_summarizer_request_is_rejected(tmp_path):
    summary_requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            summary_requests.append(request)
            return httpx.Response(
                413,
                json={
                    "error": {
                        "message": "summary request does not fit the active context window",
                        "type": "invalid_request_error",
                    }
                },
            )
        if request.url.path.endswith("/context/inspect"):
            return httpx.Response(200, json={
                "prompt_tokens": 400,
                "context_window": 16_384,
                "remaining_tokens": 15_000,
                "fits": True,
                "max_output_tokens": 512,
                "safety_margin_tokens": 128,
            })
        return httpx.Response(200, json={})

    with InferenceClient(
        config=_config(tmp_path), transport=httpx.MockTransport(handler)
    ) as client:
        events = []
        agent = client.agent(
            instructions="Keep the task context accurate.",
            memory=False,
            enable_notes=True,
            event_callback=events.append,
        )
        agent.restore_state({
            "schema_version": 1,
            "messages": [
                {"role": "system", "content": "Keep the task context accurate."},
                {"role": "user", "content": "Initial project requirements"},
                {"role": "assistant", "content": "Project structure decided."},
                {"role": "user", "content": "Implement the first part."},
                {"role": "assistant", "content": "First part is complete."},
                {"role": "user", "content": "Continue and verify the project."},
                {"role": "assistant", "content": "I will inspect the result."},
            ],
        })
        result = agent.compact(keep_recent_turns=1, max_summary_tokens=256)
        agent.flush_events()

    assert summary_requests
    assert result["compacted"] is True
    assert agent.summary is not None
    assert agent.summary["summary_source"] == "deterministic_fallback"
    assert agent.summary["goal"] == "Implement the first part." or "Continue and verify the project." in agent.summary["goal"]
    assert any(event.type == "context_compaction_fallback" for event in events)
    assert any(event.type == "context_compaction_completed" for event in events)



def test_agent_loop_guard_allows_four_failed_pip_install_attempts_before_stopping():
    from arc_v2_inference_client.agent import _ToolLoopGuard

    guard = _ToolLoopGuard()
    failures = [
        {"ok": False, "stderr": "Temporary failure in name resolution while contacting pypi.org"},
        {"ok": False, "stderr": "Could not resolve host: files.pythonhosted.org"},
        {"ok": False, "stderr": "Temporary failure in name resolution while contacting the package mirror"},
        {"ok": False, "stderr": "Failed to resolve package index hostname"},
    ]
    commands = [
        "pip3 install reportlab --break-system-packages",
        "pip3 install reportlab --index-url https://files.pythonhosted.org/simple/",
        "python -m pip install reportlab",
        "uv pip install reportlab",
    ]

    for command, failure in zip(commands[:-1], failures[:-1]):
        assert guard.observe("run_command", {"command": command}, json.dumps(failure)) is None

    detected = guard.observe(
        "run_command", {"command": commands[-1]}, json.dumps(failures[-1])
    )
    assert detected is not None
    assert detected["cause"] == "dns-resolution"
    assert detected["repeated_failures"] == 4


def test_agent_loop_guard_resets_after_a_successful_tool_call():
    from arc_v2_inference_client.agent import _ToolLoopGuard

    guard = _ToolLoopGuard()
    failure = json.dumps({"ok": False, "message": "Permission denied"})
    success = json.dumps({"ok": True, "result": "created"})

    assert guard.observe("write_file", {"path": "report.md", "content": "x"}, failure) is None
    assert guard.observe("write_file", {"path": "report.md", "content": "x"}, success) is None
    assert guard.observe("write_file", {"path": "report.md", "content": "x"}, failure) is None


def test_agent_can_expose_capabilities_just_in_time(tmp_path):
    from arc_v2_inference_client.tools import tool as define_tool

    @define_tool
    def workspace_read(path: str) -> str:
        """Read a workspace file."""
        return path

    @define_tool
    def browser_inspect(url: str) -> str:
        """Inspect a browser page."""
        return url

    with InferenceClient(config=_config(tmp_path), transport=httpx.MockTransport(lambda request: httpx.Response(200, json={}))) as client:
        agent = client.agent(
            tools=[workspace_read, browser_inspect],
            memory=False,
            enable_notes=False,
            instructions="Use only the currently available capability.",
        )

        assert agent.available_tool_names == ("workspace_read", "browser_inspect")
        agent.set_available_tools(["workspace_read"])
        params = agent._context_check_kwargs()
        assert [item["function"]["name"] for item in params["tools"]] == ["workspace_read"]
        assert agent.available_tool_names == ("workspace_read",)

        agent.enable_tools(["browser_inspect"])
        assert set(agent.available_tool_names) == {"workspace_read", "browser_inspect"}

        agent.disable_tools(["workspace_read"])
        assert agent.available_tool_names == ("browser_inspect",)

        with pytest.raises(ValueError, match="Unknown tools"):
            agent.set_available_tools(["not_registered"])


def test_agent_refreshes_available_tools_after_harness_activation(tmp_path):
    observed_surfaces = []
    holder = {}

    @tool
    def request_capability(capability: str) -> dict:
        if capability != "inspect":
            return {"ok": False, "message": "Unsupported capability"}
        holder["agent"].enable_tools(["browser_inspect"])
        return {"ok": True, "enabled": "inspect"}

    @tool
    def browser_inspect(url: str) -> dict:
        return {"ok": True, "url": url}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/chat/completions"):
            payload = json.loads(request.content)
            names = [
                item["function"]["name"]
                for item in payload.get("tools", [])
            ]
            observed_surfaces.append(names)
            turn = len(observed_surfaces)
            if turn == 1:
                call = {
                    "id": "call-enable-inspect", "type": "function",
                    "function": {
                        "name": "request_capability",
                        "arguments": json.dumps({"capability": "inspect"}),
                    },
                }
                return httpx.Response(200, json={
                    "id": "turn-1",
                    "choices": [{"message": {
                        "role": "assistant", "content": None, "tool_calls": [call],
                    }, "finish_reason": "tool_calls"}],
                    "usage": {},
                })
            if turn == 2:
                assert "browser_inspect" in names
                call = {
                    "id": "call-inspect", "type": "function",
                    "function": {
                        "name": "browser_inspect",
                        "arguments": json.dumps({"url": "http://localhost:3000"}),
                    },
                }
                return httpx.Response(200, json={
                    "id": "turn-2",
                    "choices": [{"message": {
                        "role": "assistant", "content": None, "tool_calls": [call],
                    }, "finish_reason": "tool_calls"}],
                    "usage": {},
                })
            return httpx.Response(200, json={
                "id": "turn-3",
                "choices": [{"message": {
                    "role": "assistant", "content": "Preview inspected.",
                }, "finish_reason": "stop"}],
                "usage": {},
            })
        return httpx.Response(200, json={})

    with InferenceClient(
        config=_config(tmp_path), transport=httpx.MockTransport(handler)
    ) as client:
        agent = client.agent(
            instructions="Use only currently exposed capabilities.",
            tools=[request_capability, browser_inspect],
            memory=False,
            enable_notes=False,
            max_iterations=4,
        )
        holder["agent"] = agent
        agent._preflight_context = lambda params=None: False
        agent.set_available_tools(["request_capability"])
        result = agent.run("Inspect the local preview.")
    assert result.text == "Preview inspected."
    assert len(observed_surfaces) == 3
    assert observed_surfaces[0] == ["request_capability"]
    assert "browser_inspect" in observed_surfaces[1]
    assert "browser_inspect" in observed_surfaces[2]


def test_agent_loop_guard_allows_four_distinct_browser_preview_recovery_attempts():
    from arc_v2_inference_client.agent import _ToolLoopGuard

    guard = _ToolLoopGuard()
    failed = {"ok": False, "message": "Chromium is not available in the sandbox."}
    attempts = [
        ("browser_screenshot", {"url": "http://localhost:3000"}),
        ("browser_inspect", {"url": "http://localhost:3000"}),
        ("run_command", {"command": "python3 -m http.server 8000"}),
        ("start_process", {"command": "npm run dev"}),
    ]

    for name, arguments in attempts[:-1]:
        assert guard.observe(name, arguments, json.dumps(failed)) is None

    detected = guard.observe(attempts[-1][0], attempts[-1][1], json.dumps(failed))
    assert detected is not None
    assert detected["cause"] == "browser-preview-failed"
    assert detected["repeated_failures"] == 4


def test_agent_loop_guard_resets_browser_family_after_success():
    from arc_v2_inference_client.agent import _ToolLoopGuard

    guard = _ToolLoopGuard()
    failure = json.dumps({"ok": False, "message": "Chromium unavailable"})
    success = json.dumps({"ok": True, "screenshot": "artifacts/preview.png"})
    assert guard.observe("browser_screenshot", {"url": "http://localhost"}, failure) is None
    assert guard.observe("browser_inspect", {"url": "http://localhost"}, success) is None
    assert guard.observe(
        "run_command", {"command": "pip install playwright"},
        json.dumps({"ok": False, "exit_code": 1, "stderr": "Network unreachable"}),
    ) is None



def test_task_ledger_persists_phases_and_failed_attempts():
    from arc_v2_inference_client.agent import (
        _ensure_active_task, _record_task_tool_result_state, _set_active_task_phase,
    )

    state = {}
    task = _ensure_active_task(state, "Build and verify a local website")
    assert task["phase"] == "understand"
    assert task["schema_version"] == 2
    _set_active_task_phase(state, "implement", next_action="Create the landing page")
    assert task["phase"] == "implement"
    assert task["next_action"] == "Create the landing page"

    def record_failure():
        return _record_task_tool_result_state(
            state, "browser_inspect", {"url": "http://127.0.0.1:8000"},
            {"ok": False, "message": "Host Chromium is unavailable"},
            False, "Host Chromium is unavailable",
        )

    assert record_failure() is None
    assert record_failure() is None
    assert record_failure() is None
    blocked = record_failure()
    assert blocked is not None and blocked["status"] == "blocked"
    assert len(task["failed_attempts"]) == 4


def test_task_ledger_accepts_every_arc_code_task_phase():
    from arc_v2_inference_client import InferenceClient

    phases = (
        "understand", "discover", "plan", "setup", "implement", "test",
        "preview", "verify", "waiting", "finish", "blocked",
    )
    client = InferenceClient("http://127.0.0.1:7842")
    try:
        agent = client.agent(instructions="test", tools=[], memory=False, enable_notes=False)
        agent.begin_task("Create and verify a local project")
        for phase in phases:
            agent.set_task_phase(phase, next_action=f"Continue through {phase}")
            active = agent.task_state["active_task"]
            assert active["phase"] == phase
            assert active["next_action"] == f"Continue through {phase}"
    finally:
        client.close()


def test_unknown_task_phase_is_still_rejected():
    from arc_v2_inference_client import InferenceClient

    client = InferenceClient("http://127.0.0.1:7842")
    try:
        agent = client.agent(instructions="test", tools=[], memory=False, enable_notes=False)
        agent.begin_task("Test phase validation")
        try:
            agent.set_task_phase("not-a-real-phase")
        except ValueError as exc:
            assert "Unknown task phase" in str(exc)
        else:
            raise AssertionError("Unknown task phases must remain rejected")
    finally:
        client.close()


def test_task_focus_guard_allows_three_retries_then_blocks_the_fourth():
    from arc_v2_inference_client.agent import (
        _ensure_active_task, _record_task_tool_result_state, _task_retry_blocker,
    )

    state = {}
    _ensure_active_task(state, "Inspect a website")
    args = {"url": "http://127.0.0.1:8000", "viewport": "desktop"}

    for attempt in range(3):
        _record_task_tool_result_state(
            state, "browser_inspect", args,
            {"ok": False, "message": f"Preview attempt {attempt + 1} failed"},
            False, f"Preview attempt {attempt + 1} failed",
        )
        assert _task_retry_blocker(state, "browser_inspect", args) is None

    _record_task_tool_result_state(
        state, "browser_inspect", args,
        {"ok": False, "message": "Preview attempt 4 failed"},
        False, "Preview attempt 4 failed",
    )
    blocked = _task_retry_blocker(state, "browser_inspect", args)
    assert blocked is not None and blocked["blocked"] is True
    assert "Do not repeat" in blocked["next_step"]


def test_successful_prerequisite_clears_task_focus_block():
    from arc_v2_inference_client.agent import (
        _ensure_active_task, _record_task_tool_result_state, _task_retry_blocker,
    )

    state = {}
    _ensure_active_task(state, "Inspect a website")
    args = {"url": "http://127.0.0.1:8000"}
    for _ in range(4):
        _record_task_tool_result_state(
            state, "browser_inspect", args,
            {"ok": False, "message": "Chromium missing"},
            False, "Chromium missing",
        )
    assert _task_retry_blocker(state, "browser_inspect", args) is not None

    _record_task_tool_result_state(
        state, "run_command", {"command": "python -m pip install playwright"},
        {"ok": True, "stdout": "installed"}, True, None,
    )
    assert _task_retry_blocker(state, "browser_inspect", args) is None


def test_task_phase_and_focus_state_survive_agent_state_restore(tmp_path):
    from arc_v2_inference_client.agent import _ensure_active_task, _set_active_task_phase

    client = InferenceClient("http://127.0.0.1:7842", config=_config(tmp_path))
    agent = client.agent(instructions="test", tools=[])
    task = _ensure_active_task(agent.task_state, "Build a project")
    _set_active_task_phase(agent.task_state, "verify", next_action="Run final checks")
    task["failed_attempts"].append({"tool": "run_command", "reason": "first failure"})
    state = agent.export_state()
    restored = client.agent(instructions="test", tools=[])
    restored.restore_state(state)
    active = restored.task_state["active_task"]
    assert active["phase"] == "verify"
    assert active["next_action"] == "Run final checks"
    assert active["failed_attempts"][0]["reason"] == "first failure"



def test_success_does_not_clear_a_different_blocked_task_family():
    from arc_v2_inference_client.agent import (
        _ensure_active_task, _record_task_tool_result_state, _task_retry_blocker,
    )

    state = {}
    _ensure_active_task(state, "Build and verify a local website")
    browser_args = {"url": "http://127.0.0.1:8000"}
    git_args = {"path": "."}
    for _ in range(4):
        _record_task_tool_result_state(
            state, "browser_inspect", browser_args,
            {"ok": False, "message": "Chromium missing"},
            False, "Chromium missing",
        )
    for _ in range(4):
        _record_task_tool_result_state(
            state, "git_status", git_args,
            {"ok": False, "message": "Repository unavailable"},
            False, "Repository unavailable",
        )

    _record_task_tool_result_state(
        state, "read_file", {"path": "index.html"},
        {"ok": True, "content": "<html/>"}, True, None,
    )

    assert _task_retry_blocker(state, "browser_inspect", browser_args) is not None
    assert _task_retry_blocker(state, "git_status", git_args) is not None
    assert state["active_task"]["focus_guard"]["status"] == "blocked"


def test_begin_task_is_public_for_harness_preflight():
    from arc_v2_inference_client import InferenceClient

    client = InferenceClient("http://127.0.0.1:7842")
    agent = client.agent(instructions="test", tools=[])
    agent.begin_task("Create a website")
    active = agent.task_state["active_task"]
    assert active["goal"] == "Create a website"
    assert active["phase"] == "understand"
    client.close()

def test_public_tool_completion_event_contains_bounded_result_preview():
    from arc_v2_inference_client.agent import _public_event
    from arc_v2_inference_client.types import AgentEvent

    result = json.dumps({"ok": True, "files": ["index.html"], "count": 1})
    event = _public_event(AgentEvent("tool_call_completed", {
        "call_id": "call-1",
        "name": "list_files",
        "result": result,
        "success": True,
        "error": None,
    }))

    assert event.data["result_preview"] == result
    assert event.data["result_truncated"] is False
    assert "result" not in event.data


def test_public_tool_completion_preview_is_bounded():
    from arc_v2_inference_client.agent import _public_event
    from arc_v2_inference_client.types import AgentEvent

    event = _public_event(AgentEvent("tool_call_completed", {
        "call_id": "call-1",
        "result": "x" * 20_000,
    }))

    assert len(event.data["result_preview"]) == 12_000
    assert event.data["result_truncated"] is True


def test_stream_executes_tool_calls_without_unbound_loop_detection(tmp_path):
    tool_calls = []
    request_count = 0

    @tool
    def record_step(value: str) -> str:
        tool_calls.append(value)
        return f"recorded: {value}"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal request_count
        if not request.url.path.endswith("/chat/completions"):
            return httpx.Response(200, json={})

        request_count += 1
        if request_count == 1:
            chunks = [
                {
                    "id": "chat-tool-1",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [{
                                "index": 0,
                                "id": "call-record-1",
                                "type": "function",
                                "function": {
                                    "name": "record_step",
                                    "arguments": json.dumps({"value": "streamed tool executed"}),
                                },
                            }],
                        },
                        "finish_reason": None,
                    }],
                },
                {
                    "id": "chat-tool-1",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "tool_calls",
                    }],
                },
            ]
        else:
            chunks = [
                {
                    "id": "chat-final",
                    "choices": [{
                        "index": 0,
                        "delta": {"role": "assistant", "content": "Tool executed successfully."},
                        "finish_reason": None,
                    }],
                },
                {
                    "id": "chat-final",
                    "choices": [{
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }],
                },
            ]

        body = "".join("data: " + json.dumps(item) + "\\n\\n" for item in chunks)
        body += "data: [DONE]\\n\\n"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body.encode(),
        )

    with InferenceClient(
        config=_config(tmp_path),
        transport=httpx.MockTransport(handler),
    ) as client:
        agent = client.agent(
            instructions="Use the provided tool when requested.",
            tools=[record_step],
            memory=False,
            enable_notes=False,
            max_iterations=3,
        )
        list(agent.stream("Call record_step once, then summarize.", trace=True))

    assert request_count == 2
    assert tool_calls == ["streamed tool executed"]
    assert agent.last_result is not None
    assert agent.last_result.text == "Tool executed successfully."

