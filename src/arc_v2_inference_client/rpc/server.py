"""Async JSON-RPC worker exposing the existing ARC Inference Client SDK.

The worker is an adapter, not a second Agent implementation. stdout carries
JSONL protocol messages only; diagnostics belong on stderr.
"""
from __future__ import annotations

import asyncio
import base64
import binascii
import sys
import uuid
from urllib.parse import urlsplit
from dataclasses import dataclass
from typing import Any, TextIO

from ..agent import AsyncAgent
from ..client import AsyncInferenceClient
from ..tools import Tool
from .capabilities import AgentCapabilityRegistry
from .protocol import (
    MAX_MESSAGE_BYTES,
    PROTOCOL_NAME,
    PROTOCOL_VERSION,
    RpcFault,
    encode_message,
    error_response,
    parse_message,
    success_response,
)
from .serialization import to_jsonable


_AGENT_OPTIONS = {
    "instructions", "system_prompt", "max_iterations", "tool_choice",
    "max_output_tokens", "max_tool_call_tokens", "subagent_context_limit",
    "subagent_max_tool_call_tokens", "temperature", "top_p", "top_k", "min_p",
    "context_limit", "context_overflow", "reasoning_effort", "tool_error_mode",
    "title", "memory", "memory_namespace", "memory_limit", "memory_max_chars",
    "enable_notes", "notes_reminder_interval", "session_id", "compaction_enabled",
    "compaction_threshold", "compaction_recent_turns", "compaction_summary_tokens",
}
_MEMORY_METHODS = {
    "health", "identity", "curiosity", "build_context", "retrieve", "ingest",
    "remember", "remember_fact", "remember_episode", "remember_preference",
    "remember_procedure", "list_memories", "get_memory", "update_memory",
    "archive", "forget", "stats", "set_persona_entry", "set_directive",
}
_RUNTIME_METHODS = {
    "status", "capabilities", "version", "memory", "config", "clear_cache", "process_content"
}


@dataclass(slots=True)
class _AgentEntry:
    agent: AsyncAgent
    lock: asyncio.Lock
    capabilities: AgentCapabilityRegistry | None = None
    active_request_id: str | None = None
    active_task: asyncio.Task[Any] | None = None


class _RemoteToolError(RuntimeError):
    pass


class RpcServer:
    """Serve the ARC async SDK over a bidirectional JSONL RPC connection."""

    def __init__(
        self,
        client: AsyncInferenceClient | None = None,
        *,
        input_stream: TextIO | None = None,
        output_stream: TextIO | None = None,
        host_tool_timeout: float = 300.0,
    ) -> None:
        if host_tool_timeout <= 0:
            raise ValueError("host_tool_timeout must be positive")
        self.client = client or AsyncInferenceClient()
        self._owns_client = client is None
        self._input = input_stream or sys.stdin
        self._output = output_stream or sys.stdout
        self._host_tool_timeout = float(host_tool_timeout)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._write_lock = asyncio.Lock()
        self._event_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._pending_host_calls: dict[str, asyncio.Future[Any]] = {}
        self._agents: dict[str, _AgentEntry] = {}
        self._audio_tasks: dict[str, asyncio.Task[Any]] = {}
        self._request_tasks: set[asyncio.Task[Any]] = set()
        self._event_writer_task: asyncio.Task[None] | None = None
        self._closing = False

    async def serve(self) -> None:
        """Run until the parent closes stdin or requests system.shutdown."""
        self._loop = asyncio.get_running_loop()
        self._event_writer_task = asyncio.create_task(self._event_writer())
        try:
            while not self._closing:
                line = await self._read_frame()
                if line == "":
                    break
                if line is None:
                    await self._write(error_response(None, -32600, "Message too large"))
                    continue
                try:
                    message = parse_message(line)
                except RpcFault as fault:
                    await self._write(fault.as_object(None))
                    continue

                # The same stdio stream is bidirectional: TypeScript responses to
                # host-tool callback requests return through this reader.
                if "method" not in message and "id" in message:
                    self._resolve_host_response(message)
                    continue

                task = asyncio.create_task(self._handle_request(message))
                self._request_tasks.add(task)
                task.add_done_callback(self._request_tasks.discard)
        finally:
            self._closing = True
            for entry in self._agents.values():
                if entry.active_task is not None and not entry.active_task.done():
                    entry.active_task.cancel()
            if self._request_tasks:
                _, pending = await asyncio.wait(self._request_tasks, timeout=5.0)
                for task in pending:
                    task.cancel()
                if pending:
                    await asyncio.gather(*pending, return_exceptions=True)
            for entry in self._agents.values():
                if entry.capabilities is not None:
                    try:
                        await entry.capabilities.aclose()
                    except Exception:
                        pass
                try:
                    await entry.agent.areset()
                except Exception:
                    pass
            if self._event_writer_task is not None:
                try:
                    await asyncio.wait_for(self._event_queue.join(), timeout=2.0)
                except asyncio.TimeoutError:
                    pass
            for future in self._pending_host_calls.values():
                if not future.done():
                    future.set_exception(_RemoteToolError("RPC worker is shutting down"))
            self._pending_host_calls.clear()
            if self._event_writer_task is not None:
                self._event_writer_task.cancel()
                await asyncio.gather(self._event_writer_task, return_exceptions=True)
            if self._owns_client:
                await self.client.aclose()

    async def _read_frame(self) -> str | None:
        """Read one bounded JSONL frame; return None for an oversized frame."""
        chunks: list[str] = []
        size_bytes = 0
        oversized = False
        while True:
            # A bounded chunk size prevents a single untrusted line from being
            # fully allocated before its byte length is checked.
            piece = await asyncio.to_thread(self._input.readline, 64 * 1024)
            if piece == "":
                if not chunks and not oversized:
                    return ""
                break
            if not oversized:
                piece_size = len(piece.encode("utf-8", errors="replace"))
                if size_bytes + piece_size > MAX_MESSAGE_BYTES:
                    oversized = True
                    chunks.clear()
                else:
                    chunks.append(piece)
                    size_bytes += piece_size
            if piece.endswith("\n"):
                break
        return None if oversized else "".join(chunks)

    async def _event_writer(self) -> None:
        while True:
            message = await self._event_queue.get()
            try:
                await self._write(message)
            finally:
                self._event_queue.task_done()

    async def _write(self, message: dict[str, Any]) -> None:
        frame = encode_message(message)
        async with self._write_lock:
            self._output.write(frame)
            self._output.flush()

    async def _notify(self, method: str, params: dict[str, Any]) -> None:
        await self._write({"jsonrpc": "2.0", "method": method, "params": params})

    def _notify_from_thread(self, method: str, params: dict[str, Any]) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        message = {"jsonrpc": "2.0", "method": method, "params": params}
        try:
            loop.call_soon_threadsafe(self._event_queue.put_nowait, message)
        except RuntimeError:
            return

    def _resolve_host_response(self, message: dict[str, Any]) -> None:
        request_id = str(message.get("id"))
        future = self._pending_host_calls.pop(request_id, None)
        if future is None or future.done():
            return
        if "error" in message:
            error = message.get("error") or {}
            future.set_exception(_RemoteToolError(str(error.get("message", "Host tool failed"))))
        else:
            future.set_result(message.get("result"))

    async def _call_host(self, method: str, params: dict[str, Any]) -> Any:
        request_id = f"host-{uuid.uuid4().hex}"
        future = asyncio.get_running_loop().create_future()
        self._pending_host_calls[request_id] = future
        try:
            await self._write({
                "jsonrpc": "2.0", "id": request_id,
                "method": method, "params": params,
            })
            return await asyncio.wait_for(future, timeout=self._host_tool_timeout)
        except asyncio.TimeoutError as exc:
            try:
                await self._notify("host.tool.cancel", {"request_id": request_id})
            except Exception:
                pass
            raise _RemoteToolError(
                f"Host tool callback timed out after {self._host_tool_timeout:g}s"
            ) from exc
        except asyncio.CancelledError:
            try:
                await self._notify("host.tool.cancel", {"request_id": request_id})
            except Exception:
                pass
            raise
        finally:
            self._pending_host_calls.pop(request_id, None)

    async def _handle_request(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        notification = "id" not in message
        try:
            params = message.get("params") or {}
            if not isinstance(params, dict):
                raise RpcFault(-32602, "Invalid params", "This RPC method expects an object")
            result = await self._dispatch(str(message["method"]), params, request_id)
            if not notification:
                await self._write(success_response(request_id, to_jsonable(result)))
        except RpcFault as fault:
            if not notification:
                await self._write(fault.as_object(request_id))
        except asyncio.CancelledError:
            if not notification:
                await self._write(error_response(request_id, -32800, "Request cancelled"))
        except (KeyError, TypeError, ValueError) as exc:
            if not notification:
                await self._write(error_response(request_id, -32602, str(exc)))
        except Exception as exc:
            if not notification:
                await self._write(error_response(
                    request_id, -32000, str(exc), {"type": type(exc).__name__}
                ))

    async def _dispatch(self, method: str, params: dict[str, Any], request_id: Any) -> Any:
        if method == "rpc.handshake":
            return {
                "protocol": PROTOCOL_NAME,
                "protocol_version": PROTOCOL_VERSION,
                "sdk_version": self._sdk_version(),
                "capabilities": [
                    "agent.create", "agent.chat", "agent.stream", "agent.cancel",
                    "agent.state", "agent.notes", "agent.context", "agent.compaction",
                    "agent.attachments", "agent.sessions", "agent.host_tools",
                    "agent.capabilities", "agent.files", "agent.sandbox", "agent.packages",
                    "memory", "runtime", "sessions",
                ],
            }
        if method == "system.ping":
            return {"ok": True}
        if method == "system.info":
            return {
                "protocol": PROTOCOL_NAME,
                "protocol_version": PROTOCOL_VERSION,
                "sdk_version": self._sdk_version(),
                "agent_count": len(self._agents),
            }
        if method == "system.shutdown":
            self._closing = True
            return {"shutting_down": True}
        if method.startswith("agent."):
            return await self._dispatch_agent(method, params, request_id)
        if method.startswith("sessions."):
            return await self._dispatch_sessions(method, params)
        if method.startswith("memory."):
            return await self._dispatch_memory(method, params)
        if method.startswith("runtime."):
            return await self._dispatch_runtime(method, params)
        if method.startswith("audio."):
            return await self._dispatch_audio(method, params, request_id)
        if method == "inference.request":
            return await self._dispatch_request(params)
        raise RpcFault(-32601, f"Method not found: {method}")

    @staticmethod
    def _sdk_version() -> str:
        try:
            from importlib.metadata import PackageNotFoundError, version
            try:
                return version("arc-v2-inference-client")
            except PackageNotFoundError:
                from .. import __version__
                return str(__version__)
        except Exception:
            return "unknown"

    async def _dispatch_agent(self, method: str, params: dict[str, Any], request_id: Any) -> Any:
        if method == "agent.create":
            return await self._create_agent(params)

        agent_id = str(params.get("agent_id") or "")
        entry = self._agents.get(agent_id)
        if entry is None:
            raise RpcFault(-32004, f"Unknown agent: {agent_id}")
        agent = entry.agent

        if method.startswith("agent.capabilities."):
            controller = entry.capabilities
            if controller is None:
                raise RpcFault(-32005, "Agent capability registry is unavailable")
            operation = method.removeprefix("agent.capabilities.")
            if operation == "list":
                return controller.list()
            if operation in {"enable", "disable", "set"}:
                names = params.get("names")
                if not isinstance(names, list) or not all(isinstance(item, str) for item in names):
                    raise RpcFault(-32602, "names must be an array of capability names")
                # This update is deliberately not guarded by entry.lock. The SDK
                # refreshes the tool definitions each model turn, so capabilities
                # can change while a streamed turn is in progress.
                if operation == "enable":
                    return controller.enable(names)
                if operation == "disable":
                    return controller.disable(names)
                return controller.set(names)
            raise RpcFault(-32601, f"Method not found: {method}")
        if method.startswith(("agent.files.", "agent.sandbox.", "agent.packages.")):
            controller = entry.capabilities
            if controller is None:
                raise RpcFault(-32005, "Agent capability registry is unavailable")
            namespace, operation = method.split(".", 2)[1:]
            resource_operation = {
                "files": f"files.{operation}",
                "sandbox": f"sandbox.{operation}",
                "packages": f"packages.{operation}",
            }[namespace]
            try:
                return await controller.call(resource_operation, params)
            except KeyError:
                raise RpcFault(-32601, f"Method not found: {method}") from None

        if method == "agent.cancel":
            task = entry.active_task
            cancelled = bool(
                task is not None and not task.done() and task is not asyncio.current_task()
            )
            if cancelled:
                task.cancel()
            return {"cancelled": cancelled, "agent_id": agent_id}
        if method == "agent.close":
            task = entry.active_task
            if task is not None and not task.done() and task is not asyncio.current_task():
                task.cancel()
            async with entry.lock:
                if entry.capabilities is not None:
                    await entry.capabilities.aclose()
                await agent.areset()
            self._agents.pop(agent_id, None)
            return {"closed": True, "agent_id": agent_id}
        if method.startswith("agent.notes."):
            operation = method.removeprefix("agent.notes.")
            async with entry.lock:
                if operation == "add":
                    return agent.notes.add(
                        str(params.get("content") or ""),
                        tags=params.get("tags"),
                        priority=int(params.get("priority", 0)),
                    )
                if operation == "update":
                    return agent.notes.update(
                        str(params.get("note_id") or ""),
                        content=params.get("content"),
                        tags=params.get("tags"),
                        priority=params.get("priority"),
                    )
                if operation == "get":
                    return agent.notes.get(str(params.get("note_id") or ""))
                if operation == "search":
                    return agent.notes.search(
                        str(params.get("query") or ""),
                        tags=params.get("tags"),
                        limit=int(params.get("limit", 10)),
                    )
                if operation == "clear":
                    return {"cleared": agent.notes.clear(params.get("note_id"))}
            raise RpcFault(-32601, f"Method not found: {method}")
        if method == "agent.context.create":
            async with entry.lock:
                context = await agent.create_runtime_context()
                return {
                    "context_id": context.id,
                    "client_id": context.client_id,
                    "session_id": context.session_id,
                }
        if method.startswith("agent.context."):
            operation = method.removeprefix("agent.context.")
            async with entry.lock:
                context = agent.runtime_context
                if context is None or getattr(context, "released", False):
                    raise RpcFault(-32005, "Agent has no active Runtime context")
                if operation == "status":
                    return await context.status()
                if operation == "suspend":
                    return await context.suspend()
                if operation == "resume":
                    return await context.resume()
                if operation == "release":
                    result = await context.release()
                    agent.runtime_context = None
                    return result
            raise RpcFault(-32601, f"Method not found: {method}")
        if method == "agent.tools.list":
            return {
                "registered": list(agent.tools),
                "available": list(agent.available_tool_names),
            }
        if method == "agent.tools.set":
            names = params.get("names")
            if not isinstance(names, list) or not all(isinstance(item, str) for item in names):
                raise RpcFault(-32602, "names must be an array of strings")
            if entry.capabilities is not None:
                state = entry.capabilities.set_available_tools(names)
                return {"available": state["available_tools"]}
            agent.set_available_tools(names)
            return {"available": list(agent.available_tool_names)}
        if method == "agent.info":
            return {
                "agent_id": agent_id,
                "session_id": agent.session_id,
                "title": agent.title,
                "warning": agent.warning,
                "memory_enabled": agent.memory_enabled,
                "registered_tools": list(agent.tools),
                "available_tools": list(agent.available_tool_names),
                "capabilities": entry.capabilities.list() if entry.capabilities is not None else None,
                "message_count": len(agent.messages),
                "last_request_id": getattr(agent, "last_request_id", None),
            }
        if method == "agent.messages.list":
            async with entry.lock:
                return agent.messages
        if method == "agent.compact":
            options = {
                "keep_recent_turns": int(params.get("keep_recent_turns", 4)),
                "max_summary_tokens": int(params.get("max_summary_tokens", 512)),
            }
            if params.get("summary") is not None:
                if not isinstance(params["summary"], dict):
                    raise RpcFault(-32602, "summary must be an object")
                options["summary"] = params["summary"]
            if params.get("request_overrides") is not None:
                if not isinstance(params["request_overrides"], dict):
                    raise RpcFault(-32602, "request_overrides must be an object")
                options["request_overrides"] = params["request_overrides"]
            async with entry.lock:
                return await agent.compact(**options)
        if method == "agent.attachment.add_reference":
            reference = params.get("reference")
            if not isinstance(reference, dict):
                raise RpcFault(-32602, "reference must be an object")
            async with entry.lock:
                agent.add_attachment_reference(reference)
            return {"attached": True, "attachment_count": len(agent.attachments)}
        if method == "agent.state.get":
            async with entry.lock:
                return agent.export_state()
        if method == "agent.state.restore":
            state = params.get("state")
            if not isinstance(state, dict):
                raise RpcFault(-32602, "state must be an object")
            async with entry.lock:
                agent.restore_state(state)
            return {"restored": True, "session_id": agent.session_id}
        if method == "agent.reset":
            async with entry.lock:
                if entry.capabilities is not None:
                    await entry.capabilities.aclose()
                await agent.areset()
            return {"reset": True}
        if method == "agent.save":
            async with entry.lock:
                return await agent.save(params.get("session_id"), title=params.get("title"))
        if method == "agent.open_session":
            session_id = str(params.get("session_id") or "")
            if not session_id:
                raise RpcFault(-32602, "session_id is required")
            async with entry.lock:
                await agent.open_session(session_id)
            return {"opened": True, "session_id": session_id}
        if method in {"agent.chat", "agent.stream", "agent.run_python", "agent.run_subagent"}:
            prompt = self._require_prompt(params)
            raw_options = params.get("options") or {}
            if not isinstance(raw_options, dict):
                raise RpcFault(-32602, "options must be an object")
            options = dict(raw_options)
            if method == "agent.run_subagent":
                tool_names = options.pop("tool_names", None)
                if tool_names is not None:
                    if not isinstance(tool_names, list) or not all(
                        isinstance(name, str) for name in tool_names
                    ):
                        raise RpcFault(-32602, "tool_names must be an array of strings")
                    missing = set(tool_names).difference(agent.tools)
                    if missing:
                        raise RpcFault(-32602, "Unknown subagent tools", {"tools": sorted(missing)})
                    options["tools"] = [agent.tools[name] for name in tool_names]

            async with entry.lock:
                entry.active_request_id = str(request_id) if request_id is not None else None
                entry.active_task = asyncio.current_task()
                try:
                    if method == "agent.chat":
                        return await agent.run(prompt, **options)
                    if method == "agent.run_python":
                        return await agent.run_python(prompt, **options)
                    if method == "agent.run_subagent":
                        return await agent.run_subagent(prompt, **options)

                    sequence = 0
                    async for item in agent.stream(prompt, **options):
                        # Lifecycle events are sent through the callback; the
                        # iterator carries model stream chunks.
                        if item.__class__.__name__ == "AgentEvent":
                            continue
                        sequence += 1
                        await self._notify("rpc.event", {
                            "request_id": str(request_id),
                            "agent_id": agent_id,
                            "sequence": sequence,
                            "kind": "stream",
                            "event": to_jsonable(item),
                        })
                    return agent.last_result
                finally:
                    try:
                        await asyncio.wait_for(agent.aflush_events(), timeout=2.0)
                    except Exception:
                        pass
                    entry.active_request_id = None
                    entry.active_task = None

        raise RpcFault(-32601, f"Method not found: {method}")

    @staticmethod
    def _require_prompt(params: dict[str, Any]) -> str:
        prompt = params.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise RpcFault(-32602, "prompt must be a non-empty string")
        return prompt

    async def _create_agent(self, params: dict[str, Any]) -> dict[str, Any]:
        options = params.get("options")
        if options is None:
            options = {key: value for key, value in params.items() if key in _AGENT_OPTIONS}
        if not isinstance(options, dict):
            raise RpcFault(-32602, "options must be an object")
        unknown = set(options).difference(_AGENT_OPTIONS)
        if unknown:
            raise RpcFault(-32602, "Unsupported Agent options", {"options": sorted(unknown)})

        agent_id = str(uuid.uuid4())
        remote_tools = params.get("tools") or []
        if not isinstance(remote_tools, list):
            raise RpcFault(-32602, "tools must be an array")
        tool_specs: list[Tool] = []
        names: set[str] = set()
        for item in remote_tools:
            if not isinstance(item, dict):
                raise RpcFault(-32602, "Each tool definition must be an object")
            name = item.get("name")
            description = item.get("description", "")
            schema = item.get("parameters") or {"type": "object", "properties": {}}
            if not isinstance(name, str) or not name or name in names:
                raise RpcFault(-32602, "Tool names must be non-empty and unique")
            if name in {"notes", "memory"}:
                raise RpcFault(-32602, f"The tool name {name!r} is reserved by the SDK")
            if not isinstance(description, str) or not isinstance(schema, dict):
                raise RpcFault(-32602, f"Invalid tool definition: {name}")
            names.add(name)

            async def execute_remote(_tool_name: str = name, **arguments: Any) -> Any:
                return await self._call_host("host.tool.execute", {
                    "agent_id": agent_id,
                    "name": _tool_name,
                    "arguments": arguments,
                })

            tool_specs.append(Tool(
                function=execute_remote,
                name=name,
                description=description,
                parameters=schema,
            ))

        def on_event(event: Any) -> None:
            self._notify_from_thread("rpc.event", {
                "request_id": (
                    self._agents[agent_id].active_request_id
                    if agent_id in self._agents else None
                ),
                "agent_id": agent_id,
                "kind": "agent",
                "event": to_jsonable(event),
            })

        workspace = params.get("workspace")
        requested_capabilities = params.get("capabilities")
        if workspace is not None and not isinstance(workspace, dict):
            raise RpcFault(-32602, "workspace must be an object")
        if requested_capabilities is not None and not isinstance(requested_capabilities, dict):
            raise RpcFault(-32602, "capabilities must be an object")
        effective_capabilities = {
            "notes": bool(options.get("enable_notes", True)),
            "memory": bool(options.get("memory", False)),
        }
        if requested_capabilities:
            for name, enabled in requested_capabilities.items():
                if name not in {"notes", "memory", "files", "sandbox", "python_packages"}:
                    raise RpcFault(-32602, f"Unknown Agent capability: {name}")
                if not isinstance(enabled, bool):
                    raise RpcFault(-32602, f"capabilities.{name} must be a boolean")
                effective_capabilities[name] = enabled
        options["enable_notes"] = effective_capabilities["notes"]
        options["memory"] = effective_capabilities["memory"]

        agent = self.client.agent(event_callback=on_event, tools=tool_specs, **options)
        controller: AgentCapabilityRegistry | None = None
        entry = _AgentEntry(agent=agent, lock=asyncio.Lock())
        try:
            controller = AgentCapabilityRegistry(
                self.client,
                agent,
                host_tool_names=[tool.name for tool in tool_specs],
                workspace=workspace,
                requested=effective_capabilities,
            )
            entry.capabilities = controller
            self._agents[agent_id] = entry
            await agent.initialize()
            if options.get("session_id"):
                await agent.open_session(str(options["session_id"]))
        except Exception:
            self._agents.pop(agent_id, None)
            if controller is not None:
                try:
                    await controller.aclose()
                except Exception:
                    pass
            try:
                await agent.areset()
            except Exception:
                pass
            raise

        return {
            "agent_id": agent_id,
            "session_id": agent.session_id,
            "registered_tools": list(agent.tools),
            "available_tools": list(agent.available_tool_names),
            "memory_enabled": agent.memory_enabled,
            "notes_enabled": "notes" in agent.available_tool_names,
            "capabilities": controller.list(),
        }

    async def _dispatch_sessions(self, method: str, params: dict[str, Any]) -> Any:
        operation = method.removeprefix("sessions.")
        if operation == "list":
            return await self.client.sessions.list(
                limit=int(params.get("limit", 50)), offset=int(params.get("offset", 0))
            )
        if operation == "search":
            return await self.client.sessions.search(
                str(params.get("query", "")), limit=int(params.get("limit", 50))
            )
        if operation == "get":
            return await self.client.sessions.get(str(params.get("session_id") or ""))
        if operation == "delete":
            return {"deleted": await self.client.sessions.delete(str(params.get("session_id") or ""))}
        if operation == "rename":
            return await self.client.sessions.rename(
                str(params.get("session_id") or ""), str(params.get("title") or "")
            )
        if operation == "export":
            return {"document": await self.client.sessions.export(str(params.get("session_id") or ""))}
        if operation == "import":
            document = params.get("document")
            if not isinstance(document, str):
                raise RpcFault(-32602, "document must be a string")
            return await self.client.sessions.import_session(
                document, session_id=params.get("session_id")
            )
        raise RpcFault(-32601, f"Method not found: {method}")

    async def _dispatch_memory(self, method: str, params: dict[str, Any]) -> Any:
        operation = method.removeprefix("memory.")
        if operation not in _MEMORY_METHODS:
            raise RpcFault(-32601, f"Method not found: {method}")
        function = getattr(self.client.memory, operation)
        return await function(**params)

    async def _dispatch_runtime(self, method: str, params: dict[str, Any]) -> Any:
        operation = method.removeprefix("runtime.")
        if operation not in _RUNTIME_METHODS:
            raise RpcFault(-32601, f"Method not found: {method}")
        if operation == "config":
            runtime_url = self.client.base_url
            parsed = urlsplit(runtime_url)
            runtime_port = parsed.port
            if runtime_port is None:
                runtime_port = {"http": 80, "https": 443}.get(parsed.scheme.lower())
            return {
                "runtime_url": runtime_url,
                "runtime_port": runtime_port,
            }
        function = getattr(self.client.runtime, operation)
        return await function(**params)

    async def _dispatch_request(self, params: dict[str, Any]) -> Any:
        """Expose the SDK's existing JSON Runtime request method over RPC."""
        method = params.get("method")
        path = params.get("path")
        if not isinstance(method, str) or not isinstance(path, str):
            raise RpcFault(-32602, "method and path must be strings")
        json_body = params.get("json_body")
        query = params.get("params")
        headers = params.get("headers")
        if query is not None and not isinstance(query, dict):
            raise RpcFault(-32602, "params must be an object")
        if headers is not None and not isinstance(headers, dict):
            raise RpcFault(-32602, "headers must be an object")
        return await self.client.request(
            method.upper(), path, json_body=json_body, params=query, headers=headers
        )

    async def _dispatch_audio(
        self, method: str, params: dict[str, Any], request_id: Any
    ) -> Any:
        operation = method.removeprefix("audio.")
        if operation == "cancel":
            target_id = str(params.get("stream_id") or "")
            task = self._audio_tasks.get(target_id)
            if task is None or task.done():
                return {"cancelled": False}
            task.cancel()
            return {"cancelled": True}
        if operation == "transcribe":
            encoded = params.get("audio")
            if not isinstance(encoded, str):
                raise RpcFault(-32602, "audio must be a base64 string")
            try:
                payload = base64.b64decode(encoded, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise RpcFault(-32602, "audio must be valid base64") from exc
            if not payload:
                raise RpcFault(-32602, "audio must not be empty")
            if len(payload) > 20 * 1024 * 1024:
                raise RpcFault(-32602, "audio payload exceeds the 20 MiB limit")
            filename = params.get("filename", "audio.wav")
            if not isinstance(filename, str):
                raise RpcFault(-32602, "filename must be a string")
            result = await self.client.audio.transcribe(
                payload,
                language=params.get("language"),
                filename=filename,
            )
            return to_jsonable(result)
        if operation == "synthesize":
            text = params.get("text")
            if not isinstance(text, str):
                raise RpcFault(-32602, "text must be a string")
            result = await self.client.audio.synthesize(
                text,
                language=params.get("language"),
                voice=params.get("voice"),
                response_format=str(params.get("response_format", "wav")),
            )
            return to_jsonable(result)
        if operation == "providers":
            return await self.client.audio.providers()
        if operation == "stream":
            text = params.get("text")
            if not isinstance(text, str):
                raise RpcFault(-32602, "text must be a string")
            sequence = 0
            task = asyncio.current_task()
            stream_id = str(request_id)
            if task is not None:
                self._audio_tasks[stream_id] = task
            try:
                async for chunk in self.client.audio.stream(
                    text, language=params.get("language"), voice=params.get("voice")
                ):
                    sequence += 1
                    await self._notify("rpc.event", {
                        "request_id": stream_id,
                        "agent_id": "audio",
                        "sequence": sequence,
                        "kind": "audio",
                        "event": to_jsonable(chunk),
                    })
            finally:
                self._audio_tasks.pop(stream_id, None)
            return {"chunks": sequence}
        raise RpcFault(-32601, f"Method not found: {method}")


async def serve_stdio() -> None:
    """Create the standard async SDK client and serve its JSON-RPC bridge."""
    server = RpcServer()
    await server.serve()
