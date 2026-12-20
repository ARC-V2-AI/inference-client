"""Backend-neutral retained Runtime contexts and ARC lifecycle events."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator, AsyncIterator, Mapping
from urllib.parse import urlencode

import httpx

from .errors import InferenceAPIError, InferenceConnectionError, InferenceTimeoutError


@dataclass(frozen=True, slots=True)
class RuntimeEvent:
    request_id: str
    sequence: int
    type: str
    event_id: str | None = None
    timestamp: str | None = None
    stage: str | None = None
    status: str | None = None
    message: str | None = None
    progress: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    correlation: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "RuntimeEvent":
        return cls(
            request_id=str(value.get("request_id") or ""),
            sequence=int(value.get("sequence") or 0),
            type=str(value.get("event_type") or value.get("type") or value.get("event") or "unknown"),
            event_id=str(value.get("event_id")) if value.get("event_id") is not None else None,
            timestamp=value.get("timestamp"),
            stage=value.get("stage"), status=value.get("status"),
            message=value.get("message"),
            progress=float(value["progress"]) if value.get("progress") is not None else None,
            details=dict(value.get("details") or {}),
            correlation=dict(value.get("correlation") or {
                key: value[key] for key in ("client_id", "session_id", "context_id", "parent_request_id")
                if value.get(key) is not None
            }),
            raw=dict(value),
        )


class RuntimeContext:
    """A retained Runtime context handle; the transcript remains Client-owned."""

    def __init__(self, client: Any, context_id: str, client_id: str, *, session_id: str | None = None):
        self.client = client
        self.id = context_id
        self.client_id = client_id
        self.session_id = session_id
        self.released = False

    def _headers(self) -> dict[str, str]:
        result = {"X-ARC-Client-ID": self.client_id}
        if self.session_id:
            result["X-ARC-Session-ID"] = self.session_id
        return result

    def status(self) -> dict[str, Any]:
        return self.client.request("GET", f"runtime/contexts/{self.id}", headers=self._headers())

    def suspend(self) -> dict[str, Any]:
        return self.client.request("POST", f"runtime/contexts/{self.id}/suspend",
                                   headers=self._headers(), json_body={})

    def resume(self) -> dict[str, Any]:
        return self.client.request("POST", f"runtime/contexts/{self.id}/resume",
                                   headers=self._headers(), json_body={})

    def release(self) -> dict[str, Any]:
        result = self.client.request("DELETE", f"runtime/contexts/{self.id}", headers=self._headers())
        self.released = True
        return result

    def chat(self, messages: list[Any], **kwargs: Any):
        if self.released:
            raise RuntimeError("Runtime context has been released")
        return self.client.chat.create(
            messages, _arc_client_id=self.client_id, _arc_context_id=self.id,
            _arc_session_id=self.session_id, **kwargs,
        )


class AsyncRuntimeContext(RuntimeContext):
    async def status(self) -> dict[str, Any]:
        return await self.client.request("GET", f"runtime/contexts/{self.id}", headers=self._headers())

    async def suspend(self) -> dict[str, Any]:
        return await self.client.request("POST", f"runtime/contexts/{self.id}/suspend",
                                         headers=self._headers(), json_body={})

    async def resume(self) -> dict[str, Any]:
        return await self.client.request("POST", f"runtime/contexts/{self.id}/resume",
                                         headers=self._headers(), json_body={})

    async def release(self) -> dict[str, Any]:
        result = await self.client.request("DELETE", f"runtime/contexts/{self.id}",
                                           headers=self._headers())
        self.released = True
        return result

    async def chat(self, messages: list[Any], **kwargs: Any):
        if self.released:
            raise RuntimeError("Runtime context has been released")
        return await self.client.chat.create(
            messages, _arc_client_id=self.client_id, _arc_context_id=self.id,
            _arc_session_id=self.session_id, **kwargs,
        )


class RuntimeContextResource:
    def __init__(self, client: Any):
        self.client = client

    def create(self, messages: list[Any] | None = None, *, client_id: str | None = None,
               session_id: str | None = None) -> RuntimeContext:
        owner = client_id or f"client-{uuid.uuid4().hex}"
        headers = {"X-ARC-Client-ID": owner}
        if session_id:
            headers["X-ARC-Session-ID"] = session_id
        raw = self.client.request("POST", "runtime/contexts",
                                  json_body={"messages": messages or []}, headers=headers)
        return RuntimeContext(self.client, str(raw["context_id"]), owner, session_id=session_id)

    def attach(self, context_id: str, *, client_id: str, session_id: str | None = None) -> RuntimeContext:
        return RuntimeContext(self.client, context_id, client_id, session_id=session_id)


class AsyncRuntimeContextResource(RuntimeContextResource):
    async def create(self, messages: list[Any] | None = None, *, client_id: str | None = None,
                     session_id: str | None = None) -> AsyncRuntimeContext:
        owner = client_id or f"client-{uuid.uuid4().hex}"
        headers = {"X-ARC-Client-ID": owner}
        if session_id:
            headers["X-ARC-Session-ID"] = session_id
        raw = await self.client.request("POST", "runtime/contexts",
                                        json_body={"messages": messages or []}, headers=headers)
        return AsyncRuntimeContext(self.client, str(raw["context_id"]), owner, session_id=session_id)

    def attach(self, context_id: str, *, client_id: str, session_id: str | None = None) -> AsyncRuntimeContext:
        return AsyncRuntimeContext(self.client, context_id, client_id, session_id=session_id)


class RuntimeEventResource:
    """Sync reader for the separate request-correlated ARC SSE event channel."""

    def __init__(self, client: Any):
        self.client = client

    def stream(self, request_id: str, *, after: int = 0) -> Iterator[RuntimeEvent]:
        params = urlencode({"request_id": request_id, "after": after})
        path = f"runtime/events?{params}"
        last_sequence = after
        try:
            with self.client._http.stream("GET", path, headers={"Accept": "text/event-stream"}) as response:
                if not response.is_success:
                    response.read()
                    from ._shared import response_json
                    response_json(response, "GET", path)
                data_lines: list[str] = []
                for line in response.iter_lines():
                    line = line.strip()
                    if not line:
                        if data_lines:
                            raw = json.loads("\n".join(data_lines))
                            data_lines.clear()
                            event = RuntimeEvent.from_dict(raw)
                            if event.sequence > last_sequence:
                                last_sequence = event.sequence
                                yield event
                            if event.type in {"request_completed", "request_failed", "request_cancelled",
                                              "file_processing_completed", "tool_code_validation_completed",
                                              "tool_code_validation_failed"}:
                                return
                        continue
                    if line.startswith(":") or line.startswith("event:") or line.startswith("id:"):
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                if data_lines:
                    raw = json.loads("\\n".join(data_lines))
                    event = RuntimeEvent.from_dict(raw)
                    if event.sequence > last_sequence:
                        yield event
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError("GET", path, str(exc), url=self.client.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError("GET", path, str(exc), url=self.client.base_url) from exc


class AsyncRuntimeEventResource:
    def __init__(self, client: Any):
        self.client = client

    async def stream(self, request_id: str, *, after: int = 0) -> AsyncIterator[RuntimeEvent]:
        params = urlencode({"request_id": request_id, "after": after})
        path = f"runtime/events?{params}"
        last_sequence = after
        try:
            async with self.client._http.stream("GET", path, headers={"Accept": "text/event-stream"}) as response:
                if not response.is_success:
                    await response.aread()
                    from ._shared import response_json
                    response_json(response, "GET", path)
                data_lines: list[str] = []
                async for line in response.aiter_lines():
                    line = line.strip()
                    if not line:
                        if data_lines:
                            raw = json.loads("\n".join(data_lines))
                            data_lines.clear()
                            event = RuntimeEvent.from_dict(raw)
                            if event.sequence > last_sequence:
                                last_sequence = event.sequence
                                yield event
                            if event.type in {"request_completed", "request_failed", "request_cancelled",
                                              "file_processing_completed", "tool_code_validation_completed",
                                              "tool_code_validation_failed"}:
                                return
                        continue
                    if line.startswith(":") or line.startswith("event:") or line.startswith("id:"):
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                if data_lines:
                    raw = json.loads("\\n".join(data_lines))
                    event = RuntimeEvent.from_dict(raw)
                    if event.sequence > last_sequence:
                        yield event
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError("GET", path, str(exc), url=self.client.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError("GET", path, str(exc), url=self.client.base_url) from exc
