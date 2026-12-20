"""Synchronous and asynchronous clients for the independent ARC Memory service.

The memory API is deliberately separate from the inference API: it has its own
base URL, bearer token, timeout and lifecycle. Retrieved records are returned
as data; applications must not silently promote them to trusted instructions.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

import httpx

from .errors import (
    InferenceConnectionError,
    InferenceProtocolError,
    InferenceTimeoutError,
    MemoryAPIError,
)


def _decode_response(
    response: httpx.Response, method: str, path: str, *, base_url: str
) -> dict[str, Any]:
    if not response.is_success:
        detail: Any = response.text
        try:
            body = response.json()
            if isinstance(body, Mapping):
                detail = body.get("detail", body.get("error", body))
            else:
                detail = body
        except ValueError:
            pass
        raise MemoryAPIError(
            response.status_code,
            method,
            path,
            detail,
            url=str(response.request.url) if response.request else f"{base_url}{path}",
            request_id=response.headers.get("x-request-id"),
            headers=response.headers,
        )
    if response.status_code == 204 or not response.content:
        return {}
    try:
        data = response.json()
    except ValueError as exc:
        raise InferenceProtocolError(
            f"ARC Memory {method} {path} returned invalid JSON"
        ) from exc
    if not isinstance(data, dict):
        raise InferenceProtocolError(
            f"ARC Memory {method} {path} returned a non-object JSON response"
        )
    return data


class _MemoryOperations:
    """Endpoint definitions shared by sync and async transports."""

    def __init__(self, base_url: str):
        self.base_url = base_url.strip().rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            raise ValueError("memory base_url must be an absolute http(s) URL")

    def _request(self, method: str, path: str, *, payload: Any = None,
                 params: Mapping[str, Any] | None = None) -> Any:
        raise NotImplementedError

    def health(self):
        return self._request("GET", "/health")

    def identity(self):
        return self._request("GET", "/v1/memory/identity")

    def curiosity(self, *, limit: int = 20):
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        return self._request("GET", "/v1/memory/curiosity", params={"limit": limit})

    def build_context(
        self,
        query: str,
        *,
        namespace: str = "default",
        memory_limit: int = 8,
        max_memory_chars: int = 7000,
        first_contact: bool = False,
        memory_types: Sequence[str] | None = None,
    ):
        payload: dict[str, Any] = {
            "query": query,
            "namespace": namespace,
            "memory_limit": memory_limit,
            "max_memory_chars": max_memory_chars,
            "first_contact": first_contact,
        }
        if memory_types is not None:
            payload["memory_types"] = list(memory_types)
        return self._request("POST", "/v1/memory/context", payload=payload)

    def retrieve(
        self, query: str, *, namespace: str = "default", limit: int = 8,
        mode: str = "any", memory_types: Sequence[str] | None = None,
        min_confidence: float = 0.0,
    ):
        payload: dict[str, Any] = {
            "query": query, "namespace": namespace, "limit": limit,
            "mode": mode, "min_confidence": min_confidence,
        }
        if memory_types is not None:
            payload["memory_types"] = list(memory_types)
        return self._request("POST", "/v1/memory/retrieve", payload=payload)

    def ingest(
        self, drafts: Sequence[Mapping[str, Any]], *,
        namespace: str = "default", embed: bool = True,
    ):
        return self._request(
            "POST", "/v1/memory/ingest",
            payload={"drafts": [dict(item) for item in drafts],
                     "namespace": namespace, "embed": embed},
        )

    def remember(self, content: str, **fields: Any):
        return self._request(
            "POST", "/v1/memory/memories", payload={"content": content, **fields}
        )

    def remember_fact(self, subject: str, predicate: str, object: str, **fields: Any):
        return self._request(
            "POST", "/v1/memory/facts",
            payload={"subject": subject, "predicate": predicate, "object": object, **fields},
        )

    def remember_episode(self, content: str, **fields: Any):
        return self._request(
            "POST", "/v1/memory/episodes", payload={"content": content, **fields}
        )

    def remember_preference(self, subject: str, preference: str, **fields: Any):
        return self._request(
            "POST", "/v1/memory/preferences",
            payload={"subject": subject, "preference": preference, **fields},
        )

    def remember_procedure(self, title: str, instructions: str, **fields: Any):
        return self._request(
            "POST", "/v1/memory/procedures",
            payload={"title": title, "instructions": instructions, **fields},
        )

    def list_memories(
        self, *, namespace: str = "default", status: str = "active",
        memory_type: str | None = None, limit: int = 100, offset: int = 0,
    ):
        params: dict[str, Any] = {
            "namespace": namespace, "status": status, "limit": limit, "offset": offset
        }
        if memory_type is not None:
            params["memory_type"] = memory_type
        return self._request("GET", "/v1/memory/memories", params=params)

    def get_memory(self, memory_id: int, *, namespace: str = "default"):
        return self._request(
            "GET", f"/v1/memory/memories/{int(memory_id)}",
            params={"namespace": namespace},
        )

    def update_memory(self, memory_id: int, *, namespace: str = "default", **fields: Any):
        return self._request(
            "PATCH", f"/v1/memory/memories/{int(memory_id)}",
            payload={"namespace": namespace, **fields},
        )

    def archive(self, memory_id: int, *, namespace: str = "default"):
        return self._request(
            "POST", f"/v1/memory/memories/{int(memory_id)}/archive",
            params={"namespace": namespace},
        )

    def forget(self, memory_id: int, *, namespace: str = "default"):
        return self._request(
            "DELETE", f"/v1/memory/memories/{int(memory_id)}",
            params={"namespace": namespace},
        )

    def stats(self, *, namespace: str = "default"):
        return self._request("GET", "/v1/memory/stats", params={"namespace": namespace})

    def set_persona_entry(
        self, category: str, key: str, content: str, *,
        priority: int = 50, enabled: bool = True, override_protected: bool = False,
    ):
        path = f"/v1/memory/persona/{quote(category, safe='')}/{quote(key, safe='')}"
        return self._request(
            "PUT", path,
            payload={"content": content, "priority": priority,
                     "enabled": enabled, "override_protected": override_protected},
        )

    def set_directive(
        self, scope: str, key: str, content: str, *,
        priority: int = 50, enabled: bool = True,
    ):
        path = f"/v1/memory/directives/{quote(scope, safe='')}/{quote(key, safe='')}"
        return self._request(
            "PUT", path,
            payload={"content": content, "priority": priority, "enabled": enabled},
        )


class MemoryClient(_MemoryOperations):
    """Synchronous client for ARC Memory (default ``http://127.0.0.1:7843``)."""

    def __init__(
        self, base_url: str = "http://127.0.0.1:7843", *,
        api_token: str | None = None, timeout: float | httpx.Timeout = 10.0,
        headers: Mapping[str, str] | None = None,
        transport: httpx.BaseTransport | None = None,
    ):
        super().__init__(base_url)
        request_headers = {"Accept": "application/json"}
        if api_token:
            request_headers["Authorization"] = f"Bearer {api_token}"
        if headers:
            request_headers.update(headers)
        self._http = httpx.Client(
            base_url=self.base_url, headers=request_headers, timeout=timeout,
            transport=transport,
        )

    def _request(self, method: str, path: str, *, payload: Any = None,
                 params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = self._http.request(method, path, json=payload, params=params)
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(method, path, str(exc), url=self.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError(method, path, str(exc), url=self.base_url) from exc
        return _decode_response(response, method, path, base_url=self.base_url)

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "MemoryClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class AsyncMemoryClient(_MemoryOperations):
    """Asynchronous client for ARC Memory.

    Every endpoint method inherited from this class returns an awaitable.
    """

    def __init__(
        self, base_url: str = "http://127.0.0.1:7843", *,
        api_token: str | None = None, timeout: float | httpx.Timeout = 10.0,
        headers: Mapping[str, str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        super().__init__(base_url)
        request_headers = {"Accept": "application/json"}
        if api_token:
            request_headers["Authorization"] = f"Bearer {api_token}"
        if headers:
            request_headers.update(headers)
        self._http = httpx.AsyncClient(
            base_url=self.base_url, headers=request_headers, timeout=timeout,
            transport=transport,
        )

    async def _request(self, method: str, path: str, *, payload: Any = None,
                       params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        try:
            response = await self._http.request(method, path, json=payload, params=params)
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(method, path, str(exc), url=self.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError(method, path, str(exc), url=self.base_url) from exc
        return _decode_response(response, method, path, base_url=self.base_url)

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> "AsyncMemoryClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()
