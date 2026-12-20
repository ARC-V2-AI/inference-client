"""Structured errors raised by ARC inference and memory clients."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class InferenceClientError(RuntimeError):
    """Base class for client-side, transport, protocol and API failures."""


class InferenceAPIError(InferenceClientError):
    """An HTTP error returned by an ARC service."""

    def __init__(
        self,
        status_code: int,
        method: str,
        path: str,
        detail: Any,
        *,
        url: str | None = None,
        request_id: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        self.status_code = int(status_code)
        self.method = method.upper()
        self.path = path
        self.detail = detail
        self.url = url
        self.request_id = request_id
        self.headers = dict(headers or {})
        self.error_code = (
            detail.get("code") or detail.get("type")
            if isinstance(detail, Mapping)
            else None
        )
        self.retry_after = self.headers.get("retry-after")
        self.is_retryable = self.status_code in {408, 425, 429, 500, 502, 503, 504}
        location = f" ({url})" if url else ""
        request = f" [request_id={request_id}]" if request_id else ""
        super().__init__(
            f"{self.method} {path} returned HTTP {self.status_code}{location}: "
            f"{detail}{request}"
        )


class MemoryAPIError(InferenceAPIError):
    """An HTTP error returned by the ARC Memory service."""


class InferenceTransportError(InferenceClientError):
    """A network failure while communicating with an ARC service."""

    def __init__(self, method: str, path: str, message: str, *, url: str | None = None):
        self.method = method.upper()
        self.path = path
        self.url = url
        location = f" ({url})" if url else ""
        super().__init__(f"{self.method} {path} failed{location}: {message}")


class InferenceTimeoutError(InferenceTransportError, TimeoutError):
    """An ARC request exceeded its configured timeout."""


class InferenceConnectionError(InferenceTransportError):
    """The ARC service could not be reached."""


class InferenceProtocolError(InferenceClientError):
    """A service returned a response that violated the expected protocol."""


class AgentLoopError(InferenceClientError):
    """Raised when the agent exceeds its configured tool-call iteration limit."""


class ToolExecutionError(InferenceClientError):
    """Raised when a local tool cannot be executed or its arguments are invalid."""
