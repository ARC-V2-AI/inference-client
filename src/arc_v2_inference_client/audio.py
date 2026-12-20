from __future__ import annotations

from typing import Any

import httpx

from ._shared import response_json
from .errors import InferenceConnectionError, InferenceTimeoutError
from .types import AudioResult


class AudioResource:
    """Local audio synthesis and provider inspection."""

    def __init__(self, client: Any) -> None:
        self.client = client

    def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
        response_format: str = "wav",
    ) -> AudioResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        payload: dict[str, Any] = {"input": text, "response_format": response_format}
        if language is not None:
            payload["language"] = language
        if voice is not None:
            payload["voice"] = voice
        try:
            response = self.client._http.post(
                "audio/speech", json=payload, headers={"Accept": "audio/wav"}
            )
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError("POST", "audio/speech", str(exc), url=self.client.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError("POST", "audio/speech", str(exc), url=self.client.base_url) from exc
        if not response.is_success:
            response_json(response, "POST", "audio/speech")
        return AudioResult(
            audio=response.content,
            sample_rate=_int_header(response, "X-ARC-Sample-Rate"),
            provider=response.headers.get("X-ARC-Speech-Provider", "unknown"),
            voice=response.headers.get("X-ARC-Speech-Voice", ""),
            content_type=response.headers.get("content-type", "audio/wav"),
        )

    def providers(self) -> dict[str, Any]:
        return self.client.request("GET", "runtime/audio/providers")


class AsyncAudioResource:
    """Asynchronous local audio synthesis and provider inspection."""

    def __init__(self, client: Any) -> None:
        self.client = client

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
        response_format: str = "wav",
    ) -> AudioResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        payload: dict[str, Any] = {"input": text, "response_format": response_format}
        if language is not None:
            payload["language"] = language
        if voice is not None:
            payload["voice"] = voice
        try:
            response = await self.client._http.post(
                "audio/speech", json=payload, headers={"Accept": "audio/wav"}
            )
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError("POST", "audio/speech", str(exc), url=self.client.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError("POST", "audio/speech", str(exc), url=self.client.base_url) from exc
        if not response.is_success:
            response_json(response, "POST", "audio/speech")
        return AudioResult(
            audio=response.content,
            sample_rate=_int_header(response, "X-ARC-Sample-Rate"),
            provider=response.headers.get("X-ARC-Speech-Provider", "unknown"),
            voice=response.headers.get("X-ARC-Speech-Voice", ""),
            content_type=response.headers.get("content-type", "audio/wav"),
        )

    async def providers(self) -> dict[str, Any]:
        return await self.client.request("GET", "runtime/audio/providers")


def _int_header(response: httpx.Response, name: str) -> int | None:
    value = response.headers.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
