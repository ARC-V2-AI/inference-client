from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator, Iterator
from os import PathLike
from pathlib import Path
from typing import Any

import httpx

from ._shared import response_json
from .errors import InferenceConnectionError, InferenceTimeoutError
from .types import AudioChunk, AudioResult, AudioTranscriptionResult


def _read_audio_source(
    source: bytes | bytearray | memoryview | str | PathLike[str],
) -> tuple[bytes, str]:
    if isinstance(source, (bytes, bytearray, memoryview)):
        payload = bytes(source)
        filename = "audio.wav"
    elif isinstance(source, (str, PathLike)):
        path = Path(source).expanduser()
        if path.stat().st_size > 20 * 1024 * 1024:
            raise ValueError("audio payload exceeds the 20 MiB limit")
        payload = path.read_bytes()
        filename = path.name or "audio.wav"
    else:
        raise TypeError("audio must be bytes or a local filesystem path")
    if not payload:
        raise ValueError("audio payload must not be empty")
    if len(payload) > 20 * 1024 * 1024:
        raise ValueError("audio payload exceeds the 20 MiB limit")
    return payload, filename


def _transcription_result(value: Any) -> AudioTranscriptionResult:
    if not isinstance(value, dict):
        raise RuntimeError("Runtime returned an invalid audio transcription response")
    try:
        text = str(value["text"])
        language = str(value["language"])
        provider = str(value.get("provider", "moonshine"))
        sample_rate = int(value.get("sample_rate", 16_000))
        duration_s = float(value.get("duration_s", 0.0))
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Runtime returned incomplete audio transcription metadata") from exc
    if sample_rate <= 0 or duration_s < 0:
        raise RuntimeError("Runtime returned invalid audio transcription metadata")
    return AudioTranscriptionResult(
        text=text,
        language=language,
        provider=provider,
        sample_rate=sample_rate,
        duration_s=duration_s,
    )


class AudioResource:
    """Local audio transcription, synthesis and provider inspection."""

    def __init__(self, client: Any) -> None:
        self.client = client

    def transcribe(
        self,
        audio: bytes | bytearray | memoryview | str | PathLike[str],
        *,
        language: str | None = None,
        architecture: str | None = None,
    ) -> AudioTranscriptionResult:
        """Transcribe a local audio file or byte payload to plain text."""
        payload, filename = _read_audio_source(audio)
        request: dict[str, Any] = {
            "audio": base64.b64encode(payload).decode("ascii"),
            "filename": filename,
        }
        if language is not None:
            request["language"] = language
        if architecture is not None:
            request["architecture"] = architecture
        result = self.client.request("POST", "audio/transcriptions", json_body=request)
        return _transcription_result(result)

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

    def stream(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
    ) -> Iterator[AudioChunk]:
        """Stream TTS PCM chunks with text alignment and voice metadata."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        payload: dict[str, Any] = {
            "input": text,
            "language": language,
            "voice": voice,
            "response_format": "pcm",
            "stream": True,
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        try:
            with self.client._http.stream(
                "POST", "audio/speech", json=payload,
                headers={"Accept": "application/x-ndjson"},
            ) as response:
                if not response.is_success:
                    response.read()
                    response_json(response, "POST", "audio/speech")
                for line in response.iter_lines():
                    if not line:
                        continue
                    chunk = _parse_audio_chunk(line)
                    if chunk is not None:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError("POST", "audio/speech", str(exc), url=self.client.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError("POST", "audio/speech", str(exc), url=self.client.base_url) from exc

    def providers(self) -> dict[str, Any]:
        return self.client.request("GET", "runtime/audio/providers")


class AsyncAudioResource:
    """Asynchronous local audio transcription, synthesis and provider inspection."""

    def __init__(self, client: Any) -> None:
        self.client = client

    async def transcribe(
        self,
        audio: bytes | bytearray | memoryview | str | PathLike[str],
        *,
        language: str | None = None,
        filename: str | None = None,
    ) -> AudioTranscriptionResult:
        """Asynchronously transcribe a local audio file or byte payload."""
        payload, source_filename = await asyncio.to_thread(_read_audio_source, audio)
        filename = filename or source_filename
        request: dict[str, Any] = {
            "audio": base64.b64encode(payload).decode("ascii"),
            "filename": filename,
        }
        if language is not None:
            request["language"] = language
        result = await self.client.request("POST", "audio/transcriptions", json_body=request)
        return _transcription_result(result)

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

    async def stream(
        self,
        text: str,
        *,
        language: str | None = None,
        voice: str | None = None,
    ) -> AsyncIterator[AudioChunk]:
        """Asynchronously stream TTS PCM chunks with text alignment."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        payload: dict[str, Any] = {
            "input": text,
            "language": language,
            "voice": voice,
            "response_format": "pcm",
            "stream": True,
        }
        payload = {key: value for key, value in payload.items() if value is not None}
        try:
            async with self.client._http.stream(
                "POST", "audio/speech", json=payload,
                headers={"Accept": "application/x-ndjson"},
            ) as response:
                if not response.is_success:
                    await response.aread()
                    response_json(response, "POST", "audio/speech")
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    chunk = _parse_audio_chunk(line)
                    if chunk is not None:
                        yield chunk
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError("POST", "audio/speech", str(exc), url=self.client.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError("POST", "audio/speech", str(exc), url=self.client.base_url) from exc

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


def _parse_audio_chunk(line: str) -> AudioChunk | None:
    try:
        packet = json.loads(line)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Runtime returned malformed TTS stream JSON") from exc
    if not isinstance(packet, dict):
        raise RuntimeError("Runtime returned a non-object TTS stream packet")
    if packet.get("type") == "error":
        raise RuntimeError(
            f"TTS stream failed ({packet.get('error', 'error')}): {packet.get('message', 'unknown error')}"
        )
    if packet.get("type") != "audio_chunk":
        return None
    try:
        audio = base64.b64decode(packet["audio"], validate=True)
        sample_rate = int(packet["sample_rate"])
        sequence = int(packet["sequence"])
        provider = str(packet["provider"])
        voice = str(packet.get("voice", ""))
        text = str(packet.get("text", ""))
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("Runtime returned an incomplete TTS audio chunk") from exc
    if sample_rate <= 0 or sequence < 0 or not audio or len(audio) % 2:
        raise RuntimeError("Runtime returned invalid PCM audio metadata")
    return AudioChunk(
        audio=audio,
        sample_rate=sample_rate,
        provider=provider,
        voice=voice,
        text=text,
        sequence=sequence,
    )
