from __future__ import annotations

import asyncio
import base64
import json

import httpx
import pytest

from arc_v2_inference_client import AsyncInferenceClient, InferenceClient


def test_sync_audio_synthesize_returns_audio_and_provider_metadata():
    requests = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={
                "content-type": "audio/wav",
                "X-ARC-Sample-Rate": "22050",
                "X-ARC-Speech-Provider": "piper",
                "X-ARC-Speech-Voice": "piper_de_DE-test",
            },
            content=b"RIFF-test-audio",
        )

    with InferenceClient(
        "http://localhost:7842",
        transport=httpx.MockTransport(handler),
    ) as client:
        result = client.audio.synthesize(
            "Hallo ARC",
            language="de",
            voice="piper_de_DE-test",
        )

    assert result.audio == b"RIFF-test-audio"
    assert result.sample_rate == 22_050
    assert result.provider == "piper"
    assert result.voice == "piper_de_DE-test"
    assert requests[0].url.path.endswith("/audio/speech")
    payload = json.loads(requests[0].content)
    assert payload == {
        "input": "Hallo ARC",
        "language": "de",
        "voice": "piper_de_DE-test",
        "response_format": "wav",
    }


def test_sync_audio_synthesize_rejects_empty_text():
    with InferenceClient("http://localhost:7842", transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
        with pytest.raises(ValueError):
            client.audio.synthesize("   ")


def test_async_audio_synthesize_returns_audio():
    async def run() -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "audio/wav", "X-ARC-Sample-Rate": "24000"},
                content=b"RIFF-async-audio",
            )

        async with AsyncInferenceClient(
            "http://localhost:7842",
            transport=httpx.MockTransport(handler),
        ) as client:
            result = await client.audio.synthesize(
                "Hello ARC",
                language="en",
            )

        assert result.audio == b"RIFF-async-audio"
        assert result.sample_rate == 24_000

    asyncio.run(run())


def _audio_packet() -> dict:
    return {
        "type": "audio_chunk",
        "sequence": 0,
        "sample_rate": 22_050,
        "provider": "piper",
        "voice": "piper_de_DE-test",
        "text": "Hallo ARC.",
        "audio": base64.b64encode(b"\\x00\\x00\\x01\\x00").decode("ascii"),
        "format": "pcm_s16le_mono",
    }


def test_sync_audio_stream_yields_aligned_pcm_chunks():
    packet = _audio_packet()
    body = json.dumps(packet) + "\\n"

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        assert payload["stream"] is True
        assert payload["response_format"] == "pcm"
        return httpx.Response(
            200,
            headers={"content-type": "application/x-ndjson"},
            content=body.encode("utf-8"),
        )

    with InferenceClient(
        "http://localhost:7842",
        transport=httpx.MockTransport(handler),
    ) as client:
        chunks = list(client.audio.stream("Hallo ARC", language="de"))

    assert len(chunks) == 1
    assert chunks[0].audio == b"\\x00\\x00\\x01\\x00"
    assert chunks[0].sample_rate == 22_050
    assert chunks[0].text == "Hallo ARC."
    assert chunks[0].sequence == 0
    assert chunks[0].duration_s > 0


def test_sync_audio_stream_surfaces_mid_stream_error():
    body = json.dumps({"type": "error", "error": "RuntimeError", "message": "failed"}) + "\\n"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body.encode("utf-8"))

    with InferenceClient(
        "http://localhost:7842",
        transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(RuntimeError, match="TTS stream failed"):
            list(client.audio.stream("Hello ARC", language="en"))


def test_async_audio_stream_yields_chunks():
    async def run() -> None:
        packet = _audio_packet()
        body = json.dumps(packet) + "\\n"

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=body.encode("utf-8"))

        async with AsyncInferenceClient(
            "http://localhost:7842",
            transport=httpx.MockTransport(handler),
        ) as client:
            chunks = [chunk async for chunk in client.audio.stream("Hallo ARC", language="de")]

        assert len(chunks) == 1
        assert chunks[0].provider == "piper"
        assert chunks[0].sample_rate == 22_050

    asyncio.run(run())
