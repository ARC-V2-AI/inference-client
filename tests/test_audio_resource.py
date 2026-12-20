from __future__ import annotations

import asyncio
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
