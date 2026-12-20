from __future__ import annotations

import json

import httpx
import pytest

from arc_v2_inference_client import (
    ClientConfig,
    InferenceClient,
    InferenceConnectionError,
    InferenceTimeoutError,
    MemoryAPIError,
)
from arc_v2_inference_client.types import ChatMessage, StreamEvent


def test_client_config_from_env():
    config = ClientConfig.from_env({
        "ARC_RUNTIME_URL": "http://runtime:7842",
        "ARC_RUNTIME_API_KEY": "runtime-secret",
        "ARC_RUNTIME_TIMEOUT": "45",
        "ARC_MEMORY_URL": "http://memory:7843",
        "ARC_MEMORY_API_TOKEN": "memory-secret",
        "ARC_MEMORY_TIMEOUT": "7",
    })
    assert config.runtime_url == "http://runtime:7842"
    assert config.runtime_api_key == "runtime-secret"
    assert config.runtime_timeout == 45
    assert config.memory_url == "http://memory:7843"
    assert config.memory_api_token == "memory-secret"
    assert config.memory_timeout == 7


def test_chat_message_preserves_multimodal_and_audio_fields():
    message = ChatMessage(
        "user",
        content=[
            {"type": "text", "text": "Describe"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
        ],
        audio={"id": "audio"},
        audio_transcript="hello",
    )
    data = message.to_dict()
    assert data["content"][1]["type"] == "image_url"
    assert data["audio"] == {"id": "audio"}
    assert data["audio_transcript"] == "hello"


def test_stream_event_carries_reasoning_audio_usage_and_finish():
    chunk = {
        "choices": [{
            "delta": {
                "reasoning_content": "thinking",
                "audio": {"data": "abc"},
                "audio_transcript": "spoken",
            },
            "finish_reason": "stop",
            "warning": "sample warning",
        }],
        "usage": {"prompt_tokens": 2, "completion_tokens": 3},
    }
    event = StreamEvent.from_chunk(chunk)
    assert event.reasoning == "thinking"
    assert event.audio == {"data": "abc"}
    assert event.audio_transcript == "spoken"
    assert event.finish_reason == "stop"
    assert event.usage["completion_tokens"] == 3
    assert event.is_final


def test_memory_client_auth_context_and_runtime_endpoints():
    seen = []

    def memory_handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        assert request.headers["Authorization"] == "Bearer mem-token"
        return httpx.Response(200, json={
            "system_message": "identity + retrieved memories",
            "memories": [{"content": "reference data"}],
        })

    def runtime_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/runtime/capabilities"):
            return httpx.Response(200, json={"modalities": {"input": ["text", "image"]}})
        if request.url.path.endswith("/runtime/version"):
            return httpx.Response(200, json={"module": "arc_v2_inference_runtime.api"})
        if request.url.path.endswith("/content/process"):
            payload = json.loads(request.content)
            return httpx.Response(200, json={"content": payload["content"], "warnings": []})
        return httpx.Response(200, json={})

    with InferenceClient(
        transport=httpx.MockTransport(runtime_handler),
        memory_api_token="mem-token",
        memory_transport=httpx.MockTransport(memory_handler),
    ) as client:
        context = client.memory.build_context("query", namespace="arc")
        assert context["system_message"].startswith("identity")
        assert json.loads(seen[0].content)["namespace"] == "arc"
        assert client.runtime.capabilities()["modalities"]["input"] == ["text", "image"]
        assert "module" in client.runtime.version()
        assert client.runtime.process_content("abc")["content"] == "abc"


def test_memory_http_error_preserves_detail_and_request_id():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            401,
            json={"detail": "Invalid or missing bearer token."},
            headers={"x-request-id": "req-123"},
        )

    with InferenceClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
        memory_transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(MemoryAPIError) as error:
            client.memory.identity()
    assert error.value.status_code == 401
    assert error.value.request_id == "req-123"
    assert "bearer token" in str(error.value.detail)


def test_runtime_transport_errors_are_specific():
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("connection timed out", request=request)

    with InferenceClient(
        transport=httpx.MockTransport(timeout_handler),
        memory_transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
    ) as client:
        with pytest.raises(InferenceTimeoutError):
            client.runtime.status()


def test_memory_connection_error_is_specific():
    def broken_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with InferenceClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
        memory_transport=httpx.MockTransport(broken_handler),
    ) as client:
        with pytest.raises(InferenceConnectionError):
            client.memory.health()



@pytest.mark.asyncio
async def test_async_memory_resource_is_awaitable_and_authenticated():
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"status": "ok", "service": "memory"})

    from arc_v2_inference_client import AsyncInferenceClient

    async with AsyncInferenceClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
        memory_api_token="async-token",
        memory_transport=httpx.MockTransport(handler),
    ) as client:
        result = await client.memory.health()

    assert result["service"] == "memory"
    assert seen[0].headers["Authorization"] == "Bearer async-token"


@pytest.mark.asyncio
async def test_async_memory_timeout_is_translated():
    async def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    from arc_v2_inference_client import AsyncInferenceClient

    async with AsyncInferenceClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})),
        memory_transport=httpx.MockTransport(handler),
    ) as client:
        with pytest.raises(InferenceTimeoutError):
            await client.memory.identity()
