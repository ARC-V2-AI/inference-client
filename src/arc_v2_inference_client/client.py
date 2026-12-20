from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterable, Iterator, Mapping, Sequence
from typing import Any

import httpx

from ._shared import (
    chat_payload,
    parse_sse_data,
    response_json,
    stream_event,
    tokenize_response,
)
from .config import ClientConfig
from .errors import InferenceConnectionError, InferenceTimeoutError
from .memory import AsyncMemoryClient, MemoryClient
from .files import AsyncFileResource, FileResource
from .sessions import AsyncSessionStore, SessionStore
from .runtime_resources import (AsyncRuntimeContextResource, AsyncRuntimeEventResource, RuntimeContextResource, RuntimeEventResource)
from .types import (
    ChatContext,
    ChatResponse,
    EmbeddingResponse,
    ModelInfo,
    StreamEvent,
)

_DEFAULT_URL = "http://127.0.0.1:7842"
_DEFAULT_MEMORY_URL = "http://127.0.0.1:7843"


class InferenceClient:
    """Synchronous client for the ARC V2 inference-runtime HTTP API.

    `base_url` may be the server root (`http://127.0.0.1:7842`) or the
    versioned API root (`http://127.0.0.1:7842/v1`).
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        headers: Mapping[str, str] | None = None,
        verify: bool | str = True,
        transport: httpx.BaseTransport | None = None,
        config: ClientConfig | None = None,
        memory_base_url: str | None = None,
        memory_api_token: str | None = None,
        memory_timeout: float | httpx.Timeout | None = None,
        memory_headers: Mapping[str, str] | None = None,
        memory_transport: httpx.BaseTransport | None = None,
    ) -> None:
        from ._shared import normalize_base_url

        settings = config if config is not None else ClientConfig.from_env()
        base_url = base_url if base_url is not None else settings.runtime_url
        api_key = api_key if api_key is not None else settings.runtime_api_key
        timeout = timeout if timeout is not None else settings.runtime_timeout
        memory_base_url = (
            memory_base_url if memory_base_url is not None else settings.memory_url
        )
        memory_api_token = (
            memory_api_token if memory_api_token is not None else settings.memory_api_token
        )
        memory_timeout = (
            memory_timeout if memory_timeout is not None else settings.memory_timeout
        )

        request_headers = {"Accept": "application/json"}
        if api_key:
            request_headers["Authorization"] = f"Bearer {api_key}"
        if headers:
            request_headers.update(headers)
        self.base_url = normalize_base_url(base_url)
        self._http = httpx.Client(
            base_url=self.base_url,
            headers=request_headers,
            timeout=timeout,
            verify=verify,
            transport=transport,
        )
        self.chat = _ChatResource(self)
        self.completions = _CompletionResource(self)
        self.embeddings = _EmbeddingResource(self)
        self.models = _ModelsResource(self)
        self.model = _ModelResource(self)
        self.tokenizer = _TokenizerResource(self)
        self.context = _ContextResource(self)
        self.runtime = _RuntimeResource(self)
        self.memory = MemoryClient(
            memory_base_url or _DEFAULT_MEMORY_URL,
            api_token=memory_api_token,
            timeout=memory_timeout,
            headers=memory_headers,
            transport=memory_transport,
        )
        self.files = FileResource(self, max_bytes=settings.file_max_bytes)
        self.content = self.files
        self.sessions = SessionStore(settings.session_db_path)
        self.contexts = RuntimeContextResource(self)
        self.events = RuntimeEventResource(self)

    def request(self, method: str, path: str, *, json_body: Any = None, params: Mapping[str, Any] | None = None, headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        try:
            response = self._http.request(method, path.lstrip("/"), json=json_body, params=params, headers=headers)
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(method, path, str(exc), url=self.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError(method, path, str(exc), url=self.base_url) from exc
        return response_json(response, method.upper(), path)

    def _stream(self, path: str, payload: dict[str, Any], *, headers: Mapping[str, str] | None = None) -> Iterator[StreamEvent]:
        stream_headers = {"Accept": "text/event-stream", "Cache-Control": "no-cache"}
        if headers:
            stream_headers.update(headers)
        try:
            with self._http.stream(
                "POST",
                path.lstrip("/"),
                json=payload,
                headers=stream_headers,
            ) as response:
                if not response.is_success:
                    response.read()
                    response_json(response, "POST", path)
                data_lines: list[str] = []
                for raw_line in response.iter_lines():
                    line = raw_line.strip()
                    if not line:
                        if data_lines:
                            data = parse_sse_data("\n".join(data_lines))
                            data_lines.clear()
                            if data is None:
                                return
                            if data:
                                yield stream_event(data)
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                if data_lines:
                    data = parse_sse_data("\n".join(data_lines))
                    if data:
                        yield stream_event(data)
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError("POST", path, str(exc), url=self.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError("POST", path, str(exc), url=self.base_url) from exc

    def tokenize(
        self,
        input: str | Sequence[str],
        *,
        add_bos: bool = False,
        special: bool = True,
        include_tokens: bool = False,
    ):
        return self.tokenizer.tokenize(
            input, add_bos=add_bos, special=special, include_tokens=include_tokens
        )

    def agent(self, **kwargs: Any):
        from .agent import Agent
        return Agent(self, **kwargs)

    def python_tool_executor(self, tools: Iterable[Any], **limits: Any):
        from .python_tools import PythonToolExecutor
        from .tools import ensure_tool
        registry = {spec.name: spec for spec in (ensure_tool(item) for item in tools)}
        return PythonToolExecutor(self, registry, **limits)

    def sandbox(self, workspace: str, **options: Any):
        """Create a fail-closed OS sandbox rooted at a project workspace."""
        from .sandbox import Sandbox
        return Sandbox(workspace, **options)

    def close(self) -> None:
        self.memory.close()
        self._http.close()

    def __enter__(self) -> "InferenceClient":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


class AsyncInferenceClient:
    """Asynchronous client for the ARC V2 inference-runtime HTTP API."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        api_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        headers: Mapping[str, str] | None = None,
        verify: bool | str = True,
        transport: httpx.AsyncBaseTransport | None = None,
        config: ClientConfig | None = None,
        memory_base_url: str | None = None,
        memory_api_token: str | None = None,
        memory_timeout: float | httpx.Timeout | None = None,
        memory_headers: Mapping[str, str] | None = None,
        memory_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        from ._shared import normalize_base_url

        settings = config if config is not None else ClientConfig.from_env()
        base_url = base_url if base_url is not None else settings.runtime_url
        api_key = api_key if api_key is not None else settings.runtime_api_key
        timeout = timeout if timeout is not None else settings.runtime_timeout
        memory_base_url = (
            memory_base_url if memory_base_url is not None else settings.memory_url
        )
        memory_api_token = (
            memory_api_token if memory_api_token is not None else settings.memory_api_token
        )
        memory_timeout = (
            memory_timeout if memory_timeout is not None else settings.memory_timeout
        )

        request_headers = {"Accept": "application/json"}
        if api_key:
            request_headers["Authorization"] = f"Bearer {api_key}"
        if headers:
            request_headers.update(headers)
        self.base_url = normalize_base_url(base_url)
        self._http = httpx.AsyncClient(
            base_url=self.base_url,
            headers=request_headers,
            timeout=timeout,
            verify=verify,
            transport=transport,
        )
        self.chat = _AsyncChatResource(self)
        self.completions = _AsyncCompletionResource(self)
        self.embeddings = _AsyncEmbeddingResource(self)
        self.models = _AsyncModelsResource(self)
        self.model = _AsyncModelResource(self)
        self.tokenizer = _AsyncTokenizerResource(self)
        self.context = _AsyncContextResource(self)
        self.runtime = _AsyncRuntimeResource(self)
        self.memory = AsyncMemoryClient(
            memory_base_url or _DEFAULT_MEMORY_URL,
            api_token=memory_api_token,
            timeout=memory_timeout,
            headers=memory_headers,
            transport=memory_transport,
        )
        self.files = AsyncFileResource(self, max_bytes=settings.file_max_bytes)
        self.content = self.files
        self.sessions = AsyncSessionStore(settings.session_db_path)
        self.contexts = AsyncRuntimeContextResource(self)
        self.events = AsyncRuntimeEventResource(self)

    async def request(self, method: str, path: str, *, json_body: Any = None, params: Mapping[str, Any] | None = None, headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        try:
            response = await self._http.request(method, path.lstrip("/"), json=json_body, params=params, headers=headers)
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError(method, path, str(exc), url=self.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError(method, path, str(exc), url=self.base_url) from exc
        return response_json(response, method.upper(), path)

    async def _stream(self, path: str, payload: dict[str, Any], *, headers: Mapping[str, str] | None = None) -> AsyncIterator[StreamEvent]:
        stream_headers = {"Accept": "text/event-stream", "Cache-Control": "no-cache"}
        if headers:
            stream_headers.update(headers)
        try:
            async with self._http.stream(
                "POST",
                path.lstrip("/"),
                json=payload,
                headers=stream_headers,
            ) as response:
                if not response.is_success:
                    await response.aread()
                    response_json(response, "POST", path)
                data_lines: list[str] = []
                async for raw_line in response.aiter_lines():
                    line = raw_line.strip()
                    if not line:
                        if data_lines:
                            data = parse_sse_data("\n".join(data_lines))
                            data_lines.clear()
                            if data is None:
                                return
                            if data:
                                yield stream_event(data)
                        continue
                    if line.startswith(":"):
                        continue
                    if line.startswith("data:"):
                        data_lines.append(line[5:].lstrip())
                if data_lines:
                    data = parse_sse_data("\n".join(data_lines))
                    if data:
                        yield stream_event(data)
        except httpx.TimeoutException as exc:
            raise InferenceTimeoutError("POST", path, str(exc), url=self.base_url) from exc
        except httpx.RequestError as exc:
            raise InferenceConnectionError("POST", path, str(exc), url=self.base_url) from exc

    async def tokenize(
        self,
        input: str | Sequence[str],
        *,
        add_bos: bool = False,
        special: bool = True,
        include_tokens: bool = False,
    ):
        return await self.tokenizer.tokenize(
            input, add_bos=add_bos, special=special, include_tokens=include_tokens
        )

    def agent(self, **kwargs: Any):
        from .agent import AsyncAgent
        return AsyncAgent(self, **kwargs)

    def python_tool_executor(self, tools: Iterable[Any], **limits: Any):
        from .python_tools import PythonToolExecutor
        from .tools import ensure_tool
        registry = {spec.name: spec for spec in (ensure_tool(item) for item in tools)}
        return PythonToolExecutor(self, registry, **limits)

    def sandbox(self, workspace: str, **options: Any):
        """Create a fail-closed OS sandbox rooted at a project workspace."""
        from .sandbox import Sandbox
        return Sandbox(workspace, **options)

    async def aclose(self) -> None:
        await self.memory.aclose()
        await self._http.aclose()

    async def __aenter__(self) -> "AsyncInferenceClient":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()


class _ChatResource:
    def __init__(self, client: InferenceClient) -> None:
        self.client = client
        self.completions = self

    def create(self, messages: Iterable[Any], **kwargs: Any):
        headers: dict[str, str] = {}
        for argument, header in (
            ("_arc_request_id", "X-ARC-Request-ID"),
            ("_arc_client_id", "X-ARC-Client-ID"),
            ("_arc_session_id", "X-ARC-Session-ID"),
            ("_arc_context_id", "X-ARC-Context-ID"),
            ("_arc_parent_request_id", "X-ARC-Parent-Request-ID"),
        ):
            value = kwargs.pop(argument, None)
            if value:
                headers[header] = str(value)
        payload = chat_payload(list(messages), **kwargs)
        if payload["stream"]:
            return self.client._stream("chat/completions", payload, headers=headers)
        return ChatResponse(self.client.request("POST", "chat/completions", json_body=payload, headers=headers))

    def context(self, messages: Iterable[Any], **kwargs: Any) -> ChatContext:
        payload = chat_payload(list(messages), stream=kwargs.pop("stream", False), **kwargs)
        return self.client.context.check(payload=payload)


class _AsyncChatResource:
    def __init__(self, client: AsyncInferenceClient) -> None:
        self.client = client
        self.completions = self

    async def create(self, messages: Iterable[Any], **kwargs: Any):
        headers: dict[str, str] = {}
        for argument, header in (
            ("_arc_request_id", "X-ARC-Request-ID"),
            ("_arc_client_id", "X-ARC-Client-ID"),
            ("_arc_session_id", "X-ARC-Session-ID"),
            ("_arc_context_id", "X-ARC-Context-ID"),
            ("_arc_parent_request_id", "X-ARC-Parent-Request-ID"),
        ):
            value = kwargs.pop(argument, None)
            if value:
                headers[header] = str(value)
        payload = chat_payload(list(messages), **kwargs)
        if payload["stream"]:
            return self.client._stream("chat/completions", payload, headers=headers)
        return ChatResponse(await self.client.request("POST", "chat/completions", json_body=payload, headers=headers))

    async def context(self, messages: Iterable[Any], **kwargs: Any) -> ChatContext:
        payload = chat_payload(list(messages), stream=kwargs.pop("stream", False), **kwargs)
        return await self.client.context.check(payload=payload)


class _CompletionResource:
    def __init__(self, client: InferenceClient) -> None:
        self.client = client

    def create(self, prompt: str | Sequence[str], **kwargs: Any) -> dict[str, Any] | Iterator[StreamEvent]:
        payload = {"prompt": prompt}
        payload.update({key: value for key, value in kwargs.items() if value is not None})
        if payload.get("stream"):
            return self.client._stream("completions", payload)
        return self.client.request("POST", "completions", json_body=payload)


class _AsyncCompletionResource:
    def __init__(self, client: AsyncInferenceClient) -> None:
        self.client = client

    async def create(self, prompt: str | Sequence[str], **kwargs: Any):
        payload = {"prompt": prompt}
        payload.update({key: value for key, value in kwargs.items() if value is not None})
        if payload.get("stream"):
            return self.client._stream("completions", payload)
        return await self.client.request("POST", "completions", json_body=payload)


class _EmbeddingResource:
    def __init__(self, client: InferenceClient) -> None:
        self.client = client

    def create(self, input: str | Sequence[str], *, input_type: str = "document", instruction: str | None = None, **kwargs: Any) -> EmbeddingResponse:
        payload: dict[str, Any] = {"input": input, "input_type": input_type}
        if instruction is not None:
            payload["instruction"] = instruction
        payload.update({key: value for key, value in kwargs.items() if value is not None})
        return EmbeddingResponse(self.client.request("POST", "embeddings", json_body=payload))


class _AsyncEmbeddingResource:
    def __init__(self, client: AsyncInferenceClient) -> None:
        self.client = client

    async def create(self, input: str | Sequence[str], *, input_type: str = "document", instruction: str | None = None, **kwargs: Any) -> EmbeddingResponse:
        payload: dict[str, Any] = {"input": input, "input_type": input_type}
        if instruction is not None:
            payload["instruction"] = instruction
        payload.update({key: value for key, value in kwargs.items() if value is not None})
        return EmbeddingResponse(await self.client.request("POST", "embeddings", json_body=payload))


class _ModelResource:
    def __init__(self, client: InferenceClient) -> None:
        self.client = client

    def get(self) -> ModelInfo:
        return ModelInfo(self.client.request("GET", "model"))


class _AsyncModelResource:
    def __init__(self, client: AsyncInferenceClient) -> None:
        self.client = client

    async def get(self) -> ModelInfo:
        return ModelInfo(await self.client.request("GET", "model"))


class _ModelsResource:
    def __init__(self, client: InferenceClient) -> None:
        self.client = client

    def list(self) -> dict[str, Any]:
        return self.client.request("GET", "models")

    def current(self) -> ModelInfo:
        return self.client.model.get()


class _AsyncModelsResource:
    def __init__(self, client: AsyncInferenceClient) -> None:
        self.client = client

    async def list(self) -> dict[str, Any]:
        return await self.client.request("GET", "models")

    async def current(self) -> ModelInfo:
        return await self.client.model.get()


class _TokenizerResource:
    def __init__(self, client: InferenceClient) -> None:
        self.client = client

    def tokenize(self, input: str | Sequence[str], *, add_bos: bool = False, special: bool = True, include_tokens: bool = False):
        raw = self.client.request(
            "POST", "tokenize",
            json_body={"input": input, "add_bos": add_bos, "special": special, "include_tokens": include_tokens},
        )
        return tokenize_response(raw)


class _AsyncTokenizerResource:
    def __init__(self, client: AsyncInferenceClient) -> None:
        self.client = client

    async def tokenize(self, input: str | Sequence[str], *, add_bos: bool = False, special: bool = True, include_tokens: bool = False):
        raw = await self.client.request(
            "POST", "tokenize",
            json_body={"input": input, "add_bos": add_bos, "special": special, "include_tokens": include_tokens},
        )
        return tokenize_response(raw)


class _ContextResource:
    def __init__(self, client: InferenceClient) -> None:
        self.client = client

    def check(self, messages: Iterable[Any] | None = None, *, payload: dict[str, Any] | None = None, **kwargs: Any) -> ChatContext:
        if payload is None:
            if messages is None:
                raise TypeError("messages or payload is required")
            payload = chat_payload(list(messages), **kwargs)
        return ChatContext(self.client.request("POST", "context/inspect", json_body=payload))


class _AsyncContextResource:
    def __init__(self, client: AsyncInferenceClient) -> None:
        self.client = client

    async def check(self, messages: Iterable[Any] | None = None, *, payload: dict[str, Any] | None = None, **kwargs: Any) -> ChatContext:
        if payload is None:
            if messages is None:
                raise TypeError("messages or payload is required")
            payload = chat_payload(list(messages), **kwargs)
        return ChatContext(await self.client.request("POST", "context/inspect", json_body=payload))


class _RuntimeResource:
    """Runtime inspection and global cache controls (administrative scope)."""

    def __init__(self, client: InferenceClient) -> None:
        self.client = client

    def status(self) -> dict[str, Any]:
        return self.client.request("GET", "runtime/status")

    def capabilities(self) -> dict[str, Any]:
        return self.client.request("GET", "runtime/capabilities")

    def version(self) -> dict[str, Any]:
        return self.client.request("GET", "runtime/version")

    def process_content(
        self, content: str, *, content_type: str = "text",
        profile: str = "general", compression_level: int = 0,
        query: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "content": content, "content_type": content_type,
            "profile": profile, "compression_level": compression_level,
        }
        if query is not None:
            payload["query"] = query
        return self.client.request("POST", "content/process", json_body=payload)

    def memory(self) -> dict[str, Any]:
        return self.client.request("GET", "runtime/memory")

    def clear_cache(self) -> dict[str, Any]:
        return self.client.request("POST", "runtime/cache/clear")


class _AsyncRuntimeResource:
    """Asynchronous runtime inspection and global cache controls."""

    def __init__(self, client: AsyncInferenceClient) -> None:
        self.client = client

    async def status(self) -> dict[str, Any]:
        return await self.client.request("GET", "runtime/status")

    async def capabilities(self) -> dict[str, Any]:
        return await self.client.request("GET", "runtime/capabilities")

    async def version(self) -> dict[str, Any]:
        return await self.client.request("GET", "runtime/version")

    async def process_content(
        self, content: str, *, content_type: str = "text",
        profile: str = "general", compression_level: int = 0,
        query: str | None = None,
    ) -> dict[str, Any]:
        payload = {
            "content": content, "content_type": content_type,
            "profile": profile, "compression_level": compression_level,
        }
        if query is not None:
            payload["query"] = query
        return await self.client.request("POST", "content/process", json_body=payload)

    async def memory(self) -> dict[str, Any]:
        return await self.client.request("GET", "runtime/memory")

    async def clear_cache(self) -> dict[str, Any]:
        return await self.client.request("POST", "runtime/cache/clear")
