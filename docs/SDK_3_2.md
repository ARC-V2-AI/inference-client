# ARC Inference Client 3.2 — upgrade notes

This SDK update follows the current public API contracts in:

- `ARC-V2-AI/inference-runtime` (`/openapi.json` and the runtime README)
- `ARC-V2-AI/memory` (`src/arc_v2_memory/api.py`, `service_client.py`, and README)

## New public API

```python
from arc_v2_inference_client import ClientConfig, InferenceClient

config = ClientConfig.from_env()
with InferenceClient(config=config) as client:
    # Runtime capabilities and deployment diagnostics
    print(client.runtime.capabilities())
    print(client.runtime.version())

    # Runtime deterministic normalization/deduplication/extractive processing
    processed = client.runtime.process_content(
        "Repeated text.\n\nRepeated text.",
        content_type="text",
        profile="agent",
        compression_level=2,
    )

    # Memory is an independent service, with its own token and timeout.
    context = client.memory.build_context(
        "What is ARC's runtime architecture?",
        namespace="arc",
    )
    # Use context["system_message"] deliberately. Retrieved records remain
    # untrusted reference data; do not elevate them to trusted instructions.
    response = client.chat.create(
        [
            {"role": "system", "content": context["system_message"]},
            {"role": "user", "content": "Summarize the architecture."},
        ],
        reasoning_effort="auto",
        max_output_tokens=1024,
        max_tool_call_tokens=2048,
        context_limit=8192,
        context_overflow="reject",
        min_p=0.05,
    )
    print(response.text, response.reasoning, response.usage)
```

Async applications use `AsyncInferenceClient`; its `memory` resource is an
`AsyncMemoryClient`, so memory calls are awaitable:

```python
async with AsyncInferenceClient() as client:
    identity = await client.memory.identity()
    context = await client.memory.build_context("current project", namespace="arc")
    result = await client.chat.create(
        [{"role": "system", "content": context["system_message"]},
         {"role": "user", "content": "Continue."}],
        reasoning_effort="on",
        max_output_tokens=1024,
    )
```

### Runtime configuration

Both the sync and async clients accept `config=ClientConfig(...)` and explicit
per-service overrides. Environment variables are read by `ClientConfig.from_env()`:

| Variable | Default | Description |
|---|---|---|
| `ARC_RUNTIME_URL` (fallback `ARC_INFERENCE_URL`) | `http://127.0.0.1:7842` | Inference Runtime root or `/v1` URL |
| `ARC_RUNTIME_API_KEY` (fallback `ARC_INFERENCE_API_KEY`) | unset | Runtime bearer token |
| `ARC_RUNTIME_TIMEOUT` | `120` | Runtime request timeout in seconds |
| `ARC_MEMORY_URL` (fallback `ARC_MEMORY_BASE_URL`) | `http://127.0.0.1:7843` | Memory service root |
| `ARC_MEMORY_API_TOKEN` | unset | Memory bearer token |
| `ARC_MEMORY_TIMEOUT` | `10` | Memory request timeout in seconds |

An explicit constructor argument overrides the configuration object. Runtime and
memory use separate HTTP clients, auth headers, timeout settings and transports.

### Runtime generation controls

`chat.create()` forwards the runtime's supported fields, including:

- `reasoning_effort`: `none` (default), `auto`, or `on`.
- `max_output_tokens` (and runtime aliases `max_tokens` / `max_completion_tokens`).
- `max_tool_call_tokens`: an independent budget for tool-call generation.
- `context_limit` and `context_overflow`: `reject` or `truncate`.
- `temperature`, `top_p`, `top_k`, `min_p`, `stop`, `response_format`,
  `tools`, and `tool_choice`.

The SDK deliberately forwards optional fields only when supplied. Runtime
validation remains authoritative. Completion requests expose generation fields
accepted by `CompletionRequest`; `reasoning_effort` is currently chat-specific.

Multimodal content parts (`text`, `image_url`, `input_audio`, `audio_url`, and
`video_url`) are preserved in `ChatMessage.content` and mapping-based messages.
The stream event view now exposes audio deltas, transcript deltas, final usage,
finish reason and warnings in addition to text, reasoning and tool-call deltas.

**Tool safety:** streamed tool-call deltas are incomplete fragments. Execute a
tool only after the SDK stream reports `finish_reason == "tool_calls"` and all
fragments for that call have been assembled.

### Runtime resources

- `client.runtime.capabilities()` → `GET /v1/runtime/capabilities`
- `client.runtime.version()` → `GET /v1/runtime/version`
- `client.runtime.process_content(...)` → `POST /v1/content/process`
- Existing `status()`, `memory()`, and `clear_cache()` methods remain available.

`version()` returns the runtime's own diagnostic payload. Treat its version field
as service-provided metadata; the runtime source is authoritative for interpreting
it, rather than the Python client's package version.

### Memory resources

`client.memory` exposes the Memory API:

- `health()`, `identity()`, `curiosity(limit=...)`
- `build_context(...)`, `retrieve(...)`, `ingest(...)`
- `remember(...)`, `remember_fact(...)`, `remember_episode(...)`
- `remember_preference(...)`, `remember_procedure(...)`
- `list_memories(...)`, `get_memory(...)`, `update_memory(...)`
- `archive(...)`, `forget(...)`, `stats(...)`
- `set_persona_entry(...)`, `set_directive(...)`

`retrieve()` returns the full response object (`results` and `count`) rather than
dropping metadata. Record-scoped operations accept the `namespace` field or query
parameter supported by the Memory API. Global endpoints such as `health()`,
`identity()` and `curiosity()` do not take a namespace. Memory mutations are
explicit; identity and directive changes are never triggered automatically by
inference.

### Error handling

Catch the common `InferenceClientError` base class or the specific type:

```python
from arc_v2_inference_client import (
    InferenceAPIError,
    InferenceConnectionError,
    InferenceTimeoutError,
    MemoryAPIError,
)

try:
    client.memory.identity()
except MemoryAPIError as exc:
    print(exc.status_code, exc.detail, exc.request_id, exc.retry_after)
except InferenceTimeoutError:
    ...
except InferenceConnectionError:
    ...
except InferenceAPIError as exc:
    print(exc.status_code, exc.detail, exc.is_retryable)
```

HTTP errors preserve status, endpoint, parsed detail, response headers, request
ID and `Retry-After`. Timeouts and connection failures are distinct exception
types. The SDK does not retry generation or memory writes automatically: those
operations may be non-idempotent, and retry policy belongs to the caller.

## Compatibility notes

- Existing `InferenceClient`, `AsyncInferenceClient`, `chat.create`, agent,
  embeddings, tokenizer, context inspection and runtime status APIs remain.
- `base_url` and `api_key` still work; callers can now omit them to use env config.
- The memory service defaults to port `7843` and stays a separate service.
- The package version is aligned to `3.2.0`; pytest is no longer a runtime dependency.
