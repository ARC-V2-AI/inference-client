<div align="center">

# ARC V2 Inference Client

**Python client and local agent SDK for the ARC V2 inference runtime.**

</div>

The client provides stateless chat/completion requests, streaming, token/context inspection, runtime resource controls, embeddings, local speech synthesis, sync/async Agents, persistent local sessions, task Notes, automatic file ingestion, validated Python tool orchestration and Runtime lifecycle events. The Client owns the durable Agent transcript; Runtime contexts are optional inference accelerators and ARC Memory remains a separate service.

## Contents

- [Optional TypeScript RPC bridge](docs/RPC_BRIDGE.md)
- [Install](#install)
- [Quick start](#quick-start)
- [Token and context control](#token-and-context-control)
- [Agents, Notes and Memory](#agents-notes-and-memory)
- [Persistent sessions](#persistent-sessions)
- [Files and Python tool programs](#files-and-python-tool-programs)
- [OS sandbox and process management](#os-sandbox-and-process-management)
- [Runtime contexts and events](#runtime-contexts-and-events)
- [Streaming](#streaming)
- [Embeddings](#embeddings)
- [Speech synthesis](#speech-synthesis)
- [Configuration](#configuration)
- [API surface](#api-surface)
- [Documentation](#documentation)
- [Design boundaries](#design-boundaries)
- [Optional TypeScript RPC bridge](#optional-typescript-rpc-bridge)

## Install

```bash
uv add git+https://github.com/ARC-V2-AI/inference-client.git
```

## Quick start

```python
from arc_v2_inference_client import InferenceClient

with InferenceClient("http://127.0.0.1:7842") as client:
    response = client.chat.create(
        [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "Explain ARC V2 in one sentence."},
        ],
        stream=False,
        max_output_tokens=256,
        context_limit=4096,
        context_overflow="reject",
    )
    print(response.text)
    print(response.usage)
```

Pass either the server root (`http://127.0.0.1:7842`) or `/v1` API root. The client normalizes both forms.

## Token and context control

```python
with InferenceClient() as client:
    tokens = client.tokenize("How many tokens is this?")
    print(tokens.total_tokens)

    context = client.chat.context(
        [{"role": "user", "content": "Can this prompt fit?"}],
        max_output_tokens=512,
        context_limit=4096,
        context_overflow="reject",
    )
    print(context.prompt_tokens, context.fits, context.remaining_tokens)
```

The server renders messages using the loaded model's native chat template and counts them with its tokenizer. `context_limit` can restrict one request below the server's configured window. `context_overflow` accepts `"reject"` or `"truncate"` (oldest complete user turns are removed only in truncate mode).

Responses expose token usage:

```python
print(response.usage)
# {"prompt_tokens": ..., "completion_tokens": ..., "total_tokens": ...}
```

## Agents, Notes and Memory

```python
from arc_v2_inference_client import InferenceClient, tool

@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b

with InferenceClient() as client:
    agent = client.agent(
        instructions="Use tools when helpful. Be concise.",
        tools=[add],
        memory=True,  # optional separate ARC Memory integration
    )
    result = agent.run("What is 12 + 30?")
    print(result.text)

    # Task Notes are temporary Agent state, not long-term Memory.
    note = agent.notes.add("Keep the API backward compatible", tags=["constraint"])
    print(agent.notes.search("API"))
```

Sync and async Agents reuse the existing `Tool`/`@tool` registry. Notes are
available through a built-in model-facing `notes` tool and a deterministic
reminder; note content is not injected wholesale each turn. `memory=True`
enables a single `memory` action tool and bounded retrieval from the independent
ARC Memory service. Retrieved records are reference data, not privileged
instructions. Memory integration fails soft when the service is offline.

`export_state()` / `restore_state()` now include a versioned Agent state with
messages, Notes, summary, task state, tool audit events and asset references.

## Persistent sessions

```python
with InferenceClient() as client:
    agent = client.agent(instructions="You are a project assistant.")
    agent.run("Start a project plan.")
    saved = agent.save(title="Project plan")

    resumed = client.agent(instructions="You are a project assistant.")
    resumed.open_session(saved.id)
    print(resumed.run("Continue the plan.").text)
```

The default local SQLite store is `~/.arc/sessions.sqlite3`. Set
`ARC_SESSION_DB_PATH` to change it. Session transcripts remain recoverable
without a Runtime KV snapshot or across model/runtime upgrades. See
[Session API](docs/SESSIONS.md).

## Files and Python tool programs

```python
with InferenceClient() as client:
    document = client.files.read("report.pdf")
    print(document.detected_kind, document.text, document.warnings)

    agent = client.agent(tools=[add])
    result = agent.run_python("Use the registered tools and calculate the result.")
    print(result.execution.result, result.answer.text)
```

The file API detects format and routes documents to Runtime content processing
and media to existing Runtime multimodal adapters. Files are bounded by
`ARC_FILE_MAX_BYTES` (20 MiB maximum); the Runtime currently accepts JSON
content payloads rather than streamed uploads. Python orchestration is opt-in:
Runtime validates the complete program, then a restricted Client AST interpreter
executes only explicitly registered tools. It never uses Python `exec` or
`eval`. See [Files and Tool Programs](docs/FILES_AND_TOOL_PROGRAMS.md).

## OS sandbox and process management

On Linux, the SDK exposes a per-workspace OS sandbox backed by bubblewrap
(`bwrap`) and `prlimit`. It mounts the project workspace read/write, exposes
the system runtime read-only, isolates user/PID/IPC/UTS/network namespaces,
drops capabilities, and applies CPU, address-space, file-size, process-count,
open-file, wall-time and output limits. Network access is disabled.

```python
with InferenceClient() as client:
    with client.sandbox("./workspace") as sandbox:
        result = sandbox.run(["/usr/bin/python3", "-m", "compileall", "."], timeout_s=30)
        if not result.ok:
            raise RuntimeError(result.stderr or result.stdout)

        server = sandbox.start_process(
            [".venv/bin/python", "-m", "http.server", "8000"]
        )
        print(sandbox.process_status(server.process_id))
        print(sandbox.process_output(server.process_id))
        sandbox.stop_process(server.process_id)
```

The sandbox fails closed: if `bwrap` or `prlimit` is missing, or namespace
creation is denied by the host, it raises `SandboxUnavailableError` instead
of executing the command directly on the host. This first backend is Linux-only
and network-disabled; network-enabled dependency installation requires a
separate container backend and is not silently allowed by this implementation.
The sandbox is an OS isolation boundary, not a substitute for reviewing code
before executing it.

## Runtime contexts and events

```python
with InferenceClient() as client:
    agent = client.agent(instructions="You are concise.")
    context = agent.create_runtime_context()
    result = agent.run("Hello")
    context.suspend()
    context.resume()

    # A separate ARC progress stream; chat SSE remains OpenAI-compatible.
    for event in client.events.stream(agent.last_request_id):
        print(event.type, event.stage, event.status)
```

Runtime contexts retain text-only prompt/KV state in bounded process RAM; they
are not durable sessions and do not survive Runtime restart. The full transcript
remains in the Client SessionStore. Runtime progress is delivered separately
from standard OpenAI-compatible responses and streams. See
[Contexts and Events](docs/CONTEXTS_AND_EVENTS.md).

## Streaming

```python
for event in client.chat.create(
    [{"role": "user", "content": "Explain tool calling."}],
    stream=True,
):
    if event.type == "text":
        print(event.text, end="", flush=True)
```

The stream exposes text, reasoning fragments, tool-call deltas, finish information and the raw event payload. Final usage is included in the final event's raw data.

## Embeddings

```python
embeddings = client.embeddings.create(
    ["Passage to index", "Another passage"],
    input_type="document",
)

query_embedding = client.embeddings.create(
    "Find passages about local inference",
    input_type="query",
    instruction="Retrieve documents relevant to the user's question.",
)
```

The runtime returns HTTP 503 when a dedicated embedding model is not configured and fallback is disabled.

## Speech synthesis

The Runtime can synthesize local WAV audio through Moonshine Voice. The SDK
returns the audio bytes together with provider metadata; it does not play audio
automatically, so applications can route it to their own playback device.

```python
with InferenceClient() as client:
    speech = client.audio.synthesize(
        "Hallo! This is ARC speaking.",
        language="de",
    )
    print(speech.provider, speech.voice, speech.sample_rate)
    with open("arc-response.wav", "wb") as file:
        file.write(speech.audio)
```

The async client exposes the same API with `await client.audio.synthesize(...)`.
Use `client.audio.stream(...)` (or `async for` on the async client) to consume
JSONL audio chunks. Each `AudioChunk` contains PCM16 bytes, sample rate, provider,
voice, sequence number and the text associated with the chunk. The SDK does not
play audio automatically; applications control buffering and playback.

Use `client.audio.providers()` to inspect STT/TTS providers, available
languages and loaded voice state. Language is selected per request; the SDK
can segment mixed German/English responses and synthesize the segments in order.

## Runtime resource inspection

```python
with InferenceClient() as client:
    print(client.runtime.capabilities())
    print(client.runtime.status())
    print(client.runtime.memory())
```

`clear_cache()` is a global administrative operation and may invalidate
Runtime context snapshots. It is not a context-switching API.

## Async usage

```python
from arc_v2_inference_client import AsyncInferenceClient

async with AsyncInferenceClient() as client:
    agent = client.agent(instructions="You are concise.")
    result = await agent.run("Hello")
    saved = await agent.save(title="Conversation")
    await agent.open_session(saved.id)
    file_result = await client.files.read("report.pdf")
    print(result.text, file_result.text)
```

Async sessions, file processing, Memory methods, Runtime context resources,
events and Python orchestration have awaitable equivalents. Async Agents
support regular synchronous tools and `async def` tools.

## Configuration

| Variable | Type | Default | Purpose |
|---|---|---|---|
| `ARC_RUNTIME_URL` (fallback `ARC_INFERENCE_URL`) | URL string | `http://127.0.0.1:7842` | Runtime API URL |
| `ARC_RUNTIME_API_KEY` (fallback `ARC_INFERENCE_API_KEY`) | string | unset | Runtime bearer token |
| `ARC_RUNTIME_TIMEOUT` | positive float | `120` seconds | Runtime HTTP timeout |
| `ARC_MEMORY_URL` (fallback `ARC_MEMORY_BASE_URL`) | URL string | `http://127.0.0.1:7843` | Separate Memory service |
| `ARC_MEMORY_API_TOKEN` | string | unset | Memory bearer token |
| `ARC_MEMORY_TIMEOUT` | positive float | `10` seconds | Memory HTTP timeout |
| `ARC_SESSION_DB_PATH` | path | `~/.arc/sessions.sqlite3` | Local SQLite session store |
| `ARC_FILE_MAX_BYTES` | integer | `20971520` | File API limit (maximum 20 MiB) |

Explicit constructor arguments override `ClientConfig.from_env()`. The SDK does
not load `.env` files automatically.

## API surface

| Client method | Runtime route / storage | Purpose |
|---|---|---|
| `client.chat.create(...)` | `POST /v1/chat/completions` | Stateless chat and streaming |
| `client.completions.create(...)` | `POST /v1/completions` | Text completion |
| `client.embeddings.create(...)` | `POST /v1/embeddings` | Embeddings |
| `client.audio.synthesize(...)` | `POST /v1/audio/speech` | Local TTS WAV bytes and provider metadata |
| `client.audio.stream(...)` | `POST /v1/audio/speech` | Stream JSONL PCM audio chunks with text alignment |
| `client.audio.providers()` | `GET /v1/runtime/audio/providers` | STT/TTS provider status |
| `client.files.read(path)` | `POST /v1/content/process` or multimodal chat | Automatic file ingestion |
| `client.sandbox(workspace)` | Linux bubblewrap + prlimit | Isolated command and process execution |
| `client.sessions.*` | Local SQLite | Durable transcript sessions |
| `client.contexts.create(...)` | `POST /v1/runtime/contexts` | Retained Runtime context |
| `client.events.stream(request_id)` | `GET /v1/runtime/events` | ARC lifecycle progress |
| `client.tokenize(...)` | `POST /v1/tokenize` | Token counts and IDs |
| `client.chat.context(...)` | `POST /v1/context/inspect` | Rendered prompt budget |
| `client.runtime.capabilities()` | `GET /v1/runtime/capabilities` | Backend/media capability inspection |
| `client.runtime.status()` | `GET /v1/runtime/status` | Runtime and queue state |
| `client.runtime.memory()` | `GET /v1/runtime/memory` | Process and GPU memory snapshot |

## Documentation

- [Agent API](docs/AGENT_API.md)
- [Sessions](docs/SESSIONS.md)
- [Files and Python Tool Programs](docs/FILES_AND_TOOL_PROGRAMS.md)
- [Runtime Contexts and Events](docs/CONTEXTS_AND_EVENTS.md)
- [SDK 3.3 upgrade notes](docs/SDK_3_3.md)

## Design boundaries

- Runtime: model lifecycle, native rendering/tokenization, content extraction, AST validation, retained text contexts and ARC progress events.
- Client/Agent: transcript/session persistence, Notes, tool execution, restricted Python orchestration, subagent lifecycle, compaction and file convenience APIs.
- ARC Memory: identity, protected directives, SQLite persistence, retrieval, embeddings and long-term knowledge.
- Runtime KV snapshots: bounded process-local acceleration only; never the sole transcript archive.

Keep the Runtime bound to localhost or behind an authenticated gateway. Runtime and Memory credentials are configured separately.

## Optional TypeScript RPC bridge

The SDK includes an optional JSON-RPC worker for local Bun/TypeScript applications.
Install the RPC extra and start the worker from your uv project:

```bash
uv add "arc-v2-inference-client[rpc]"
uv run arc-inference-rpc
```

The worker exposes the existing `AsyncAgent`, Notes, ARC Memory integration,
tool registry, sessions and Runtime inspection over JSON Lines on stdin/stdout.
The `rpc` extra is a dependency-free install marker; the console entry point ships
with the SDK. It does not start an HTTP server or add a runtime dependency.

See [Local JSON-RPC Bridge](docs/RPC_BRIDGE.md) for the protocol and method reference.

### Native Agent capabilities

The RPC worker also exposes SDK-owned Agent capabilities without requiring
TypeScript tool callbacks: workspace file operations, the Linux sandbox,
Python package management, Notes and ARC Memory. Capabilities are enabled or
disabled per Agent and can be changed while a stream is running; updates apply
at the next model/tool-selection boundary. Workspace tools require an explicit
workspace root and remain disabled by default.

See [Native Agent capabilities in the RPC guide](docs/RPC_BRIDGE.md#native-agent-capabilities)
for the capability groups, TypeScript API, workspace boundaries and sandbox
requirements.

