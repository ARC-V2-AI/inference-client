# ARC Inference Client 3.3 — upgrade notes

SDK 3.3 extends the existing Client/Agent API without replacing its Tool
registry, Memory HTTP client, OpenAI-compatible chat request shape or streaming
protocol.

## New high-level APIs

| API | Purpose |
|---|---|
| `client.files.read(path)` / `await client.files.read(path)` | Automatic local file processing |
| `client.sessions` | SQLite session persistence |
| `agent.save()` / `agent.open_session(id)` | Save and resume local Agent state |
| `agent.notes` and built-in `notes` tool | Task-scoped scratchpad |
| `agent.run_python(prompt)` | Opt-in validated Python tool orchestration |
| `agent.run_subagent(prompt, tools=[...])` | Sequential delegated task |
| `agent.create_runtime_context()` | Runtime retained-context acceleration |
| `client.events.stream(request_id)` | Separate ARC progress event channel |
| `client.contexts.create(...) ` | Low-level retained Runtime context handle |

Detailed sync/async examples are in `AGENT_API.md`, `SESSIONS.md`,
`FILES_AND_TOOL_PROGRAMS.md`, and `CONTEXTS_AND_EVENTS.md`.

## Configuration

`ClientConfig.from_env()` reads:

| Variable | Type | Default | Description |
|---|---|---|---|
| `ARC_RUNTIME_URL` (fallback `ARC_INFERENCE_URL`) | URL string | `http://127.0.0.1:7842` | Runtime root or `/v1` API URL |
| `ARC_RUNTIME_API_KEY` (fallback `ARC_INFERENCE_API_KEY`) | string | unset | Runtime bearer token |
| `ARC_RUNTIME_TIMEOUT` | positive float seconds | `120` | Runtime HTTP timeout |
| `ARC_MEMORY_URL` (fallback `ARC_MEMORY_BASE_URL`) | URL string | `http://127.0.0.1:7843` | Separate Memory service URL |
| `ARC_MEMORY_API_TOKEN` | string | unset | Memory bearer token |
| `ARC_MEMORY_TIMEOUT` | positive float seconds | `10` | Memory HTTP timeout |
| `ARC_SESSION_DB_PATH` | filesystem path | `~/.arc/sessions.sqlite3` | SQLite Agent session database |
| `ARC_FILE_MAX_BYTES` | positive integer, maximum 20 MiB | `20971520` | Maximum local file size accepted by the file API |

Explicit constructor arguments override `ClientConfig`. The SDK does not load
`.env` files automatically; use your application's environment loader when
needed.

## Dependencies and install

Runtime dependencies remain `httpx>=0.27` and `pydantic>=2.7`. New session,
Notes and interpreter features use the Python standard library. The `test`
extra installs pytest and pytest-asyncio:

```bash
pip install "arc-v2-inference-client[test]"
```

Document parsers such as pypdf, python-docx, python-pptx and openpyxl belong on
the Runtime host, not as mandatory Client dependencies. Their availability is
reported by Runtime's content processor capabilities.

## Compatibility and operational notes

- Existing `InferenceClient`, `AsyncInferenceClient`, `chat.create()`,
  embeddings, tokenizer, context inspection, `Tool` and `@tool` remain.
- Python orchestration is opt-in. Ordinary Function Tool Calling remains the
  default.
- Memory remains a separate service. The SDK does not embed Memory's SQLite DB,
  retrieval logic or identity mutation interfaces.
- Session transcript persistence is independent from Runtime KV snapshots.
  Runtime context IDs are optional, process-local acceleration handles.
- Retained Runtime contexts are text-only in the current Runtime API.
- File API requests are bounded to 20 MiB and currently use JSON payloads; the
  Runtime API does not expose streamed upload or content-asset references.
- OpenAI-compatible response bodies and SSE are unchanged. ARC progress events
  use a separate endpoint.
- Agent callbacks are asynchronous and bounded. Callback payloads redact user
  prompts, tool arguments and results. Full trace data can contain sensitive
  content and must be treated accordingly.

See the individual API documents for detailed failure behavior and examples.
