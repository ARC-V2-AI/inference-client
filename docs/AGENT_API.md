# Agent API — SDK 3.3

This guide describes the synchronous `Agent` and asynchronous `AsyncAgent`.
Both reuse the existing `Tool`, `@tool`, and Memory HTTP clients. The Agent
owns the local transcript and task state; Runtime owns model execution and
optional process-local KV snapshots; ARC Memory owns long-term persistence.

## Create an Agent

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
        max_iterations=8,
        max_output_tokens=512,
    )
    result = agent.run("What is 12 + 30?")
    print(result.text)
```

`AsyncInferenceClient.agent()` creates `AsyncAgent`; call `await agent.run(...)`.
The existing function-tool loop remains the default. Tool-call fragments from a
stream are not executed until a complete tool-call finish state has arrived.

### Explicit initialization and resume

Memory identity/directives are loaded lazily on the first turn. Applications
that restore a session at startup can explicitly initialize trusted identity
before showing the Agent as ready:

```python
agent = client.agent(instructions="You are ARC.", memory=True)
agent.initialize()
agent.open_session("session-id")
```

For async applications use `await agent.initialize()` and
`await agent.open_session(...)`. The SDK checks restored system state to avoid
injecting the same identity block twice.

## Notes

Notes are task-scoped scratchpad records in Agent state. They are not written to
ARC Memory and are not injected wholesale into every prompt. The built-in
`notes` tool is enabled by default.

```python
note = agent.notes.add("Do not change the public API", tags=["constraint"], priority=5)
matches = agent.notes.search("public API")
agent.notes.update(note.id, content="Keep public APIs backward compatible")
```

The model-facing `notes` tool accepts one action: `add`, `update`, `read`,
`search`, or `clear`. Every configurable reminder interval (default: 5 Agent
turns), the Agent adds a short reminder that notes exist; note contents are only
returned when the tool is used. Notes, reminder counters and tags are included
in `export_state()` and SQLite sessions.

Constructor options:
- `enable_notes=True`
- `notes_reminder_interval=5`
- `notes=AgentNotes(...)` to provide an existing scratchpad

## ARC Memory convenience integration

Memory integration is opt-in. The existing low-level `client.memory` resource
is still available for all Memory endpoints.

```python
agent = client.agent(
    instructions="You are ARC.",
    memory=True,
    memory_namespace="default",
    memory_limit=5,
    memory_max_chars=3000,
)
answer = agent.run("What did we decide about the runtime?")
```

On the first Agent turn, `memory=True` loads trusted identity and core directives
from `client.memory.identity()`. Each turn retrieves a bounded set of relevant
records. Retrieved records are explicitly labelled as untrusted reference data;
they are not promoted to system instructions. The single model-facing `memory`
tool exposes `search`, `remember`, `update`, and `forget`. It does not expose
persona or protected-directive mutation endpoints.

If the Memory service is offline, inference continues without retrieved context.
The most recent diagnostic is available through `agent.warning`. The Memory DB,
embeddings and retrieval algorithms remain owned by the separate Memory service.

## Opt-in Python tool orchestration

Normal function tool calling remains the default. Use `run_python()` only for
requests where a sequence of registered tool calls and deterministic
transformations is useful.

```python
@tool
def lookup_price(sku: str) -> dict:
    """Look up one product."""
    return {"sku": sku, "price": 12.5}

@tool
def lookup_tax(country: str) -> float:
    """Get the tax rate for a country."""
    return 0.19

agent = client.agent(tools=[lookup_price, lookup_tax])
result = agent.run_python(
    "Look up SKU A-12, add the country's tax, and return the gross price.",
    max_steps=200,
    max_program_iterations=20,
    timeout_s=10.0,
)
print(result.execution.result)
print(result.execution.calls)
print(result.answer.text)
```

`AsyncAgent.run_python()` is the awaitable equivalent.

The Agent collects a complete non-streamed program, sends it and the registered
tool schemas to Runtime `POST /v1/runtime/tool-code/validate`, and interprets
only the accepted normalized source on the Client. Runtime never executes the
program. The interpreter supports a deliberately small AST subset, approved
standard-library helpers and `tools.<registered_name>(keyword=value)` calls.
It does not support arbitrary imports, filesystem/network/subprocess access,
environment access, reflection, `exec`, `eval`, or dynamically selected
callables. Unsupported syntax fails closed.

Limits:
- `max_steps=200`
- `max_program_iterations=20`
- `timeout_s=10.0`

The audit is kept in `agent.tool_events` and session state. Tool side effects
cannot be rolled back, and a timed-out synchronous tool running in a worker
thread cannot be forcibly terminated by Python. The tool implementation itself
must still enforce its own safety and resource limits.

## Subagents

The first implementation is sequential: one Main Agent and at most one active
Subagent per call. Subagents receive only the explicitly supplied tools and a
compact task prompt; the main transcript is not copied into the Subagent.

```python
report = agent.run_subagent(
    "Inspect the content processor API and identify unsupported file types.",
    tools=[lookup_price],  # only tools explicitly granted to the child
)
print(report["findings"])
```

The report keys are `task`, `findings`, `decisions`, `artifacts`,
`unresolved_questions`, `confidence`, and `limitations`. When Runtime
retained contexts are available, the parent context is suspended, a child
context is used, and the parent is resumed. Older Runtime installations that
return 404/405 for the context endpoints fall back to stateless inference.
Model weights are not deliberately unloaded for this lifecycle.

## Compaction

Automatic context preflight is enabled by default:
- `compaction_enabled=True`
- `compaction_threshold=0.78` of usable context (prompt window less reserved output)
- `compaction_recent_turns=4`
- `compaction_summary_tokens=512`

Before generation, the Agent asks Runtime to inspect the rendered prompt and
token budget. When the configured threshold is reached, old tool outputs are
archived, then older messages are summarized into a validated structure with
`goal`, `constraints`, `important_facts`, `decisions`, `completed_tasks`,
`open_tasks`, and `next_action`. System messages remain protected and the
newest turns are retained. The candidate is checked again before the transcript
is replaced. The complete original transcript remains in the session archive.

Manual compaction is available through `agent.compact(...)`. A summary supplied
by an application must contain every required field with the expected types.
If protected state and the newest turn cannot fit, compaction raises rather
than discarding protected content. Summaries are lossy; retrieve the archived
messages when exact earlier details are required.

## Progress callbacks

Pass `event_callback=callback` to receive basic local lifecycle events without
enabling full trace storage:

```python
def on_event(event):
    print(event.type, event.data)

agent = client.agent(event_callback=on_event)
result = agent.run("Summarize this document")
agent.flush_events()  # wait for queued local callbacks, useful in tests
```

Callbacks run on a bounded background queue and are observational: callback
errors do not fail inference. Under pressure, low-priority updates may be
dropped; the queue makes room for terminal events. Callback payloads redact
prompt text, tool arguments and tool results. Use `trace=True` only when
detailed in-process diagnostics are required; trace data can contain private
inputs and outputs.

For Runtime progress, use the separate ARC event channel described in
[Contexts and Events](CONTEXTS_AND_EVENTS.md). OpenAI-compatible response bodies
and SSE frames are unchanged.

## State and session methods

- `agent.export_state() -> dict`
- `agent.restore_state(state) -> None`
- `agent.save(session_id=None, title=None) -> SessionRecord`
- `agent.open_session(session_id) -> None`
- `agent.create_runtime_context() -> RuntimeContext`
- `agent.attach_runtime_context(context) -> None`
- `agent.add_attachment_reference(reference) -> None`

Async Agent save/open/context creation are awaitable. See
[Sessions](SESSIONS.md) for the persistence contract.


## Context-aware budgets and subagent handoff

The Agent constructor accepts `max_tool_call_tokens`, `subagent_context_limit` and
`subagent_max_tool_call_tokens`. Context preflight includes the same tool schemas,
tool choice, reasoning effort and token budgets as the request that follows it.
This prevents a preflight result from reporting a fit while Runtime later reserves
its larger default tool-call budget and rejects the actual request.

Subagents inherit parent sampling and reasoning defaults. Their context size and
tool-call output budget can be bounded independently. When a parent Runtime context
exists, `run_subagent()` snapshots it to bounded host RAM, creates an independent
child context, releases the child context after the task, and resumes the parent.
The returned report includes `runtime_handoff` with actual suspend, child-release
and resume results. Events are also emitted for each lifecycle step. A successful
resume reports whether the prior KV snapshot was restored or the context had to be
reconstructed from retained messages. Model weights stay loaded; only one live KV
sequence is active in Runtime at a time.

`create_runtime_context()` seeds the complete local transcript once and clears
the pending-message delta queue, avoiding duplicate turns on the first retained
context request.


## Just-in-time tool surfaces

An agent can keep a complete local tool registry while exposing only the capabilities
needed for the current phase. Hidden tools are omitted from both native tool schemas
and programmatic-tool registries, and a model call to a hidden tool is rejected.

```python
agent = client.agent(tools=[read_file, write_file, browser_inspect])
agent.set_available_tools(["read_file", "write_file"])
# Later, when verification begins:
agent.enable_tools(["browser_inspect"])
# After the phase:
agent.disable_tools(["browser_inspect"])
```

The registry is not deleted when a tool is hidden. This keeps capability activation
cheap and local to the harness; it does not add a catalogue or instructions to the
model context.


When `set_available_tools()`, `enable_tools()` or `disable_tools()` is called
from a tool implementation, the Agent rebuilds the advertised function schemas
before the next model iteration in the same `run()` or `stream()`. The harness
can therefore stage capabilities without ending the task or restarting the Agent.


## Capability-family no-progress guard

The SDK stops an autonomous loop when distinct failed tool calls are clearly retries
of one unavailable capability. For example, a failed browser screenshot followed by
a sandbox Playwright installation attempt is classified as one blocked browser-preview
path. Any successful tool call resets the guard. The guard emits a structured
`tool_loop_detected` event so the harness can show the blocker and ask the user.
