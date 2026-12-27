# Local JSON-RPC Bridge

The ARC Inference Client optionally exposes its existing async SDK through a
persistent JSON-RPC 2.0 worker. This is intended for local applications such as
ARC Code that have a TypeScript/Bun frontend and want to keep Agent orchestration,
Notes, Memory integration, Tools and Sessions in the Python SDK.

The bridge is an adapter, not a second Agent implementation. It constructs and
calls the existing `AsyncInferenceClient` and `AsyncAgent` objects. The normal
Python API remains unchanged and importing the SDK does not start a worker.

## Installation

The RPC transport uses the Python standard library. Install it through the
optional `rpc` extra so the capability is explicit and the normal SDK install
remains minimal:

```bash
uv add "arc-v2-inference-client[rpc] @ git+https://github.com/ARC-V2-AI/inference-client.git"
```

The `rpc` extra is a dependency-free installation marker: the bridge uses only
the standard library. The `arc-inference-rpc` console entry point ships with the
SDK. No FastAPI, Uvicorn, or listening network server is installed.

## Start the worker

Run the worker from the same uv project where the SDK is installed:

```bash
uv run arc-inference-rpc
```

The worker reads JSON-RPC requests from stdin and writes JSON-RPC responses and
events to stdout. It stays alive until stdin closes or the parent requests
`system.shutdown`. Diagnostics are written to stderr. Do not write application
logs or print statements to stdout while the process is used as an RPC worker.

Optional command-line overrides:

```bash
uv run arc-inference-rpc --runtime-url http://127.0.0.1:7842 \
  --memory-url http://127.0.0.1:7843 \
  --session-db ~/.arc/sessions.sqlite3
```

The worker otherwise uses the existing `ClientConfig.from_env()` environment
variables and the same defaults as the normal SDK.

## Architecture

```text
Bun / TypeScript application
  └── @arc-v2/inference-client-rpc
        └── JSON-RPC 2.0 over stdin/stdout (JSON Lines)
              └── arc-inference-rpc worker
                    └── AsyncInferenceClient
                          ├── AsyncAgent
                          ├── Agent Notes and Tool registry
                          ├── ARC Memory client
                          ├── SQLite SessionStore
                          └── Runtime resources and events
```

The worker is bidirectional. In addition to Python-originated notifications,
Python can issue a JSON-RPC request back to the TypeScript host to execute a
TypeScript-defined tool. The host returns the tool result or a structured error.
Tool code is never serialized or evaluated in Python.

## JSON-RPC protocol

- JSON-RPC version: `2.0`.
- Framing: one UTF-8 JSON object per line (JSONL).
- Maximum inbound frame size: 32 MiB (allows the SDK's base64 encoded audio limit).
- Request IDs: strings or integers; the TypeScript client uses unique strings.
- Notifications: messages without an `id` do not receive a response.
- Errors: standard JSON-RPC codes are used for parse, invalid request, method,
  parameter and internal errors. `-32800` indicates cancellation; `-32004`
  indicates an unknown Agent.

The client must call `rpc.handshake` before using the worker. The response
contains the protocol name/version, SDK version and supported capabilities.

Events are sent as `rpc.event` notifications. `params` contains `request_id`,
`agent_id`, `kind`, optional `sequence`, and the SDK event payload in `event`.
`kind` is `stream` for model stream chunks and `agent` for lifecycle/tool events.
Audio stream notifications use `kind: "audio"` and carry the SDK audio chunk
in `event`.

## Methods

### Runtime and audio

`runtime.status`, `runtime.capabilities`, `runtime.version`, `runtime.memory`,
`runtime.config`,
`runtime.clear_cache`, and `runtime.process_content` forward to the matching
SDK Runtime resources. `inference.request` forwards a JSON request using the
SDK's configured Runtime client. `audio.transcribe` accepts base64 audio,
`audio.synthesize` returns base64 audio bytes, `audio.providers` lists installed
providers, and `audio.stream` emits aligned PCM chunks as `rpc.event` messages.
The TypeScript client decodes audio byte results into `Uint8Array` values.

### System

| Method | Purpose |
|---|---|
| `rpc.handshake` | Negotiate protocol and report capabilities. |
| `system.ping` | Check worker responsiveness. |
| `system.info` | Return SDK/protocol version and active Agent count. |
| `system.shutdown` | Request graceful shutdown. |

### Agent

| Method | Purpose |
|---|---|
| `agent.create` | Create the existing `AsyncAgent`; optionally enable Memory and Notes and register host tools. |
| `agent.chat` | Run a non-streaming Agent turn. |
| `agent.stream` | Stream the Agent turn; final result is returned after events. |
| `agent.cancel` | Cancel the active asyncio task for that Agent. |
| `agent.save` | Save the Agent transcript through the existing session store. |
| `agent.open_session` | Restore a saved session. |
| `agent.info` / `agent.messages.list` | Inspect Agent status and a copy of its current transcript. |
| `agent.state.get` / `agent.state.restore` | Export/restore the SDK's versioned Agent state. |
| `agent.compact` | Request the SDK's context-compaction procedure. |
| `agent.attachment.add_reference` | Attach a durable asset/archive reference to the Agent session. |
| `agent.tools.list` / `agent.tools.set` | Inspect and change the visible tool surface. |
| `agent.notes.add/update/get/search/clear` | Manage task-scoped Agent Notes. |
| `agent.context.create/status/suspend/resume/release` | Manage the Agent's optional retained Runtime context. |
| `agent.run_python` | Use the SDK's opt-in validated Python tool-program path. |
| `agent.run_subagent` | Run the SDK's sequential delegated Agent. |
| `agent.reset` / `agent.close` | Reset or release an Agent. |

`agent.create` accepts the supported `AsyncAgent` constructor options in
`params.options`. `params.tools` is an array of host tool definitions containing
`name`, `description` and a JSON Schema `parameters` object. The Python side
registers a local proxy `Tool`; when the Agent selects it, the proxy requests
`host.tool.execute` from the TypeScript host.

### Agent Notes and Runtime contexts

The `agent.notes.*` methods call the Agent's existing `AgentNotes` scratchpad.
These notes are scoped to the Agent task and remain distinct from long-term ARC
Memory. Notes operations are serialized with turns on the same Agent.

The `agent.context.*` methods manage the optional retained Runtime context owned
by the Agent. Context operations are also serialized with Agent turns. The
session transcript remains durable in the SDK SessionStore; Runtime KV snapshots
are only process-local accelerators.

### Sessions

`list`, `search`, `get`, `delete`, `rename`, `export` and `import` are available
under the `sessions.*` method namespace. These methods call the existing async
SQLite `SessionStore` facade.

### Memory

The following existing ARC Memory client operations are exposed under
`memory.*`: `health`, `identity`, `curiosity`, `build_context`, `retrieve`,
`ingest`, `remember`, `remember_fact`, `remember_episode`,
`remember_preference`, `remember_procedure`, `list_memories`, `get_memory`,
`update_memory`, `archive`, `forget`, `stats`, `set_persona_entry` and
`set_directive`.

Agent-level Memory remains opt-in using `memory: true` at Agent creation. It
continues to use the independent ARC Memory service and preserves the existing
SDK's trust boundaries and fail-soft behavior.

### Runtime

`runtime.status`, `runtime.capabilities`, `runtime.version` and `runtime.memory`
expose the existing Runtime resource inspection methods. `runtime.config`
reports the effective Runtime URL and port configured for this worker. The
service can use the existing `--runtime-url` worker option to override the
inherited configuration explicitly.

## TypeScript tools

The frontend may register a tool definition with an `execute` function. Only its
schema is sent during `agent.create`; the function remains in the TypeScript
process. When the Python Agent invokes the tool, the worker sends:

```json
{"jsonrpc":"2.0","id":"host-…","method":"host.tool.execute","params":{"agent_id":"…","name":"read_file","arguments":{"path":"README.md"}}}
```

The TypeScript host responds with a regular JSON-RPC result or error. Tool
handlers must validate their inputs and enforce project/workspace permissions
themselves. The RPC bridge does not turn a local tool into a sandbox.

## Lifecycle and concurrency

- One Python worker owns one `AsyncInferenceClient` instance.
- Multiple Agent objects may coexist in one worker.
- Operations on a single Agent are serialized to protect its mutable transcript;
  independent Agents can run concurrently.
- Cancellation cancels the active asyncio request task, allowing the existing
  async HTTP stream to close and propagate disconnection to the Runtime.
- Closing an Agent releases its retained Runtime context through `areset()`.
- Closing the worker cancels active work, flushes queued Agent callbacks, and
  closes the AsyncInferenceClient.

## Security boundaries

The intended default is a local child process with inherited user permissions.
The worker does not bind a TCP port. It does not accept Python source, import
paths or executable code over RPC. TypeScript tool handlers remain in the host
process. Applications are responsible for restricting tool file access,
commands, network access and any other side effects. Do not expose the stdio
worker to untrusted input or bridge it to a remote transport without adding an
authentication and authorization layer.

## Compatibility

The RPC protocol is versioned independently from the Python package. Both sides
must support the same protocol major version. The handshake reports the exact
SDK version and protocol version so the TypeScript package can fail fast when
versions are incompatible.

## Native Agent capabilities

The bridge registers SDK-owned tools in the Python Agent. They are available
without defining TypeScript host callbacks. The tools are registered once when
an Agent is created; capabilities only control which groups are advertised to
the model. They can be enabled, disabled and re-enabled on the same Agent.

### Creation options

Pass workspace and capability configuration as top-level RPC fields. The
workspace is an existing local directory on the Python worker host:

```ts
const agent = await arc.agent.create({
  instructions: "You are ARC Code.",
  workspace: {
    root: "/home/user/project",
    share_network: false,
  },
  capabilities: {
    notes: true,
    memory: true,
    files: true,
    sandbox: true,
    python_packages: false,
  },
});
```

All capability groups except Notes and Memory require `workspace.root`.
Workspace capabilities are disabled by default. The default capability state
preserves the prior Agent defaults: Notes enabled, Memory disabled.

### Capability groups and built-in tools

| Capability | Built-in Agent tools | Purpose |
|---|---|---|
| `notes` | `notes` | Task-scoped Agent scratchpad. |
| `memory` | `memory` | Search, remember, update and forget ARC Memory entries. |
| `files` | `read_file`, `write_file`, `list_files` | Read/process, create/replace UTF-8 files and list files within the workspace. |
| `sandbox` | `run_command`, `start_process`, `process_status`, `process_output`, `stop_process`, `sandbox_status` | Run and manage commands in the SDK's fail-closed Linux bubblewrap sandbox. |
| `python_packages` | `install_package`, `list_packages`, `uninstall_package`, `clear_package_cache`, `reset_package_environment` | Manage packages in the sandbox's persistent workspace virtual environment. |

Package management depends on the sandbox. Enabling `python_packages` also
enables `sandbox`; disabling `sandbox` disables `python_packages`.

The existing `agent.run_python` method remains a separate validated Python
tool-program workflow. It does not execute arbitrary Python source.

### Change capabilities while an Agent is running

Capability changes do not recreate or reset the Agent. They update the
Python Agent's available tool surface immediately; the new surface is used
when the Agent constructs the next model request:

```ts
await agent.capabilities.enable(["files", "sandbox"]);
await agent.capabilities.disable("sandbox");
await agent.capabilities.enable("sandbox");

// Replace the complete capability selection:
await agent.capabilities.set(["notes", "memory", "files"]);

const state = await agent.capabilities.list();
console.log(state.capabilities, state.available_tools);
```

A toggle can be issued while a streamed turn is in progress. It takes effect
at the next tool-selection/model-request boundary. A tool call or sandbox
process that has already started is not rolled back; stop a running process
explicitly with `agent.sandbox.stopProcess(processId)`.

The legacy `agent.tools.set` operation remains supported. It preserves
TypeScript host tools and maps native tool names to their capability groups.

### Direct typed resource access

The same capabilities are available directly to the TypeScript application,
not only to the model as Agent tools:

```ts
// Files: all paths are workspace-relative.
const file = await agent.files.read("src/main.py");
await agent.files.write("src/generated.py", "print('ARC')\\n");
const files = await agent.files.list({ pattern: "**/*.py", limit: 100 });

// Sandbox: bubblewrap is required; the SDK never silently executes unsandboxed.
const status = await agent.sandbox.status();
const result = await agent.sandbox.run(["python", "-m", "pytest"], {
  cwd: ".",
  timeoutS: 120,
});
const process = await agent.sandbox.startProcess(["python", "-m", "http.server", "8000"]);
const output = await agent.sandbox.processOutput(process.process_id);
await agent.sandbox.stopProcess(process.process_id);

// Packages use the sandbox's persistent virtual environment.
await agent.packages.install("requests>=2.31");
const installed = await agent.packages.list();
await agent.packages.uninstall("requests");
```

Direct file operations and sandbox/package methods are capability-gated too.
For example, `agent.files.read()` rejects while the `files` capability is
disabled. TypeScript does not need to implement or register a host tool for
these SDK-owned functions.

### Workspace and security behavior

- File paths must be relative to `workspace.root`; parent traversal and
  symlinks resolving outside the workspace are rejected.
- `write_file` writes UTF-8 text atomically and is limited to 4 MiB (or the
  configured file limit, whichever is smaller). The File API keeps the SDK's
  existing configured input-size limit.
- `list_files` is bounded to 500 results and excludes common dependency/cache
  directories such as `.git`, `node_modules`, `.venv` and `.arc-sandbox`.
- The sandbox requires Linux, bubblewrap (`bwrap`) and `prlimit`. If these are
  unavailable, execution fails closed.
- The sandbox has no network access by default. Set
  `workspace.share_network: true` only when package installation or another
  command genuinely needs network access.
- Package installation accepts package names and version constraints, not
  arbitrary URLs or filesystem paths. Packages are installed into the
  workspace-persistent sandbox virtual environment.
- Disabling a capability hides its Agent tools and rejects corresponding
  direct resource calls. It does not terminate a process that was already
  started; use the explicit process stop method.

