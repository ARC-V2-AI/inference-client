# Files and Python Tool Programs

## File API

Use `client.files.read(path)` (or `await client.files.read(path)`) for a local
file. `client.content` is an alias.

```python
with InferenceClient() as client:
    result = client.files.read("report.pdf", profile="agent")
    print(result.detected_kind, result.text)
    print(result.warnings, result.source_sha256)
```

The result is a typed `FileResult` with source path, filename, MIME type,
detected kind, extracted text, source SHA-256, byte size, supported/partial
flags, warnings, modality metadata, raw Runtime response and request ID.

Text, Markdown, JSON, CSV/TSV and supported code/document formats use
`POST /v1/content/process`. Runtime performs authoritative signature checking
and extraction. Images, audio and video use existing Runtime multimodal chat
adapters after the SDK checks `/v1/runtime/capabilities`; they are not sent to
the document extractor.

The source is read-only and never overwritten. The returned source hash is
checked against the local bytes. A caller can archive a copy with
`client.sessions.archive_blob(data)` and persist its reference in the Agent.

### Limits and format support

- The default and maximum client file limit is 20 MiB (`ARC_FILE_MAX_BYTES`).
- The current Runtime content API accepts content in a JSON request; it does not
  provide streamed file upload or a server asset-reference upload route. The
  SDK therefore reads the bounded file into memory and base64-encodes binary
  inputs where required.
- PDF, DOCX, PPTX and XLSX extraction depends on optional parser packages
  installed on the Runtime host. If a parser is missing, Runtime returns an
  unsupported/partial result with a warning.
- OCR is not automatically run by the Runtime document processor. A scanned
  PDF can produce no extracted text; inspect warnings and keep the original.
- Media processing depends on the loaded model and Runtime adapters. An image
  requires native image support; audio requires native audio handling or the
  configured transcription fallback; video requires native video or an
  image-capable model for frame sampling.
- Remote URLs are not fetched by this local file API; pass a local path. For
  media URLs use the Runtime's explicit multimodal URL/data-part policy.

Low-level `client.runtime.process_content(...)` remains available for advanced
text-processing calls.

## Python orchestration

The normal `Tool` and `@tool` function-call loop is unchanged. For explicit
Python orchestration, call `agent.run_python(...)` or its async equivalent.

The SDK asks the model for one complete fenced Python program, submits the
source and current registered tool schemas to Runtime's
`POST /v1/runtime/tool-code/validate`, and only executes the returned
normalized source when Runtime says it is valid. Partial streamed source is
never passed to an executor. Runtime is a validator only; tool implementations
remain on the Client.

Example:

```python
@tool
def lookup_user(user_id: int) -> dict:
    return {"id": user_id, "active": True}

agent = client.agent(tools=[lookup_user])
run = agent.run_python("Look up user 42 and return whether they are active.")
print(run.execution.result)
print(run.execution.calls)
print(run.answer.text)
```

The interpreter is not Python `exec` in a restricted globals dictionary. It
walks a small AST allowlist and evaluates approved expressions/statements.
Supported constructs include assignments, bounded `for` loops, `if`, basic
operators/containers, selected helpers from `math`, `json`, `re`,
`statistics`, `datetime`, and direct calls to `tools.<registered_name>`
using keyword arguments.

Arbitrary imports, filesystem/network/subprocess access, environment access,
reflection, dynamic keyword expansion, dynamic tool lookup, function/class
definitions, `while`, comprehensions, `exec` and `eval` are rejected. The
runtime static validator is not itself a sandbox; the client interpreter is a
separate defense-in-depth boundary. Registered tool functions are trusted
application code and must enforce their own permission/resource boundaries.

Execution defaults: 200 interpreter steps, 20 loop iterations and 10 seconds.
Synchronous tools are dispatched off the event loop; a thread that has started
a side effect cannot be forcibly killed on timeout. Cancellation stops the
interpreter's wait and prevents subsequent steps; it cannot roll back an
already completed external operation.

Audit records include tool name, arguments, result or error, success and
duration. Oversized tool results are archived with a preview/reference. Keep
audit/session storage access controlled because it may contain private tool
inputs and outputs.
