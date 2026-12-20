# Runtime Contexts and ARC Events

## Retained inference contexts

Create a text-only Runtime context using the backend-neutral resource:

```python
with InferenceClient() as client:
    agent = client.agent(instructions="You are concise.")
    context = agent.create_runtime_context()
    result = agent.run("Hello")
    context.suspend()
    # Other sequential Agent/Subagent work may use the same loaded model.
    context.resume()
```

The context is owned by an opaque Client ID sent in
`X-ARC-Client-ID`. Retained chat sends only new user/tool messages with
`X-ARC-Context-ID`; Runtime restores the retained message history and appends
its own assistant response. The full logical transcript remains in Agent and
SessionStore state.

Resource methods:
- `client.contexts.create(messages=None, client_id=None, session_id=None)`
- `client.contexts.attach(context_id, client_id, session_id=None)`
- Handle: `status()`, `chat(messages, **kwargs)`, `suspend()`, `resume()`, `release()`

Async resources expose awaitable equivalents.

Runtime snapshots are bounded process-local host-RAM acceleration. They are not
durable and do not survive Runtime restart. Runtime may rebuild from its retained
message state when the snapshot is missing/incompatible. The SDK transcript is
the recovery source of truth. Changing model/runtime may invalidate a snapshot
without making the session transcript inaccessible.

Current retained contexts are text-only. Image/audio/video requests should use
stateless multimodal chat. Sequential context switching reuses model weights;
it does not require the SDK to unload/reload the model. The number of contexts
and snapshot size are bounded by Runtime configuration.

Do not use the global `client.runtime.clear_cache()` to switch an Agent context:
it is an administrative operation and may invalidate snapshots belonging to
other contexts. Release only the context owned by the caller.

## ARC lifecycle events

OpenAI-compatible `chat.create()` response JSON and SSE remain unchanged.
ARC lifecycle progress uses the separate Runtime endpoint
`GET /v1/runtime/events?request_id=<id>&after=<sequence>`.

```python
request_id = "request-123"  # also pass as _arc_request_id to chat.create
for event in client.events.stream(request_id, after=0):
    print(event.type, event.stage, event.status, event.details)
```

`RuntimeEvent` fields:
- `request_id`, `sequence`, `event_id`, `type`, `timestamp`
- `stage`, `status`, `message`, optional `progress`
- `details` and correlation metadata (`client_id`, `session_id`,
  `context_id`, `parent_request_id` where present)

Runtime event payloads are diagnostic metadata, not agent instructions. Do not
put prompts, uploaded bytes or full document text in event data. Events are
replayed from a bounded Runtime history. The caller should persist the largest
sequence it has consumed and reconnect with `after=<last_sequence>`; repeated
sequence numbers are ignored by the SDK reader. If an event endpoint is
unavailable, low-level chat remains usable.

The sync client returns a normal iterator; the async client returns an async
iterator. Consumption is separate from generation, so applications should
subscribe before issuing the request or use the request ID to replay the event
history after sending it. Keep the request ID for correlation.

## Metrics

Only metrics actually emitted by the Runtime are available. Queue wait,
prompt evaluation/prefill, time to first token (TTFT), generated token count,
total duration and throughput may be exposed in Runtime event `details`
or the final chat usage/trace metadata.

- Queue wait is time waiting for a Runtime worker, not model generation.
- Prompt evaluation/prefill is model time spent processing the prompt.
- TTFT is measured from the Runtime's request/generation timing boundary to
  the first generated token; it is not end-to-end UI/network latency.
- ITL is valid only when Runtime emits true token-level timestamps. If only
  chunk timestamps are exposed, display chunk intervals, not a purported ITL.
- Tokens/second should state whether it uses generation duration or total
  request duration.

The SDK does not fabricate TTFT, ITL, queue or prefill metrics when the Runtime
does not provide them. UI applications should show a neutral “Preparing
request” or “Generating” state rather than invented reasoning while waiting.
