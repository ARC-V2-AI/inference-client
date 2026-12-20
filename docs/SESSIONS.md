# Agent Sessions

The Client owns the durable transcript. Runtime snapshots are optional
acceleration state; ARC Memory owns long-term knowledge and identity. A session
must remain reopenable after Runtime restart, model change or snapshot eviction.

## Default store

`InferenceClient.sessions` is a `SessionStore`; the asynchronous client exposes
an `AsyncSessionStore` facade.

Default SQLite path: `~/.arc/sessions.sqlite3`. Override it with
`ARC_SESSION_DB_PATH` or `ClientConfig(session_db_path=...)`.

```python
from arc_v2_inference_client import InferenceClient

with InferenceClient() as client:
    agent = client.agent(instructions="You are a project assistant.")
    agent.run("Start a project plan.")
    record = agent.save(title="Project plan")

    reopened = client.agent(instructions="You are a project assistant.")
    reopened.open_session(record.id)
    result = reopened.run("Continue from the previous discussion.")
```

Async usage:

```python
async with AsyncInferenceClient() as client:
    agent = client.agent(instructions="You are a project assistant.")
    await agent.run("Start a project plan.")
    record = await agent.save(title="Project plan")
    reopened = client.agent(instructions="You are a project assistant.")
    await reopened.open_session(record.id)
    result = await reopened.run("Continue")
```

## SessionStore API

`SessionStore(path=None)` implements:
- `create(state=None, title="New conversation", session_id=None)`
- `save(session_id, state, title=None)`
- `get(session_id)`, `open(session_id)`, `resume(session_id)`
- `list(limit=50, offset=0)`, `search(query, limit=50)`
- `rename(session_id, title)`, `delete(session_id)`
- `export(session_id)`, `import_session(document, session_id=None)`
- `archive_blob(data, suffix=".bin")`, `read_blob(reference)`

The default database uses SQLite WAL mode and transaction boundaries. The
session schema version is 1. Agent `export_state()` returns JSON-compatible
logical state: messages, title, Notes, current summary and versioned summary history,
task state, tool audit events,
attachment references, archived transcript references and an optional Runtime
context manifest. Runtime context IDs are not treated as durable transcript
state; restoring an exported Agent detaches the old process-local context.

Large blobs are saved in a sibling asset directory and referenced by SHA-256,
size and relative URI. Applications may use `agent.add_attachment_reference()`
to persist their own external asset/archive references. Source files are not
deleted by the file API.

## Export and migration

`Agent.restore_state()` remains compatible with the earlier
`{"messages": [...]}` state shape (schema version is assumed to be 1). Unknown
schema versions fail explicitly rather than being silently reinterpreted.
`SessionStore.export()` returns a JSON session envelope; use
`import_session()` to import it into another local store.

The transcript is independent of llama.cpp version, model path, tokenizer,
chat template and KV layout. A missing or incompatible binary snapshot does
not make the conversation inaccessible.

## Retention and recovery

The store does not silently delete sessions. Use `delete()` explicitly and
retain/export backups according to application policy. SQLite WAL files should
be backed up using SQLite's backup API or with a consistent filesystem backup;
copying only the main database file while a writer is active may omit WAL data.

The SDK does not encrypt the local database or asset archive. Protect the home
directory and backups using operating-system access controls and encryption
appropriate for the data handled by the application.
