"""Local, versioned persistence for ARC Agent sessions.

The transcript is the durable source of truth. Runtime KV snapshots are never
stored as the only copy of a conversation.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import sqlite3
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


SCHEMA_VERSION = 1


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


@dataclass(frozen=True, slots=True)
class SessionRecord:
    id: str
    title: str
    created_at: str
    updated_at: str
    state: dict[str, Any]
    schema_version: int = SCHEMA_VERSION


class SessionStore:
    """SQLite-backed local Agent session store.

    Each operation opens its own connection and uses a transaction, making the
    store safe to share between threads and resilient to process interruption.
    Large binary assets can be archived separately with :meth:`archive_blob`.
    """

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        default = Path.home() / ".arc" / "sessions.sqlite3"
        self.path = Path(path).expanduser() if path is not None else default
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.assets_dir = self.path.parent / (self.path.stem + "_assets")
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.assets_dir.chmod(0o700)
        except OSError:
            pass
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    schema_version INTEGER NOT NULL,
                    state_json TEXT NOT NULL
                )
            """)
            db.execute("CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC)")
        try:
            self.path.chmod(0o600)
        except OSError:
            pass

    @staticmethod
    def _validate_state(state: Mapping[str, Any]) -> dict[str, Any]:
        if not isinstance(state, Mapping):
            raise TypeError("session state must be a mapping")
        result = dict(state)
        version = result.get("schema_version", SCHEMA_VERSION)
        if not isinstance(version, int) or version < 1 or version > SCHEMA_VERSION:
            raise ValueError(f"unsupported session schema_version: {version!r}")
        result["schema_version"] = SCHEMA_VERSION
        if not isinstance(result.get("messages", []), list):
            raise ValueError("session state messages must be a list")
        return result

    def create(self, state: Mapping[str, Any] | None = None, *, title: str = "New conversation",
               session_id: str | None = None) -> SessionRecord:
        identifier = session_id or str(uuid.uuid4())
        now = _now()
        saved = self._validate_state(state or {"messages": []})
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "INSERT INTO sessions(id,title,created_at,updated_at,schema_version,state_json) "
                "VALUES(?,?,?,?,?,?)",
                (identifier, title, now, now, SCHEMA_VERSION, _json(saved)),
            )
        return SessionRecord(identifier, title, now, now, saved)

    def save(self, session_id: str, state: Mapping[str, Any], *, title: str | None = None) -> SessionRecord:
        saved = self._validate_state(state)
        now = _now()
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT title,created_at FROM sessions WHERE id=?", (session_id,)).fetchone()
            if row is None:
                created = now
                chosen_title = title or "New conversation"
                db.execute(
                    "INSERT INTO sessions(id,title,created_at,updated_at,schema_version,state_json) "
                    "VALUES(?,?,?,?,?,?)",
                    (session_id, chosen_title, created, now, SCHEMA_VERSION, _json(saved)),
                )
            else:
                created = row["created_at"]
                chosen_title = title if title is not None else row["title"]
                db.execute(
                    "UPDATE sessions SET title=?,updated_at=?,schema_version=?,state_json=? WHERE id=?",
                    (chosen_title, now, SCHEMA_VERSION, _json(saved), session_id),
                )
        return SessionRecord(session_id, chosen_title, created, now, saved)

    def get(self, session_id: str) -> SessionRecord | None:
        with self._connect() as db:
            row = db.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        if row is None:
            return None
        state = json.loads(row["state_json"])
        state.setdefault("schema_version", int(row["schema_version"]))
        return SessionRecord(row["id"], row["title"], row["created_at"],
                             row["updated_at"], state, int(row["schema_version"]))

    def open(self, session_id: str) -> dict[str, Any]:
        record = self.get(session_id)
        if record is None:
            raise KeyError(f"session not found: {session_id}")
        return record.state

    def resume(self, session_id: str) -> dict[str, Any]:
        """Resume a logical session from its durable transcript."""
        return self.open(session_id)

    def list(self, *, limit: int = 50, offset: int = 0) -> list[SessionRecord]:
        if not 1 <= limit <= 500 or offset < 0:
            raise ValueError("limit must be 1..500 and offset must be non-negative")
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM sessions ORDER BY updated_at DESC LIMIT ? OFFSET ?", (limit, offset)
            ).fetchall()
        return [self._record(row) for row in rows]

    def _record(self, row: sqlite3.Row) -> SessionRecord:
        state = json.loads(row["state_json"])
        state.setdefault("schema_version", int(row["schema_version"]))
        return SessionRecord(row["id"], row["title"], row["created_at"],
                             row["updated_at"], state, int(row["schema_version"]))

    def search(self, query: str, *, limit: int = 50) -> list[SessionRecord]:
        if not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        if not query.strip():
            return self.list(limit=limit)
        needle = f"%{query.strip()}%"
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM sessions WHERE title LIKE ? OR state_json LIKE ? "
                "ORDER BY updated_at DESC LIMIT ?", (needle, needle, limit)
            ).fetchall()
        return [self._record(row) for row in rows]

    def rename(self, session_id: str, title: str) -> SessionRecord:
        if not title.strip():
            raise ValueError("session title must not be empty")
        with self._connect() as db:
            cursor = db.execute(
                "UPDATE sessions SET title=?,updated_at=? WHERE id=?",
                (title.strip(), _now(), session_id),
            )
        if cursor.rowcount == 0:
            raise KeyError(f"session not found: {session_id}")
        return self.get(session_id)  # type: ignore[return-value]

    def delete(self, session_id: str) -> bool:
        with self._connect() as db:
            cursor = db.execute("DELETE FROM sessions WHERE id=?", (session_id,))
        return cursor.rowcount > 0

    def export(self, session_id: str) -> str:
        record = self.get(session_id)
        if record is None:
            raise KeyError(f"session not found: {session_id}")
        return _json({
            "schema_version": SCHEMA_VERSION, "id": record.id, "title": record.title,
            "created_at": record.created_at, "updated_at": record.updated_at,
            "state": record.state,
        })

    def import_session(self, document: str, *, session_id: str | None = None) -> SessionRecord:
        value = json.loads(document)
        if not isinstance(value, dict) or not isinstance(value.get("state"), dict):
            raise ValueError("invalid session export document")
        return self.create(
            value["state"], title=str(value.get("title") or "Imported conversation"),
            session_id=session_id,
        )

    def archive_blob(self, data: bytes, *, suffix: str = ".bin") -> dict[str, Any]:
        if not isinstance(data, bytes):
            raise TypeError("asset data must be bytes")
        digest = hashlib.sha256(data).hexdigest()
        safe_suffix = (
            suffix if isinstance(suffix, str) and re.fullmatch(r"\.[A-Za-z0-9]{1,10}", suffix)
            else ".bin"
        )
        path = self.assets_dir / f"{digest}{safe_suffix}"
        if not path.exists():
            temporary = self.assets_dir / f".{digest}.{uuid.uuid4().hex}.tmp"
            try:
                temporary.write_bytes(data)
                try:
                    temporary.chmod(0o600)
                except OSError:
                    pass
                os.replace(temporary, path)
            finally:
                temporary.unlink(missing_ok=True)
        return {"sha256": digest, "size_bytes": len(data),
                "uri": str(path.relative_to(self.path.parent))}

    def read_blob(self, reference: Mapping[str, Any]) -> bytes:
        uri = reference.get("uri")
        if not isinstance(uri, str):
            raise ValueError("asset reference requires a uri")
        path = (self.path.parent / uri).resolve()
        if self.assets_dir.resolve() not in path.parents:
            raise ValueError("asset reference is outside the session asset archive")
        return path.read_bytes()


class AsyncSessionStore:
    """Async facade over :class:`SessionStore`; SQLite work runs off-loop."""

    def __init__(self, path: str | os.PathLike[str] | None = None) -> None:
        self.sync_store = SessionStore(path)

    async def create(self, *args: Any, **kwargs: Any) -> SessionRecord:
        return await asyncio.to_thread(self.sync_store.create, *args, **kwargs)

    async def save(self, *args: Any, **kwargs: Any) -> SessionRecord:
        return await asyncio.to_thread(self.sync_store.save, *args, **kwargs)

    async def get(self, *args: Any, **kwargs: Any) -> SessionRecord | None:
        return await asyncio.to_thread(self.sync_store.get, *args, **kwargs)

    async def open(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.sync_store.open, *args, **kwargs)

    async def resume(self, session_id: str) -> dict[str, Any]:
        """Resume a logical session from its durable transcript."""
        return await self.open(session_id)

    async def list(self, *args: Any, **kwargs: Any) -> list[SessionRecord]:
        return await asyncio.to_thread(self.sync_store.list, *args, **kwargs)

    async def search(self, *args: Any, **kwargs: Any) -> list[SessionRecord]:
        return await asyncio.to_thread(self.sync_store.search, *args, **kwargs)

    async def rename(self, *args: Any, **kwargs: Any) -> SessionRecord:
        return await asyncio.to_thread(self.sync_store.rename, *args, **kwargs)

    async def delete(self, *args: Any, **kwargs: Any) -> bool:
        return await asyncio.to_thread(self.sync_store.delete, *args, **kwargs)

    async def export(self, *args: Any, **kwargs: Any) -> str:
        return await asyncio.to_thread(self.sync_store.export, *args, **kwargs)

    async def import_session(self, *args: Any, **kwargs: Any) -> SessionRecord:
        return await asyncio.to_thread(self.sync_store.import_session, *args, **kwargs)

    async def archive_blob(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return await asyncio.to_thread(self.sync_store.archive_blob, *args, **kwargs)

    async def read_blob(self, *args: Any, **kwargs: Any) -> bytes:
        return await asyncio.to_thread(self.sync_store.read_blob, *args, **kwargs)
