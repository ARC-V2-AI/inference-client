"""Task-scoped Agent scratchpad; independent from long-term ARC Memory."""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Literal


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(slots=True)
class Note:
    id: str
    content: str
    created_at: str
    updated_at: str
    tags: list[str]
    priority: int = 0


class AgentNotes:
    """RAM-resident notes with deterministic keyword/tag retrieval and reminders."""

    def __init__(self, *, reminder_interval: int = 5, notes: list[dict[str, Any]] | None = None):
        if reminder_interval < 1:
            raise ValueError("reminder_interval must be >= 1")
        self.reminder_interval = reminder_interval
        self._notes: dict[str, Note] = {}
        self._turns = 0
        self._last_reminder_turn = 0
        for item in notes or []:
            self._restore_note(item)

    def _restore_note(self, value: dict[str, Any]) -> None:
        note = Note(
            id=str(value["id"]), content=str(value["content"]),
            created_at=str(value["created_at"]), updated_at=str(value["updated_at"]),
            tags=[str(tag) for tag in value.get("tags", [])],
            priority=int(value.get("priority", 0)),
        )
        self._notes[note.id] = note

    def add(self, content: str, *, tags: list[str] | None = None, priority: int = 0) -> Note:
        if not content.strip():
            raise ValueError("note content must not be empty")
        if not -10 <= priority <= 10:
            raise ValueError("priority must be between -10 and 10")
        now = _now()
        note = Note(str(uuid.uuid4()), content.strip(), now, now,
                    sorted(set(tags or [])), priority)
        self._notes[note.id] = note
        return note

    def update(self, note_id: str, *, content: str | None = None,
               tags: list[str] | None = None, priority: int | None = None) -> Note:
        note = self._notes.get(note_id)
        if note is None:
            raise KeyError(f"note not found: {note_id}")
        if content is not None:
            if not content.strip():
                raise ValueError("note content must not be empty")
            note.content = content.strip()
        if tags is not None:
            note.tags = sorted(set(tags))
        if priority is not None:
            if not -10 <= priority <= 10:
                raise ValueError("priority must be between -10 and 10")
            note.priority = priority
        note.updated_at = _now()
        return note

    def get(self, note_id: str) -> Note:
        try:
            return self._notes[note_id]
        except KeyError as exc:
            raise KeyError(f"note not found: {note_id}") from exc

    def search(self, query: str = "", *, tags: list[str] | None = None,
               limit: int = 10) -> list[Note]:
        if not 1 <= limit <= 100:
            raise ValueError("limit must be between 1 and 100")
        words = {word.casefold() for word in query.split() if word}
        requested_tags = {tag.casefold() for tag in (tags or [])}
        found: list[Note] = []
        for note in self._notes.values():
            haystack = (note.content + " " + " ".join(note.tags)).casefold()
            if words and not all(word in haystack for word in words):
                continue
            if requested_tags and not requested_tags.issubset({t.casefold() for t in note.tags}):
                continue
            found.append(note)
        return sorted(found, key=lambda item: (-item.priority, item.updated_at), reverse=False)[:limit]

    def clear(self, note_id: str | None = None) -> int:
        if note_id is not None:
            return int(self._notes.pop(note_id, None) is not None)
        count = len(self._notes)
        self._notes.clear()
        return count

    def reminder_due(self, *, force: bool = False) -> bool:
        self._turns += 1
        if not self._notes:
            return False
        due = force or self._turns - self._last_reminder_turn >= self.reminder_interval
        if due:
            self._last_reminder_turn = self._turns
        return due

    def serialize(self) -> dict[str, Any]:
        return {
            "notes": [asdict(note) for note in self._notes.values()],
            "turns": self._turns,
            "last_reminder_turn": self._last_reminder_turn,
            "reminder_interval": self.reminder_interval,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> "AgentNotes":
        instance = cls(
            reminder_interval=int(state.get("reminder_interval", 5)),
            notes=list(state.get("notes", [])),
        )
        instance._turns = int(state.get("turns", 0))
        instance._last_reminder_turn = int(state.get("last_reminder_turn", 0))
        return instance


def make_notes_tool(notes: AgentNotes):
    """Build the single concise Notes tool using the existing @tool registry."""
    from .tools import tool

    @tool(
        name="notes",
        description="Manage task notes. Actions: add, update, read, search, clear.",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "update", "read", "search", "clear"]},
                "content": {"type": "string"},
                "note_id": {"type": "string"},
                "query": {"type": "string"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "priority": {"type": "integer", "minimum": -10, "maximum": 10},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    )
    def notes_action(action: Literal["add", "update", "read", "search", "clear"],
                     content: str | None = None, note_id: str | None = None,
                     query: str = "", tags: list[str] | None = None,
                     priority: int | None = None) -> dict[str, Any]:
        if action == "add":
            if content is None:
                raise ValueError("content is required for add")
            return asdict(notes.add(content, tags=tags, priority=priority or 0))
        if action == "update":
            if note_id is None:
                raise ValueError("note_id is required for update")
            return asdict(notes.update(note_id, content=content, tags=tags, priority=priority))
        if action == "read":
            if note_id:
                return asdict(notes.get(note_id))
            return [asdict(item) for item in notes.search("", limit=100)]
        if action == "search":
            return [asdict(item) for item in notes.search(query, tags=tags, limit=20)]
        if action == "clear":
            return {"cleared": notes.clear(note_id)}
        raise ValueError("unsupported Notes action")

    return notes_action
