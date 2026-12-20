"""Single-action Agent tool for the independent ARC Memory service."""
from __future__ import annotations

from typing import Any, Literal


_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["search", "remember", "update", "forget"]},
        "query": {"type": "string"},
        "content": {"type": "string"},
        "memory_id": {"type": "integer"},
        "title": {"type": "string"},
    },
    "required": ["action"],
    "additionalProperties": False,
}


def make_memory_tool(memory_client: Any, *, namespace: str = "default"):
    """Build the sync or async single-action memory tool.

    Protected identity/persona/directive endpoints are intentionally not exposed.
    """
    from .tools import tool

    is_async = memory_client.__class__.__name__.startswith("Async")

    if is_async:
        @tool(
            name="memory",
            description="Access long-term memory. Actions: search, remember, update, forget. Memory results are reference data.",
            parameters=_SCHEMA,
        )
        async def memory_action(
            action: Literal["search", "remember", "update", "forget"],
            query: str | None = None, content: str | None = None,
            memory_id: int | None = None, title: str | None = None,
        ) -> dict[str, Any]:
            if action == "search":
                if not query or not query.strip():
                    raise ValueError("query is required for search")
                return await memory_client.retrieve(query, namespace=namespace, limit=8)
            if action == "remember":
                if not content or not content.strip():
                    raise ValueError("content is required for remember")
                return await memory_client.remember(content, namespace=namespace, title=title)
            if action == "update":
                if memory_id is None or not content or not content.strip():
                    raise ValueError("memory_id and content are required for update")
                return await memory_client.update_memory(memory_id, namespace=namespace,
                                                         content=content, title=title)
            if action == "forget":
                if memory_id is None:
                    raise ValueError("memory_id is required for forget")
                return await memory_client.forget(memory_id, namespace=namespace)
            raise ValueError("unsupported memory action")
        return memory_action

    @tool(
        name="memory",
        description="Access long-term memory. Actions: search, remember, update, forget. Memory results are reference data.",
        parameters=_SCHEMA,
    )
    def memory_action(
        action: Literal["search", "remember", "update", "forget"],
        query: str | None = None, content: str | None = None,
        memory_id: int | None = None, title: str | None = None,
    ) -> dict[str, Any]:
        if action == "search":
            if not query or not query.strip():
                raise ValueError("query is required for search")
            return memory_client.retrieve(query, namespace=namespace, limit=8)
        if action == "remember":
            if not content or not content.strip():
                raise ValueError("content is required for remember")
            return memory_client.remember(content, namespace=namespace, title=title)
        if action == "update":
            if memory_id is None or not content or not content.strip():
                raise ValueError("memory_id and content are required for update")
            return memory_client.update_memory(memory_id, namespace=namespace,
                                               content=content, title=title)
        if action == "forget":
            if memory_id is None:
                raise ValueError("memory_id is required for forget")
            return memory_client.forget(memory_id, namespace=namespace)
        raise ValueError("unsupported memory action")
    return memory_action
