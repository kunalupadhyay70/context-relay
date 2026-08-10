"""Plain dataclasses mirroring the six tables.

Kept dumb on purpose: no persistence logic, no validation framework. `from_row`
exists so query results stop being sqlite3.Row at the boundary.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from typing import Any, Mapping

Row = Mapping[str, Any] | sqlite3.Row

# Vocabularies. Enforced at the extraction boundary in Slice 1, not by the DB --
# a CHECK constraint here would mean a migration every time the taxonomy moves.
ITEM_TYPES = (
    "DECISION",
    "CONSTRAINT",
    "FACT",
    "PREFERENCE",
    "OPEN_QUESTION",
    "TASK",
)
ITEM_STATUSES = ("ACTIVE", "SUPERSEDED", "RESOLVED", "RETRACTED")
ROLES = ("user", "assistant", "system")


def _get(row: Row, name: str, default: Any = None) -> Any:
    try:
        val = row[name]
    except (KeyError, IndexError):
        return default
    return default if val is None else val


@dataclass
class Usage:
    """What a provider reports back about a call. `exact` mirrors count_tokens."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    exact: bool = True

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class Message:
    id: int | None = None
    conversation_id: int | None = None
    role: str = "user"
    content: str = ""
    provider: str | None = None
    model: str | None = None
    token_count: int | None = None
    created_at: str | None = None

    @classmethod
    def from_row(cls, row: Row) -> "Message":
        return cls(
            id=_get(row, "id"),
            conversation_id=_get(row, "conversation_id"),
            role=_get(row, "role", "user"),
            content=_get(row, "content", ""),
            provider=_get(row, "provider"),
            model=_get(row, "model"),
            token_count=_get(row, "token_count"),
            created_at=_get(row, "created_at"),
        )

    def as_turn(self) -> dict[str, str]:
        """Provider-neutral turn. Adapters translate this into their own shape."""
        return {"role": self.role, "content": self.content}


@dataclass
class MemoryItem:
    id: int | None = None
    project_id: int | None = None
    type: str = "FACT"
    key: str = ""
    title: str = ""
    body: str = ""
    rejected_alternatives: str = ""
    status: str = "ACTIVE"
    importance: int = 3
    source_message_id: int | None = None
    superseded_by: int | None = None
    created_at: str | None = None
    updated_at: str | None = None

    @classmethod
    def from_row(cls, row: Row) -> "MemoryItem":
        return cls(
            id=_get(row, "id"),
            project_id=_get(row, "project_id"),
            type=_get(row, "type", "FACT"),
            key=_get(row, "key", ""),
            title=_get(row, "title", ""),
            body=_get(row, "body", ""),
            rejected_alternatives=_get(row, "rejected_alternatives", ""),
            status=_get(row, "status", "ACTIVE"),
            importance=_get(row, "importance", 3),
            source_message_id=_get(row, "source_message_id"),
            superseded_by=_get(row, "superseded_by"),
            created_at=_get(row, "created_at"),
            updated_at=_get(row, "updated_at"),
        )


@dataclass
class Artifact:
    id: int | None = None
    project_id: int | None = None
    path: str = ""
    version: int = 1
    content: str = ""
    content_hash: str = ""
    in_focus: int = 0
    created_at: str | None = None

    @classmethod
    def from_row(cls, row: Row) -> "Artifact":
        return cls(
            id=_get(row, "id"),
            project_id=_get(row, "project_id"),
            path=_get(row, "path", ""),
            version=_get(row, "version", 1),
            content=_get(row, "content", ""),
            content_hash=_get(row, "content_hash", ""),
            in_focus=_get(row, "in_focus", 0),
            created_at=_get(row, "created_at"),
        )


@dataclass
class Packet:
    """One assembled context packet. `sections` is ordered and drives rendering."""

    id: int | None = None
    conversation_id: int | None = None
    strategy: str = "full_transcript"
    budget: int = 0
    rendered_text: str = ""
    token_count: int = 0
    section_tokens: dict[str, int] = field(default_factory=dict)
    selected_item_ids: list[int] = field(default_factory=list)
    build_ms: int = 0
    created_at: str | None = None
    # Slice 2: which artifact rows contributed to this packet.
    artifact_ids: list[int] = field(default_factory=list)
    # Not persisted as columns; carried for the inspector panel in Slice 2.
    # `system` is the reconstructed context only -- the dialogue rides in `turns`
    # as native role-tagged messages and is deliberately absent from `system`,
    # so the transcript is never transmitted twice. `rendered_text` holds both,
    # because it is the audit record rather than the wire format.
    turns: list[dict[str, str]] = field(default_factory=list)
    system: str = ""
    window_size: int = 0
    history_size: int = 0

    @property
    def over_budget(self) -> bool:
        return self.budget > 0 and self.token_count > self.budget

    @property
    def truncated(self) -> bool:
        return self.window_size < self.history_size

    @classmethod
    def from_row(cls, row: Row) -> "Packet":
        import json

        return cls(
            id=_get(row, "id"),
            conversation_id=_get(row, "conversation_id"),
            strategy=_get(row, "strategy", "full_transcript"),
            budget=_get(row, "budget", 0),
            rendered_text=_get(row, "rendered_text", ""),
            token_count=_get(row, "token_count", 0),
            section_tokens=json.loads(_get(row, "section_tokens_json", "{}")),
            selected_item_ids=json.loads(_get(row, "selected_item_ids_json", "[]")),
            artifact_ids=json.loads(_get(row, "artifact_ids_json", "[]")),
            build_ms=_get(row, "build_ms", 0),
            created_at=_get(row, "created_at"),
        )


__all__ = [
    "ITEM_TYPES",
    "ITEM_STATUSES",
    "ROLES",
    "Usage",
    "Message",
    "MemoryItem",
    "Artifact",
    "Packet",
]
