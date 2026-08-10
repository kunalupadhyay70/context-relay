"""SQLite schema and access helpers.

Six tables, stdlib sqlite3, no ORM. `segments` and `embeddings` are December work
and are deliberately absent -- empty tables invite premature filling.
"""

from __future__ import annotations

import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

DEFAULT_DB = os.environ.get("RELAY_DB", "relay.db")

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS projects (
    id               INTEGER PRIMARY KEY,
    name             TEXT NOT NULL,
    preferences_text TEXT DEFAULT '',
    created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conversations (
    id         INTEGER PRIMARY KEY,
    project_id INTEGER NOT NULL REFERENCES projects(id),
    title      TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- append-only; the source of truth. Nothing in this table is ever updated.
CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY,
    conversation_id INTEGER NOT NULL REFERENCES conversations(id),
    role            TEXT NOT NULL,            -- user | assistant | system
    content         TEXT NOT NULL,
    provider        TEXT,
    model           TEXT,
    token_count     INTEGER,
    created_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS memory_items (
    id                    INTEGER PRIMARY KEY,
    project_id            INTEGER NOT NULL REFERENCES projects(id),
    type                  TEXT NOT NULL,      -- DECISION|CONSTRAINT|FACT|PREFERENCE|OPEN_QUESTION|TASK
    key                   TEXT NOT NULL,      -- normalized slot, e.g. datastore.primary
    title                 TEXT NOT NULL,
    body                  TEXT NOT NULL DEFAULT '',
    rejected_alternatives TEXT DEFAULT '',
    status                TEXT NOT NULL,      -- ACTIVE|SUPERSEDED|RESOLVED|RETRACTED
    importance            INTEGER NOT NULL DEFAULT 3,
    source_message_id     INTEGER REFERENCES messages(id),
    superseded_by         INTEGER REFERENCES memory_items(id),
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_project_key_status
    ON memory_items (project_id, key, status);

CREATE TABLE IF NOT EXISTS artifacts (
    id           INTEGER PRIMARY KEY,
    project_id   INTEGER NOT NULL REFERENCES projects(id),
    path         TEXT NOT NULL,
    version      INTEGER NOT NULL,
    content      TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    in_focus     INTEGER NOT NULL DEFAULT 0,  -- 1 = full content goes in the packet
    created_at   TEXT NOT NULL,
    UNIQUE (project_id, path, version)
);

CREATE TABLE IF NOT EXISTS context_packets (
    id                     INTEGER PRIMARY KEY,
    conversation_id        INTEGER NOT NULL REFERENCES conversations(id),
    strategy               TEXT NOT NULL,
    budget                 INTEGER NOT NULL,
    rendered_text          TEXT NOT NULL,
    token_count            INTEGER NOT NULL,
    section_tokens_json    TEXT NOT NULL DEFAULT '{}',
    selected_item_ids_json TEXT NOT NULL DEFAULT '[]',
    artifact_ids_json      TEXT NOT NULL DEFAULT '[]',
    build_ms               INTEGER NOT NULL DEFAULT 0,
    created_at             TEXT NOT NULL
);
"""


def now() -> str:
    """UTC, second resolution, sortable as text."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    """Open a connection with row access by name and FKs enforced."""
    conn = sqlite3.connect(str(path or DEFAULT_DB), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> sqlite3.Connection:
    conn.executescript(SCHEMA)
    conn.commit()
    # Migrate existing databases that predate the artifact_ids_json column.
    # `executescript` above only creates tables when they don't exist; existing
    # DBs keep their old schema and need the column added explicitly.
    try:
        conn.execute(
            "ALTER TABLE context_packets "
            "ADD COLUMN artifact_ids_json TEXT NOT NULL DEFAULT '[]'"
        )
        conn.commit()
    except Exception:
        pass  # column already present in fresh or previously-migrated DB
    return conn


# --- tiny query helpers -----------------------------------------------------
# These exist so callers never hand-roll cursor bookkeeping. They are not an ORM
# and are not trying to become one.


def execute(
    conn: sqlite3.Connection, sql: str, params: Sequence[Any] = (), commit: bool = True
) -> int:
    """Run a write. Returns lastrowid.

    `commit=False` leaves the write inside the caller's transaction. Without it
    a multi-statement operation cannot be made atomic, because this helper's own
    commit ends the enclosing transaction after the first statement -- so a later
    rollback finds nothing to undo.
    """
    cur = conn.execute(sql, params)
    if commit:
        conn.commit()
    return int(cur.lastrowid or 0)


def query(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> list[sqlite3.Row]:
    return list(conn.execute(sql, params).fetchall())


def query_one(conn: sqlite3.Connection, sql: str, params: Sequence[Any] = ()) -> sqlite3.Row | None:
    return conn.execute(sql, params).fetchone()


# --- domain-level writes ----------------------------------------------------


def create_project(conn: sqlite3.Connection, name: str, preferences_text: str = "") -> int:
    return execute(
        conn,
        "INSERT INTO projects (name, preferences_text, created_at) VALUES (?, ?, ?)",
        (name, preferences_text, now()),
    )


def create_conversation(conn: sqlite3.Connection, project_id: int, title: str) -> int:
    return execute(
        conn,
        "INSERT INTO conversations (project_id, title, created_at) VALUES (?, ?, ?)",
        (project_id, title, now()),
    )


def add_message(
    conn: sqlite3.Connection,
    conversation_id: int,
    role: str,
    content: str,
    provider: str | None = None,
    model: str | None = None,
    token_count: int | None = None,
) -> int:
    return execute(
        conn,
        """INSERT INTO messages
           (conversation_id, role, content, provider, model, token_count, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (conversation_id, role, content, provider, model, token_count, now()),
    )


def get_messages(conn: sqlite3.Connection, conversation_id: int) -> list[sqlite3.Row]:
    return query(
        conn,
        "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
        (conversation_id,),
    )


def get_or_create_default(conn: sqlite3.Connection) -> tuple[int, int]:
    """Convenience for the UI: first project + its first conversation, created on demand."""
    proj = query_one(conn, "SELECT id FROM projects ORDER BY id ASC LIMIT 1")
    project_id = proj["id"] if proj else create_project(conn, "Default project")
    convo = query_one(
        conn,
        "SELECT id FROM conversations WHERE project_id = ? ORDER BY id ASC LIMIT 1",
        (project_id,),
    )
    conversation_id = convo["id"] if convo else create_conversation(conn, project_id, "Main")
    return int(project_id), int(conversation_id)


def bootstrap(path: str | Path | None = None) -> sqlite3.Connection:
    return init_db(connect(path))


# --- artifact helpers -------------------------------------------------------


def upsert_artifact(
    conn: sqlite3.Connection, project_id: int, path: str, content: str
) -> int:
    """Add or replace an artifact. The new version becomes in_focus; old
    versions of the same path are defocused so exactly one version is active
    at a time.

    `version` is a monotone counter per (project, path). Keeping old rows lets
    the audit trail show what content was in context for a given packet.
    """
    import hashlib

    content_hash = hashlib.sha256(content.encode()).hexdigest()
    row = query_one(
        conn,
        "SELECT MAX(version) AS v FROM artifacts WHERE project_id = ? AND path = ?",
        (project_id, path),
    )
    version = ((row["v"] if row and row["v"] is not None else 0)) + 1

    # Defocus all previous versions of this path before inserting the new one.
    execute(
        conn,
        "UPDATE artifacts SET in_focus = 0 WHERE project_id = ? AND path = ?",
        (project_id, path),
        commit=False,
    )
    new_id = execute(
        conn,
        """INSERT INTO artifacts
           (project_id, path, version, content, content_hash, in_focus, created_at)
           VALUES (?, ?, ?, ?, ?, 1, ?)""",
        (project_id, path, version, content, content_hash, now()),
    )
    return new_id


def get_focused_artifacts(conn: sqlite3.Connection, project_id: int):
    """In-focus artifacts for this project, ordered by insertion (oldest first).

    The ordering is stable so packet assembly is deterministic: the same set
    of artifacts always produces the same rendered text.
    """
    from .models import Artifact

    rows = query(
        conn,
        "SELECT * FROM artifacts WHERE project_id = ? AND in_focus = 1 ORDER BY id ASC",
        (project_id,),
    )
    return [Artifact.from_row(r) for r in rows]


def get_all_artifacts(conn: sqlite3.Connection, project_id: int):
    """Latest version of each artifact path for this project.

    Used by the UI to display the full artifact list regardless of focus state.
    """
    from .models import Artifact

    rows = query(
        conn,
        """SELECT a.* FROM artifacts a
           INNER JOIN (
               SELECT path, MAX(version) AS max_v
               FROM artifacts WHERE project_id = ? GROUP BY path
           ) m ON a.path = m.path AND a.version = m.max_v
           WHERE a.project_id = ?
           ORDER BY a.path ASC""",
        (project_id, project_id),
    )
    return [Artifact.from_row(r) for r in rows]


def set_artifact_focus(
    conn: sqlite3.Connection, artifact_id: int, in_focus: bool
) -> None:
    """Toggle whether an artifact contributes to the context packet."""
    execute(
        conn,
        "UPDATE artifacts SET in_focus = ? WHERE id = ?",
        (1 if in_focus else 0, artifact_id),
    )


__all__ = [
    "SCHEMA",
    "now",
    "connect",
    "init_db",
    "bootstrap",
    "execute",
    "query",
    "query_one",
    "create_project",
    "create_conversation",
    "add_message",
    "get_messages",
    "get_or_create_default",
    "upsert_artifact",
    "get_focused_artifacts",
    "get_all_artifacts",
    "set_artifact_focus",
]
