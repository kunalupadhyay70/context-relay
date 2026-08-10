"""Storage-layer properties.

The `messages` table is the source of truth for the whole project. If content
does not come back byte-identical, every downstream claim about supersession and
retrieval is built on sand, so the roundtrip is checked against the same
adversarial payloads the normalization layer sees.
"""

from __future__ import annotations

import sqlite3

import pytest

from relay import db
from relay.models import MemoryItem, Message

PAYLOADS = [
    pytest.param("", id="empty"),
    pytest.param("plain ascii", id="ascii"),
    pytest.param("héllo wörld", id="diacritics"),
    pytest.param("日本語のテキスト", id="japanese"),
    pytest.param("🧠🔁📦", id="emoji-astral"),
    pytest.param("مرحبا بالعالم", id="rtl-arabic"),
    pytest.param("line1\nline2\r\nline3", id="mixed-eol"),
    pytest.param("tab\there", id="tab"),
    pytest.param("'; DROP TABLE messages; --", id="sql-injection"),
    pytest.param('{"nested": {"json": [1, 2]}}', id="json"),
    pytest.param("x" * 100_000, id="100kb"),
    pytest.param("null\x00byte", id="null-byte"),
    pytest.param("  leading and trailing  ", id="whitespace-preserved"),
    pytest.param("100% \\ backslash \" quote '", id="escapes"),
]

ROLES = ["user", "assistant", "system"]


@pytest.fixture()
def convo(conn):
    pid = db.create_project(conn, "P")
    return db.create_conversation(conn, pid, "M")


@pytest.mark.parametrize("payload", PAYLOADS)
@pytest.mark.parametrize("role", ROLES)
def test_message_content_roundtrips_byte_identical(conn, convo, payload, role):
    mid = db.add_message(conn, convo, role, payload)
    row = db.query_one(conn, "SELECT * FROM messages WHERE id = ?", (mid,))
    assert row["content"] == payload
    assert row["role"] == role
    assert Message.from_row(row).content == payload


@pytest.mark.parametrize("payload", PAYLOADS)
def test_memory_item_fields_roundtrip(conn, payload):
    pid = db.create_project(conn, "P")
    mid = db.execute(
        conn,
        """INSERT INTO memory_items
           (project_id, type, key, title, body, rejected_alternatives, status,
            importance, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (pid, "DECISION", "some.key", payload, payload, payload, "ACTIVE", 3,
         db.now(), db.now()),
    )
    item = MemoryItem.from_row(
        db.query_one(conn, "SELECT * FROM memory_items WHERE id = ?", (mid,))
    )
    assert item.title == payload
    assert item.body == payload
    assert item.rejected_alternatives == payload


@pytest.mark.parametrize("payload", PAYLOADS)
def test_project_preferences_roundtrip(conn, payload):
    pid = db.create_project(conn, "P", payload)
    row = db.query_one(conn, "SELECT * FROM projects WHERE id = ?", (pid,))
    assert row["preferences_text"] == payload


# --- ordering and append-only behaviour -------------------------------------


def test_messages_come_back_in_insertion_order(conn, convo):
    ids = [db.add_message(conn, convo, "user", f"m{i}") for i in range(50)]
    rows = db.get_messages(conn, convo)
    assert [r["id"] for r in rows] == ids
    assert [r["content"] for r in rows] == [f"m{i}" for i in range(50)]


def test_conversations_are_isolated(conn):
    pid = db.create_project(conn, "P")
    a = db.create_conversation(conn, pid, "A")
    b = db.create_conversation(conn, pid, "B")
    db.add_message(conn, a, "user", "in A")
    db.add_message(conn, b, "user", "in B")

    assert [r["content"] for r in db.get_messages(conn, a)] == ["in A"]
    assert [r["content"] for r in db.get_messages(conn, b)] == ["in B"]


def test_timestamps_are_sortable_iso_strings(conn, convo):
    db.add_message(conn, convo, "user", "first")
    row = db.query_one(conn, "SELECT * FROM messages ORDER BY id DESC LIMIT 1")
    stamp = row["created_at"]
    assert stamp.count("-") >= 2 and "T" in stamp
    assert sorted([stamp, "1999-01-01T00:00:00+00:00"])[0].startswith("1999")


# --- referential integrity ---------------------------------------------------


@pytest.mark.parametrize(
    "sql,params",
    [
        pytest.param(
            "INSERT INTO conversations (project_id, title, created_at) VALUES (?,?,?)",
            (9999, "orphan", "now"),
            id="conversation-without-project",
        ),
        pytest.param(
            "INSERT INTO messages (conversation_id, role, content, created_at) VALUES (?,?,?,?)",
            (9999, "user", "orphan", "now"),
            id="message-without-conversation",
        ),
        pytest.param(
            """INSERT INTO memory_items
               (project_id, type, key, title, status, importance, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (9999, "FACT", "k", "t", "ACTIVE", 3, "now", "now"),
            id="item-without-project",
        ),
        pytest.param(
            """INSERT INTO artifacts
               (project_id, path, version, content, content_hash, created_at)
               VALUES (?,?,?,?,?,?)""",
            (9999, "p.py", 1, "c", "h", "now"),
            id="artifact-without-project",
        ),
        pytest.param(
            """INSERT INTO context_packets
               (conversation_id, strategy, budget, rendered_text, token_count, created_at)
               VALUES (?,?,?,?,?,?)""",
            (9999, "full_transcript", 100, "t", 1, "now"),
            id="packet-without-conversation",
        ),
    ],
)
def test_orphan_rows_are_rejected(conn, sql, params):
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(conn, sql, params)


def test_supersession_chain_of_three_resolves_to_one_active(conn):
    """The Slice 1 shape, checked at the storage layer before the extractor
    exists: a key revised twice leaves exactly one ACTIVE row and a walkable
    chain back through both predecessors."""
    pid = db.create_project(conn, "P")

    def insert(title: str) -> int:
        return db.execute(
            conn,
            """INSERT INTO memory_items
               (project_id, type, key, title, body, status, importance, created_at, updated_at)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (pid, "DECISION", "datastore.primary", title, title, "ACTIVE", 4,
             db.now(), db.now()),
        )

    first, second, third = insert("MongoDB"), insert("MySQL"), insert("PostgreSQL")
    db.execute(
        conn, "UPDATE memory_items SET status='SUPERSEDED', superseded_by=? WHERE id=?",
        (second, first),
    )
    db.execute(
        conn, "UPDATE memory_items SET status='SUPERSEDED', superseded_by=? WHERE id=?",
        (third, second),
    )

    active = db.query(
        conn,
        "SELECT * FROM memory_items WHERE project_id=? AND key=? AND status='ACTIVE'",
        (pid, "datastore.primary"),
    )
    assert len(active) == 1
    assert active[0]["title"] == "PostgreSQL"

    # walk the chain forward from the oldest
    node, hops = first, 0
    while True:
        row = db.query_one(conn, "SELECT * FROM memory_items WHERE id=?", (node,))
        if row["superseded_by"] is None:
            break
        node, hops = row["superseded_by"], hops + 1
        assert hops <= 5, "supersession chain does not terminate"
    assert node == third
    assert hops == 2


def test_artifact_version_uniqueness_is_per_path(conn):
    pid = db.create_project(conn, "P")
    for path in ("a.py", "b.py"):
        for version in (1, 2):
            db.execute(
                conn,
                """INSERT INTO artifacts
                   (project_id, path, version, content, content_hash, created_at)
                   VALUES (?,?,?,?,?,?)""",
                (pid, path, version, "c", "h", db.now()),
            )
    assert len(db.query(conn, "SELECT * FROM artifacts", ())) == 4

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            conn,
            """INSERT INTO artifacts
               (project_id, path, version, content, content_hash, created_at)
               VALUES (?,?,?,?,?,?)""",
            (pid, "a.py", 1, "dupe", "h", db.now()),
        )


def test_schema_is_idempotent(conn):
    """init_db runs on every start; a second run must not error or wipe data."""
    pid = db.create_project(conn, "P")
    db.init_db(conn)
    db.init_db(conn)
    assert db.query_one(conn, "SELECT * FROM projects WHERE id=?", (pid,)) is not None


def test_expected_tables_exist_and_no_others(conn):
    rows = db.query(
        conn, "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'", ()
    )
    names = {r["name"] for r in rows}
    assert names == {
        "projects", "conversations", "messages",
        "memory_items", "artifacts", "context_packets",
    }
    # segments and embeddings are December work; empty tables invite early filling
    assert "segments" not in names
    assert "embeddings" not in names


def test_memory_index_exists():
    """The (project_id, key, status) lookup runs on every extraction in Slice 1."""
    conn = db.bootstrap(":memory:")
    rows = db.query(conn, "SELECT name FROM sqlite_master WHERE type='index'", ())
    assert any("memory_project_key_status" in r["name"] for r in rows)
    conn.close()
