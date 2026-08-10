"""Insert and read back every table, including the FK that points at itself."""

from __future__ import annotations

import json

from relay import db
from relay.models import Artifact, MemoryItem, Message, Packet


def test_project_and_conversation_roundtrip(conn):
    pid = db.create_project(conn, "Relay", "Prefers short answers.")
    cid = db.create_conversation(conn, pid, "Main")

    proj = db.query_one(conn, "SELECT * FROM projects WHERE id = ?", (pid,))
    assert proj["name"] == "Relay"
    assert proj["preferences_text"] == "Prefers short answers."
    assert proj["created_at"]

    convo = db.query_one(conn, "SELECT * FROM conversations WHERE id = ?", (cid,))
    assert convo["project_id"] == pid


def test_messages_roundtrip(conn, conversation):
    a = db.add_message(conn, conversation, "user", "pick a datastore")
    b = db.add_message(
        conn, conversation, "assistant", "postgres", provider="mock",
        model="mock-1", token_count=7,
    )
    rows = db.get_messages(conn, conversation)
    assert [r["id"] for r in rows] == [a, b]

    msg = Message.from_row(rows[1])
    assert msg.role == "assistant"
    assert msg.provider == "mock"
    assert msg.token_count == 7
    assert msg.as_turn() == {"role": "assistant", "content": "postgres"}


def test_memory_items_roundtrip_with_supersession_pointer(conn, project, conversation):
    src = db.add_message(conn, conversation, "user", "use mongo")
    old = db.execute(
        conn,
        """INSERT INTO memory_items
           (project_id, type, key, title, body, rejected_alternatives, status,
            importance, source_message_id, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (project, "DECISION", "datastore.primary", "MongoDB", "early choice",
         "", "ACTIVE", 4, src, db.now(), db.now()),
    )
    new = db.execute(
        conn,
        """INSERT INTO memory_items
           (project_id, type, key, title, body, rejected_alternatives, status,
            importance, source_message_id, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (project, "DECISION", "datastore.primary", "PostgreSQL", "relational queries",
         "MongoDB - schema churn", "ACTIVE", 4, src, db.now(), db.now()),
    )
    db.execute(
        conn,
        "UPDATE memory_items SET status='SUPERSEDED', superseded_by=? WHERE id=?",
        (new, old),
    )

    rows = db.query(
        conn, "SELECT * FROM memory_items WHERE project_id=? ORDER BY id", (project,)
    )
    items = [MemoryItem.from_row(r) for r in rows]
    assert items[0].status == "SUPERSEDED"
    assert items[0].superseded_by == new
    assert items[1].status == "ACTIVE"
    assert items[1].rejected_alternatives.startswith("MongoDB")


def test_artifacts_roundtrip_and_unique_version(conn, project):
    for version in (1, 2):
        db.execute(
            conn,
            """INSERT INTO artifacts
               (project_id, path, version, content, content_hash, in_focus, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (project, "relay/db.py", version, f"v{version}", f"h{version}", 1, db.now()),
        )
    rows = db.query(conn, "SELECT * FROM artifacts ORDER BY version", ())
    assert [Artifact.from_row(r).version for r in rows] == [1, 2]

    import sqlite3
    import pytest

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            conn,
            """INSERT INTO artifacts
               (project_id, path, version, content, content_hash, in_focus, created_at)
               VALUES (?,?,?,?,?,?,?)""",
            (project, "relay/db.py", 1, "dupe", "h1", 0, db.now()),
        )


def test_context_packets_roundtrip(conn, conversation):
    pid = db.execute(
        conn,
        """INSERT INTO context_packets
           (conversation_id, strategy, budget, rendered_text, token_count,
            section_tokens_json, selected_item_ids_json, build_ms, created_at)
           VALUES (?,?,?,?,?,?,?,?,?)""",
        (conversation, "full_transcript", 24000, "[PREAMBLE]\nx", 12,
         json.dumps({"PREAMBLE": 12}), json.dumps([3, 4]), 5, db.now()),
    )
    packet = Packet.from_row(
        db.query_one(conn, "SELECT * FROM context_packets WHERE id = ?", (pid,))
    )
    assert packet.section_tokens == {"PREAMBLE": 12}
    assert packet.selected_item_ids == [3, 4]
    assert packet.strategy == "full_transcript"


def test_foreign_keys_enforced(conn):
    import sqlite3
    import pytest

    with pytest.raises(sqlite3.IntegrityError):
        db.add_message(conn, 9999, "user", "orphan")


def test_restart_reloads_transcript(tmp_path):
    """The persistence claim: close the handle, reopen, transcript is intact."""
    path = tmp_path / "restart.db"
    c1 = db.bootstrap(path)
    pid = db.create_project(c1, "P")
    cid = db.create_conversation(c1, pid, "Main")
    for i in range(10):
        db.add_message(c1, cid, "user" if i % 2 == 0 else "assistant", f"turn {i}")
    c1.close()

    c2 = db.connect(path)
    rows = db.get_messages(c2, cid)
    assert len(rows) == 10
    assert rows[-1]["content"] == "turn 9"
    c2.close()
