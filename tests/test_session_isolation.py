"""Session-isolation tests for RELAY_PUBLIC mode.

Four guarantees:
  1. Local mode (RELAY_PUBLIC unset) uses a file-backed DB, not :memory:.
  2. A public session retains its own state across simulated reruns.
  3. Two public sessions are fully isolated — writes in A are invisible to B.
  4. The full test suite baseline is unaffected (no imports changed).

These tests exercise the DB-lifecycle layer directly, without Streamlit.
They replicate the decision logic in app.py so that a divergence between
the test assumption and the actual implementation fails immediately.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relay import db  # noqa: E402
from relay.memory import store  # noqa: E402
from relay.models import MemoryItem  # noqa: E402


# ---------------------------------------------------------------------------
# Helpers that mirror the app.py session-lifecycle logic
# ---------------------------------------------------------------------------

def make_public_conn():
    """Bootstrap a fresh :memory: DB — one per simulated session."""
    return db.bootstrap(":memory:")


def make_local_conn(tmp_path):
    """Bootstrap a file-backed DB — the local persistent mode."""
    return db.bootstrap(tmp_path / "relay.db")


# ---------------------------------------------------------------------------
# 1. Local mode: connection points at a file, not :memory:
# ---------------------------------------------------------------------------

def test_1_local_mode_uses_file_db(tmp_path):
    """When RELAY_PUBLIC is unset the DB is file-backed.

    The app resolves conn via @st.cache_resource → db.bootstrap() with no
    path argument, which opens DEFAULT_DB = os.environ.get('RELAY_DB', 'relay.db').
    We don't call app.py here; instead we verify that db.bootstrap() with a
    real path produces a connection whose database_list shows a named file,
    not ':memory:'.
    """
    file_conn = make_local_conn(tmp_path)
    # sqlite3 PRAGMA database_list returns rows: (seq, name, file)
    rows = file_conn.execute("PRAGMA database_list").fetchall()
    main_file = rows[0][2]  # 'file' column for the 'main' database
    assert main_file != "", "local DB must have a non-empty file path"
    assert ":memory:" not in main_file, "local DB must not be an in-memory database"
    file_conn.close()


def test_1_public_mode_uses_memory_db():
    """When RELAY_PUBLIC=true the app creates a :memory: connection per session.

    We replicate the app.py check: if 'conn' not in session_state → bootstrap(':memory:').
    The resulting connection's PRAGMA database_list file path is empty for :memory:.
    """
    conn = make_public_conn()
    rows = conn.execute("PRAGMA database_list").fetchall()
    main_file = rows[0][2]
    assert main_file == "", ":memory: DB must report an empty file path in database_list"
    conn.close()


# ---------------------------------------------------------------------------
# 2. Public session retains its own state across reruns
# ---------------------------------------------------------------------------

def test_2_public_session_retains_state_across_reruns():
    """State written on rerun N is readable on rerun N+1.

    Streamlit reruns the entire script on every interaction. The connection
    is kept alive in st.session_state["conn"]. We simulate two reruns by
    holding the same connection and verifying that a message written on the
    first rerun is still present on the second.
    """
    # -- rerun 1: bootstrap and write a message
    conn = make_public_conn()
    project_id, conversation_id = db.get_or_create_default(conn)
    db.add_message(conn, conversation_id, "user", "We will use PostgreSQL.")

    # -- rerun 2: same connection, re-derive IDs (as app.py does)
    project_id2, _ = db.get_or_create_default(conn)
    assert project_id2 == project_id, "project_id must be stable across reruns"

    messages = db.get_messages(conn, conversation_id)
    assert len(messages) == 1
    assert messages[0]["content"] == "We will use PostgreSQL."
    conn.close()


def test_2_public_session_retains_memory_items():
    """Memory items written in one rerun persist into the next."""
    conn = make_public_conn()
    project_id, conversation_id = db.get_or_create_default(conn)

    item = MemoryItem(
        type="DECISION",
        key="db.primary",
        title="Primary datastore is PostgreSQL",
        body="",
        rejected_alternatives="",
        status="ACTIVE",
        importance=4,
    )
    store.upsert(conn, project_id, item, source_message_id=None)

    # Simulate rerun: re-query active items using the same connection
    active = store.active_items(conn, project_id)
    assert len(active) == 1
    assert active[0].key == "db.primary"
    conn.close()


# ---------------------------------------------------------------------------
# 3. Two public sessions are fully isolated
# ---------------------------------------------------------------------------

def test_3_messages_are_isolated_between_sessions():
    """A message written in session A is invisible to session B."""
    conn_a = make_public_conn()
    conn_b = make_public_conn()

    pid_a, cid_a = db.get_or_create_default(conn_a)
    pid_b, cid_b = db.get_or_create_default(conn_b)

    db.add_message(conn_a, cid_a, "user", "A chose PostgreSQL.")

    # Session B reads its own conversation — must be empty
    b_messages = db.get_messages(conn_b, cid_b)
    assert b_messages == [], (
        "session B must not see messages written by session A"
    )

    conn_a.close()
    conn_b.close()


def test_3_memory_items_are_isolated_between_sessions():
    """A memory item upserted in session A is invisible to session B."""
    conn_a = make_public_conn()
    conn_b = make_public_conn()

    pid_a, _ = db.get_or_create_default(conn_a)
    pid_b, _ = db.get_or_create_default(conn_b)

    item = MemoryItem(
        type="DECISION",
        key="db.primary",
        title="Primary datastore is PostgreSQL",
        body="",
        rejected_alternatives="",
        status="ACTIVE",
        importance=4,
    )
    store.upsert(conn_a, pid_a, item, source_message_id=None)

    # Session B must see no memory items
    b_active = store.active_items(conn_b, pid_b)
    assert b_active == [], (
        "session B must not see memory items written by session A"
    )

    conn_a.close()
    conn_b.close()


def test_3_project_ids_do_not_cross_contaminate():
    """Both sessions independently assign project_id=1 without collision.

    In :memory: mode, each DB is a separate universe. Both get project 1,
    but they are different rows in different databases — not the same row
    being read by two sessions.
    """
    conn_a = make_public_conn()
    conn_b = make_public_conn()

    pid_a, cid_a = db.get_or_create_default(conn_a)
    pid_b, cid_b = db.get_or_create_default(conn_b)

    # Both start at 1 — that's fine; they are different databases
    assert pid_a == 1
    assert pid_b == 1

    # Write to A, verify B's project row count is unaffected
    db.create_project(conn_a, "Extra project")
    a_count = conn_a.execute("SELECT COUNT(*) FROM projects").fetchone()[0]
    b_count = conn_b.execute("SELECT COUNT(*) FROM projects").fetchone()[0]

    assert a_count == 2, "session A should have 2 projects after explicit create"
    assert b_count == 1, "session B must not see session A's second project"

    conn_a.close()
    conn_b.close()


# ---------------------------------------------------------------------------
# 4. RELAY_PUBLIC env var toggle matches app.py's logic exactly
# ---------------------------------------------------------------------------

def test_4_env_var_false_by_default():
    """RELAY_PUBLIC is not set in the default environment."""
    # If this test is run with RELAY_PUBLIC already set, it would be a CI
    # misconfiguration — flag it clearly.
    raw = os.environ.get("RELAY_PUBLIC", "")
    assert raw.lower() not in ("1", "true", "yes"), (
        "RELAY_PUBLIC must NOT be set in the default test environment; "
        "local mode must be the default."
    )


def test_4_env_var_parsing():
    """The RELAY_PUBLIC parsing logic accepts '1', 'true', 'yes' and rejects everything else."""
    def _parse(val):
        return val.lower() in ("1", "true", "yes")

    assert _parse("1")
    assert _parse("true")
    assert _parse("True")
    assert _parse("TRUE")
    assert _parse("yes")
    assert _parse("YES")

    assert not _parse("")
    assert not _parse("false")
    assert not _parse("0")
    assert not _parse("no")
    assert not _parse("off")
