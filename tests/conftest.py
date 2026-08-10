from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relay import db  # noqa: E402

LIVE = os.environ.get("RELAY_LIVE_TESTS") == "1"


def calling_is_free(adapter) -> bool:
    """True when `complete()` on this adapter costs nothing and touches nothing.

    Some checks -- "does the adapter mutate the caller's list?" -- want to
    invoke `complete()` and do not care whether it succeeds. Those must not fire
    real, billable requests just because the developer happens to have a key in
    .env, so anything network-backed is off limits unless RELAY_LIVE_TESTS=1.
    """
    return LIVE or not adapter.available()


@pytest.fixture()
def conn():
    """In-memory database, fresh per test.

    The matrix suites build hundreds of throwaway conversations; putting those
    on disk cost more wall time than the assertions did. Tests that specifically
    exercise persistence across a reopen create their own file-backed database
    from tmp_path instead -- see test_restart_reloads_transcript.
    """
    c = db.bootstrap(":memory:")
    yield c
    c.close()


@pytest.fixture()
def project(conn):
    return db.create_project(conn, "Test project", "Terse answers. No preamble.")


@pytest.fixture()
def conversation(conn, project):
    return db.create_conversation(conn, project, "Main")
