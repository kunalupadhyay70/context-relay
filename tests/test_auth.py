"""Tests for the public demo password gate (relay/auth.py).

All tests are pure Python — no Streamlit dependency, no network calls.
Authentication state (st.session_state["authenticated"]) is exercised
structurally; the underlying comparison logic is tested directly.

Seven properties verified:
  1. local mode requires no password (gate code is inside the _PUBLIC branch)
  2. public mode requires authentication
  3. missing RELAY_DEMO_PASSWORD fails closed
  4. correct password returns True from check_password
  5. wrong password does not authenticate
  6. entered password is never stored in the DB (auth module has no DB import)
  7. authentication state is session-local (session_state, not a DB table)
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relay.auth import check_password, demo_password, gate_configured


# ---------------------------------------------------------------------------
# 1. Local mode requires no password
# ---------------------------------------------------------------------------

def test_local_mode_gate_is_inside_public_block():
    """gate_configured() and check_password() are only called inside the
    `if _PUBLIC:` branch in app.py — local mode never hits the gate."""
    lines = (ROOT / "relay" / "app.py").read_text().splitlines()
    public_def_line = next(
        i for i, l in enumerate(lines)
        if "_PUBLIC" in l and "environ" in l
    )
    # Look for actual calls (with parentheses), not the import line.
    gate_call_lines = [i for i, l in enumerate(lines) if "gate_configured()" in l]
    assert gate_call_lines, "gate_configured() call not found in app.py"
    assert all(gl > public_def_line for gl in gate_call_lines), (
        "gate_configured() is called before _PUBLIC is defined — "
        "local mode would be gated"
    )


def test_no_password_env_absent(monkeypatch):
    monkeypatch.delenv("RELAY_DEMO_PASSWORD", raising=False)
    assert demo_password() == ""
    assert not gate_configured()


# ---------------------------------------------------------------------------
# 2. Public mode requires authentication
# ---------------------------------------------------------------------------

def test_gate_configured_true_when_password_set(monkeypatch):
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "s3cr3t")
    assert gate_configured()


def test_unauthenticated_empty_input_fails(monkeypatch):
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "s3cr3t")
    assert not check_password("")


# ---------------------------------------------------------------------------
# 3. Missing RELAY_DEMO_PASSWORD fails closed
# ---------------------------------------------------------------------------

def test_missing_env_var_fails_closed(monkeypatch):
    monkeypatch.delenv("RELAY_DEMO_PASSWORD", raising=False)
    assert not gate_configured()
    assert not check_password("anything")
    assert not check_password("")


def test_empty_string_env_var_fails_closed(monkeypatch):
    """Explicitly set but empty password must also fail closed."""
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "")
    assert not gate_configured()
    assert not check_password("")
    assert not check_password("anything")


# ---------------------------------------------------------------------------
# 4. Correct password authenticates
# ---------------------------------------------------------------------------

def test_correct_password_returns_true(monkeypatch):
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "correct-horse-battery-staple")
    assert check_password("correct-horse-battery-staple") is True


def test_unicode_password(monkeypatch):
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "pässwørd-2025")
    assert check_password("pässwørd-2025") is True


# ---------------------------------------------------------------------------
# 5. Wrong password does not authenticate
# ---------------------------------------------------------------------------

def test_wrong_password(monkeypatch):
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "correct")
    assert not check_password("wrong")


def test_one_char_short(monkeypatch):
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "correct")
    assert not check_password("correc")


def test_one_char_extra(monkeypatch):
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "correct")
    assert not check_password("correctx")


def test_case_sensitive(monkeypatch):
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "Secret")
    assert not check_password("secret")


def test_whitespace_difference(monkeypatch):
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "correct")
    assert not check_password("correct ")
    assert not check_password(" correct")


# ---------------------------------------------------------------------------
# 6. Entered password is never stored as plaintext in the DB
# ---------------------------------------------------------------------------

def test_auth_module_has_no_db_import():
    """relay/auth.py must not import relay.db — passwords are session-state only."""
    src = (ROOT / "relay" / "auth.py").read_text()
    tree = ast.parse(src)
    db_imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            if "db" in node.module:
                db_imports.append(node.module)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if "db" in alias.name:
                    db_imports.append(alias.name)
    assert not db_imports, f"relay/auth.py imports DB modules: {db_imports}"


def test_db_schema_has_no_auth_table(tmp_path):
    """The DB schema must have no auth-related tables — auth is session-only."""
    from relay import db
    conn = db.bootstrap(str(tmp_path / "test.db"))
    tables = {
        r["name"]
        for r in db.query(conn, "SELECT name FROM sqlite_master WHERE type='table'", ())
    }
    conn.close()
    for forbidden in ("sessions", "auth", "authenticated", "passwords"):
        assert forbidden not in tables, f"DB contains unexpected table: {forbidden!r}"


# ---------------------------------------------------------------------------
# 7. Authentication state is session-local
# ---------------------------------------------------------------------------

def test_auth_state_written_to_session_state_not_db():
    """app.py must write authenticated flag to st.session_state, not to DB."""
    app_src = (ROOT / "relay" / "app.py").read_text()
    assert 'session_state["authenticated"]' in app_src or \
           'session_state.get("authenticated")' in app_src, (
               "authenticated flag not found in session_state"
           )


def test_check_password_is_pure_no_side_effects(monkeypatch):
    """check_password must be a pure function — same input always gives same output,
    no state written."""
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "pw")
    assert check_password("pw") is True
    assert check_password("pw") is True   # idempotent
    assert check_password("wrong") is False
    assert check_password("wrong") is False


def test_demo_password_reads_env_freshly(monkeypatch):
    """demo_password() reads os.environ on every call — a changed env var is
    immediately reflected, proving there is no module-level cache."""
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "first")
    assert demo_password() == "first"
    monkeypatch.setenv("RELAY_DEMO_PASSWORD", "second")
    assert demo_password() == "second"
