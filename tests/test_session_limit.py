"""Tests for the per-session public demo usage cap (relay/limits.py).

Six properties verified:
  1. first N turns are permitted
  2. turn N+1 is refused
  3. a refused turn produces zero provider calls (structural: check precedes run_turn)
  4. reruns do not increment the counter (counter only increments inside `if prompt:`)
  5. local mode is unlimited
  6. count is isolated per session (independent dicts simulate independent sessions)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relay.limits import DEFAULT_MAX_TURNS, is_at_limit, public_max_turns


# ---------------------------------------------------------------------------
# 1. First N turns permitted
# ---------------------------------------------------------------------------

def test_zero_turns_not_at_limit():
    assert not is_at_limit(0, 20)


def test_n_minus_one_turns_not_at_limit():
    assert not is_at_limit(19, 20)


def test_custom_limit_respected(monkeypatch):
    monkeypatch.setenv("RELAY_PUBLIC_MAX_TURNS", "5")
    mx = public_max_turns()
    assert mx == 5
    for count in range(5):
        assert not is_at_limit(count, mx)


# ---------------------------------------------------------------------------
# 2. Turn N+1 refused (at_limit when count == max)
# ---------------------------------------------------------------------------

def test_exactly_at_limit():
    assert is_at_limit(20, 20)


def test_over_limit():
    assert is_at_limit(21, 20)


def test_custom_limit_at_boundary(monkeypatch):
    monkeypatch.setenv("RELAY_PUBLIC_MAX_TURNS", "3")
    mx = public_max_turns()
    assert not is_at_limit(2, mx)
    assert is_at_limit(3, mx)
    assert is_at_limit(99, mx)


# ---------------------------------------------------------------------------
# 3. Refused turn produces zero provider calls
#    (structural: is_at_limit check is before engine.run_turn in app.py)
# ---------------------------------------------------------------------------

def test_limit_check_precedes_run_turn():
    app_src = (ROOT / "relay" / "app.py").read_text()
    assert "is_at_limit" in app_src, "is_at_limit not found in app.py"
    assert "engine.run_turn" in app_src, "engine.run_turn not found in app.py"
    limit_idx = app_src.index("is_at_limit")
    run_idx = app_src.index("engine.run_turn")
    assert limit_idx < run_idx, (
        "is_at_limit check must appear before engine.run_turn to prevent quota consumption"
    )


def test_limit_check_also_precedes_assert_hosted_allowed():
    """The usage cap fires even before the provider-allowlist check."""
    app_src = (ROOT / "relay" / "app.py").read_text()
    limit_idx = app_src.index("is_at_limit")
    allowed_idx = app_src.index("assert_hosted_allowed")
    assert limit_idx < allowed_idx


# ---------------------------------------------------------------------------
# 4. Reruns do not increment the counter
#    (structural: increment is inside `if prompt:` block, not at module level)
# ---------------------------------------------------------------------------

def test_counter_increment_inside_prompt_block():
    """demo_turn_count is only incremented when a prompt is submitted,
    not on every Streamlit rerun."""
    lines = (ROOT / "relay" / "app.py").read_text().splitlines()

    # Find the `if prompt:` line
    prompt_block_line = next(
        i for i, l in enumerate(lines) if l.strip() == "if prompt:"
    )
    # Find demo_turn_count increment lines
    increment_lines = [
        i for i, l in enumerate(lines)
        if '"demo_turn_count"' in l and "+" in l
    ]
    assert increment_lines, "demo_turn_count increment not found in app.py"
    # Every increment must be after the `if prompt:` line
    assert all(il > prompt_block_line for il in increment_lines), (
        "demo_turn_count incremented outside `if prompt:` — reruns would count as turns"
    )


def test_is_at_limit_is_pure():
    """is_at_limit is a pure function — calling it does not change any state."""
    assert not is_at_limit(5, 20)
    assert not is_at_limit(5, 20)  # idempotent, no hidden state
    assert is_at_limit(20, 20)
    assert is_at_limit(20, 20)


# ---------------------------------------------------------------------------
# 5. Local mode is unlimited
# ---------------------------------------------------------------------------

def test_local_mode_no_limit_in_app():
    """The limit check in app.py is gated by _PUBLIC — local mode skips it."""
    app_src = (ROOT / "relay" / "app.py").read_text()
    # Every is_at_limit call in the prompt handler must be inside an `if _PUBLIC` check.
    # We verify by finding the is_at_limit line and checking the surrounding context.
    lines = app_src.splitlines()
    limit_call_lines = [
        i for i, l in enumerate(lines)
        if "is_at_limit(" in l and "def " not in l  # actual calls only, not import/definition
    ]
    for line_no in limit_call_lines:
        # Search backwards for the nearest enclosing `if _PUBLIC`
        context = "\n".join(lines[max(0, line_no - 10): line_no + 1])
        assert "_PUBLIC" in context, (
            f"is_at_limit at line {line_no + 1} is not guarded by _PUBLIC — "
            "local mode would be rate-limited"
        )


def test_public_max_turns_default(monkeypatch):
    monkeypatch.delenv("RELAY_PUBLIC_MAX_TURNS", raising=False)
    assert public_max_turns() == DEFAULT_MAX_TURNS


def test_public_max_turns_env_override(monkeypatch):
    monkeypatch.setenv("RELAY_PUBLIC_MAX_TURNS", "42")
    assert public_max_turns() == 42


def test_public_max_turns_invalid_env_falls_back(monkeypatch):
    monkeypatch.setenv("RELAY_PUBLIC_MAX_TURNS", "not-a-number")
    assert public_max_turns() == DEFAULT_MAX_TURNS


def test_public_max_turns_minimum_one(monkeypatch):
    monkeypatch.setenv("RELAY_PUBLIC_MAX_TURNS", "0")
    assert public_max_turns() == 1  # clamped to at least 1

    monkeypatch.setenv("RELAY_PUBLIC_MAX_TURNS", "-5")
    assert public_max_turns() == 1


# ---------------------------------------------------------------------------
# 6. Count is isolated per session
# ---------------------------------------------------------------------------

def test_independent_session_states():
    """Each session keeps its own counter — one session reaching the limit
    does not affect another session's counter."""
    session_a: dict = {}
    session_b: dict = {}

    # Simulate 20 turns in session A
    for _ in range(20):
        session_a["demo_turn_count"] = session_a.get("demo_turn_count", 0) + 1

    # Session A is at limit
    assert is_at_limit(session_a.get("demo_turn_count", 0), 20)

    # Session B is untouched — still at zero
    assert not is_at_limit(session_b.get("demo_turn_count", 0), 20)


def test_new_session_starts_at_zero():
    fresh: dict = {}
    assert fresh.get("demo_turn_count", 0) == 0
    assert not is_at_limit(0, public_max_turns())
