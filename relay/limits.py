"""Session-level usage cap for the public demo.

Kept separate from app.py so the logic is unit-testable without Streamlit.
app.py reads the counter from st.session_state and calls these helpers;
this module never touches session state directly.
"""

from __future__ import annotations

import os

DEFAULT_MAX_TURNS = 20


def public_max_turns() -> int:
    """Maximum chat turns allowed per public demo session.

    Reads RELAY_PUBLIC_MAX_TURNS from the environment; falls back to 20.
    Always returns at least 1 so a misconfigured value cannot lock out all turns.
    """
    try:
        val = int(os.environ.get("RELAY_PUBLIC_MAX_TURNS", DEFAULT_MAX_TURNS))
        return max(1, val)
    except (ValueError, TypeError):
        return DEFAULT_MAX_TURNS


def is_at_limit(turn_count: int, max_turns: int) -> bool:
    """True when no further turns are permitted in this session."""
    return turn_count >= max_turns
