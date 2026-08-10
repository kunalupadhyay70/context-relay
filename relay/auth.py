"""Public demo password gate helpers.

Kept separate from app.py so the comparison logic is unit-testable without
Streamlit. app.py calls gate_configured() and check_password(); only app.py
writes st.session_state["authenticated"] — this module never touches state.
"""

from __future__ import annotations

import hmac
import os


def demo_password() -> str:
    """Return the configured demo password from the environment, or ''."""
    return os.environ.get("RELAY_DEMO_PASSWORD", "")


def gate_configured() -> bool:
    """True when a non-empty RELAY_DEMO_PASSWORD has been set in the environment."""
    return bool(demo_password())


def check_password(entered: str) -> bool:
    """Constant-time comparison against the server password.

    Returns False immediately if no server password is configured (fail-closed).
    Never logs or stores the entered value.
    """
    server = demo_password()
    if not server:
        return False
    return hmac.compare_digest(entered.encode(), server.encode())
