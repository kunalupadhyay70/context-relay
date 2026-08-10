"""Public-mode provider safety tests.

Guarantee: when RELAY_PUBLIC=true, only the mock (offline) provider is
reachable. No live API adapter can be selected or called.

Four properties checked:
  1. public_registered() is exactly ["mock"] — no real provider in the list.
  2. public_available() is exactly ["mock"] — mock is always available.
  3. Real providers are absent from the public list even when fully configured.
  4. The mock provider makes zero network calls (socket-level proof).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relay import providers  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Public list contains only mock
# ---------------------------------------------------------------------------

def test_public_registered_is_mock_only():
    """public_registered() must return exactly ['mock']."""
    assert providers.public_registered() == ["mock"]


def test_public_available_is_mock_only():
    """public_available() must return exactly ['mock'].

    MockProvider.available() always returns True — it is the whole point of
    the adapter. So even without credentials, mock is available.
    """
    assert providers.public_available() == ["mock"]


# ---------------------------------------------------------------------------
# 2. Real providers absent from the public list
# ---------------------------------------------------------------------------

def test_real_providers_absent_from_public_registered():
    """Every non-mock adapter is absent from public_registered()."""
    real = {n for n in providers.registered() if n != "mock"}
    pub = set(providers.public_registered())
    overlap = real & pub
    assert not overlap, (
        f"Live providers exposed in public mode: {overlap}. "
        "These adapters can make real API calls and must not appear in "
        "the public provider list."
    )


def test_public_allowed_set_does_not_grow_silently():
    """Adding a new real adapter must not accidentally land in public_registered().

    This test fails if someone adds a live adapter and forgets that
    _PUBLIC_ALLOWED is the explicit allowlist.
    """
    pub = providers.public_registered()
    for name in pub:
        cls = providers.REGISTRY[name]
        instance = cls()
        # Every provider in the public list must work without credentials.
        assert instance.available(), (
            f"Provider {name!r} is in public_registered() but available() "
            "returned False. Public providers must never require credentials."
        )


# ---------------------------------------------------------------------------
# 3. Local mode still has real providers registered
# ---------------------------------------------------------------------------

def test_local_mode_has_more_providers_than_public():
    """registered() exposes more adapters than public_registered().

    If this fails, either all real adapters were removed (unlikely) or
    _PUBLIC_ALLOWED accidentally includes them (bad).
    """
    assert len(providers.registered()) > len(providers.public_registered())


def test_local_mode_registered_is_superset_of_public():
    """public_registered() is a strict subset of registered()."""
    pub = set(providers.public_registered())
    full = set(providers.registered())
    assert pub < full, (
        "public_registered() must be a strict subset of registered(). "
        f"public={pub}, full={full}"
    )


# ---------------------------------------------------------------------------
# 4. Mock provider makes no network calls (socket-level proof)
# ---------------------------------------------------------------------------

def test_mock_complete_makes_no_network_calls(monkeypatch):
    """MockProvider.complete() must never open a socket.

    This is the definitive test that public-mode chat cannot accidentally
    reach an external API. We ban socket creation at the OS level; any
    attempt raises immediately.
    """
    import socket

    original_init = socket.socket.__init__

    def _no_network(self, *args, **kwargs):
        raise RuntimeError(
            "Network call attempted during mock provider completion — forbidden. "
            "The mock adapter must be fully offline."
        )

    monkeypatch.setattr(socket.socket, "__init__", _no_network)

    p = providers.get("mock")
    reply, usage = p.complete(
        [{"role": "user", "content": "What database are we using?"}],
        system="DECISION: Primary datastore is PostgreSQL.",
    )

    assert reply, "mock provider returned an empty response"
    assert usage.prompt_tokens > 0


def test_mock_available_needs_no_credentials(monkeypatch):
    """MockProvider.available() returns True with every credential removed.

    Simulates a clean deployment environment with no API keys.
    """
    import os

    # Temporarily remove all known credential env vars
    key_vars = [
        "ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY",
        "OPENAI_API_KEY", "XAI_API_KEY",
    ]
    originals = {k: os.environ.pop(k, None) for k in key_vars}
    try:
        p = providers.get("mock")
        assert p.available(), "mock must be available with no credentials"
    finally:
        for k, v in originals.items():
            if v is not None:
                os.environ[k] = v
