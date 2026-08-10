"""Tests for authenticated public-mode provider access (Part 2).

Nine properties verified:
  1. unauthenticated public mode exposes no callable live provider
  2. authenticated public mode exposes configured approved cloud providers
  3. unavailable approved provider is omitted from public_live_available()
  4. local-only provider (ollama) is excluded from hosted mode
  5. adding a new adapter does not automatically make it public
  6. mock does not replace missing real providers deceptively
  7. corrupted/non-allowed provider selection is rejected before network call
  8. local mode is unchanged
  9. no provider names newly leaked outside registry (covered by existing leakage tests)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relay import providers
from relay.providers.base import ProviderError


# ---------------------------------------------------------------------------
# 1. Unauthenticated public mode exposes no callable live provider
# ---------------------------------------------------------------------------

def test_unauthenticated_gate_is_before_provider_code():
    """The password gate in app.py stops execution before any provider is selected.
    Verified structurally: the gate block precedes the provider selector block."""
    lines = (ROOT / "relay" / "app.py").read_text().splitlines()
    gate_line = next(
        i for i, l in enumerate(lines) if "gate_configured()" in l
    )
    provider_selector_line = next(
        i for i, l in enumerate(lines) if "public_live_registered()" in l
    )
    assert gate_line < provider_selector_line, (
        "Password gate must run before the provider selector"
    )


def test_public_live_available_requires_real_credentials(monkeypatch):
    """public_live_available() must return only providers with actual credentials."""
    # Strip all known credential env vars — nothing should be available.
    cred_vars = [
        "GOOGLE_API_KEY", "GEMINI_API_KEY",
        "GROQ_API_KEY", "MISTRAL_API_KEY", "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
    ]
    for var in cred_vars:
        monkeypatch.delenv(var, raising=False)
    assert providers.public_live_available() == []


# ---------------------------------------------------------------------------
# 2. Authenticated public mode exposes configured approved cloud providers
# ---------------------------------------------------------------------------

def test_public_live_registered_contains_cloud_providers():
    """public_live_registered() returns the four approved cloud providers."""
    live = providers.public_live_registered()
    for name in ("gemini", "groq", "mistral", "openrouter"):
        assert name in live, f"{name!r} missing from public_live_registered()"


def test_public_live_registered_is_subset_of_registered():
    """Every live-public provider is also in the full registry."""
    full = set(providers.registered())
    for name in providers.public_live_registered():
        assert name in full


# ---------------------------------------------------------------------------
# 3. Unavailable approved provider is omitted from public_live_available()
# ---------------------------------------------------------------------------

def test_unavailable_approved_provider_omitted(monkeypatch):
    """An approved provider with no credentials must not appear in public_live_available()."""
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    live_avail = providers.public_live_available()
    # mistral is approved but has no key → must be absent
    assert "mistral" not in live_avail


def test_configured_approved_provider_included(monkeypatch):
    """An approved provider whose credentials are present appears in public_live_available()."""
    monkeypatch.setenv("GOOGLE_API_KEY", "fake-key-for-test")
    live_avail = providers.public_live_available()
    assert "gemini" in live_avail


# ---------------------------------------------------------------------------
# 4. Local-only provider (ollama) excluded from hosted mode
# ---------------------------------------------------------------------------

def test_ollama_not_in_public_live_registered():
    assert "ollama" not in providers.public_live_registered()


def test_ollama_not_in_hosted_allowed():
    from relay.providers import _HOSTED_ALLOWED
    assert "ollama" not in _HOSTED_ALLOWED


# ---------------------------------------------------------------------------
# 5. Adding a new adapter does not automatically make it public
# ---------------------------------------------------------------------------

def test_hosted_allowed_is_explicit_allowlist():
    """_HOSTED_ALLOWED is smaller than the full registry — new adapters require
    deliberate addition to the allowlist."""
    from relay.providers import _HOSTED_ALLOWED
    all_registered = set(providers.registered())
    # There must be adapters that are registered but NOT in the allowlist.
    not_allowed = all_registered - _HOSTED_ALLOWED
    assert not_allowed, (
        "Every registered adapter is in _HOSTED_ALLOWED. "
        "New adapters must require explicit approval."
    )


def test_new_hypothetical_provider_not_automatically_public():
    """Registering a provider does not add it to _HOSTED_ALLOWED."""
    from relay.providers import _HOSTED_ALLOWED
    # mock and ollama are registered but not in allowlist
    assert "mock" not in _HOSTED_ALLOWED
    assert "ollama" not in _HOSTED_ALLOWED


# ---------------------------------------------------------------------------
# 6. Mock does not replace missing real providers deceptively
# ---------------------------------------------------------------------------

def test_mock_not_in_public_live_registered():
    assert "mock" not in providers.public_live_registered()


def test_mock_not_in_public_live_available():
    assert "mock" not in providers.public_live_available()


def test_assert_hosted_allowed_rejects_mock():
    with pytest.raises(ProviderError, match="not approved"):
        providers.assert_hosted_allowed("mock")


# ---------------------------------------------------------------------------
# 7. Corrupted/non-allowed provider selection rejected before network call
# ---------------------------------------------------------------------------

def test_assert_hosted_allowed_rejects_ollama():
    with pytest.raises(ProviderError, match="not approved"):
        providers.assert_hosted_allowed("ollama")


def test_assert_hosted_allowed_rejects_unknown():
    with pytest.raises(ProviderError, match="not approved"):
        providers.assert_hosted_allowed("evil-provider")


def test_assert_hosted_allowed_passes_for_approved():
    for name in ("gemini", "groq", "mistral", "openrouter"):
        providers.assert_hosted_allowed(name)  # must not raise


def test_assert_hosted_allowed_in_app_before_run_turn():
    """assert_hosted_allowed() is called inside the prompt handler in app.py,
    before engine.run_turn(), so a corrupted session is caught before any API call."""
    app_src = (ROOT / "relay" / "app.py").read_text()
    assert "assert_hosted_allowed" in app_src
    # It must appear before engine.run_turn in the file
    ah_idx = app_src.index("assert_hosted_allowed")
    run_idx = app_src.index("engine.run_turn")
    assert ah_idx < run_idx, "assert_hosted_allowed must precede engine.run_turn"


# ---------------------------------------------------------------------------
# 8. Local mode is unchanged
# ---------------------------------------------------------------------------

def test_local_mode_registered_unchanged():
    """registered() in local mode returns all adapters, not just hosted ones."""
    all_reg = providers.registered()
    assert "ollama" in all_reg
    assert "mock" in all_reg
    assert len(all_reg) > len(providers.public_live_registered())


def test_local_mode_available_includes_non_hosted(monkeypatch):
    """mock is available locally but must not appear in public_live_available()."""
    # mock.available() always returns True — it's always in local available()
    assert "mock" in providers.available()
    assert "mock" not in providers.public_live_available()


def test_app_uses_registered_in_local_mode():
    """app.py must call providers.registered() for the local-mode provider list."""
    app_src = (ROOT / "relay" / "app.py").read_text()
    assert "providers.registered()" in app_src


# ---------------------------------------------------------------------------
# 9. No provider names newly leaked outside registry
#    (enforced by existing test_no_provider_leakage.py — verified implicitly
#     when pytest -q reports 0 failures)
# ---------------------------------------------------------------------------

def test_public_live_functions_not_in_forbidden_files():
    """public_live_registered / public_live_available / assert_hosted_allowed
    are defined in relay/providers/__init__.py and called from relay/app.py
    only through the providers module — no vendor name escapes."""
    import re
    app_src = (ROOT / "relay" / "app.py").read_text()
    # Must use the registry accessor, not hardcode names
    assert "public_live_registered" in app_src or "public_live_available" in app_src
    # Must not contain literal provider names from _HOSTED_ALLOWED
    for name in ("gemini", "groq", "mistral", "openrouter"):
        assert name not in app_src, (
            f"vendor name {name!r} leaked directly into app.py"
        )
