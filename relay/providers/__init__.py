"""Adapter registry.

Adapters self-register on import. Adding a provider is one file plus one import
line at the bottom of this module -- no change to schema, memory, builder or UI.

`available()` returns only adapters whose credentials are present, so the UI can
grey out unconfigured providers rather than crash on selection.
"""

from __future__ import annotations

from .base import (
    ESTIMATE_MARGIN,
    Provider,
    ProviderError,
    Turn,
    enforce_alternation,
    estimate_tokens,
    merge_consecutive,
    normalize,
    strip_system,
)

REGISTRY: dict[str, type] = {}

# Names allowed in RELAY_PUBLIC=true mode. No live API calls, no quota exposure.
# Kept for the unauthenticated/offline mock path and its existing tests.
_PUBLIC_ALLOWED: frozenset[str] = frozenset({"mock"})

# Providers approved for the authenticated hosted public demo.
# Requirements: cloud-hosted, no local daemon, credentials can be injected via
# env vars on the server. Add a name here ONLY after deliberate review.
# ollama: excluded — requires a local daemon; unavailable on hosted infra.
# mock:   excluded — deterministic stub, would misrepresent the live demo.
# claude: not included — not configured in the current hosted environment.
_HOSTED_ALLOWED: frozenset[str] = frozenset({"gemini", "groq", "mistral", "openrouter"})


def register(cls: type) -> type:
    """Class decorator. Keyed on the adapter's declared `name`."""
    name = getattr(cls, "name", None)
    if not name:
        raise ValueError(f"{cls.__name__} must declare a class-level `name`")
    if name in REGISTRY and REGISTRY[name] is not cls:
        raise ValueError(f"duplicate provider name: {name}")
    REGISTRY[name] = cls
    return cls


def registered() -> list[str]:
    """Every adapter, configured or not."""
    return sorted(REGISTRY)


def available() -> list[str]:
    """Only adapters that can actually be called right now."""
    out = []
    for name, cls in REGISTRY.items():
        try:
            if cls().available():
                out.append(name)
        except Exception:
            continue
    return sorted(out)


def public_registered() -> list[str]:
    """Providers exposed in RELAY_PUBLIC=true mode (no live API calls)."""
    return [n for n in registered() if n in _PUBLIC_ALLOWED]


def public_available() -> list[str]:
    """Available providers in RELAY_PUBLIC=true mode."""
    return [n for n in available() if n in _PUBLIC_ALLOWED]


def public_live_registered() -> list[str]:
    """Cloud providers approved for the authenticated hosted public demo.

    Returns the approved subset of all registered providers regardless of
    whether they are currently configured. The UI greys out unconfigured ones;
    the allowlist itself does not change based on credentials.
    """
    return [n for n in registered() if n in _HOSTED_ALLOWED]


def public_live_available() -> list[str]:
    """Approved cloud providers that are currently configured and callable."""
    return [n for n in available() if n in _HOSTED_ALLOWED]


def assert_hosted_allowed(name: str) -> None:
    """Defense-in-depth: raise ProviderError if name is not in the hosted allowlist.

    Called immediately before engine.run_turn() in public mode so that a
    corrupted or replayed session cannot invoke an off-list adapter even if
    the UI-level filtering was bypassed.
    """
    if name not in _HOSTED_ALLOWED:
        raise ProviderError(
            f"provider {name!r} is not approved for the hosted public demo; "
            f"allowed: {sorted(_HOSTED_ALLOWED)}"
        )


def get(name: str, **kwargs):
    """Instantiate an adapter by registered name."""
    try:
        cls = REGISTRY[name]
    except KeyError:
        raise ProviderError(
            f"unknown provider {name!r}; registered: {registered()}"
        ) from None
    return cls(**kwargs)


# Import for side effects. One line per adapter -- this is the whole cost of
# adding OpenAI, xAI or Perplexity later.
from . import anthropic_p  # noqa: E402,F401
from . import google_p  # noqa: E402,F401
from . import groq_p  # noqa: E402,F401
from . import mistral_p  # noqa: E402,F401
from . import ollama_p  # noqa: E402,F401
from . import openrouter_p  # noqa: E402,F401
from . import mock_p  # noqa: E402,F401

__all__ = [
    "REGISTRY",
    "register",
    "registered",
    "available",
    "public_registered",
    "public_available",
    "public_live_registered",
    "public_live_available",
    "assert_hosted_allowed",
    "get",
    "Provider",
    "ProviderError",
    "Turn",
    "ESTIMATE_MARGIN",
    "estimate_tokens",
    "merge_consecutive",
    "strip_system",
    "enforce_alternation",
    "normalize",
]
