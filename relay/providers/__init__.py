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
_PUBLIC_ALLOWED: frozenset[str] = frozenset({"mock"})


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
