"""Context Relay.

Loads `.env` on package import, before any adapter reads its credentials from
the environment. Without this, keys written to `.env` are invisible to
`os.environ.get` and every adapter reports itself unconfigured -- which looks
identical to having no key at all, and is a confusing five minutes.

Hand-rolled rather than pulling in python-dotenv: it is fifteen lines and the
dependency list is deliberately four entries long.
"""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "0.1.0"


def load_env(path: str | Path | None = None, override: bool = False) -> dict[str, str]:
    """Read KEY=VALUE lines from `.env` into os.environ. Returns what it set.

    Real environment variables win by default -- an exported key should beat a
    stale line in a file you forgot about.
    """
    env_path = Path(path) if path else Path(__file__).resolve().parent.parent / ".env"
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded

    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        # removeprefix, not lstrip -- lstrip takes a character set, so it would
        # happily eat the leading letters of a key that starts with one of them.
        key = key.strip().removeprefix("export").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if not key or (not override and key in os.environ):
            continue
        os.environ[key] = value
        loaded[key] = value
    return loaded


load_env()
