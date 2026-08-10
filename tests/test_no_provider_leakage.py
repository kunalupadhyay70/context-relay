"""The abstraction's structural check.

If a vendor name appears anywhere outside relay/providers/, some module has
started reasoning about a specific provider and the adapter layer has already
failed. Cheaper to catch here than in review.

Scope: relay/context/, relay/memory/, relay/app.py, relay/engine.py, relay/db.py,
relay/models.py. Everything except the adapter package itself.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "relay"
PROVIDER_PKG = ROOT / "providers"

# Vendor and model-family names. Extend when an adapter is added.
FORBIDDEN = [
    "anthropic", "claude", "google", "gemini", "genai",
    "openai", "gpt", "tiktoken", "xai", "grok", "groq",
    "mistral", "openrouter", "ollama", "perplexity", "sonar",
]
PATTERN = re.compile("|".join(rf"\b{re.escape(w)}\b" for w in FORBIDDEN), re.IGNORECASE)


def _guarded_files() -> list[Path]:
    return sorted(
        p for p in ROOT.rglob("*.py") if PROVIDER_PKG not in p.parents and p.parent != PROVIDER_PKG
    )


def test_there_are_files_to_guard():
    files = _guarded_files()
    assert files
    assert any(p.name == "app.py" for p in files)
    assert any(p.parent.name == "context" for p in files)


@pytest.mark.parametrize("path", _guarded_files(), ids=lambda p: p.name)
def test_no_vendor_names_outside_the_adapter_package(path):
    hits = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        for match in PATTERN.finditer(line):
            hits.append(f"{path.name}:{lineno}: {match.group(0)!r} in {line.strip()!r}")
    assert not hits, "vendor names leaked outside relay/providers/:\n" + "\n".join(hits)


def test_registry_is_the_only_place_names_are_bound():
    """The UI must read its options from the registry, never from a literal list."""
    app = (ROOT / "app.py").read_text()
    assert "providers.registered()" in app or "providers.available()" in app
    assert "REGISTRY" not in app, "app.py should use the accessors, not the dict"


def test_adding_a_provider_touches_one_file_plus_one_import():
    """Structural version of the git diff --stat check in the Slice 0 DoD:
    every adapter is a single module, and the registry's only knowledge of it is
    one import line."""
    init = (PROVIDER_PKG / "__init__.py").read_text()
    modules = sorted(
        p.stem for p in PROVIDER_PKG.glob("*.py") if p.stem not in ("__init__", "base")
    )
    assert modules, "no adapter modules found"
    for mod in modules:
        assert f"from . import {mod}" in init, f"{mod} is not imported by the registry"
    # and nothing else in the registry mentions it
    for mod in modules:
        occurrences = init.count(mod)
        assert occurrences == 1, f"{mod} appears {occurrences}x in the registry; expected 1"
