"""Ollama local adapter.

Ollama exposes an OpenAI-compatible endpoint at /v1. This adapter uses the
openai SDK pointed at localhost — no API key, no network egress.

Vendor quirks absorbed here:
  - available() pings the Ollama REST API to verify the daemon is running;
    no credentials exist to check instead
  - base_url is http://localhost:11434/v1 by default (override: OLLAMA_BASE_URL)
  - system prompt goes as the first element of the messages list (role="system")
  - usage may be absent on older Ollama builds; falls back to zero gracefully
  - no dedicated token-counting endpoint; count_tokens uses the chars/4 estimate
"""

from __future__ import annotations

import os
import urllib.request

from ..models import Usage
from . import register
from .base import ProviderError, Turn, estimate_tokens, normalize

_DEFAULT_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
CONTEXT_WINDOW = 128_000
MAX_OUTPUT = 4_096


@register
class OllamaProvider:
    name = "ollama"

    def __init__(self, model: str | None = None, base_url: str | None = None):
        self.model = model or DEFAULT_MODEL
        raw = base_url or os.environ.get("OLLAMA_BASE_URL", _DEFAULT_BASE_URL)
        self._base_url = raw.rstrip("/")
        self._client = None

    # -- plumbing ------------------------------------------------------------

    def available(self) -> bool:
        try:
            from openai import OpenAI  # noqa: F401
        except ImportError:
            return False
        try:
            urllib.request.urlopen(f"{self._base_url}/api/tags", timeout=2)
            return True
        except Exception:
            return False

    def _get_client(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as e:
                raise ProviderError("the `openai` package is not installed") from e
            try:
                # Ollama requires a non-empty api_key; the value is ignored.
                self._client = OpenAI(api_key="ollama", base_url=f"{self._base_url}/v1")
            except Exception as e:
                raise ProviderError(f"{self.name}: could not create client: {e}") from e
        return self._client

    # -- contract ------------------------------------------------------------

    def complete(self, messages: list[Turn], system: str = "") -> tuple[str, Usage]:
        msgs, sys_prompt = normalize(messages, system)
        if not msgs:
            raise ProviderError(f"{self.name}: no user turns to send")
        ollama_msgs: list[dict] = []
        if sys_prompt:
            ollama_msgs.append({"role": "system", "content": sys_prompt})
        ollama_msgs.extend(msgs)
        client = self._get_client()
        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=ollama_msgs,
                max_tokens=MAX_OUTPUT,
            )
        except Exception as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}: {e}") from e

        choice = (resp.choices or [None])[0]
        text = getattr(getattr(choice, "message", None), "content", "") or "" if choice else ""
        if not text:
            finish = getattr(choice, "finish_reason", None) if choice else None
            raise ProviderError(f"{self.name}: empty response (finish_reason={finish})")

        # Ollama may omit usage on older builds; default to zero rather than crash.
        raw_usage = getattr(resp, "usage", None)
        usage = Usage(
            prompt_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
            exact=False,
        )
        return text, usage

    def count_tokens(self, text: str) -> tuple[int, bool]:
        return estimate_tokens(text), False

    def limits(self) -> dict[str, int]:
        return {"context_window": CONTEXT_WINDOW, "max_output": MAX_OUTPUT}
