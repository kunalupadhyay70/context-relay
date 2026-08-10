"""OpenRouter adapter.

OpenRouter exposes an OpenAI-compatible REST API that proxies to many models,
including free-tier ones. This adapter uses the openai SDK with a base_url
override — no vendor-specific client needed beyond that.

Vendor quirks absorbed here:
  - base_url is https://openrouter.ai/api/v1 instead of the OpenAI default
  - system prompt goes as the first element of the messages list (role="system")
  - response shape is identical to OpenAI: choices[0].message.content
  - free-tier models impose rate limits; those surface as ProviderError
  - no dedicated token-counting endpoint; count_tokens uses the chars/4 estimate
"""

from __future__ import annotations

import os

from ..models import Usage
from . import register
from .base import ProviderError, Turn, estimate_tokens, normalize

_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
CONTEXT_WINDOW = 128_000
MAX_OUTPUT = 4_096


@register
class OpenRouterProvider:
    name = "openrouter"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or DEFAULT_MODEL
        # None means "read the environment"; "" means "explicitly no key".
        self._api_key = os.environ.get("OPENROUTER_API_KEY", "") if api_key is None else api_key
        self._client = None

    # -- plumbing ------------------------------------------------------------

    def available(self) -> bool:
        if not self._api_key:
            return False
        try:
            from openai import OpenAI  # noqa: F401
        except ImportError:
            return False
        return True

    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise ProviderError("OPENROUTER_API_KEY is not set")
            try:
                from openai import OpenAI
            except ImportError as e:
                raise ProviderError("the `openai` package is not installed") from e
            try:
                self._client = OpenAI(api_key=self._api_key, base_url=_BASE_URL)
            except Exception as e:
                raise ProviderError(f"{self.name}: could not create client: {e}") from e
        return self._client

    # -- contract ------------------------------------------------------------

    def complete(self, messages: list[Turn], system: str = "") -> tuple[str, Usage]:
        msgs, sys_prompt = normalize(messages, system)
        if not msgs:
            raise ProviderError(f"{self.name}: no user turns to send")
        or_msgs: list[dict] = []
        if sys_prompt:
            or_msgs.append({"role": "system", "content": sys_prompt})
        or_msgs.extend(msgs)
        client = self._get_client()
        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=or_msgs,
                max_tokens=MAX_OUTPUT,
            )
        except Exception as e:
            raise ProviderError(f"{self.name}: {type(e).__name__}: {e}") from e

        choice = (resp.choices or [None])[0]
        text = getattr(getattr(choice, "message", None), "content", "") or "" if choice else ""
        if not text:
            finish = getattr(choice, "finish_reason", None) if choice else None
            raise ProviderError(f"{self.name}: empty response (finish_reason={finish})")

        usage = Usage(
            prompt_tokens=getattr(resp.usage, "prompt_tokens", 0) or 0,
            completion_tokens=getattr(resp.usage, "completion_tokens", 0) or 0,
            exact=True,
        )
        return text, usage

    def count_tokens(self, text: str) -> tuple[int, bool]:
        return estimate_tokens(text), False

    def limits(self) -> dict[str, int]:
        return {"context_window": CONTEXT_WINDOW, "max_output": MAX_OUTPUT}
