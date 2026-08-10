"""Anthropic adapter.

Vendor quirks absorbed here:
  - system prompt is a top-level parameter, not a message
  - consecutive same-role turns are rejected, so they get merged
  - the transcript must open with a user turn
  - response content is a list of blocks; text lives in .text on type=="text"
  - token counting has a dedicated endpoint, so exact=True
"""

from __future__ import annotations

import os

from ..models import Usage
from . import register
from .base import ProviderError, Turn, estimate_tokens, normalize

DEFAULT_MODEL = os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5")
CONTEXT_WINDOW = 200_000
MAX_OUTPUT = 8_192


@register
class AnthropicProvider:
    name = "claude"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or DEFAULT_MODEL
        # None means "read the environment"; "" means "explicitly no key".
        self._api_key = (
            os.environ.get("ANTHROPIC_API_KEY", "") if api_key is None else api_key
        )
        self._client = None

    # -- plumbing ------------------------------------------------------------

    def available(self) -> bool:
        if not self._api_key:
            return False
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return True

    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise ProviderError("ANTHROPIC_API_KEY is not set")
            try:
                import anthropic
            except ImportError as e:
                raise ProviderError("the `anthropic` package is not installed") from e
            try:
                self._client = anthropic.Anthropic(api_key=self._api_key)
            except Exception as e:
                # See the note in the sibling adapter: unwrapped construction
                # failures escape the UI's ProviderError handler.
                raise ProviderError(f"{self.name}: could not create client: {e}") from e
        return self._client

    # -- contract ------------------------------------------------------------

    def complete(self, messages: list[Turn], system: str = "") -> tuple[str, Usage]:
        msgs, sys_prompt = normalize(messages, system)
        if not msgs:
            raise ProviderError("no user turns to send")
        client = self._get_client()
        try:
            resp = client.messages.create(
                model=self.model,
                max_tokens=MAX_OUTPUT,
                system=sys_prompt or None,
                messages=msgs,
            )
        except Exception as e:  # normalize vendor exceptions at the boundary
            # The type is kept: a status line alone cannot distinguish the API
            # rejecting a credential from a proxy refusing the connection.
            raise ProviderError(f"{self.name}: {type(e).__name__}: {e}") from e

        text = "".join(
            block.text for block in resp.content if getattr(block, "type", "") == "text"
        )
        usage = Usage(
            prompt_tokens=getattr(resp.usage, "input_tokens", 0) or 0,
            completion_tokens=getattr(resp.usage, "output_tokens", 0) or 0,
            exact=True,
        )
        return text, usage

    def count_tokens(self, text: str) -> tuple[int, bool]:
        if not self.available():
            return estimate_tokens(text), False
        try:
            resp = self._get_client().messages.count_tokens(
                model=self.model,
                messages=[{"role": "user", "content": text}],
            )
            return int(resp.input_tokens), True
        except Exception:
            # A counting failure must never take down a turn.
            return estimate_tokens(text), False

    def limits(self) -> dict[str, int]:
        return {"context_window": CONTEXT_WINDOW, "max_output": MAX_OUTPUT}
