"""Groq adapter.

Vendor quirks absorbed here:
  - system prompt goes as the first element of the messages list (role="system"),
    not a separate top-level parameter
  - response shape is OpenAI-compatible: choices[0].message.content
  - usage is resp.usage.prompt_tokens / completion_tokens, exact from the API
  - no dedicated token-counting endpoint; count_tokens uses the chars/4 estimate
"""

from __future__ import annotations

import os

from ..models import Usage
from . import register
from .base import ProviderError, Turn, estimate_tokens, normalize

DEFAULT_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
CONTEXT_WINDOW = 131_000
# Free-plan TPM cap is 8 000. MAX_OUTPUT=8192 alone exceeds it once input tokens
# are added. Default to 2048; override with GROQ_MAX_OUTPUT if on a paid plan.
MAX_OUTPUT = int(os.environ.get("GROQ_MAX_OUTPUT", "2048"))


@register
class GroqProvider:
    name = "groq"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or DEFAULT_MODEL
        # None means "read the environment"; "" means "explicitly no key".
        self._api_key = os.environ.get("GROQ_API_KEY", "") if api_key is None else api_key
        self._client = None

    # -- plumbing ------------------------------------------------------------

    def available(self) -> bool:
        if not self._api_key:
            return False
        try:
            import groq  # noqa: F401
        except ImportError:
            return False
        return True

    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise ProviderError("GROQ_API_KEY is not set")
            try:
                import groq
            except ImportError as e:
                raise ProviderError("the `groq` package is not installed") from e
            try:
                self._client = groq.Groq(api_key=self._api_key)
            except Exception as e:
                raise ProviderError(f"{self.name}: could not create client: {e}") from e
        return self._client

    # -- contract ------------------------------------------------------------

    def complete(self, messages: list[Turn], system: str = "") -> tuple[str, Usage]:
        msgs, sys_prompt = normalize(messages, system)
        if not msgs:
            raise ProviderError(f"{self.name}: no user turns to send")
        groq_msgs: list[dict] = []
        if sys_prompt:
            groq_msgs.append({"role": "system", "content": sys_prompt})
        groq_msgs.extend(msgs)
        client = self._get_client()
        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=groq_msgs,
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
