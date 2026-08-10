"""Google (Gemini) adapter.

Vendor quirks absorbed here:
  - the assistant role is called "model", not "assistant"
  - turns are {"role": r, "parts": [{"text": ...}]}, not {"role", "content"}
  - the system prompt goes in GenerateContentConfig.system_instruction
  - usage lives on resp.usage_metadata with different field names
  - token counting has an endpoint, so exact=True
"""

from __future__ import annotations

import os

from ..models import Usage
from . import register
from .base import ProviderError, Turn, estimate_tokens, normalize

DEFAULT_MODEL = os.environ.get("GOOGLE_MODEL", "gemini-3.5-flash-lite")
CONTEXT_WINDOW = 1_000_000
MAX_OUTPUT = 8_192

# The vendor's own docs use both names. Reading only one of them means a user
# who followed the other set of instructions sees the adapter greyed out with a
# perfectly good key sitting in their environment. First match wins, matching
# the SDK's own precedence.
KEY_VARS = ("GOOGLE_API_KEY", "GEMINI_API_KEY")

_ROLE_MAP = {"user": "user", "assistant": "model"}


def _key_from_env() -> str:
    for var in KEY_VARS:
        value = os.environ.get(var, "")
        if value:
            return value
    return ""


@register
class GoogleProvider:
    name = "gemini"

    def __init__(self, model: str | None = None, api_key: str | None = None):
        self.model = model or DEFAULT_MODEL
        # None means "read the environment"; "" means "explicitly no key".
        # Collapsing the two with `api_key or os.environ.get(...)` made it
        # impossible to construct an unconfigured adapter on a machine that has
        # a key exported -- which silently changed what the tests were testing.
        self._api_key = _key_from_env() if api_key is None else api_key
        self._client = None

    # -- plumbing ------------------------------------------------------------

    def available(self) -> bool:
        if not self._api_key:
            return False
        try:
            from google import genai  # noqa: F401
        except ImportError:
            return False
        return True

    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise ProviderError(
                    "GOOGLE_API_KEY is not set (GEMINI_API_KEY also accepted)"
                )
            try:
                from google import genai
            except ImportError as e:
                raise ProviderError("the `google-genai` package is not installed") from e
            try:
                self._client = genai.Client(api_key=self._api_key)
            except Exception as e:
                # Client construction fails on things like a misconfigured proxy
                # or a malformed key. Unwrapped, those escape as httpx or vendor
                # types that the UI's `except ProviderError` does not catch, and
                # the app dies instead of showing a message.
                raise ProviderError(f"{self.name}: could not create client: {e}") from e
        return self._client

    @staticmethod
    def _to_contents(messages: list[Turn]) -> list[dict]:
        return [
            {"role": _ROLE_MAP[m["role"]], "parts": [{"text": m["content"]}]}
            for m in messages
        ]

    # -- contract ------------------------------------------------------------

    def complete(self, messages: list[Turn], system: str = "") -> tuple[str, Usage]:
        msgs, sys_prompt = normalize(messages, system)
        if not msgs:
            raise ProviderError("no user turns to send")
        client = self._get_client()
        try:
            from google.genai import types

            config = types.GenerateContentConfig(
                system_instruction=sys_prompt or None,
                max_output_tokens=MAX_OUTPUT,
            )
            resp = client.models.generate_content(
                model=self.model,
                contents=self._to_contents(msgs),
                config=config,
            )
        except Exception as e:
            # The exception type is part of the diagnosis. "403 Forbidden" alone
            # cannot distinguish the API rejecting a credential from a proxy
            # refusing the connection, and those have unrelated fixes.
            raise ProviderError(f"{self.name}: {type(e).__name__}: {e}") from e

        # resp.text raises rather than returning None when the candidate was
        # blocked or truncated, so a safety filter would otherwise surface as an
        # opaque crash three frames up.
        try:
            text = resp.text or ""
        except Exception:
            text = ""
        if not text:
            reason = getattr(
                getattr(resp, "prompt_feedback", None), "block_reason", None
            )
            finish = None
            candidates = getattr(resp, "candidates", None) or []
            if candidates:
                finish = getattr(candidates[0], "finish_reason", None)
            raise ProviderError(
                f"{self.name}: empty response "
                f"(block_reason={reason}, finish_reason={finish})"
            )

        meta = getattr(resp, "usage_metadata", None)
        # Thinking models bill reasoning tokens separately from the visible
        # answer: they land in thoughts_token_count, not candidates_token_count.
        # Counting only the latter understates real usage on 2.5-series models,
        # which is the number the eval harness will later divide by.
        completion = (getattr(meta, "candidates_token_count", 0) or 0) + (
            getattr(meta, "thoughts_token_count", 0) or 0
        )
        usage = Usage(
            prompt_tokens=getattr(meta, "prompt_token_count", 0) or 0,
            completion_tokens=completion,
            exact=True,
        )
        return text, usage

    def count_tokens(self, text: str) -> tuple[int, bool]:
        if not self.available():
            return estimate_tokens(text), False
        try:
            resp = self._get_client().models.count_tokens(model=self.model, contents=text)
            return int(resp.total_tokens), True
        except Exception:
            return estimate_tokens(text), False

    def limits(self) -> dict[str, int]:
        return {"context_window": CONTEXT_WINDOW, "max_output": MAX_OUTPUT}
