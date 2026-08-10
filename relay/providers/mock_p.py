"""Offline adapter. No API key, no network, deterministic output.

Three jobs:
  1. let the whole loop run in CI and on a plane
  2. act as the third adapter in the Slice 0 switch test, proving the abstraction
     is not secretly two-provider-shaped
  3. exercise the `exact=False` branch of the budgeting path, which the two live
     adapters never reach -- it reports estimated counts on purpose

It answers by looking things up in the context it was handed, so if the packet
is wrong the mock's answer is visibly wrong too. A mock that always said "ok"
would hide exactly the bug this project exists to catch.
"""

from __future__ import annotations

import hashlib
import re

from ..models import Usage
from . import register
from .base import ProviderError, Turn, estimate_tokens, normalize

CONTEXT_WINDOW = 32_000
MAX_OUTPUT = 4_096

_STOPWORDS = {
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "did", "do", "does", "is", "are", "was", "were", "the", "a", "an", "we",
    "you", "i", "it", "that", "this", "for", "and", "to", "of", "in", "on",
    "our", "my", "again", "using", "use", "about", "with", "chose", "choose",
}


_ROLE_PREFIX = re.compile(r"^(user|assistant|system)\s*:\s*", re.IGNORECASE)


def _keywords(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9_.]{3,}", text.lower())
    return [w for w in words if w not in _STOPWORDS]


def _normalize_line(text: str) -> str:
    """Strip the role label and punctuation so an echoed turn is recognisable."""
    body = _ROLE_PREFIX.sub("", text.strip())
    return re.sub(r"[^a-z0-9 ]+", "", body.lower()).strip()


@register
class MockProvider:
    name = "mock"

    def __init__(self, model: str | None = None, **_ignored):
        self.model = model or "mock-1"

    # -- plumbing ------------------------------------------------------------

    def available(self) -> bool:
        return True  # the point of this adapter

    # -- contract ------------------------------------------------------------

    def complete(self, messages: list[Turn], system: str = "") -> tuple[str, Usage]:
        msgs, sys_prompt = normalize(messages, system)
        if not msgs:
            # Same failure as the live adapters, deliberately. An adapter that
            # returns a polite string where its siblings raise is a divergence
            # the caller has to special-case, which is the thing this layer
            # exists to prevent.
            raise ProviderError(f"{self.name}: no user turns to send")

        last_user = msgs[-1]["content"]
        haystack = sys_prompt + "\n" + "\n".join(m["content"] for m in msgs[:-1])
        answer = self._lookup(last_user, haystack)


        prompt_text = sys_prompt + "".join(m["content"] for m in msgs)
        digest = hashlib.sha256(prompt_text.encode()).hexdigest()[:8]
        body = (
            f"[mock:{digest}] saw {len(msgs)} turns, "
            f"{len(sys_prompt)} chars of system context.\n{answer}"
        )
        usage = Usage(
            prompt_tokens=estimate_tokens(prompt_text),
            completion_tokens=estimate_tokens(body),
            exact=False,
        )
        return body, usage

    @staticmethod
    def _lookup(question: str, haystack: str) -> str:
        """Return the context line best matching the question's keywords.

        Crude on purpose -- it is a retrieval check, not a language model.

        Echoes of the question itself are excluded. The rendered packet contains
        the current user turn verbatim, so without this the highest-scoring line
        is always the question, and the mock would score a perfect retrieval
        while retrieving nothing.
        """
        keys = _keywords(question)
        if not keys or not haystack.strip():
            return "No context available to answer from."

        q_norm = _normalize_line(question)
        best, best_score = "", 0
        for line in haystack.splitlines():
            stripped = line.strip()
            if len(stripped) < 8:
                continue
            if _normalize_line(stripped) == q_norm:
                continue  # the question, echoed back from the dialogue section
            low = stripped.lower()
            score = sum(1 for k in keys if k in low)
            if score > best_score:
                best, best_score = stripped, score
        if best_score == 0:
            return f"Nothing in context matches {keys[:3]}."
        return f"From context: {best}"

    def count_tokens(self, text: str) -> tuple[int, bool]:
        # No tokenizer. Says so honestly -- the builder then applies its margin.
        return estimate_tokens(text), False

    def limits(self) -> dict[str, int]:
        return {"context_window": CONTEXT_WINDOW, "max_output": MAX_OUTPUT}
