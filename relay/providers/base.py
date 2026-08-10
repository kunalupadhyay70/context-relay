"""The provider contract, plus normalization utilities adapters may reuse.

The contract is deliberately three methods wide. Everything a specific vendor
does differently -- where the system prompt lives, whether strict user/assistant
alternation is enforced, whether consecutive same-role turns must be merged,
what the response object looks like -- is absorbed *inside* the adapter.

The test for whether this abstraction is holding: if a provider-specific `if`
ever appears in relay/context/, relay/memory/, or relay/app.py, it has failed.
`tests/test_no_provider_leakage.py` checks exactly that.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ..models import Usage

Turn = dict[str, str]  # {"role": "user"|"assistant", "content": str}


class ProviderError(RuntimeError):
    """Any adapter failure, normalized. Callers never see vendor exception types."""


@runtime_checkable
class Provider(Protocol):
    name: str
    model: str

    def complete(self, messages: list[Turn], system: str = "") -> tuple[str, Usage]:
        """Return (assistant_text, usage). Must not raise vendor-specific errors."""
        ...

    def count_tokens(self, text: str) -> tuple[int, bool]:
        """Return (count, exact).

        `exact` is part of the contract because provider support is uneven: some
        expose a counting endpoint, some ship a local tokenizer, some offer
        nothing. When exact is False the packet builder applies a safety margin
        instead of treating an estimate as authoritative.
        """
        ...

    def limits(self) -> dict[str, int]:
        """{"context_window": int, "max_output": int}"""
        ...

    def available(self) -> bool:
        """True when credentials are present. Drives the UI dropdown."""
        ...


# --- shared normalization helpers -------------------------------------------
# Available to adapters, mandatory for none. An adapter calls what its vendor needs.

CHARS_PER_TOKEN = 4.0
ESTIMATE_MARGIN = 0.15  # applied by the builder when exact=False


def estimate_tokens(text: str) -> int:
    """Last-resort chars/4 estimate. Always paired with exact=False."""
    return max(1, int(len(text) / CHARS_PER_TOKEN))


def merge_consecutive(messages: list[Turn], sep: str = "\n\n") -> list[Turn]:
    """Collapse runs of same-role turns into one. Some APIs reject the runs."""
    out: list[Turn] = []
    for m in messages:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + sep + m["content"]}
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def strip_system(messages: list[Turn]) -> tuple[list[Turn], str]:
    """Pull any system turns out of the list and concatenate them.

    Providers that take the system prompt as a top-level parameter need this;
    providers that want it as the first message can put it back themselves.
    """
    system_parts = [m["content"] for m in messages if m["role"] == "system"]
    rest = [m for m in messages if m["role"] != "system"]
    return rest, "\n\n".join(p for p in system_parts if p)


def enforce_alternation(messages: list[Turn]) -> list[Turn]:
    """Merge same-role runs and guarantee the list opens with a user turn.

    A leading assistant turn is dropped rather than padded -- inventing an empty
    user message would put a fabricated turn into the transcript the model sees.
    """
    msgs = merge_consecutive([m for m in messages if m["role"] in ("user", "assistant")])
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    return msgs


def normalize(messages: list[Turn], system: str = "") -> tuple[list[Turn], str]:
    """The common path: strip system turns, fold them into `system`, alternate."""
    rest, embedded = strip_system(messages)
    merged_system = "\n\n".join(p for p in (system, embedded) if p)
    return enforce_alternation(rest), merged_system


__all__ = [
    "Provider",
    "ProviderError",
    "Turn",
    "Usage",
    "CHARS_PER_TOKEN",
    "ESTIMATE_MARGIN",
    "estimate_tokens",
    "merge_consecutive",
    "strip_system",
    "enforce_alternation",
    "normalize",
]
