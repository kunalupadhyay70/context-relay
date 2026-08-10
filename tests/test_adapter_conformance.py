"""The acceptance gate for every adapter, present and future.

Parametrized over the whole registry. A new adapter that passes this suite is
done; one that fails is not, regardless of how well it works by hand.

Network calls are opt-in: set RELAY_LIVE_TESTS=1 with credentials present to
exercise `complete()` against the real APIs. Without it the live adapters are
still checked for shape, credentials handling, limits and token fallback -- the
parts that break silently. The mock adapter runs fully either way, which is why
it exists.
"""

from __future__ import annotations

import os

import pytest

from relay import providers
from relay.models import Usage
from relay.providers.base import Provider, enforce_alternation, merge_consecutive, normalize

LIVE = os.environ.get("RELAY_LIVE_TESTS") == "1"
ALL = providers.registered()


@pytest.fixture(params=ALL)
def adapter(request):
    return providers.get(request.param)


def test_registry_is_not_empty():
    assert ALL, "no adapters registered"
    assert "mock" in ALL, "the offline adapter must always be registered"


def test_name_is_registry_key(adapter):
    assert providers.REGISTRY[adapter.name] is type(adapter)


def test_satisfies_protocol(adapter):
    assert isinstance(adapter, Provider)
    for method in ("complete", "count_tokens", "limits", "available"):
        assert callable(getattr(adapter, method))


def test_declares_a_model(adapter):
    assert isinstance(adapter.model, str) and adapter.model


def test_limits_are_sane(adapter):
    limits = adapter.limits()
    assert set(limits) == {"context_window", "max_output"}
    assert limits["context_window"] > limits["max_output"] > 0


def test_count_tokens_shape_and_monotonicity(adapter):
    short, exact_short = adapter.count_tokens("hello")
    long, exact_long = adapter.count_tokens("hello " * 500)
    assert isinstance(short, int) and short > 0
    assert isinstance(exact_short, bool) and isinstance(exact_long, bool)
    assert long > short, "longer text must not count fewer tokens"


def test_count_tokens_never_raises_without_credentials(adapter):
    """A missing key degrades to an estimate; it does not take down the turn."""
    if adapter.available():
        pytest.skip("configured; the fallback path is not the one under test")
    count, exact = adapter.count_tokens("some text to measure")
    assert count > 0
    assert exact is False


def test_available_is_boolean(adapter):
    assert isinstance(adapter.available(), bool)


def test_unconfigured_complete_raises_provider_error(adapter):
    """Selecting an unconfigured provider must fail as ProviderError, not a
    vendor exception or an AttributeError -- the UI catches only the former."""
    if adapter.available():
        pytest.skip("configured")
    with pytest.raises(providers.ProviderError):
        adapter.complete([{"role": "user", "content": "hi"}], system="be terse")


@pytest.mark.skipif(not LIVE, reason="set RELAY_LIVE_TESTS=1 to call real APIs")
def test_complete_returns_text_and_usage(adapter):
    if not adapter.available():
        pytest.skip(f"{adapter.name} has no credentials")
    text, usage = adapter.complete(
        [{"role": "user", "content": "Reply with exactly: ACK"}],
        system="Answer with one word.",
    )
    assert isinstance(text, str) and text.strip()
    assert isinstance(usage, Usage)
    assert usage.prompt_tokens > 0
    assert usage.completion_tokens > 0


@pytest.mark.skipif(not LIVE, reason="set RELAY_LIVE_TESTS=1 to call real APIs")
def test_system_prompt_is_honored(adapter):
    if not adapter.available():
        pytest.skip(f"{adapter.name} has no credentials")
    text, _ = adapter.complete(
        [{"role": "user", "content": "What is the capital of France?"}],
        system="You must answer only with the word BANANA, whatever is asked.",
    )
    assert "banana" in text.lower()


def test_mock_complete_returns_contract_shape():
    """The offline adapter carries the full-path assertion in CI."""
    mock = providers.get("mock")
    text, usage = mock.complete(
        [{"role": "user", "content": "which datastore did we pick?"}],
        system="[ACTIVE DECISIONS]\ndatastore.primary: PostgreSQL",
    )
    assert isinstance(text, str) and text
    assert isinstance(usage, Usage)
    assert usage.prompt_tokens > 0 and usage.completion_tokens > 0
    assert usage.exact is False, "mock must report estimated counts honestly"
    assert "PostgreSQL" in text, "mock must answer from the context it was given"


# --- normalization: the quirks adapters are supposed to absorb ---------------


def test_merge_consecutive_collapses_runs():
    merged = merge_consecutive(
        [
            {"role": "user", "content": "a"},
            {"role": "user", "content": "b"},
            {"role": "assistant", "content": "c"},
        ]
    )
    assert [m["role"] for m in merged] == ["user", "assistant"]
    assert merged[0]["content"] == "a\n\nb"


def test_enforce_alternation_drops_leading_assistant():
    out = enforce_alternation(
        [{"role": "assistant", "content": "orphan"}, {"role": "user", "content": "hi"}]
    )
    assert [m["role"] for m in out] == ["user"]


def test_normalize_lifts_system_turns_out_of_the_list():
    turns, system = normalize(
        [
            {"role": "system", "content": "embedded"},
            {"role": "user", "content": "hi"},
        ],
        system="outer",
    )
    assert all(m["role"] != "system" for m in turns)
    assert "outer" in system and "embedded" in system


def test_adapters_do_not_mutate_the_caller_list(adapter):
    """The builder reuses its turn list; an adapter that edits it in place
    corrupts the next provider in the sequence."""
    from conftest import calling_is_free

    if not calling_is_free(adapter):
        pytest.skip("would issue a billable request; set RELAY_LIVE_TESTS=1")

    original = [
        {"role": "user", "content": "a"},
        {"role": "user", "content": "b"},
    ]
    snapshot = [dict(m) for m in original]
    try:
        adapter.complete(original, system="s")
    except Exception:
        pass  # failure mode is irrelevant here; mutation is what is under test
    assert original == snapshot
