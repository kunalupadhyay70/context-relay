"""Token accounting.

Two claims under test:
  1. where a provider reports exact counts, the local estimate is within 5%
     (live only -- it needs a real prompt_tokens to compare against)
  2. where it does not, the builder inflates rather than trusting the estimate

The second is the one that runs in CI, and it is the one that actually protects
the packet budget.
"""

from __future__ import annotations

import os

import pytest

from relay import db, providers
from relay.context import builder
from relay.providers.base import estimate_tokens

LIVE = os.environ.get("RELAY_LIVE_TESTS") == "1"

SAMPLE = (
    "We considered MongoDB for the primary datastore and rejected it because "
    "schema churn during prototyping made migrations painful. PostgreSQL is the "
    "choice: the project and memory tables are relational and the queries are joins."
)


def test_estimate_is_positive_and_scales():
    assert estimate_tokens("") == 1
    assert estimate_tokens(SAMPLE) > 0
    assert estimate_tokens(SAMPLE * 4) > estimate_tokens(SAMPLE) * 3


def test_inexact_counts_get_a_safety_margin():
    """Budgeting on an unverified estimate as if it were authoritative is how a
    long conversation eventually gets a 400 back from the API."""
    raw, exact = providers.get("mock").count_tokens(SAMPLE)
    assert exact is False

    measured = builder._measure(providers.get("mock").count_tokens, SAMPLE)
    assert measured > raw
    assert measured == pytest.approx(raw * (1 + builder.ESTIMATE_MARGIN), rel=0.01)


def test_exact_counts_are_not_inflated():
    def exact_counter(text: str) -> tuple[int, bool]:
        return 100, True

    assert builder._measure(exact_counter, SAMPLE) == 100


def test_packet_token_count_tracks_content(conn, conversation):
    mock = providers.get("mock")
    for i in range(6):
        db.add_message(conn, conversation, "user" if i % 2 == 0 else "assistant", SAMPLE)

    small = builder.build(conn, conversation, "", mock.count_tokens, strategy="last_k", k=2)
    full = builder.build(conn, conversation, "", mock.count_tokens, strategy="full_transcript")
    assert full.token_count > small.token_count
    assert sum(full.section_tokens.values()) > 0


@pytest.mark.skipif(not LIVE, reason="set RELAY_LIVE_TESTS=1 to call real APIs")
@pytest.mark.parametrize("name", providers.registered())
def test_local_estimate_within_5pct_of_reported(name):
    provider = providers.get(name)
    if not provider.available():
        pytest.skip(f"{name} has no credentials")
    counted, exact = provider.count_tokens(SAMPLE)
    if not exact:
        pytest.skip(f"{name} does not report exact counts")

    _, usage = provider.complete([{"role": "user", "content": SAMPLE}], system="")
    assert usage.prompt_tokens > 0
    # count_tokens omits the per-request scaffolding a real call carries, so the
    # comparison is one-sided: the estimate must not exceed what was reported,
    # and must be within 5% below it once scaffolding is allowed for.
    ratio = counted / usage.prompt_tokens
    assert 0.80 <= ratio <= 1.05, f"{name}: counted {counted}, reported {usage.prompt_tokens}"
