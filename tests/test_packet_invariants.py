"""Invariants that must hold for every packet, across a matrix of states.

Parametrized over conversation length x strategy x k x budget. These are the
properties the later slices build on: if `window_size <= history_size` stops
holding, the coverage line starts lying to the model, and a model that believes
it has the whole conversation confabulates instead of asking.
"""

from __future__ import annotations

import pytest

from relay import db, providers
from relay.context import builder
from relay.context.render import SECTION_ORDER

SIZES = [0, 1, 2, 3, 7, 20, 51]
KS = [2, 5, 20]
BUDGETS = [300, 2_000, 50_000]

COUNTER = providers.get("mock").count_tokens


def _make(conn, n: int) -> int:
    pid = db.create_project(conn, "P")
    cid = db.create_conversation(conn, pid, "M")
    for i in range(n):
        db.add_message(
            conn, cid, "user" if i % 2 == 0 else "assistant", f"msg {i} " + "q" * 60
        )
    return cid


@pytest.fixture(params=SIZES, ids=lambda n: f"n{n}")
def state(request, conn):
    """(conn, conversation_id, message_count) for each conversation length."""
    return conn, _make(conn, request.param), request.param


# --- structural invariants ---------------------------------------------------


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
@pytest.mark.parametrize("k", KS)
def test_window_never_exceeds_history(state, strategy, k):
    conn, cid, n = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy, k=k)
    assert p.window_size <= p.history_size == n


@pytest.mark.parametrize("k", KS)
def test_full_transcript_keeps_everything(state, k):
    conn, cid, n = state
    p = builder.build(conn, cid, "", COUNTER, strategy="full_transcript", k=k)
    assert p.window_size == n
    assert p.truncated is False


@pytest.mark.parametrize("k", KS)
def test_last_k_keeps_at_most_k(state, k):
    conn, cid, n = state
    p = builder.build(conn, cid, "", COUNTER, strategy="last_k", k=k, budget=50_000)
    assert p.window_size <= min(k, n)


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
def test_turn_count_matches_window(state, strategy):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy, budget=50_000)
    assert len(p.turns) == p.window_size


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
def test_turns_carry_only_dialogue_roles(state, strategy):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy)
    assert all(t["role"] in ("user", "assistant") for t in p.turns)
    assert all(set(t) == {"role", "content"} for t in p.turns)


# --- accounting invariants ---------------------------------------------------


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
def test_token_count_is_non_negative_and_zero_only_when_empty(state, strategy):
    conn, cid, n = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy)
    assert p.token_count > 0  # the preamble is always present
    assert p.token_count >= len(p.turns)


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
def test_section_tokens_reconcile(state, strategy):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy)
    drift = abs(sum(p.section_tokens.values()) - p.token_count)
    assert drift <= len(p.section_tokens), f"breakdown drifted by {drift}"


@pytest.mark.parametrize("budget", BUDGETS)
def test_over_budget_flag_is_accurate(state, budget):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, budget=budget)
    assert p.over_budget == (p.token_count > budget)


@pytest.mark.parametrize("budget", BUDGETS)
@pytest.mark.parametrize("k", KS)
def test_last_k_respects_budget_or_bottoms_out(state, budget, k):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, strategy="last_k", budget=budget, k=k)
    assert p.token_count <= budget or p.window_size <= builder.MIN_K


# --- rendering invariants ----------------------------------------------------


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
def test_rendered_text_contains_every_windowed_message(state, strategy):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy)
    for turn in p.turns:
        assert turn["content"] in p.rendered_text


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
def test_system_excludes_every_windowed_message(state, strategy):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy)
    for turn in p.turns:
        assert turn["content"] not in p.system


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
def test_sections_appear_in_declared_order(state, strategy):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy)
    positions = [
        p.rendered_text.index(f"[{name}]")
        for name in SECTION_ORDER
        if f"[{name}]" in p.rendered_text
    ]
    assert positions == sorted(positions)


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
def test_no_empty_section_headers(state, strategy):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy)
    for name in SECTION_ORDER:
        header = f"[{name}]"
        if header in p.rendered_text:
            after = p.rendered_text.split(header, 1)[1].lstrip("\n")
            assert after and not after.startswith("["), f"{name} rendered empty"


def test_coverage_line_is_honest_about_omissions(conn):
    cid = _make(conn, 40)
    full = builder.build(conn, cid, "", COUNTER, strategy="full_transcript")
    partial = builder.build(conn, cid, "", COUNTER, strategy="last_k", k=6, budget=50_000)

    assert "nothing omitted" in full.rendered_text
    assert "not included" in partial.rendered_text
    assert "34" in partial.rendered_text  # 40 - 6 omitted, stated explicitly


# --- persistence invariants --------------------------------------------------


@pytest.mark.parametrize("strategy", builder.STRATEGIES)
def test_saved_packet_reloads_identically(state, strategy):
    conn, cid, _ = state
    p = builder.build(conn, cid, "", COUNTER, strategy=strategy)
    pid = builder.save(conn, p)

    from relay.models import Packet

    row = db.query_one(conn, "SELECT * FROM context_packets WHERE id = ?", (pid,))
    reloaded = Packet.from_row(row)
    assert reloaded.rendered_text == p.rendered_text
    assert reloaded.token_count == p.token_count
    assert reloaded.section_tokens == p.section_tokens
    assert reloaded.strategy == strategy


def test_unknown_strategy_is_rejected_loudly(conn):
    cid = _make(conn, 3)
    with pytest.raises(ValueError, match="unknown strategy"):
        builder.build(conn, cid, "", COUNTER, strategy="vector_rag")


@pytest.mark.parametrize("k", [0, 1])
def test_degenerate_k_does_not_hang_or_crash(conn, k):
    cid = _make(conn, 10)
    p = builder.build(conn, cid, "", COUNTER, strategy="last_k", k=k, budget=50_000)
    assert p.window_size <= max(k, 0)
    assert p.rendered_text
