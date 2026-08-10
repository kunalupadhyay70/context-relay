"""One test per bug found in the Slice 0 audit.

Each of these failed before the fix. They are separated from the feature tests
so that a future refactor that reintroduces one gets an unambiguous name in the
failure output rather than a vague assertion in a large file.
"""

from __future__ import annotations

import pytest

from relay import db, engine, providers
from relay.context import builder


@pytest.fixture()
def convo(conn):
    pid = db.create_project(conn, "P")
    cid = db.create_conversation(conn, pid, "M")
    for i in range(8):
        db.add_message(
            conn, cid, "user" if i % 2 == 0 else "assistant", f"MARKER_{i} " + "x" * 120
        )
    return cid


# --- BUG 1: the whole transcript was sent twice -----------------------------
# `system` was the full rendered packet including RECENT DIALOGUE, while `turns`
# carried the same messages natively. Every turn paid for the conversation twice
# and the duplication grew linearly with conversation length.


def test_dialogue_is_not_duplicated_between_system_and_turns(conn, convo):
    mock = providers.get("mock")
    packet = builder.build(conn, convo, "", mock.count_tokens)
    turn_text = "\n".join(t["content"] for t in packet.turns)

    for i in range(8):
        marker = f"MARKER_{i}"
        in_system = packet.system.count(marker)
        in_turns = turn_text.count(marker)
        assert in_turns == 1, f"{marker} should appear once in turns, saw {in_turns}"
        assert in_system == 0, f"{marker} leaked into the system prompt {in_system}x"


def test_system_prompt_does_not_grow_with_conversation_length(conn):
    """The reconstructed-context section is bounded; only the turns grow."""
    mock = providers.get("mock")
    pid = db.create_project(conn, "P")
    cid = db.create_conversation(conn, pid, "M")

    sizes = []
    for i in range(30):
        db.add_message(conn, cid, "user" if i % 2 == 0 else "assistant", "y" * 200)
        sizes.append(len(builder.build(conn, cid, "", mock.count_tokens).system))

    # COVERAGE mentions message counts so it moves by a few characters; the
    # transcript itself must not be in there.
    assert max(sizes) - min(sizes) < 200, f"system prompt grew from {min(sizes)} to {max(sizes)}"


def test_rendered_text_still_contains_everything(conn, convo):
    """rendered_text is the audit record, not the wire format -- the inspector
    and the eval harness both read it, so it keeps the dialogue."""
    mock = providers.get("mock")
    packet = builder.build(conn, convo, "", mock.count_tokens)
    for i in range(8):
        assert f"MARKER_{i}" in packet.rendered_text


# --- BUG 2: one count_tokens round-trip per section -------------------------
# For adapters where counting is an HTTP call, the old builder spent six
# requests per turn to populate an inspector bar chart.


def test_token_counting_is_called_at_most_twice_per_build(conn, convo):
    mock = providers.get("mock")
    calls: list[str] = []

    def counting_counter(text: str):
        calls.append(text)
        return mock.count_tokens(text)

    builder.build(conn, convo, "", counting_counter)
    assert len(calls) <= 2, f"{len(calls)} token-count calls per turn"


def test_section_breakdown_sums_to_the_authoritative_total(conn, convo):
    """The per-section numbers are apportioned from one real measurement, so
    they must reconcile. A breakdown that does not add up is worse than none."""
    mock = providers.get("mock")
    packet = builder.build(conn, convo, "", mock.count_tokens)
    assert abs(sum(packet.section_tokens.values()) - packet.token_count) <= len(
        packet.section_tokens
    )  # rounding only


# --- BUG 3: budget was accepted and ignored ---------------------------------


@pytest.mark.parametrize("budget", [200, 500, 1_000, 4_000])
def test_last_k_shrinks_to_fit_budget(conn, budget):
    mock = providers.get("mock")
    pid = db.create_project(conn, "P")
    cid = db.create_conversation(conn, pid, "M")
    for i in range(60):
        db.add_message(conn, cid, "user" if i % 2 == 0 else "assistant", "z" * 400)

    packet = builder.build(
        conn, cid, "", mock.count_tokens, strategy="last_k", budget=budget, k=60
    )
    assert packet.token_count <= budget or packet.window_size <= builder.MIN_K


def test_full_transcript_reports_being_over_budget_rather_than_hiding_it(conn):
    """full_transcript is the control condition: it does not fit to budget. It
    must say so, so the UI can warn instead of the API returning a 400."""
    mock = providers.get("mock")
    pid = db.create_project(conn, "P")
    cid = db.create_conversation(conn, pid, "M")
    for i in range(40):
        db.add_message(conn, cid, "user" if i % 2 == 0 else "assistant", "w" * 500)

    packet = builder.build(conn, cid, "", mock.count_tokens, budget=100)
    assert packet.over_budget is True
    assert packet.truncated is False


# --- BUG 4: the mock scored a perfect retrieval by matching the question -----


def test_mock_does_not_answer_by_echoing_the_question():
    mock = providers.get("mock")
    text, _ = mock.complete(
        [{"role": "user", "content": "Which datastore is the primary one?"}],
        system="[ACTIVE DECISIONS]\ndatastore.primary: PostgreSQL, chosen over MongoDB",
    )
    assert "PostgreSQL" in text
    assert "Which datastore is the primary one?" not in text.split("From context:")[-1]


def test_mock_admits_when_context_lacks_the_answer():
    mock = providers.get("mock")
    text, _ = mock.complete(
        [{"role": "user", "content": "What deployment target did we pick?"}],
        system="[ACTIVE DECISIONS]\nui.framework: Streamlit",
    )
    assert "Nothing in context matches" in text or "Streamlit" in text


# --- BUG 5: sidebar described the previous conversation after switching ------


def test_app_resolves_conversation_before_reading_from_it():
    """Static check: session state must be resolved above the sidebar block."""
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "relay" / "app.py"
    text = src.read_text()
    resolve_at = text.index('st.session_state.setdefault("conversation_id"')
    sidebar_at = text.index("with st.sidebar:")
    assert resolve_at < sidebar_at, "conversation is resolved after the sidebar reads it"


# --- engine-level: the two bugs above must not reappear through run_turn -----


def test_run_turn_sends_each_message_once(conn):
    mock = providers.get("mock")
    pid = db.create_project(conn, "P")
    cid = db.create_conversation(conn, pid, "M")

    engine.run_turn(conn, cid, mock, "UNIQUE_PHRASE_ALPHA")
    _, packet, _ = engine.run_turn(conn, cid, mock, "second question")

    turn_text = "\n".join(t["content"] for t in packet.turns)
    assert turn_text.count("UNIQUE_PHRASE_ALPHA") == 1
    assert packet.system.count("UNIQUE_PHRASE_ALPHA") == 0


def test_run_turn_stores_user_message_exactly_once(conn):
    mock = providers.get("mock")
    pid = db.create_project(conn, "P")
    cid = db.create_conversation(conn, pid, "M")
    engine.run_turn(conn, cid, mock, "only once please")
    rows = db.get_messages(conn, cid)
    assert sum(1 for r in rows if r["content"] == "only once please") == 1
