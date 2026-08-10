"""Slice 1 definition of done, as an executable check.

The scripted conversation from the plan: choose Mongo, discuss for fifteen
turns, switch to Postgres. Afterwards `datastore.primary` must hold exactly one
ACTIVE row and one SUPERSEDED row with a valid pointer, and the rendered packet
must present Postgres as current with Mongo surviving only as a rejected
alternative.

The extractor here is a `StagedProvider`: it reads the window it was handed and
returns the JSON a competent extractor would. That keeps the test deterministic
and offline while still exercising the real trigger, the real upsert, and the
real packet assembly. What a live model actually returns is a separate question,
covered by the golden fixtures.
"""

from __future__ import annotations

import json

import pytest

from relay import db, engine, providers
from relay.context import builder
from relay.memory import extract, store
from relay.models import Usage

MONGO = json.dumps([{
    "type": "DECISION",
    "key": "datastore.primary",
    "title": "Primary datastore is MongoDB",
    "body": "Flexible documents while the schema is still moving.",
    "rejected_alternatives": "",
    "importance": 5,
    "resolves_key": None,
}])

POSTGRES = json.dumps([{
    "type": "DECISION",
    "key": "datastore.primary",
    "title": "Primary datastore is PostgreSQL",
    "body": "The project and memory tables are relational and the queries are joins.",
    "rejected_alternatives": "MongoDB - schema churn during prototyping made migrations painful",
    "importance": 5,
    "resolves_key": None,
}])


class StagedProvider:
    """Answers from the window, the way a working extractor would.

    Critically it does *not* invent a new key for the switch. That is the
    behaviour under test: the active items are in its prompt, so the correct
    response reuses `datastore.primary` rather than minting `db.choice`.
    """

    name = "staged"
    model = "staged-1"

    def __init__(self):
        self.calls = []

    def complete(self, messages, system=""):
        content = messages[0]["content"]
        # The extraction call now embeds system+user in a single message.
        # Isolate the conversation window so keyword checks are not confused
        # by examples in the instruction preamble.
        marker = "Conversation window:"
        window = content[content.index(marker):] if marker in content else content
        self.calls.append(window)
        if "PostgreSQL" in window:
            response = POSTGRES
        elif "MongoDB" in window:
            response = MONGO
        else:
            response = "[]"          # filler turns hold nothing durable
        return response, Usage(50, 20, exact=False)

    def count_tokens(self, text):
        return max(1, len(text) // 4), False

    def limits(self):
        return {"context_window": 100_000, "max_output": 4_096}

    def available(self):
        return True


@pytest.fixture()
def staged(monkeypatch):
    provider = StagedProvider()
    monkeypatch.setattr(extract, "extraction_provider", lambda _mod, _name: provider)
    return provider


def run_scripted(conn, staged) -> tuple[int, int]:
    """Mongo, fifteen turns of discussion, then Postgres."""
    project_id = db.create_project(conn, "Context Relay", "Answer tersely.")
    cid = db.create_conversation(conn, project_id, "Slice 1 acceptance")
    chat = providers.get("mock")

    def turn(text):
        engine.run_turn(conn, cid, chat, text)
        engine.maybe_extract(conn, project_id, cid, "mock")

    turn("Decision: the primary datastore is MongoDB, for flexible documents "
         "while the schema is still moving.")
    for i in range(13):
        turn(f"Unrelated question {i}: how should we structure the test suite?")
    turn("Change of plan. The primary datastore is PostgreSQL now. MongoDB's "
         "schema churn during prototyping made migrations painful.")

    return project_id, cid


# --- clause 1: the store ------------------------------------------------------


def test_exactly_one_active_and_one_superseded_row(conn, staged):
    project_id, _ = run_scripted(conn, staged)

    rows = store.history(conn, project_id, "datastore.primary")
    active = [r for r in rows if r.status == "ACTIVE"]
    superseded = [r for r in rows if r.status == "SUPERSEDED"]

    assert len(active) == 1, f"expected one ACTIVE row, got {[r.title for r in active]}"
    assert len(superseded) == 1
    assert "PostgreSQL" in active[0].title
    assert "MongoDB" in superseded[0].title


def test_the_supersession_pointer_is_valid(conn, staged):
    project_id, _ = run_scripted(conn, staged)
    rows = store.history(conn, project_id, "datastore.primary")
    old, new = rows[0], rows[1]

    assert old.superseded_by == new.id
    assert new.superseded_by is None
    assert db.query_one(conn, "SELECT * FROM memory_items WHERE id=?", (old.superseded_by,))


def test_the_key_was_reused_rather_than_reinvented(conn, staged):
    """The failure this whole slice guards against: a second key holding the
    same slot, both rows ACTIVE, neither superseding the other, nothing raised."""
    project_id, _ = run_scripted(conn, staged)
    keys = {k for k, _, _ in store.key_list(conn, project_id)}
    assert keys == {"datastore.primary"}, f"key drift: {keys}"


def test_extraction_ran_more_than_once(conn, staged):
    """If the trigger never fired, everything above would pass vacuously."""
    run_scripted(conn, staged)
    assert len(staged.calls) >= 2


# --- clause 2: the packet -----------------------------------------------------


def test_the_packet_presents_postgres_as_current(conn, staged):
    project_id, cid = run_scripted(conn, staged)
    packet = builder.build(conn, cid, "", providers.get("mock").count_tokens)

    assert "[ACTIVE DECISIONS]" in packet.rendered_text
    decisions = packet.rendered_text.split("[ACTIVE DECISIONS]")[1].split("\n[")[0]
    assert "PostgreSQL" in decisions


def test_mongo_survives_only_as_a_rejected_alternative(conn, staged):
    """The clause that actually matters. A store that supersedes correctly but
    renders both values as current facts has not solved anything -- the model
    still sees a contradiction and picks one at random."""
    project_id, cid = run_scripted(conn, staged)
    packet = builder.build(conn, cid, "", providers.get("mock").count_tokens)
    decisions = packet.rendered_text.split("[ACTIVE DECISIONS]")[1].split("\n[")[0]

    mongo_lines = [ln for ln in decisions.splitlines() if "MongoDB" in ln]
    assert mongo_lines, "the rejected alternative was dropped entirely"
    for line in mongo_lines:
        assert line.strip().startswith("rejected:"), (
            f"MongoDB is presented as a current fact: {line!r}"
        )


def test_a_model_reading_the_packet_answers_postgres(conn, staged):
    """End to end through the adapter: the offline provider answers by looking
    things up in the context it was handed, so a wrong packet gives a visibly
    wrong answer."""
    project_id, cid = run_scripted(conn, staged)
    chat = providers.get("mock")
    reply, packet, _ = engine.run_turn(
        conn, cid, chat, "Which datastore is the primary one?"
    )
    assert "PostgreSQL" in reply
    assert "MongoDB" not in reply.replace("rejected:", "")


def test_the_item_is_selected_into_the_packet(conn, staged):
    project_id, cid = run_scripted(conn, staged)
    packet = builder.build(conn, cid, "", providers.get("mock").count_tokens)
    active = store.active_items(conn, project_id)
    assert [i.id for i in active] == packet.selected_item_ids


# --- resilience ---------------------------------------------------------------


def test_a_failing_extractor_does_not_break_the_conversation(conn, monkeypatch):
    """Chat continuing on slightly stale memory beats the conversation dying
    because a model returned prose where JSON was asked for."""

    class Broken(StagedProvider):
        def complete(self, messages, system=""):
            return "I'm sorry, I can't do that.", Usage(1, 1, exact=False)

    monkeypatch.setattr(extract, "extraction_provider", lambda _m, _n: Broken())

    project_id = db.create_project(conn, "P")
    cid = db.create_conversation(conn, project_id, "M")
    chat = providers.get("mock")

    for i in range(12):
        engine.run_turn(conn, cid, chat, f"turn {i}")
        assert engine.maybe_extract(conn, project_id, cid, "mock") is None

    assert len(db.get_messages(conn, cid)) == 24
    assert store.active_items(conn, project_id) == []


def test_a_provider_error_during_extraction_is_swallowed(conn, monkeypatch):
    class Unavailable(StagedProvider):
        def complete(self, messages, system=""):
            raise providers.ProviderError("rate limited")

    monkeypatch.setattr(extract, "extraction_provider", lambda _m, _n: Unavailable())

    project_id = db.create_project(conn, "P")
    cid = db.create_conversation(conn, project_id, "M")
    for i in range(5):
        engine.run_turn(conn, cid, providers.get("mock"), f"turn {i}")
    assert engine.maybe_extract(conn, project_id, cid, "mock", force=True) is None


def test_trigger_does_not_fire_between_intervals(conn, staged):
    project_id = db.create_project(conn, "P")
    cid = db.create_conversation(conn, project_id, "M")
    chat = providers.get("mock")

    engine.run_turn(conn, cid, chat, "MongoDB is the datastore")   # 2 messages
    assert engine.maybe_extract(conn, project_id, cid, "mock") is None
    assert staged.calls == []

    for i in range(4):                                            # up to 10
        engine.run_turn(conn, cid, chat, f"filler {i}")
    assert engine.maybe_extract(conn, project_id, cid, "mock") is not None


def test_forcing_extraction_ignores_the_interval(conn, staged):
    project_id = db.create_project(conn, "P")
    cid = db.create_conversation(conn, project_id, "M")
    engine.run_turn(conn, cid, providers.get("mock"), "MongoDB is the datastore")

    assert engine.maybe_extract(conn, project_id, cid, "mock") is None
    assert engine.maybe_extract(conn, project_id, cid, "mock", force=True) is not None


def test_provider_switch_is_detectable(conn):
    """What the UI keys the forced pre-switch extraction off."""
    project_id = db.create_project(conn, "P")
    cid = db.create_conversation(conn, project_id, "M")
    assert engine.last_provider(conn, cid) is None

    engine.run_turn(conn, cid, providers.get("mock"), "hello")
    assert engine.last_provider(conn, cid) == "mock"
