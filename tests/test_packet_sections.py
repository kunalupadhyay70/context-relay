"""Memory items reaching the packet, and the budget split that governs them.

Slice 0 rendered two sections and left seven empty. These tests cover what
happens now that the rest have content: which items are selected, which are
excluded, and what the packet does when the budget cannot hold them all.
"""

from __future__ import annotations

import pytest

from relay import db, providers
from relay.context import builder
from relay.memory import store
from relay.models import MemoryItem

COUNTER = providers.get("mock").count_tokens


@pytest.fixture()
def project(conn):
    return db.create_project(conn, "Context Relay", "Answer tersely. No preamble.")


@pytest.fixture()
def convo(conn, project):
    cid = db.create_conversation(conn, project, "M")
    for i in range(6):
        db.add_message(conn, cid, "user" if i % 2 == 0 else "assistant", f"turn {i}")
    return cid


def add(conn, project, **kw):
    defaults = dict(type="DECISION", key="datastore.primary", title="PostgreSQL",
                    body="relational queries", status="ACTIVE", importance=4)
    defaults.update(kw)
    return store.upsert(conn, project, MemoryItem(**defaults))


# --- items reach the right sections ------------------------------------------


@pytest.mark.parametrize(
    "type,section",
    [
        ("DECISION", "ACTIVE DECISIONS"),
        ("FACT", "ACTIVE DECISIONS"),
        ("CONSTRAINT", "CONSTRAINTS"),
        ("OPEN_QUESTION", "OPEN QUESTIONS"),
        ("TASK", "CURRENT TASK"),
    ],
)
def test_each_type_lands_in_its_section(conn, project, convo, type, section):
    add(conn, project, type=type, key="slot.one", title="MARKER_VALUE")
    p = builder.build(conn, convo, "", COUNTER)
    assert f"[{section}]" in p.rendered_text
    body = p.rendered_text.split(f"[{section}]")[1]
    assert "MARKER_VALUE" in body.split("[")[0]


def test_sections_with_no_items_are_not_emitted(conn, project, convo):
    add(conn, project, type="DECISION")
    p = builder.build(conn, convo, "", COUNTER)
    assert "[ACTIVE DECISIONS]" in p.rendered_text
    assert "[CONSTRAINTS]" not in p.rendered_text
    assert "[OPEN QUESTIONS]" not in p.rendered_text


def test_selected_item_ids_records_what_went_in(conn, project, convo):
    _, a = add(conn, project, key="datastore.primary")
    _, b = add(conn, project, key="ui.framework", title="Streamlit")
    p = builder.build(conn, convo, "", COUNTER)
    assert sorted(p.selected_item_ids) == sorted([a, b])


def test_preferences_and_project_reach_the_packet(conn, project, convo):
    p = builder.build(conn, convo, "", COUNTER)
    assert "Answer tersely" in p.rendered_text
    assert "Context Relay" in p.rendered_text


def test_items_travel_in_the_system_prompt_not_the_turns(conn, project, convo):
    """Reconstructed context belongs in `system`; only real dialogue is sent as
    turns. Otherwise the model cannot tell what it actually said from what was
    reassembled on its behalf."""
    add(conn, project, title="MARKER_ITEM")
    p = builder.build(conn, convo, "", COUNTER)
    assert "MARKER_ITEM" in p.system
    assert all("MARKER_ITEM" not in t["content"] for t in p.turns)


def test_item_rendering_carries_reasoning_and_date(conn, project, convo):
    add(conn, project, body="chosen for joins",
        rejected_alternatives="MongoDB - schema churn")
    p = builder.build(conn, convo, "", COUNTER)
    assert "why: chosen for joins" in p.rendered_text
    assert "rejected: MongoDB" in p.rendered_text
    assert "[20" in p.rendered_text  # an ISO date on the item line


# --- supersession is respected -----------------------------------------------


def test_superseded_items_never_reach_the_packet(conn, project, convo):
    add(conn, project, title="MongoDB", body="document store")
    add(conn, project, title="PostgreSQL", body="relational queries")

    p = builder.build(conn, convo, "", COUNTER)
    decisions = p.rendered_text.split("[ACTIVE DECISIONS]")[1].split("[")[0]
    assert "PostgreSQL" in decisions
    assert "MongoDB" not in decisions


def test_the_rejected_value_appears_only_as_a_rejected_alternative(conn, project, convo):
    """Slice 1 definition of done, clause 2. A store that supersedes correctly
    but renders both values as current has not solved anything."""
    add(conn, project, title="MongoDB", body="document store")
    add(conn, project, title="PostgreSQL", body="relational queries",
        rejected_alternatives="MongoDB - schema churn during prototyping")

    p = builder.build(conn, convo, "", COUNTER)
    decisions = p.rendered_text.split("[ACTIVE DECISIONS]")[1].split("\n[")[0]

    assert "PostgreSQL" in decisions
    for line in decisions.splitlines():
        if "MongoDB" in line:
            assert line.strip().startswith("rejected:"), (
                f"MongoDB appears outside a rejected-alternatives line: {line!r}"
            )


def test_resolved_questions_drop_out(conn, project, convo):
    add(conn, project, type="OPEN_QUESTION", key="q.deploy", title="Where do we deploy?")
    assert "[OPEN QUESTIONS]" in builder.build(conn, convo, "", COUNTER).rendered_text

    store.resolve(conn, project, "q.deploy")
    assert "[OPEN QUESTIONS]" not in builder.build(conn, convo, "", COUNTER).rendered_text


def test_retracted_items_drop_out(conn, project, convo):
    add(conn, project, key="datastore.primary")
    store.retract(conn, project, "datastore.primary")
    p = builder.build(conn, convo, "", COUNTER)
    assert "[ACTIVE DECISIONS]" not in p.rendered_text
    assert p.selected_item_ids == []


# --- the budget split ---------------------------------------------------------


@pytest.mark.parametrize("budget", [1_000, 8_000, 24_000, 100_000])
def test_split_shares_sum_to_the_budget(budget):
    parts = builder.split_budget(budget)
    assert set(parts) == set(builder.SPLIT)
    assert abs(sum(parts.values()) - budget) <= len(parts)


def test_split_matches_the_planned_proportions():
    parts = builder.split_budget(10_000)
    assert parts["dialogue"] == 4_500
    assert parts["items"] == 2_500
    assert parts["artifacts"] == 2_000
    assert parts["context"] == 500
    assert parts["slack"] == 500


def test_low_importance_items_are_dropped_first(conn, project, convo):
    """A budget that fits half the items keeps the half that matters."""
    for i in range(40):
        add(conn, project, key=f"slot.k{i}", importance=(5 if i == 0 else 1),
            title=f"item {i}", body="x" * 300)

    p = builder.build(conn, convo, "", COUNTER, budget=2_000)
    kept = {i.id for i in store.active_items(conn, project) if i.id in set(p.selected_item_ids)}
    assert kept, "everything was dropped"

    top = store.active_items(conn, project)[0]
    assert top.id in p.selected_item_ids, "the most important item was dropped"
    assert len(p.selected_item_ids) < 40, "the item budget was not enforced"


def test_at_least_one_item_survives_a_tiny_budget(conn, project, convo):
    """Dropping every item silently would look identical to having none."""
    add(conn, project, title="critical", body="y" * 5_000, importance=5)
    p = builder.build(conn, convo, "", COUNTER, budget=200)
    assert len(p.selected_item_ids) == 1


def test_unused_artifact_share_cascades_into_dialogue(conn, project):
    """Artifacts are reserved but empty until Slice 2. Holding their 20% idle
    would shrink the transcript for no reason."""
    cid = db.create_conversation(conn, project, "M")
    for i in range(60):
        db.add_message(conn, cid, "user" if i % 2 == 0 else "assistant", "word " * 60)

    p = builder.build(conn, cid, "", COUNTER, strategy="last_k", k=60, budget=6_000)
    dialogue_only = builder.split_budget(6_000)["dialogue"]
    assert p.token_count > dialogue_only, "the cascade did not happen"
    assert p.token_count <= 6_000


@pytest.mark.parametrize("budget", [500, 1_500, 4_000, 12_000])
@pytest.mark.parametrize("items", [0, 5, 30])
@pytest.mark.parametrize("messages", [2, 20, 80])
def test_last_k_stays_under_budget(conn, project, budget, items, messages):
    """Pulled forward from Slice 2's test_packet_under_budget. Now that the
    sections carry real content, this is a constraint rather than a flag."""
    cid = db.create_conversation(conn, project, "M")
    for i in range(messages):
        db.add_message(conn, cid, "user" if i % 2 == 0 else "assistant", "word " * 40)
    for i in range(items):
        add(conn, project, key=f"slot.k{i}", title=f"item {i}", body="z" * 200)

    p = builder.build(conn, cid, "", COUNTER, strategy="last_k", k=80, budget=budget)
    assert p.token_count <= budget or p.window_size <= builder.MIN_K


def test_full_transcript_still_refuses_to_trim(conn, project):
    """It is the control condition. Fitting it to budget would make it a second
    strategy competing with the ones under measurement."""
    cid = db.create_conversation(conn, project, "M")
    for i in range(40):
        db.add_message(conn, cid, "user" if i % 2 == 0 else "assistant", "word " * 50)

    p = builder.build(conn, cid, "", COUNTER, budget=500)
    assert p.window_size == 40
    assert p.truncated is False
    assert p.over_budget is True


def test_token_counting_still_costs_at_most_two_calls(conn, project, convo):
    """Fitting is decided with the free local estimator; only the final packet
    is measured with the provider's counter, which may be a network call."""
    for i in range(20):
        add(conn, project, key=f"slot.k{i}", title=f"item {i}", body="q" * 100)

    calls = []

    def counting(text):
        calls.append(text)
        return COUNTER(text)

    builder.build(conn, convo, "", counting, strategy="last_k", k=6, budget=4_000)
    assert len(calls) <= 2, f"{len(calls)} counter calls"


def test_a_project_with_no_items_builds_the_same_packet_as_before(conn, project, convo):
    p = builder.build(conn, convo, "", COUNTER)
    assert p.selected_item_ids == []
    assert "[ACTIVE DECISIONS]" not in p.rendered_text
    assert "[PREAMBLE]" in p.rendered_text
