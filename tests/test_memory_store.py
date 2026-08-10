"""Keyed memory: upsert, supersession, resolution.

No model involved, so a failure here is unambiguously a storage bug. That is the
point of landing this module before the extractor.
"""

from __future__ import annotations

import pytest

from relay import db
from relay.memory import store
from relay.models import ITEM_TYPES, MemoryItem


@pytest.fixture()
def project(conn):
    return db.create_project(conn, "Relay")


def item(key="datastore.primary", title="PostgreSQL", body="relational queries",
         type="DECISION", importance=4, rejected="") -> MemoryItem:
    return MemoryItem(
        type=type, key=key, title=title, body=body,
        rejected_alternatives=rejected, status="ACTIVE", importance=importance,
    )


# --- the headline behaviour --------------------------------------------------


def test_supersede(conn, project):
    """Two items, same key, different body -> one ACTIVE, one SUPERSEDED,
    pointer correct."""
    action, old_id = store.upsert(conn, project, item(title="MongoDB", body="document store"))
    assert action == "inserted"

    action, new_id = store.upsert(conn, project, item(title="PostgreSQL", body="relational queries"))
    assert action == "superseded"

    rows = store.history(conn, project, "datastore.primary")
    assert len(rows) == 2
    assert rows[0].status == "SUPERSEDED"
    assert rows[0].superseded_by == new_id
    assert rows[1].status == "ACTIVE"
    assert rows[1].title == "PostgreSQL"

    active = store.active_items(conn, project)
    assert len(active) == 1 and active[0].title == "PostgreSQL"


def test_no_churn(conn, project):
    """Re-extracting an identical decision creates no new row.

    This is what makes the extractor's three-message window overlap free."""
    store.upsert(conn, project, item())
    for _ in range(5):
        action, _ = store.upsert(conn, project, item())
        assert action == "unchanged"
    assert len(store.history(conn, project, "datastore.primary")) == 1


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("relational queries", id="identical"),
        pytest.param("  relational   queries  ", id="whitespace"),
        pytest.param("Relational Queries", id="case"),
        pytest.param("relational queries.", id="trailing-period"),
        pytest.param("relational queries!!", id="trailing-punct"),
        pytest.param("relational\nqueries", id="newline-as-space"),
    ],
)
def test_cosmetic_differences_do_not_churn(conn, project, variant):
    store.upsert(conn, project, item(body="relational queries"))
    action, _ = store.upsert(conn, project, item(body=variant))
    assert action == "unchanged"


@pytest.mark.parametrize(
    "variant",
    [
        pytest.param("relational queries and joins", id="added-clause"),
        pytest.param("document store", id="different-value"),
        pytest.param("", id="emptied"),
        pytest.param("relational queries over project tables", id="qualified"),
    ],
)
def test_substantive_differences_do_supersede(conn, project, variant):
    """Over-merging is the unrecoverable direction: a real revision treated as
    unchanged loses memory with no error and no log line."""
    store.upsert(conn, project, item(body="relational queries"))
    action, _ = store.upsert(conn, project, item(body=variant))
    assert action == "superseded"


def test_title_change_alone_supersedes(conn, project):
    store.upsert(conn, project, item(title="MongoDB", body="same reasoning"))
    action, _ = store.upsert(conn, project, item(title="PostgreSQL", body="same reasoning"))
    assert action == "superseded"


def test_one_active_row_per_key_after_many_revisions(conn, project):
    for i in range(12):
        store.upsert(conn, project, item(title=f"choice {i}", body=f"reason {i}"))
    active = [r for r in store.history(conn, project, "datastore.primary") if r.status == "ACTIVE"]
    assert len(active) == 1
    assert active[0].title == "choice 11"


def test_supersession_chain_terminates_at_the_active_row(conn, project):
    ids = []
    for i in range(5):
        _, rid = store.upsert(conn, project, item(body=f"reason {i}"))
        ids.append(rid)

    node, hops = ids[0], 0
    while True:
        row = db.query_one(conn, "SELECT * FROM memory_items WHERE id=?", (node,))
        if row["superseded_by"] is None:
            break
        node, hops = row["superseded_by"], hops + 1
        assert hops <= 10, "chain does not terminate"
    assert node == ids[-1]
    assert hops == 4


def test_rejected_alternatives_travel_with_the_active_item(conn, project):
    """The old value must survive as a rejected alternative, not as a current
    fact. This is DoD clause 2 at the storage layer."""
    store.upsert(conn, project, item(title="MongoDB", body="document store"))
    store.upsert(conn, project, item(
        title="PostgreSQL", body="relational queries",
        rejected="MongoDB - schema churn during prototyping",
    ))
    active = store.active_items(conn, project)[0]
    assert "MongoDB" in active.rejected_alternatives
    assert "MongoDB" not in active.title
    assert "MongoDB" not in active.body


# --- keys and slots ----------------------------------------------------------


def test_different_keys_do_not_interfere(conn, project):
    store.upsert(conn, project, item(key="datastore.primary", title="PostgreSQL"))
    store.upsert(conn, project, item(key="ui.framework", title="Streamlit"))
    store.upsert(conn, project, item(key="deploy.target", title="Fly.io"))
    assert len(store.active_items(conn, project)) == 3
    assert store.existing_keys(conn, project) == {
        "datastore.primary", "ui.framework", "deploy.target"
    }


def test_projects_are_isolated(conn):
    a = db.create_project(conn, "A")
    b = db.create_project(conn, "B")
    store.upsert(conn, a, item(title="PostgreSQL"))
    store.upsert(conn, b, item(title="MongoDB"))
    assert store.active_items(conn, a)[0].title == "PostgreSQL"
    assert store.active_items(conn, b)[0].title == "MongoDB"


@pytest.mark.parametrize(
    "key",
    [
        "datastore.primary", "ui.framework", "api.endpoint.schedule",
        "bug.duplicate_placement", "deploy.target", "a", "a.b.c.d.e",
        "x1.y2", "cache.ttl_seconds",
    ],
)
def test_valid_keys_are_accepted(conn, project, key):
    action, _ = store.upsert(conn, project, item(key=key))
    assert action == "inserted"


@pytest.mark.parametrize(
    "key",
    [
        pytest.param("", id="empty"),
        pytest.param("Datastore.Primary", id="uppercase"),
        pytest.param("datastore primary", id="space"),
        pytest.param("datastore-primary", id="hyphen-top-level"),
        pytest.param(".leading", id="leading-dot"),
        pytest.param("trailing.", id="trailing-dot"),
        pytest.param("double..dot", id="double-dot"),
        pytest.param("datastore/primary", id="slash"),
        pytest.param("датастор.primary", id="non-ascii"),
    ],
)
def test_malformed_keys_are_rejected_before_any_write(conn, project, key):
    with pytest.raises(store.MemoryError_):
        store.upsert(conn, project, item(key=key))
    assert db.query(conn, "SELECT * FROM memory_items", ()) == []


@pytest.mark.parametrize("type", ITEM_TYPES)
def test_every_declared_type_round_trips(conn, project, type):
    store.upsert(conn, project, item(key=f"slot.{type.lower()}", type=type))
    assert store.active_items(conn, project, types=(type,))[0].type == type


@pytest.mark.parametrize("bad", ["decision", "NOTE", "", "FACTS"])
def test_unknown_types_are_rejected(conn, project, bad):
    with pytest.raises(store.MemoryError_):
        store.upsert(conn, project, item(type=bad))


@pytest.mark.parametrize("bad", [0, 6, -1, "4", None, 3.5])
def test_importance_outside_the_scale_is_rejected(conn, project, bad):
    with pytest.raises(store.MemoryError_):
        store.upsert(conn, project, item(importance=bad))


@pytest.mark.parametrize("blank", ["", "   ", "\n"])
def test_titleless_items_are_rejected(conn, project, blank):
    with pytest.raises(store.MemoryError_):
        store.upsert(conn, project, item(title=blank))


# --- ordering ----------------------------------------------------------------


def test_active_items_are_ordered_by_importance(conn, project):
    store.upsert(conn, project, item(key="low.one", importance=1))
    store.upsert(conn, project, item(key="high.one", importance=5))
    store.upsert(conn, project, item(key="mid.one", importance=3))
    assert [i.importance for i in store.active_items(conn, project)] == [5, 3, 1]


def test_ordering_is_the_budget_selection_order(conn, project):
    """A budget that fits half the items must keep the half that matters."""
    for i in range(10):
        store.upsert(conn, project, item(key=f"slot.k{i}", importance=(i % 5) + 1))

    ordered = store.active_items(conn, project)
    assert [i.importance for i in ordered] == sorted(
        (i.importance for i in ordered), reverse=True
    )
    assert all(i.importance == 5 for i in ordered[:2])   # exactly two 5s exist
    assert all(i.importance == 1 for i in ordered[-2:])


def test_type_filter(conn, project):
    store.upsert(conn, project, item(key="a.one", type="DECISION"))
    store.upsert(conn, project, item(key="b.one", type="CONSTRAINT"))
    store.upsert(conn, project, item(key="c.one", type="OPEN_QUESTION"))
    assert len(store.active_items(conn, project, types=("DECISION",))) == 1
    assert len(store.active_items(conn, project, types=("DECISION", "CONSTRAINT"))) == 2


# --- resolution --------------------------------------------------------------


@pytest.mark.parametrize("type", store.RESOLVABLE_TYPES)
def test_open_items_can_be_resolved(conn, project, type):
    store.upsert(conn, project, item(key="q.deploy", type=type, title="Where do we deploy?"))
    assert store.resolve(conn, project, "q.deploy") is not None
    assert store.active_items(conn, project) == []
    assert store.history(conn, project, "q.deploy")[0].status == "RESOLVED"


def test_resolving_an_unknown_key_is_a_no_op(conn, project):
    assert store.resolve(conn, project, "never.existed") is None


def test_decisions_cannot_be_resolved(conn, project):
    """An answered question is not a revised decision. Conflating them puts the
    answer in the slot where the question used to live."""
    store.upsert(conn, project, item(type="DECISION"))
    with pytest.raises(store.MemoryError_, match="not resolvable"):
        store.resolve(conn, project, "datastore.primary")


def test_retract_withdraws_without_replacing(conn, project):
    store.upsert(conn, project, item())
    assert store.retract(conn, project, "datastore.primary") is not None
    assert store.active_items(conn, project) == []
    assert store.history(conn, project, "datastore.primary")[0].superseded_by is None


def test_a_retracted_slot_can_be_filled_again(conn, project):
    store.upsert(conn, project, item(title="MongoDB"))
    store.retract(conn, project, "datastore.primary")
    action, _ = store.upsert(conn, project, item(title="PostgreSQL"))
    assert action == "inserted"
    assert len(store.active_items(conn, project)) == 1


# --- batch application -------------------------------------------------------


def test_apply_all_reports_each_action(conn, project):
    store.upsert(conn, project, item(key="datastore.primary", body="old"))
    counts = store.apply_all(conn, project, [
        item(key="datastore.primary", body="new"),
        item(key="ui.framework", title="Streamlit"),
    ])
    assert counts["superseded"] == 1
    assert counts["inserted"] == 1


def test_apply_all_is_atomic(conn, project):
    """A half-applied extraction leaves the store in a state no test describes
    and no reader can reason about."""
    store.upsert(conn, project, item(key="ui.framework", title="Streamlit"))
    before = db.query(conn, "SELECT * FROM memory_items", ())

    with pytest.raises(store.MemoryError_):
        store.apply_all(conn, project, [
            item(key="datastore.primary", title="PostgreSQL"),   # valid
            item(key="INVALID KEY", title="boom"),               # rejected
        ])

    after = db.query(conn, "SELECT * FROM memory_items", ())
    assert len(after) == len(before), "the valid item was written despite the rollback"
    assert store.get_active(conn, project, "datastore.primary") is None


def test_apply_all_handles_resolutions(conn, project):
    store.upsert(conn, project, item(key="q.deploy", type="OPEN_QUESTION", title="Where?"))
    counts = store.apply_all(conn, project, [], resolves=["q.deploy"])
    assert counts["resolved"] == 1


# --- diagnostics -------------------------------------------------------------


def test_key_list_exposes_drift(conn, project):
    """Two near-identical keys side by side is what drift looks like, and it is
    invisible from anywhere else."""
    store.upsert(conn, project, item(key="datastore.primary", title="PostgreSQL"))
    store.upsert(conn, project, item(key="db.choice", title="PostgreSQL"))
    keys = {k for k, _, _ in store.key_list(conn, project)}
    assert keys == {"datastore.primary", "db.choice"}


def test_superseded_pairs_reports_old_and_replacement(conn, project):
    store.upsert(conn, project, item(title="MongoDB"))
    store.upsert(conn, project, item(title="PostgreSQL"))
    pairs = store.superseded_pairs(conn, project)
    assert len(pairs) == 1
    old, new = pairs[0]
    assert old.title == "MongoDB" and new.title == "PostgreSQL"


@pytest.mark.parametrize(
    "existing,extracted,expected",
    [
        pytest.param({"a.b"}, ["a.b"], 1.0, id="full-reuse"),
        pytest.param({"a.b"}, ["a.b", "c.d"], 0.5, id="half"),
        pytest.param(set(), ["a.b", "c.d"], 0.0, id="all-new"),
        pytest.param({"a.b"}, [], 1.0, id="nothing-extracted"),
        pytest.param({"a.b", "c.d"}, ["a.b", "c.d", "e.f", "g.h"], 0.5, id="two-of-four"),
    ],
)
def test_key_reuse_rate(existing, extracted, expected):
    assert store.key_reuse_rate(existing, extracted) == pytest.approx(expected)


def test_reuse_rate_is_high_when_the_extractor_revises_rather_than_invents(conn, project):
    """The behaviour the metric is meant to detect, exercised end to end at the
    storage layer: a second pass over the same slots should reuse all of them."""
    first = [item(key=f"slot.k{i}", body="v1") for i in range(5)]
    store.apply_all(conn, project, first)

    existing = store.existing_keys(conn, project)
    second = [f"slot.k{i}" for i in range(5)]
    assert store.key_reuse_rate(existing, second) == 1.0
