"""The extractor: prompt construction, strict parsing, validation, application.

No network. A `ScriptedProvider` returns canned responses, so every branch of
the parser and validator is reachable deterministically. What a *real* model
returns is covered separately by the golden fixtures in test_extract_golden.py.
"""

from __future__ import annotations

import json

import pytest

from relay import db
from relay.memory import extract, store
from relay.models import ITEM_TYPES, MemoryItem, Usage


class ScriptedProvider:
    """Returns whatever it was handed. Records the prompts it received."""

    name = "scripted"
    model = "scripted-1"

    def __init__(self, response: str = "[]"):
        self.response = response
        self.calls: list[dict] = []

    def complete(self, messages, system=""):
        self.calls.append({"messages": messages, "system": system})
        return self.response, Usage(10, 10, exact=False)

    def count_tokens(self, text):
        return max(1, len(text) // 4), False

    def limits(self):
        return {"context_window": 100_000, "max_output": 4_096}

    def available(self):
        return True


ONE_DECISION = json.dumps([{
    "type": "DECISION",
    "key": "datastore.primary",
    "title": "Primary datastore is PostgreSQL",
    "body": "Relational queries over project and memory tables.",
    "rejected_alternatives": "MongoDB - schema churn",
    "importance": 4,
    "resolves_key": None,
}])


@pytest.fixture()
def project(conn):
    return db.create_project(conn, "Relay")


@pytest.fixture()
def convo(conn, project):
    cid = db.create_conversation(conn, project, "M")
    db.add_message(conn, cid, "user", "Let's use PostgreSQL, not MongoDB.")
    db.add_message(conn, cid, "assistant", "Noted.")
    return cid


# --- prompt construction -----------------------------------------------------


def test_active_items_are_put_in_front_of_the_model(conn, project, convo):
    """The mechanism of the whole slice. Without this the model mints a fresh
    key every run and supersession never fires."""
    store.upsert(conn, project, MemoryItem(
        type="DECISION", key="datastore.primary", title="MongoDB",
        body="document store", status="ACTIVE", importance=4,
    ))
    provider = ScriptedProvider(ONE_DECISION)
    extract.extract(conn, project, convo, provider)

    user = provider.calls[0]["messages"][0]["content"]
    assert "datastore.primary" in user
    assert "MongoDB" in user


def test_prompt_states_the_reuse_rule_not_just_the_format():
    system, _ = extract.build_prompt([], [])
    assert "REUSE AN EXISTING KEY VERBATIM" in system
    assert "datastore.primary" in system


def test_first_extraction_says_there_is_nothing_yet(conn, project, convo):
    provider = ScriptedProvider("[]")
    extract.extract(conn, project, convo, provider)
    assert "none yet" in provider.calls[0]["messages"][0]["content"]


def test_every_declared_type_is_offered_to_the_model():
    system, _ = extract.build_prompt([], [])
    for t in ITEM_TYPES:
        assert t in system


def test_transcript_is_rendered_with_roles(conn, project, convo):
    provider = ScriptedProvider("[]")
    extract.extract(conn, project, convo, provider)
    user = provider.calls[0]["messages"][0]["content"]
    assert "USER:" in user and "ASSISTANT:" in user
    assert "PostgreSQL" in user


# --- window ------------------------------------------------------------------


def test_window_overlaps_the_previous_one(conn, project):
    """[n-13, n], not [n-9, n]. Three messages of overlap so a decision that
    straddles a boundary is not lost; the keyed upsert makes the re-read free."""
    cid = db.create_conversation(conn, project, "M")
    for i in range(30):
        db.add_message(conn, cid, "user", f"m{i}")
    window = extract.window_messages(conn, cid)
    assert len(window) == extract.WINDOW == 14
    assert window[-1].content == "m29"
    assert window[0].content == "m16"
    assert extract.WINDOW - extract.EVERY == 4  # overlap, in messages


def test_window_handles_a_short_conversation(conn, project):
    cid = db.create_conversation(conn, project, "M")
    db.add_message(conn, cid, "user", "only one")
    assert len(extract.window_messages(conn, cid)) == 1


def test_empty_conversation_extracts_nothing(conn, project):
    cid = db.create_conversation(conn, project, "M")
    provider = ScriptedProvider(ONE_DECISION)
    result = extract.extract(conn, project, cid, provider)
    assert result.items == []
    assert provider.calls == [], "called the model with nothing to read"


@pytest.mark.parametrize(
    "count,expected",
    [(0, False), (1, False), (9, False), (10, True), (11, False), (20, True), (100, True)],
)
def test_trigger_fires_every_ten_messages(count, expected):
    assert extract.should_extract(count) is expected


# --- parsing -----------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param('[]', id="bare-empty"),
        pytest.param('[ ]', id="spaced"),
        pytest.param('```json\n[]\n```', id="json-fence"),
        pytest.param('```\n[]\n```', id="bare-fence"),
        pytest.param('Here is the JSON:\n[]', id="leading-prose"),
        pytest.param('[]\nHope that helps!', id="trailing-prose"),
        pytest.param('\n\n  []  \n', id="whitespace"),
    ],
)
def test_fences_and_prose_are_stripped(raw):
    assert extract.parse(raw) == []


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("", id="empty"),
        pytest.param("I could not find anything.", id="prose-only"),
        pytest.param("{}", id="object-not-array"),
        pytest.param('{"items": []}', id="wrapped-object"),
        pytest.param("[{,}]", id="malformed"),
        pytest.param("[1, 2,", id="truncated"),
        pytest.param("null", id="null"),
    ],
)
def test_unusable_responses_raise_rather_than_repair(raw):
    """A parser that repairs malformed output quietly turns a degrading
    extractor into a working one, right up until the numbers stop meaning
    anything."""
    with pytest.raises(extract.ExtractionError):
        extract.parse(raw)


def test_runaway_extractions_are_refused():
    payload = json.dumps([{"type": "FACT", "key": f"a.k{i}", "title": "t",
                           "importance": 3} for i in range(extract.MAX_ITEMS + 1)])
    with pytest.raises(extract.ExtractionError, match="runaway"):
        extract.parse(payload)


# --- validation --------------------------------------------------------------


def test_valid_payload_becomes_items():
    items, resolves = extract.to_items(extract.parse(ONE_DECISION))
    assert len(items) == 1 and resolves == []
    assert items[0].key == "datastore.primary"
    assert items[0].rejected_alternatives.startswith("MongoDB")


def test_keys_and_types_are_normalized_before_validation():
    payload = [{"type": "decision", "key": "  DataStore.Primary  ", "title": "x",
                "importance": 3}]
    items, _ = extract.to_items(payload)
    assert items[0].type == "DECISION"
    assert items[0].key == "datastore.primary"


@pytest.mark.parametrize(
    "entry,reason",
    [
        pytest.param({"type": "NOTE", "key": "a.b", "title": "t", "importance": 3}, "type", id="unknown-type"),
        pytest.param({"type": "FACT", "key": "Bad Key", "title": "t", "importance": 3}, "slot", id="bad-key"),
        pytest.param({"type": "FACT", "key": "a.b", "title": "", "importance": 3}, "title", id="no-title"),
        pytest.param({"type": "FACT", "key": "a.b", "title": "t", "importance": 9}, "importance", id="importance-high"),
        pytest.param({"type": "FACT", "key": "a.b", "title": "t", "importance": 0}, "importance", id="importance-low"),
        pytest.param({"key": "a.b", "title": "t", "importance": 3}, "type", id="missing-type"),
        pytest.param({"type": "FACT", "title": "t", "importance": 3}, "slot", id="missing-key"),
    ],
)
def test_invalid_entries_are_rejected(entry, reason):
    with pytest.raises(extract.ExtractionError, match=reason):
        extract.to_items([entry])


def test_non_object_elements_are_rejected():
    with pytest.raises(extract.ExtractionError, match="not an object"):
        extract.to_items(["just a string"])


def test_resolves_key_is_collected():
    payload = [{"type": "DECISION", "key": "deploy.target", "title": "Fly.io",
                "importance": 3, "resolves_key": "q.WhereDoWeDeploy"}]
    _, resolves = extract.to_items(payload)
    assert resolves == ["q.wheredowedeploy"]


# --- application -------------------------------------------------------------


def test_extraction_writes_through_to_the_store(conn, project, convo):
    result = extract.extract(conn, project, convo, ScriptedProvider(ONE_DECISION))
    assert result.applied["inserted"] == 1
    assert store.get_active(conn, project, "datastore.primary").title.endswith("PostgreSQL")


def test_apply_false_leaves_the_store_untouched(conn, project, convo):
    result = extract.extract(conn, project, convo, ScriptedProvider(ONE_DECISION), apply=False)
    assert len(result.items) == 1
    assert store.active_items(conn, project) == []


def test_a_malformed_response_writes_nothing(conn, project, convo):
    store.upsert(conn, project, MemoryItem(
        type="FACT", key="pre.existing", title="untouched", status="ACTIVE", importance=3,
    ))
    before = db.query(conn, "SELECT * FROM memory_items", ())

    with pytest.raises(extract.ExtractionError):
        extract.extract(conn, project, convo, ScriptedProvider("not json at all"))

    assert len(db.query(conn, "SELECT * FROM memory_items", ())) == len(before)


def test_one_bad_element_discards_the_whole_extraction(conn, project, convo):
    """All-or-nothing. A partially applied extraction leaves the store in a
    state no test describes and no reader can reason about."""
    payload = json.dumps([
        {"type": "DECISION", "key": "datastore.primary", "title": "PostgreSQL", "importance": 4},
        {"type": "DECISION", "key": "NOT A KEY", "title": "boom", "importance": 4},
    ])
    with pytest.raises(extract.ExtractionError):
        extract.extract(conn, project, convo, ScriptedProvider(payload))
    assert store.active_items(conn, project) == []


def test_re_extracting_the_same_decision_is_a_no_op(conn, project, convo):
    provider = ScriptedProvider(ONE_DECISION)
    first = extract.extract(conn, project, convo, provider)
    second = extract.extract(conn, project, convo, provider)
    assert first.applied["inserted"] == 1
    assert second.applied["unchanged"] == 1
    assert len(store.history(conn, project, "datastore.primary")) == 1


def test_a_revised_decision_supersedes(conn, project, convo):
    extract.extract(conn, project, convo, ScriptedProvider(json.dumps([{
        "type": "DECISION", "key": "datastore.primary", "title": "MongoDB",
        "body": "document store", "importance": 4,
    }])))
    result = extract.extract(conn, project, convo, ScriptedProvider(ONE_DECISION))
    assert result.applied["superseded"] == 1

    history = store.history(conn, project, "datastore.primary")
    assert [h.status for h in history] == ["SUPERSEDED", "ACTIVE"]
    assert history[0].superseded_by == history[1].id


# --- the drift metric --------------------------------------------------------


def test_reuse_rate_is_one_when_the_extractor_revises(conn, project, convo):
    provider = ScriptedProvider(ONE_DECISION)
    extract.extract(conn, project, convo, provider)
    second = extract.extract(conn, project, convo, provider)
    assert second.reuse_rate == 1.0
    assert second.reused_keys == ["datastore.primary"]
    assert second.new_keys == []


def test_reuse_rate_falls_when_the_extractor_invents_a_synonym(conn, project, convo):
    """What key drift actually looks like: `db.choice` on Tuesday,
    `datastore.primary` on Thursday. Nothing errors. Both rows stay ACTIVE and
    the packet starts contradicting itself. This number is the only alarm."""
    extract.extract(conn, project, convo, ScriptedProvider(ONE_DECISION))
    drifted = extract.extract(conn, project, convo, ScriptedProvider(json.dumps([{
        "type": "DECISION", "key": "db.choice", "title": "PostgreSQL", "importance": 4,
    }])))

    assert drifted.reuse_rate == 0.0
    assert drifted.new_keys == ["db.choice"]
    assert len(store.active_items(conn, project)) == 2  # the contradiction, visible


def test_extraction_records_the_window_it_read(conn, project, convo):
    result = extract.extract(conn, project, convo, ScriptedProvider(ONE_DECISION))
    assert result.window[0] > 0 and result.window[1] >= result.window[0]


def test_source_message_is_recorded_on_written_items(conn, project, convo):
    extract.extract(conn, project, convo, ScriptedProvider(ONE_DECISION))
    item = store.get_active(conn, project, "datastore.primary")
    assert item.source_message_id is not None


# --- model selection ---------------------------------------------------------


def test_extraction_model_override_is_honored(monkeypatch):
    from relay import providers

    monkeypatch.setenv("RELAY_EXTRACT_MODEL", "some-stronger-model")
    provider = extract.extraction_provider(providers, "mock")
    assert provider.model == "some-stronger-model"


def test_without_the_override_the_adapter_default_is_used(monkeypatch):
    from relay import providers

    monkeypatch.delenv("RELAY_EXTRACT_MODEL", raising=False)
    assert extract.extraction_provider(providers, "mock").model == "mock-1"
