"""The key-reuse metric itself, offline.

The scoring logic is the thing that decides whether Slice 1 passes its gate, so
it gets tested as carefully as the code it scores. A metric that quietly counts
a new memory as a reuse would report a healthy number for a broken extractor.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from eval import reuse
from relay.models import MemoryItem

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "eval" / "reuse_conversation.yaml"
SPEC = yaml.safe_load(FIXTURE.read_text())
SLOTS = reuse.load_slots(SPEC["slots"])


def item(key, title="t", body="", type="DECISION"):
    return MemoryItem(type=type, key=key, title=title, body=body,
                      status="ACTIVE", importance=3)


# --- the definition ----------------------------------------------------------


def test_reuse_counts_when_the_existing_key_is_used_verbatim():
    score = reuse.judge_extraction(
        SLOTS, ["datastore"], {"datastore": "datastore.primary"},
        [item("datastore.primary", "PostgreSQL is the primary store")],
    )
    assert score.opportunities == 1
    assert score.reused == 1
    assert score.rate == 1.0


def test_drift_is_a_new_key_on_an_existing_slot():
    score = reuse.judge_extraction(
        SLOTS, ["datastore"], {"datastore": "datastore.primary"},
        [item("db.choice", "PostgreSQL is the primary store")],
    )
    assert score.reused == 0
    assert [j.verdict for j in score.judgements] == ["drifted"]
    assert score.drifted[0].produced_key == "db.choice"
    assert score.rate == 0.0


def test_a_missed_opportunity_is_distinguished_from_drift():
    """Producing nothing for a slot is a different failure from producing the
    wrong key, and collapsing them would hide which one is happening."""
    score = reuse.judge_extraction(
        SLOTS, ["datastore"], {"datastore": "datastore.primary"},
        [item("ui.framework", "Streamlit")],
    )
    assert [j.verdict for j in score.judgements] == ["missed"]
    assert score.drifted == []


def test_new_memories_do_not_enter_the_denominator():
    """The correction that makes this metric mean something. A genuinely new
    memory had no key available to reuse; counting it either way would move the
    score for correct behaviour."""
    score = reuse.judge_extraction(
        SLOTS, ["datastore"], {"datastore": "datastore.primary"},
        [
            item("datastore.primary", "PostgreSQL"),
            item("deploy.target", "Fly.io"),         # new; no slot existed
            item("ui.framework", "Streamlit"),       # new
        ],
    )
    assert score.opportunities == 1, "new memories inflated the denominator"
    assert score.rate == 1.0
    assert sorted(score.new_memories) == ["deploy.target", "ui.framework"]


def test_no_opportunities_scores_zero_not_one():
    """A perfect score for an empty evaluation is how a broken harness passes."""
    score = reuse.judge_extraction(SLOTS, [], {}, [item("a.b")])
    assert score.opportunities == 0
    assert score.rate == 0.0


def test_an_unestablished_slot_is_not_counted_as_a_miss():
    """The fixture says the slot exists but the store does not have it, which
    means an earlier extraction failed. Counting it here would charge one
    failure twice."""
    score = reuse.judge_extraction(SLOTS, ["datastore"], {}, [item("db.choice")])
    assert score.opportunities == 0


@pytest.mark.parametrize(
    "reused,total,expected",
    [(4, 5, 0.8), (5, 5, 1.0), (0, 5, 0.0), (3, 4, 0.75), (5, 6, pytest.approx(0.833, abs=0.01))],
)
def test_rate_arithmetic(reused, total, expected):
    score = reuse.Score(judgements=[
        reuse.Judgement("s", "k", "k", verdict="reused" if i < reused else "drifted")
        for i in range(total)
    ])
    assert score.rate == expected


def test_merge_accumulates_across_passes():
    a = reuse.judge_extraction(SLOTS, ["datastore"], {"datastore": "datastore.primary"},
                               [item("datastore.primary")])
    b = reuse.judge_extraction(SLOTS, ["ui_framework"], {"ui_framework": "ui.framework"},
                               [item("ui.legacy", "Streamlit interface")])
    total = reuse.merge([a, b])
    assert total.opportunities == 2
    assert total.reused == 1
    assert total.rate == 0.5


# --- diagnostics --------------------------------------------------------------


def test_report_names_the_drifted_keys():
    """If the score is poor the report has to say which slots drifted, or the
    number is an accusation without evidence."""
    score = reuse.judge_extraction(
        SLOTS, ["datastore", "response_style"],
        {"datastore": "datastore.primary", "response_style": "preference.response_style"},
        [item("db.choice", "PostgreSQL store"), item("style.answers", "concise answers")],
    )
    text = score.report()
    assert "key_reuse_rate      : 0.00" in text
    assert "FAIL" in text
    assert "datastore.primary -> db.choice" in text
    assert "preference.response_style -> style.answers" in text


def test_report_marks_pass_at_the_gate():
    score = reuse.Score(judgements=[
        reuse.Judgement("s", "k", "k", verdict="reused") for _ in range(4)
    ] + [reuse.Judgement("s", "k", "x", verdict="drifted")])
    assert score.rate == 0.8
    assert "PASS" in score.report(0.80)


# --- the fixture is honest ----------------------------------------------------


def test_no_message_leaks_a_key_string():
    """If the conversation said a key out loud the model would copy it and the
    measurement would be of nothing."""
    text = " ".join(content for _role, content in SPEC["messages"]).lower()
    for slot in SLOTS:
        assert f"{slot}." not in text
    for suspicious in ("datastore.primary", "ui.framework", "deploy.target",
                       "preference.", "_key", "slot"):
        assert suspicious not in text, f"fixture leaks {suspicious!r}"


def test_fixture_is_sixty_messages():
    assert len(SPEC["messages"]) == 60


def test_every_extraction_point_has_ground_truth():
    for cut in SPEC["extract_after"]:
        assert cut in SPEC["opportunities"], f"no ground truth for message {cut}"


def test_there_are_enough_opportunities_to_measure():
    total = sum(len(v) for v in SPEC["opportunities"].values())
    assert total >= 5, f"only {total} reuse opportunities; too few to gate on"


def test_opportunities_reference_declared_slots():
    for cut, slots in SPEC["opportunities"].items():
        for name in slots:
            assert name in SLOTS, f"message {cut} references undeclared slot {name}"


def test_slots_are_established_before_they_are_reused():
    """An opportunity that precedes the slot's first appearance would be
    unwinnable, and would drag the score down for correct behaviour."""
    cuts = sorted(SPEC["opportunities"])
    seen: set[str] = set()
    for cut in cuts:
        for name in SPEC["opportunities"][cut]:
            assert name in seen or cut > cuts[0], (
                f"{name} is a reuse opportunity at {cut} before being established"
            )
        seen.update(SPEC["opportunities"][cut])


def test_the_evaluation_exercises_more_than_one_memory_type():
    types = {t for s in SPEC["slots"].values() for t in s["types"]}
    assert len(types) >= 3, f"only exercises {types}"
