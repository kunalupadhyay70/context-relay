"""Replay recorded extractions. Entirely offline -- no model is contacted.

The fixtures under tests/fixtures/golden/ were produced by
`scripts/record_extractions.py` against a real configured model. This test
replays them through the production parser and validator and checks the durable
semantic contract.

What is asserted and what is not:

  asserted  -- the recorded raw response still parses under the production rules
  asserted  -- the (type, key) pairs, since keys ARE the contract
  asserted  -- the slot-level behaviour each conversation was designed to probe
               (reuse across a window boundary, resolution, supersession)
  not asserted -- exact wording of titles and bodies

Wording drifts harmlessly between model versions; keys do not. Pinning prose
would mean fifty red tests for a rephrased sentence, and people who learn to
re-record without reading the diff get no value from a golden test at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from relay.memory import extract

ROOT = Path(__file__).resolve().parents[1]
SPECS = ROOT / "eval" / "golden" / "conversations.yaml"
FIXTURES = ROOT / "tests" / "fixtures" / "golden"

CONVERSATIONS = {c["id"]: c for c in yaml.safe_load(SPECS.read_text())}
RECORDED = sorted(FIXTURES.glob("*.json")) if FIXTURES.is_dir() else []

MISSING = (
    "No golden fixtures recorded yet. They must come from a real model:\n"
    "    python scripts/record_extractions.py --dry-run   # see the plan\n"
    "    python scripts/record_extractions.py             # ~7 live calls\n"
    "Hand-written fixtures would test nothing about a real extractor."
)


@pytest.fixture(params=[p.stem for p in RECORDED] or [None])
def fixture(request):
    if request.param is None:
        pytest.skip(MISSING)
    return json.loads((FIXTURES / f"{request.param}.json").read_text())


def spec_for(fixture) -> dict:
    return CONVERSATIONS[fixture["fixture_id"]]


def items_of(pass_: dict) -> list[dict]:
    return pass_["items"]


def expectation_for(spec: dict, after: int) -> dict | None:
    return next((e for e in spec.get("expectations", []) if e["after"] == after), None)


# --- the fixture set itself ---------------------------------------------------


def test_all_three_conversations_are_recorded():
    if not RECORDED:
        pytest.skip(MISSING)
    assert {p.stem for p in RECORDED} == set(CONVERSATIONS), (
        "recorded fixtures do not match the conversation set; re-run the recorder"
    )


def test_recorder_mechanics_work_before_they_are_pointed_at_a_real_api():
    """The recorder truncates and restores the transcript around each cut so the
    extraction window matches what the running system would have seen. Getting
    that wrong is silent -- fixtures would just be recorded against the wrong
    context -- and it is live-facing code, so it is checked here with a staged
    extractor rather than discovered mid-recording.
    """
    import sys

    sys.path.insert(0, str(ROOT))
    import scripts.record_extractions as rec
    from test_slice1_dod import StagedProvider

    from relay import db

    spec = CONVERSATIONS["a_decision_supersession"]
    conn = db.bootstrap(":memory:")
    try:
        payload = rec.record_one(conn, spec, StagedProvider(), "staged")
        assert [p["after_message"] for p in payload["passes"]] == spec["extract_after"]
        assert len(db.get_messages(conn, 1)) == len(spec["messages"]), (
            "the transcript was not restored between cuts"
        )
        assert payload["final_active"], "nothing survived the replay"
        assert "aiza" not in json.dumps(payload).lower()
    finally:
        conn.close()


def test_conversations_probe_different_behaviours():
    """Three variations of the same example would leave real gaps unmeasured."""
    assert len(CONVERSATIONS) == 3
    all_slots = {
        s["name"]
        for c in CONVERSATIONS.values()
        for e in c.get("expectations", [])
        for s in e.get("slots", [])
    }
    assert len(all_slots) >= 3, f"only probes {all_slots}"


# --- the recorded output still satisfies production rules ---------------------


def test_raw_response_still_parses(fixture):
    """The production parser, not a lenient copy. If a rule tightens and an old
    recording no longer passes, that is the finding."""
    for pass_ in fixture["passes"]:
        payload = extract.parse(pass_["raw_response"])
        assert isinstance(payload, list)


def test_raw_response_still_validates(fixture):
    for pass_ in fixture["passes"]:
        items, _ = extract.to_items(extract.parse(pass_["raw_response"]))
        assert [i.key for i in items] == [i["key"] for i in pass_["items"]]


def test_recorded_keys_are_well_formed(fixture):
    from relay.memory import store

    for pass_ in fixture["passes"]:
        for item in items_of(pass_):
            assert store.KEY_PATTERN.match(item["key"]), item["key"]


def test_metadata_carries_no_secrets(fixture):
    blob = json.dumps(fixture).lower()
    for marker in ("api_key", "aiza", "sk-ant-", "authorization", "bearer "):
        assert marker not in blob, f"fixture contains {marker!r}"
    assert fixture["provider"] and fixture["model"]


# --- the semantic contract ----------------------------------------------------


def test_each_extraction_produced_the_expected_minimum(fixture):
    spec = spec_for(fixture)
    for pass_ in fixture["passes"]:
        exp = expectation_for(spec, pass_["after_message"])
        if not exp or "min_items" not in exp:
            continue
        assert len(items_of(pass_)) >= exp["min_items"], (
            f"{fixture['fixture_id']} @{pass_['after_message']}: "
            f"expected >= {exp['min_items']} items"
        )


def test_expected_slots_were_populated(fixture):
    """Slot-level, not wording-level: an item whose key or text touches the
    slot's evidence terms, with a type from the allowed set."""
    from eval.reuse import SlotSpec

    spec = spec_for(fixture)
    for pass_ in fixture["passes"]:
        exp = expectation_for(spec, pass_["after_message"])
        for slot in (exp or {}).get("slots", []):
            probe = SlotSpec(slot["name"], slot["evidence"])
            hits = [
                i for i in items_of(pass_)
                if probe.matches(i["key"], i["title"], i["body"])
            ]
            assert hits, (
                f"{fixture['fixture_id']} @{pass_['after_message']}: "
                f"nothing produced for slot {slot['name']}; "
                f"got {[i['key'] for i in items_of(pass_)]}"
            )
            allowed = slot.get("must_be_type")
            if allowed:
                assert any(h["type"] in allowed for h in hits), (
                    f"slot {slot['name']} produced {[h['type'] for h in hits]}, "
                    f"expected one of {allowed}"
                )


def test_slots_are_reused_across_the_window_boundary(fixture):
    """The mechanism the whole slice rests on. By the second extraction the
    original statement has often fallen out of the window, so reuse depends on
    the ACTIVE items in the prompt rather than on re-reading the transcript."""
    spec = spec_for(fixture)
    from eval.reuse import SlotSpec

    for pass_ in fixture["passes"]:
        exp = expectation_for(spec, pass_["after_message"])
        slot_name = (exp or {}).get("reuses_slot")
        if not slot_name:
            continue

        earlier = [p for p in fixture["passes"]
                   if p["after_message"] < pass_["after_message"]]
        evidence = next(
            s["evidence"] for e in spec["expectations"]
            for s in e.get("slots", []) if s["name"] == slot_name
        )
        probe = SlotSpec(slot_name, evidence)

        established = {
            i["key"] for p in earlier for i in items_of(p)
            if probe.matches(i["key"], i["title"], i["body"])
        }
        produced = {
            i["key"] for i in items_of(pass_)
            if probe.matches(i["key"], i["title"], i["body"])
        }
        assert established, f"nothing established for {slot_name} before this pass"
        assert produced & established, (
            f"key drift on {slot_name}: had {sorted(established)}, "
            f"produced {sorted(produced)}"
        )


def test_supersession_left_one_current_value(fixture):
    spec = spec_for(fixture)
    matches = [e for e in spec.get("expectations", []) if "active_value_matches" in e]
    if not matches:
        pytest.skip("this conversation does not test supersession")

    expected = matches[-1]["active_value_matches"].lower()
    titles = " ".join(i["title"].lower() + " " + i["body"].lower()
                      for i in fixture["final_active"])
    assert expected in titles, f"expected {expected!r} among the active items"


def test_the_rejected_value_is_not_a_current_fact(fixture):
    spec = spec_for(fixture)
    rejected = next(
        (e["rejected_mentions"] for e in spec.get("expectations", [])
         if "rejected_mentions" in e),
        None,
    )
    if not rejected:
        pytest.skip("this conversation has no rejected alternative")

    for item in fixture["final_active"]:
        surface = f"{item['title']} {item['body']}".lower()
        if rejected in surface:
            assert rejected in item["rejected_alternatives"].lower(), (
                f"{rejected!r} appears as a current fact in {item['key']}"
            )


def test_a_resolution_was_recorded(fixture):
    spec = spec_for(fixture)
    wants = any(e.get("expect_resolution") for e in spec.get("expectations", []))
    if not wants:
        pytest.skip("this conversation has no resolution step")

    resolved = any(p["resolves"] for p in fixture["passes"])
    statuses = {k["status"] for k in fixture["final_keys"]}
    assert resolved or "RESOLVED" in statuses, (
        "the open question was never closed; "
        f"final statuses: {statuses}"
    )
