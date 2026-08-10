"""Slice 3 final verification: methodology tests A-L.

These tests validate that the benchmark's reporting, scoring, and isolation
properties are trustworthy. They do NOT assert that ContextRelay must win.

  A  — Held-out metadata distinguishes unique questions from total evaluations
  B  — overall_context_recall counts each evaluation exactly once
  C  — current_after_supersession and superseded_history are distinct categories
  D  — keyed current-state scoring checks model-visible included state, not DB-only
  E  — last_k scoring cannot access messages outside its retained dialogue window
  F  — negated/wrong-state phrase does not score as correct via structured path
  G  — every scored result has evidence metadata fields
  H  — failure results have no fabricated evidence
  I  — held-out aggregation excludes the dev fixture
  J  — 30/50/70 budget policy is fixed and mechanically derived
  K  — offline measurement makes zero network calls
  L  — re-running produces deterministic results
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relay import db  # noqa: E402
from relay.context import builder  # noqa: E402
from relay.providers.base import estimate_tokens  # noqa: E402
from scripts.measure_context_retention import (  # noqa: E402
    DEV_FIXTURE_PATH,
    HELDOUT_FIXTURES,
    Question,
    _insert_memory_items,
    _strategy_to_dict,
    heldout_to_json,
    load_questions,
    run_benchmark,
    run_heldout_fixtures,
    score_question,
)

RESULTS_DIR = ROOT / "results"


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def heldout_a():
    fixture_path, gt_path, name = HELDOUT_FIXTURES[0]
    return (
        yaml.safe_load(fixture_path.read_text()),
        yaml.safe_load(gt_path.read_text()),
        name,
    )


@pytest.fixture(scope="module")
def heldout_b():
    fixture_path, gt_path, name = HELDOUT_FIXTURES[1]
    return (
        yaml.safe_load(fixture_path.read_text()),
        yaml.safe_load(gt_path.read_text()),
        name,
    )


# ---------------------------------------------------------------------------
# Test A: metadata distinguishes unique questions from total evaluations
# ---------------------------------------------------------------------------


def test_a_sample_metadata_present_in_heldout_json():
    """retention_heldout.json contains sample_metadata with unique and total counts."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    assert "sample_metadata" in data
    m = data["sample_metadata"]
    assert "unique_question_count" in m
    assert "question_budget_evaluations" in m
    assert "heldout_fixture_count" in m
    assert "budget_condition_count" in m


def test_a_unique_vs_total_evaluations_distinct():
    """unique_question_count < question_budget_evaluations (different concepts)."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    m = data["sample_metadata"]
    assert m["unique_question_count"] < m["question_budget_evaluations"], (
        f"unique={m['unique_question_count']} should be less than "
        f"evaluations={m['question_budget_evaluations']}; "
        "each unique question is tested at multiple budgets"
    )


def test_a_metadata_arithmetic_correct():
    """question_budget_evaluations == unique_question_count × budget_condition_count."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    m = data["sample_metadata"]
    assert m["question_budget_evaluations"] == (
        m["unique_question_count"] * m["budget_condition_count"]
    ), (
        f"{m['question_budget_evaluations']} != "
        f"{m['unique_question_count']} × {m['budget_condition_count']}"
    )


def test_a_note_field_describes_evaluations():
    """The 'note' field in heldout JSON references 'evaluation', not 'independent questions'."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    note = data.get("note", "")
    assert "evaluation" in note.lower(), (
        f"Note field does not mention 'evaluation': {note!r}"
    )


# ---------------------------------------------------------------------------
# Test B: overall_context_recall counts each evaluation exactly once
# ---------------------------------------------------------------------------


def test_b_overall_recall_total_equals_54():
    """overall_context_recall total = 18 unique × 3 budgets = 54 evaluations."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    for strategy in ("keyed_memory", "last_k_only"):
        total = data["aggregate"][strategy]["overall_context_recall"]["total"]
        assert total == 54, (
            f"aggregate[{strategy}]['overall_context_recall']['total'] = {total}; "
            "expected 54 (18 unique questions × 3 budget conditions)"
        )


def test_b_recall_by_category_sums_match_total(heldout_a):
    """Sum of category question counts equals overall question count per run."""
    fixture, gt, name = heldout_a
    questions = load_questions(gt)
    budget = gt["budgets"]["50pct"]

    results = run_benchmark(
        budget=budget,
        k=len(fixture["messages"]),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )
    for strategy_name, r in results.items():
        cat_total = sum(t for _, t in r.recall_by_category.values())
        assert cat_total == len(questions), (
            f"{strategy_name}: recall_by_category sums to {cat_total}, "
            f"expected {len(questions)}"
        )


# ---------------------------------------------------------------------------
# Test C: current_after_supersession and superseded_history are distinct
# ---------------------------------------------------------------------------


def test_c_both_new_categories_present_in_heldout():
    """current_after_supersession and superseded_history appear across held-out GTs."""
    all_cats = set()
    for _, gt_path, _ in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        for q in gt["questions"]:
            all_cats.add(q["category"])
    assert "current_after_supersession" in all_cats
    assert "superseded_history" in all_cats


def test_c_legacy_supersession_category_absent():
    """Legacy 'supersession' category has been fully migrated in all held-out GTs."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        for q in gt["questions"]:
            assert q["category"] != "supersession", (
                f"{name}/{q['id']}: category='supersession' still present; "
                "must be reclassified to 'current_after_supersession' or 'superseded_history'"
            )


def test_c_current_after_supersession_has_superseded_phrases():
    """current_after_supersession questions carry superseded_phrases for stale detection."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        for q in gt["questions"]:
            if q["category"] == "current_after_supersession":
                assert q.get("superseded_phrases"), (
                    f"{name}/{q['id']}: current_after_supersession needs superseded_phrases"
                )


def test_c_superseded_history_has_empty_superseded_phrases():
    """superseded_history questions have empty superseded_phrases (asking FOR the old value)."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        for q in gt["questions"]:
            if q["category"] == "superseded_history":
                phrases = q.get("superseded_phrases", [])
                assert not phrases, (
                    f"{name}/{q['id']}: superseded_history should have empty "
                    f"superseded_phrases; got {phrases!r}"
                )


# ---------------------------------------------------------------------------
# Test D: keyed scoring uses model-visible (in-packet) items only
# ---------------------------------------------------------------------------


def test_d_structured_scoring_requires_item_in_selected_ids():
    """score_question uses structured path only when item_id is in selected_item_ids."""
    q = Question(
        id="test_q",
        question="What database?",
        expected_phrases=["postgresql"],
        category="current_decision",
        memory_key="db.primary",
    )
    spec = [{"key": "db.primary", "type": "DECISION",
             "title": "Primary database is PostgreSQL",
             "body": "Chosen for relational queries.",
             "rejected_alternatives": ""}]
    key_to_id = {"db.primary": 42}

    # Item present → structured hit
    result_in = score_question(
        q, "no mention here",
        strategy="keyed_memory",
        memory_items_spec=spec,
        selected_item_ids={42},
        key_to_id=key_to_id,
    )
    assert result_in.hit
    assert result_in.evidence_source == "structured_memory"

    # Item NOT present → text search miss (no "postgresql" in text)
    result_out = score_question(
        q, "no mention here",
        strategy="keyed_memory",
        memory_items_spec=spec,
        selected_item_ids={99},
        key_to_id=key_to_id,
    )
    assert not result_out.hit
    assert result_out.evidence_source == "none"


def test_d_item_in_db_but_not_packet_does_not_give_structured_credit(heldout_a):
    """Items that fit in DB but not in the packet must not yield structured_memory evidence."""
    fixture, gt, name = heldout_a
    questions = load_questions(gt)

    very_tight = 50
    conn = db.bootstrap(":memory:")
    project_id = db.create_project(conn, "test_d", "")
    conv_id = db.create_conversation(conn, project_id, "Test")
    for role, content in fixture["messages"]:
        db.add_message(conn, conv_id, role, content)
    key_to_id = _insert_memory_items(conn, project_id, gt["memory_items"])

    def _counter(text):
        return estimate_tokens(text), False

    packet = builder.build(
        conn, conv_id, "", _counter, strategy="last_k", budget=very_tight, k=5
    )
    conn.close()

    missing_ids = set(key_to_id.values()) - set(packet.selected_item_ids)
    if not missing_ids:
        pytest.skip("All items fit even at very tight budget")

    selected_set = set(packet.selected_item_ids)
    for q in questions:
        if q.memory_key and key_to_id.get(q.memory_key) in missing_ids:
            result = score_question(
                q, packet.rendered_text,
                strategy="keyed_memory",
                memory_items_spec=gt["memory_items"],
                selected_item_ids=selected_set,
                key_to_id=key_to_id,
            )
            assert result.evidence_source != "structured_memory", (
                f"{q.id}: item {q.memory_key!r} was not in packet but got "
                "evidence_source='structured_memory'"
            )


# ---------------------------------------------------------------------------
# Test E: last_k cannot access messages outside its window
# ---------------------------------------------------------------------------


def test_e_last_k_misses_long_range_facts_at_tight_budget(heldout_a):
    """At 30% budget, last_k misses at least one long_range_fact."""
    fixture, gt, name = heldout_a
    questions = load_questions(gt)
    budget = gt["budgets"]["30pct"]

    results = run_benchmark(
        budget=budget,
        k=len(fixture["messages"]),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )
    lk = results["last_k_only"]
    long_range_misses = [
        r for r in lk.question_results
        if r.category == "long_range_fact" and not r.hit
    ]
    assert long_range_misses, (
        f"{name} at 30% budget: last_k answered all long_range_fact questions. "
        "Expected at least one miss due to narrow dialogue window."
    )


def test_e_last_k_window_is_trimmed_at_tight_budget(heldout_a):
    """last_k window at 30% budget is smaller than full history."""
    fixture, gt, name = heldout_a
    questions = load_questions(gt)
    budget = gt["budgets"]["30pct"]

    results = run_benchmark(
        budget=budget,
        k=len(fixture["messages"]),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )
    lk = results["last_k_only"]
    assert lk.window_size < lk.history_size, (
        f"last_k window ({lk.window_size}) == history ({lk.history_size}); "
        "30% budget should force trimming"
    )


# ---------------------------------------------------------------------------
# Test F: structured scoring prevents false positives from negated context
# ---------------------------------------------------------------------------


def test_f_rejected_phrase_in_title_body_does_not_score_current_state():
    """A phrase in rejected_alternatives does NOT score as a current_decision hit.

    This is the core false-positive case: 'We considered X but chose Y.'
    If 'X' appears only in rejected_alternatives, a current_decision question
    for 'X' must NOT hit via the structured path.
    """
    q = Question(
        id="datastore",
        question="What is the current datastore?",
        expected_phrases=["mongodb"],
        category="current_decision",
        memory_key="db.primary",
    )
    spec = [{"key": "db.primary", "type": "DECISION",
             "title": "Primary database is PostgreSQL",
             "body": "Best fit for relational data.",
             "rejected_alternatives": "MongoDB - schema churn during prototyping"}]
    result = score_question(
        q, "",
        strategy="keyed_memory",
        memory_items_spec=spec,
        selected_item_ids={1},
        key_to_id={"db.primary": 1},
    )
    assert not result.hit, (
        "current_decision scorer found 'mongodb' but it only appears in "
        "rejected_alternatives — must NOT be credited as current state"
    )
    assert result.evidence_source == "none"


def test_f_superseded_history_uses_rejected_alternatives_not_title():
    """superseded_history scorer looks in rejected_alternatives, not title+body."""
    # Old value is only in rejected_alternatives
    q_hist = Question(
        id="old_db",
        question="What database did we start with?",
        expected_phrases=["mongodb"],
        category="superseded_history",
        memory_key="db.primary",
    )
    q_curr = Question(
        id="curr_db",
        question="What are we using now?",
        expected_phrases=["postgresql"],
        category="current_decision",
        memory_key="db.primary",
    )
    spec = [{"key": "db.primary", "type": "DECISION",
             "title": "Primary database is PostgreSQL",
             "body": "Best fit for relational queries.",
             "rejected_alternatives": "MongoDB - schema churn"}]
    key_to_id = {"db.primary": 5}
    sel = {5}

    # superseded_history: "mongodb" in rejected_alternatives → HIT
    r_hist = score_question(
        q_hist, "",
        strategy="keyed_memory",
        memory_items_spec=spec,
        selected_item_ids=sel,
        key_to_id=key_to_id,
    )
    assert r_hist.hit, "'mongodb' is in rejected_alternatives → superseded_history should hit"
    assert r_hist.evidence_source == "structured_memory"

    # current_decision: "postgresql" in title → HIT
    r_curr = score_question(
        q_curr, "",
        strategy="keyed_memory",
        memory_items_spec=spec,
        selected_item_ids=sel,
        key_to_id=key_to_id,
    )
    assert r_curr.hit, "'postgresql' is in title → current_decision should hit"
    assert r_curr.evidence_source == "structured_memory"

    # Isolation: current_decision for "mongodb" should NOT hit (only in rejected_alts)
    q_wrong = Question(
        id="wrong_curr",
        question="What are we using now?",
        expected_phrases=["mongodb"],
        category="current_decision",
        memory_key="db.primary",
    )
    r_wrong = score_question(
        q_wrong, "",
        strategy="keyed_memory",
        memory_items_spec=spec,
        selected_item_ids=sel,
        key_to_id=key_to_id,
    )
    assert not r_wrong.hit, (
        "current_decision for 'mongodb' should NOT hit; "
        "it only appears in rejected_alternatives, not title+body"
    )


# ---------------------------------------------------------------------------
# Test G: every scored result has evidence metadata fields
# ---------------------------------------------------------------------------


def test_g_all_results_have_evidence_fields(heldout_a):
    """Every QuestionResult has evidence_source and matched_evidence."""
    fixture, gt, name = heldout_a
    questions = load_questions(gt)
    budget = gt["budgets"]["50pct"]

    results = run_benchmark(
        budget=budget,
        k=len(fixture["messages"]),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )
    valid_sources = {"structured_memory", "recent_dialogue", "rendered_text", "none"}
    for strategy_name, r in results.items():
        for qr in r.question_results:
            assert hasattr(qr, "evidence_source"), (
                f"{strategy_name}/{qr.question_id}: missing evidence_source"
            )
            assert hasattr(qr, "matched_evidence"), (
                f"{strategy_name}/{qr.question_id}: missing matched_evidence"
            )
            assert qr.evidence_source in valid_sources, (
                f"{strategy_name}/{qr.question_id}: "
                f"unknown evidence_source {qr.evidence_source!r}"
            )


def test_g_evidence_fields_in_serialised_json(heldout_a):
    """_strategy_to_dict includes evidence_source and matched_evidence per question."""
    fixture, gt, name = heldout_a
    questions = load_questions(gt)
    budget = gt["budgets"]["50pct"]

    results = run_benchmark(
        budget=budget,
        k=len(fixture["messages"]),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )
    for strategy_name, r in results.items():
        d = _strategy_to_dict(r)
        for qr_dict in d["questions"]:
            assert "evidence_source" in qr_dict, (
                f"{strategy_name}/{qr_dict['id']}: 'evidence_source' missing from JSON"
            )
            assert "matched_evidence" in qr_dict, (
                f"{strategy_name}/{qr_dict['id']}: 'matched_evidence' missing from JSON"
            )


# ---------------------------------------------------------------------------
# Test H: failure results carry no fabricated evidence
# ---------------------------------------------------------------------------


def test_h_text_miss_has_empty_evidence():
    """A text-search miss must have evidence_source='none' and empty matched_evidence."""
    q = Question(
        id="missing",
        question="What is the answer?",
        expected_phrases=["xyzzy_impossible"],
        category="long_range_fact",
    )
    result = score_question(q, "Nothing relevant here.", strategy="last_k_only")
    assert not result.hit
    assert result.evidence_source == "none"
    assert result.matched_evidence == ""


def test_h_structured_miss_has_empty_evidence():
    """A structured-path miss has evidence_source='none' and empty matched_evidence."""
    q = Question(
        id="db_q",
        question="What database?",
        expected_phrases=["sqlite"],
        category="current_decision",
        memory_key="db.primary",
    )
    spec = [{"key": "db.primary", "type": "DECISION",
             "title": "Primary database is PostgreSQL",
             "body": "Relational queries.",
             "rejected_alternatives": ""}]
    result = score_question(
        q, "irrelevant",
        strategy="keyed_memory",
        memory_items_spec=spec,
        selected_item_ids={1},
        key_to_id={"db.primary": 1},
    )
    assert not result.hit
    assert result.evidence_source == "none"
    assert result.matched_evidence == ""


def test_h_hit_has_non_empty_evidence():
    """A hit must have evidence_source != 'none' and non-empty matched_evidence."""
    q = Question(
        id="hit_q",
        question="What database?",
        expected_phrases=["postgresql"],
        category="long_range_fact",
    )
    result = score_question(
        q, "We are using PostgreSQL for all data.", strategy="last_k_only"
    )
    assert result.hit
    assert result.evidence_source != "none"
    assert result.matched_evidence != ""


# ---------------------------------------------------------------------------
# Test I: held-out aggregation excludes dev fixture
# ---------------------------------------------------------------------------


def test_i_heldout_json_excludes_dev():
    """retention_heldout.json fixtures dict contains only the three held-out fixtures."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    expected = {"heldout_a_arch", "heldout_b_ml", "heldout_c_debug"}
    actual = set(data["fixtures"].keys())
    assert actual == expected, (
        f"Unexpected fixture keys: {actual - expected}; missing: {expected - actual}"
    )


def test_i_dev_fixture_name_absent():
    """The dev fixture stem does not appear as a key in the held-out JSON."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    assert DEV_FIXTURE_PATH.stem not in data["fixtures"]
    assert "development" not in data["fixtures"]


# ---------------------------------------------------------------------------
# Test J: 30/50/70 budget policy is fixed
# ---------------------------------------------------------------------------

_EXPECTED_RATIOS = {"30pct": 0.30, "50pct": 0.50, "70pct": 0.70}
_TOLERANCE = 40


def test_j_budget_ratios_are_mechanically_derived():
    """Each budget ≈ round(T × ratio) within tolerance."""
    for fixture_path, gt_path, name in HELDOUT_FIXTURES:
        fixture = yaml.safe_load(fixture_path.read_text())
        gt = yaml.safe_load(gt_path.read_text())
        full_text = "\n".join(
            f"{role}: {content}" for role, content in fixture["messages"]
        )
        T = estimate_tokens(full_text)
        for label, ratio in _EXPECTED_RATIOS.items():
            expected = round(T * ratio)
            actual = gt["budgets"][label]
            assert abs(actual - expected) <= _TOLERANCE, (
                f"{name} {label}: GT has {actual}, round({T}×{ratio})={expected} "
                f"(diff={abs(actual - expected)}, tol={_TOLERANCE})"
            )


def test_j_budget_labels_are_exactly_three():
    """Budget labels are exactly '30pct', '50pct', '70pct' — no others."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        assert set(gt["budgets"].keys()) == {"30pct", "50pct", "70pct"}, (
            f"{name}: unexpected budget labels {set(gt['budgets'].keys())!r}"
        )


# ---------------------------------------------------------------------------
# Test K: offline measurement makes zero network calls
# ---------------------------------------------------------------------------


def test_k_run_benchmark_makes_no_network_calls(monkeypatch, heldout_b):
    """run_benchmark must not open any network connection."""
    import socket

    def _no_network(self, *args, **kwargs):
        raise RuntimeError("Network call during benchmark — forbidden")

    monkeypatch.setattr(socket.socket, "__init__", _no_network)

    fixture, gt, _ = heldout_b
    questions = load_questions(gt)
    _, budget = list(gt["budgets"].items())[1]  # 50pct

    run_benchmark(
        budget=budget,
        k=len(fixture["messages"]),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )


def test_k_score_question_makes_no_network_calls(monkeypatch):
    """score_question is a pure local function — no I/O."""
    import socket

    def _no_network(self, *args, **kwargs):
        raise RuntimeError("Network call from score_question — forbidden")

    monkeypatch.setattr(socket.socket, "__init__", _no_network)

    q = Question(
        id="net_q",
        question="Any question",
        expected_phrases=["foo"],
        category="long_range_fact",
    )
    score_question(q, "foo bar baz", strategy="last_k_only")


# ---------------------------------------------------------------------------
# Test L: re-running produces deterministic results
# ---------------------------------------------------------------------------


def test_l_two_runs_produce_identical_results(heldout_a):
    """Two independent run_benchmark calls produce identical hits, sources, evidence."""
    fixture, gt, name = heldout_a
    questions = load_questions(gt)
    budget = gt["budgets"]["50pct"]

    kwargs = dict(
        budget=budget,
        k=len(fixture["messages"]),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )
    r1 = run_benchmark(**kwargs)
    r2 = run_benchmark(**kwargs)

    for strategy in ("keyed_memory", "last_k_only"):
        assert r1[strategy].packet_tokens == r2[strategy].packet_tokens
        assert r1[strategy].window_size == r2[strategy].window_size
        assert r1[strategy].context_recall == r2[strategy].context_recall
        for qr1, qr2 in zip(
            r1[strategy].question_results, r2[strategy].question_results
        ):
            assert qr1.hit == qr2.hit, (
                f"{strategy}/{qr1.question_id}: hit differed"
            )
            assert qr1.evidence_source == qr2.evidence_source, (
                f"{strategy}/{qr1.question_id}: evidence_source differed"
            )
            assert qr1.matched_evidence == qr2.matched_evidence, (
                f"{strategy}/{qr1.question_id}: matched_evidence differed"
            )


def test_l_heldout_to_json_is_deterministic():
    """heldout_to_json sample_metadata and aggregate are stable across calls."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    all_results, all_questions = run_heldout_fixtures()
    j1 = heldout_to_json(all_results, all_questions)
    j2 = heldout_to_json(all_results, all_questions)
    assert j1["sample_metadata"] == j2["sample_metadata"]
    assert j1["aggregate"] == j2["aggregate"]
