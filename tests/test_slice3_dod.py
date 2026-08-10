"""Slice 3 definition of done: Toy Measurement / Evidence.

Nine checks labelled A–I that together validate the benchmark is
structurally sound without asserting that ContextRelay must win.

What these tests guarantee:
  A. The fixture conversation is long enough to exceed the budget window.
  B. The ground truth covers multiple independent decision types.
  C. The ground truth includes at least one superseded decision.
  D. At least one ground-truth fact is outside last_k_only's dialogue window.
  E. Both strategies are evaluated at the same budget.
  F. Scoring is deterministic (case-insensitive substring, no model calls).
  G. The benchmark makes zero network calls.
  H. The JSON output has the required schema fields.
  I. Repeated runs produce identical results (no randomness).

What these tests do NOT guarantee:
  - That keyed_memory outperforms last_k_only.
  - That any specific accuracy threshold is met.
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
from relay.memory import store  # noqa: E402
from relay.models import MemoryItem  # noqa: E402
from relay.providers.base import estimate_tokens  # noqa: E402
from scripts.measure_context_retention import (  # noqa: E402
    Question,
    StrategyResult,
    run_benchmark,
    score_question,
    to_json,
)

FIXTURE_PATH = ROOT / "eval" / "reuse_conversation.yaml"
GT_PATH = ROOT / "experiments" / "retention_ground_truth.yaml"


@pytest.fixture(scope="module")
def fixture_data():
    return yaml.safe_load(FIXTURE_PATH.read_text())


@pytest.fixture(scope="module")
def gt_data():
    return yaml.safe_load(GT_PATH.read_text())


@pytest.fixture(scope="module")
def questions(gt_data):
    return [
        Question(
            id=q["id"],
            question=q["question"],
            expected_phrases=q["expected_phrases"],
            category=q["category"],
            note=q.get("note", ""),
            superseded_phrases=q.get("superseded_phrases", []),
            memory_key=q.get("memory_key", ""),
        )
        for q in gt_data["questions"]
    ]


@pytest.fixture(scope="module")
def benchmark_results(fixture_data, gt_data, questions):
    return run_benchmark(
        budget=gt_data["budget"],
        k=gt_data.get("k", 60),
        messages=fixture_data["messages"],
        memory_items_spec=gt_data["memory_items"],
        questions=questions,
    )


# ---------------------------------------------------------------------------
# Test A: fixture conversation exceeds last_k budget
# ---------------------------------------------------------------------------


def test_a_fixture_exceeds_last_k_budget(fixture_data, gt_data):
    """Full dialogue at the benchmark budget does not fit into one window.

    This proves the budget is tight enough to force a trimming decision:
    if the full history always fit, last_k and keyed_memory would differ
    only in whether items are shown, not in what dialogue is shown.
    """
    budget = gt_data["budget"]
    messages = fixture_data["messages"]

    # Measure the full dialogue as if it were a single string
    full_dialogue_text = "\n".join(
        f"{role.upper()}: {content}" for role, content in messages
    )
    full_tokens = estimate_tokens(full_dialogue_text)

    # The full conversation must cost more than the last_k dialogue allowance.
    # last_k_only's dialogue allowance is (1 - context_share - slack) * budget,
    # but conservatively we just need full_tokens > budget.
    assert full_tokens > budget, (
        f"Full conversation ({full_tokens} tokens) must exceed the budget "
        f"({budget}) so that last_k is forced to trim."
    )


# ---------------------------------------------------------------------------
# Test B: multiple independent decisions in ground truth
# ---------------------------------------------------------------------------


def test_b_multiple_independent_decisions(questions):
    """Ground truth has at least three distinct factual questions.

    A benchmark with only one question cannot differentiate strategies.
    """
    assert len(questions) >= 3


def test_b_multiple_categories(questions):
    """Ground truth spans at least two question categories."""
    categories = {q.category for q in questions}
    assert len(categories) >= 2


# ---------------------------------------------------------------------------
# Test C: at least one superseded decision
# ---------------------------------------------------------------------------


def test_c_superseded_decision_present(questions):
    """Ground truth includes at least one supersession-related question."""
    sup_cats = {"supersession", "current_after_supersession", "superseded_history"}
    sup_qs = [q for q in questions if q.category in sup_cats]
    assert len(sup_qs) >= 1


def test_c_superseded_question_has_superseded_phrases(questions):
    """current_after_supersession questions carry superseded_phrases for stale detection.

    These questions ask 'what is the current value?' after a supersession event.
    The superseded_phrases field marks the OLD value so the scorer can detect when
    context presents the old state without the correction (stale error).

    superseded_history questions (asking FOR the old value) correctly have empty
    superseded_phrases — there is no 'even older' value to detect.
    """
    for q in questions:
        if q.category in ("supersession", "current_after_supersession"):
            assert q.superseded_phrases, (
                f"Question {q.id!r} (category={q.category!r}) has no "
                "superseded_phrases. Stale-error detection requires these."
            )


# ---------------------------------------------------------------------------
# Test D: at least one ground truth fact outside last_k window
# ---------------------------------------------------------------------------


def test_d_some_fact_outside_last_k_window(benchmark_results):
    """last_k_only misses at least one question that keyed_memory answers.

    This confirms the budget is genuinely forcing a tradeoff: last_k must
    choose between recent context and early decisions.
    """
    lk = benchmark_results["last_k_only"]
    km = benchmark_results["keyed_memory"]

    lk_hits = {r.question_id for r in lk.question_results if r.hit}
    km_hits = {r.question_id for r in km.question_results if r.hit}

    # At least one question keyed_memory answers that last_k misses OR vice versa.
    assert lk_hits != km_hits, (
        "Both strategies answered identical questions. "
        "The budget may not be forcing a meaningful tradeoff. "
        "Consider adjusting the budget so the strategies differentiate."
    )


# ---------------------------------------------------------------------------
# Test E: both strategies use the same budget
# ---------------------------------------------------------------------------


def test_e_same_budget(benchmark_results, gt_data):
    """Both strategies report the same nominal budget."""
    km = benchmark_results["keyed_memory"]
    lk = benchmark_results["last_k_only"]
    expected_budget = gt_data["budget"]

    assert km.budget == expected_budget
    assert lk.budget == expected_budget


def test_e_both_within_budget(benchmark_results):
    """Neither strategy's packet exceeds its budget."""
    for name, result in benchmark_results.items():
        assert result.packet_tokens <= result.budget, (
            f"{name}: packet_tokens={result.packet_tokens} "
            f"> budget={result.budget}"
        )


# ---------------------------------------------------------------------------
# Test F: scoring is deterministic
# ---------------------------------------------------------------------------


def test_f_scoring_is_deterministic(questions):
    """score_question is a pure function: same inputs → same output."""
    q = questions[0]
    text = "We chose PostgreSQL for the primary store."

    r1 = score_question(q, text)
    r2 = score_question(q, text)

    assert r1.hit == r2.hit
    assert r1.matched_phrase == r2.matched_phrase
    assert r1.stale == r2.stale


def test_f_case_insensitive_match(questions):
    """Phrase matching ignores case."""
    q = next(q for q in questions if "postgresql" in q.expected_phrases)

    assert score_question(q, "PostgreSQL is the store.").hit
    assert score_question(q, "POSTGRESQL confirmed.").hit
    assert score_question(q, "using postgresql.").hit
    assert not score_question(q, "sqlite is the store.").hit


# ---------------------------------------------------------------------------
# Test G: zero network calls
# ---------------------------------------------------------------------------


def test_g_no_network_calls(fixture_data, gt_data, questions, monkeypatch):
    """run_benchmark must not open any network connection.

    We patch socket.socket.__init__ to raise on any network attempt.
    """
    import socket

    original_init = socket.socket.__init__

    def _no_network(self, *args, **kwargs):
        raise RuntimeError("Network call attempted during benchmark — forbidden")

    monkeypatch.setattr(socket.socket, "__init__", _no_network)

    # Should complete without touching the network.
    run_benchmark(
        budget=gt_data["budget"],
        k=gt_data.get("k", 60),
        messages=fixture_data["messages"],
        memory_items_spec=gt_data["memory_items"],
        questions=questions,
    )


# ---------------------------------------------------------------------------
# Test H: JSON output has required schema fields
# ---------------------------------------------------------------------------


def test_h_json_output_schema(benchmark_results, gt_data):
    """to_json() produces the required top-level and per-strategy fields."""
    payload = to_json(benchmark_results, FIXTURE_PATH.name, gt_data["budget"])

    # Top-level
    assert "measured_at" in payload
    assert "fixture" in payload
    assert "budget" in payload
    assert "strategies" in payload

    for strategy_name in ("keyed_memory", "last_k_only"):
        assert strategy_name in payload["strategies"]
        s = payload["strategies"][strategy_name]

        assert "context_recall" in s
        assert "stale_error_rate" not in s, (
            "stale_error_rate was demoted to diagnostic; must not appear at top level"
        )
        assert "diagnostic" in s
        assert "stale_phrase_diagnostic" in s["diagnostic"]
        assert "context_tokens_used" in s
        assert "window_messages" in s
        assert "history_messages" in s
        assert "questions" in s
        assert "recall_by_category" in s

        for qr in s["questions"]:
            assert "id" in qr
            assert "category" in qr
            assert "hit" in qr
            assert "matched_phrase" in qr
            assert "stale" in qr
            assert "evidence_source" in qr
            assert "matched_evidence" in qr


def test_h_json_accuracy_in_range(benchmark_results, gt_data):
    """context_recall values are valid fractions in [0, 1]."""
    payload = to_json(benchmark_results, FIXTURE_PATH.name, gt_data["budget"])
    for s in payload["strategies"].values():
        assert 0.0 <= s["context_recall"] <= 1.0
        assert 0.0 <= s["diagnostic"]["stale_phrase_diagnostic"] <= 1.0


# ---------------------------------------------------------------------------
# Test I: identical results on two runs (no randomness)
# ---------------------------------------------------------------------------


def test_i_reproducible_results(fixture_data, gt_data, questions):
    """Two independent run_benchmark calls with the same inputs agree exactly."""
    kwargs = dict(
        budget=gt_data["budget"],
        k=gt_data.get("k", 60),
        messages=fixture_data["messages"],
        memory_items_spec=gt_data["memory_items"],
        questions=questions,
    )

    r1 = run_benchmark(**kwargs)
    r2 = run_benchmark(**kwargs)

    for strategy in ("keyed_memory", "last_k_only"):
        s1 = r1[strategy]
        s2 = r2[strategy]

        assert s1.packet_tokens == s2.packet_tokens, (
            f"{strategy}: token count differed between runs "
            f"({s1.packet_tokens} vs {s2.packet_tokens})"
        )
        assert s1.window_size == s2.window_size
        assert s1.context_recall == s2.context_recall

        for q1, q2 in zip(s1.question_results, s2.question_results):
            assert q1.hit == q2.hit, (
                f"{strategy}/{q1.question_id}: hit differed between runs"
            )
            assert q1.stale == q2.stale
