"""Slice 3 hardening: tests A-O.

Tests validate methodology, reproducibility, and structural correctness.
None of these tests assert that ContextRelay must outperform last_k_only.
They verify that the benchmark is fair, deterministic, and well-labelled.

  A  — dev fixture is labelled "development" and excluded from held-out aggregate
  B  — budget sweep covers all four predefined values (400, 600, 800, 1000)
  C  — held-out fixture files exist and are distinct from the dev fixture
  D  — each held-out GT covers multiple independent decisions across >= 2 categories
  E  — each held-out fixture has at least one supersession with superseded_phrases
  F  — each held-out fixture contains distractor phrases not listed as expected answers
  G  — ground truth files load deterministically (same content both times)
  H  — held-out budget values match round(T * ratio) within a small tolerance
  I  — both strategies receive identical budgets in any single run
  J  — full transcript token count exceeds the smallest benchmark budget
  K  — serialised output uses context_recall terminology, not "accuracy"
  L  — held-out JSON aggregate excludes the dev fixture
  M  — held-out benchmark makes zero network calls
  N  — held-out benchmark is reproducible across two independent runs
  O  — PREFERENCE items appear in keyed_memory context after the rendering fix
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from relay.providers.base import estimate_tokens  # noqa: E402
from scripts.measure_context_retention import (  # noqa: E402
    DEV_BUDGETS,
    DEV_FIXTURE_PATH,
    DEV_GT_PATH,
    HELDOUT_FIXTURES,
    Question,
    StrategyResult,
    _strategy_to_dict,
    load_questions,
    run_benchmark,
)

RESULTS_DIR = ROOT / "results"


# ---------------------------------------------------------------------------
# Test A: dev fixture labelled "development" and not in held-out aggregate
# ---------------------------------------------------------------------------


def test_a_dev_fixture_label_in_sweep_json():
    """The budget-sweep JSON marks the fixture_label as 'development'."""
    sweep_json = RESULTS_DIR / "retention_dev_budget_sweep.json"
    if not sweep_json.exists():
        pytest.skip("retention_dev_budget_sweep.json not present — run --all first")
    data = json.loads(sweep_json.read_text())
    assert data["fixture_label"] == "development"


def test_a_dev_fixture_not_among_heldout_fixtures():
    """DEV_FIXTURE_PATH is not among the three held-out fixture paths."""
    heldout_paths = {fp for fp, _, _ in HELDOUT_FIXTURES}
    assert DEV_FIXTURE_PATH not in heldout_paths


def test_a_dev_fixture_not_in_heldout_json():
    """The held-out JSON 'fixtures' dict does not contain the dev fixture key."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    dev_name = DEV_FIXTURE_PATH.stem  # "reuse_conversation"
    assert dev_name not in data["fixtures"], (
        f"Dev fixture '{dev_name}' found in held-out aggregate — "
        "it must not contribute to held-out numbers."
    )
    assert "development" not in data["fixtures"]


# ---------------------------------------------------------------------------
# Test B: budget sweep covers all four predefined values
# ---------------------------------------------------------------------------


def test_b_dev_budgets_constant():
    """DEV_BUDGETS contains the four expected values."""
    assert set(DEV_BUDGETS) == {400, 600, 800, 1000}, (
        f"DEV_BUDGETS is {DEV_BUDGETS!r}; expected {{400, 600, 800, 1000}}"
    )


def test_b_sweep_json_covers_all_budgets():
    """The saved sweep JSON covers all four budgets."""
    sweep_json = RESULTS_DIR / "retention_dev_budget_sweep.json"
    if not sweep_json.exists():
        pytest.skip("retention_dev_budget_sweep.json not present — run --all first")
    data = json.loads(sweep_json.read_text())
    assert set(data["budgets"]) == {400, 600, 800, 1000}
    for b in DEV_BUDGETS:
        assert str(b) in data["results_by_budget"]


# ---------------------------------------------------------------------------
# Test C: held-out fixtures exist and differ from dev fixture
# ---------------------------------------------------------------------------


def test_c_heldout_fixture_files_exist():
    """Each held-out fixture YAML and its GT file exist on disk."""
    for fixture_path, gt_path, name in HELDOUT_FIXTURES:
        assert fixture_path.exists(), f"Missing fixture: {fixture_path}"
        assert gt_path.exists(), f"Missing ground truth: {gt_path}"


def test_c_heldout_fixture_names_are_distinct():
    """Held-out fixture names are all distinct."""
    names = [name for _, _, name in HELDOUT_FIXTURES]
    assert len(names) == len(set(names))


def test_c_heldout_distinct_from_dev():
    """No held-out fixture path equals the dev fixture path."""
    for fixture_path, _, name in HELDOUT_FIXTURES:
        assert fixture_path != DEV_FIXTURE_PATH, (
            f"{name} shares the dev fixture path — "
            "held-out fixtures must be separate files."
        )


def test_c_three_heldout_fixtures():
    """There are exactly three held-out fixtures."""
    assert len(HELDOUT_FIXTURES) == 3


# ---------------------------------------------------------------------------
# Test D: each held-out GT has multiple decisions across >= 2 categories
# ---------------------------------------------------------------------------


def test_d_heldout_gt_minimum_questions():
    """Each held-out GT file has at least 6 evaluation questions."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        n = len(gt["questions"])
        assert n >= 6, f"{name}: only {n} questions (need >= 6)"


def test_d_heldout_gt_multiple_categories():
    """Each held-out GT spans at least two question categories."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        cats = {q["category"] for q in gt["questions"]}
        assert len(cats) >= 2, f"{name}: only categories {cats!r}"


def test_d_heldout_gt_has_memory_items():
    """Each held-out GT has memory items to seed the oracle."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        assert len(gt["memory_items"]) >= 4, (
            f"{name}: only {len(gt['memory_items'])} memory items"
        )


# ---------------------------------------------------------------------------
# Test E: each held-out fixture has at least one supersession
# ---------------------------------------------------------------------------


def test_e_heldout_has_supersession_question():
    """Each held-out GT has at least one supersession-related question.

    After taxonomy reclassification, the canonical categories are:
      current_after_supersession — asks for the current value after a switch
      superseded_history         — asks for the old replaced value
    The legacy 'supersession' category is also accepted for backward compat.
    """
    sup_cats = {"supersession", "current_after_supersession", "superseded_history"}
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        sup_qs = [q for q in gt["questions"] if q["category"] in sup_cats]
        assert len(sup_qs) >= 1, f"{name}: no supersession question found"


def test_e_at_least_one_question_has_superseded_phrases():
    """Each fixture has at least one question with non-empty superseded_phrases.

    superseded_phrases powers stale-error detection: it marks the old value so the
    scorer can tell apart "context lacks the answer" from "context presents the
    superseded value as if it were current". Any question category may carry this —
    supersession-category questions that ask for the old value have empty
    superseded_phrases (there is no "even older" value); questions asking for the
    current state carry the old value in superseded_phrases.
    """
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        with_superseded = [q for q in gt["questions"] if q.get("superseded_phrases")]
        assert with_superseded, (
            f"{name}: no question has superseded_phrases set. "
            "At least one question is needed for stale-error detection."
        )


# ---------------------------------------------------------------------------
# Test F: each held-out fixture contains distractor phrases not in GT answers
# ---------------------------------------------------------------------------

# Known distractors: mentioned in the conversation but not the correct answer
# to any evaluation question. These verify the fixtures have realistic noise.
_FIXTURE_DISTRACTORS = {
    "heldout_a_arch": ["graphql", "celery"],
    "heldout_b_ml": ["t5", "roberta"],
    "heldout_c_debug": ["grpc", "fargate"],
}


def test_f_distractors_present_in_fixture_text():
    """Known distractor terms appear in the fixture conversation text."""
    for fixture_path, gt_path, name in HELDOUT_FIXTURES:
        if name not in _FIXTURE_DISTRACTORS:
            continue
        fixture = yaml.safe_load(fixture_path.read_text())
        full_text = " ".join(
            f"{role} {content}" for role, content in fixture["messages"]
        ).lower()
        gt = yaml.safe_load(gt_path.read_text())
        expected_phrases = {
            p.lower()
            for q in gt["questions"]
            for p in q["expected_phrases"]
        }
        for distractor in _FIXTURE_DISTRACTORS[name]:
            assert distractor in full_text, (
                f"{name}: distractor '{distractor}' not found in fixture text"
            )
            assert distractor not in expected_phrases, (
                f"{name}: distractor '{distractor}' is also an expected answer — "
                "distractors must not be correct answers"
            )


# ---------------------------------------------------------------------------
# Test G: ground truth files load deterministically
# ---------------------------------------------------------------------------


def test_g_gt_loads_deterministically():
    """Repeated YAML loads of each GT file produce identical Python objects."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt1 = yaml.safe_load(gt_path.read_text())
        gt2 = yaml.safe_load(gt_path.read_text())
        assert gt1["budgets"] == gt2["budgets"], f"{name}: budgets differ across loads"
        assert gt1["questions"] == gt2["questions"], f"{name}: questions differ across loads"
        assert gt1["memory_items"] == gt2["memory_items"], f"{name}: memory_items differ"


def test_g_gt_locked_before_measurement_documented():
    """Each held-out GT file documents that it was written before measurement."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        raw = gt_path.read_text()
        assert "BEFORE" in raw.upper(), (
            f"{name} GT file ({gt_path.name}) does not document "
            "that it was written before running the benchmark."
        )


# ---------------------------------------------------------------------------
# Test H: held-out budget values match round(T * ratio) within tolerance
# ---------------------------------------------------------------------------

_BUDGET_RATIOS = {"30pct": 0.30, "50pct": 0.50, "70pct": 0.70}
_BUDGET_TOLERANCE = 40  # tokens; covers estimation formula differences


def test_h_heldout_budget_ratios_mechanically_derived():
    """Each held-out budget ≈ round(fixture_tokens * ratio), within tolerance."""
    for fixture_path, gt_path, name in HELDOUT_FIXTURES:
        fixture = yaml.safe_load(fixture_path.read_text())
        gt = yaml.safe_load(gt_path.read_text())
        full_text = "\n".join(
            f"{role}: {content}" for role, content in fixture["messages"]
        )
        T = estimate_tokens(full_text)
        for label, ratio in _BUDGET_RATIOS.items():
            expected = round(T * ratio)
            actual = gt["budgets"][label]
            assert abs(actual - expected) <= _BUDGET_TOLERANCE, (
                f"{name} {label}: budget in GT is {actual}, "
                f"but round({T} × {ratio}) = {expected} "
                f"(diff = {abs(actual - expected)}, tolerance = {_BUDGET_TOLERANCE})"
            )


def test_h_heldout_budgets_are_strictly_ordered():
    """30pct < 50pct < 70pct for each fixture."""
    for _, gt_path, name in HELDOUT_FIXTURES:
        gt = yaml.safe_load(gt_path.read_text())
        b30 = gt["budgets"]["30pct"]
        b50 = gt["budgets"]["50pct"]
        b70 = gt["budgets"]["70pct"]
        assert b30 < b50 < b70, (
            f"{name}: budgets not strictly ordered: {b30} < {b50} < {b70}"
        )


# ---------------------------------------------------------------------------
# Test I: both strategies receive identical budgets
# ---------------------------------------------------------------------------


def test_i_both_strategies_identical_budget():
    """run_benchmark gives the same nominal budget to both strategies."""
    fixture = yaml.safe_load(DEV_FIXTURE_PATH.read_text())
    gt = yaml.safe_load(DEV_GT_PATH.read_text())
    questions = load_questions(gt)

    budget = 800
    results = run_benchmark(
        budget=budget,
        k=gt.get("k", 60),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )
    assert results["keyed_memory"].budget == budget
    assert results["last_k_only"].budget == budget
    assert results["keyed_memory"].budget == results["last_k_only"].budget


def test_i_heldout_strategies_identical_budget():
    """Held-out run gives both strategies the same budget at each budget point."""
    fixture_path, gt_path, name = HELDOUT_FIXTURES[0]
    fixture = yaml.safe_load(fixture_path.read_text())
    gt = yaml.safe_load(gt_path.read_text())
    questions = load_questions(gt)
    label, budget = list(gt["budgets"].items())[1]  # 50pct
    results = run_benchmark(
        budget=budget,
        k=len(fixture["messages"]),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )
    assert results["keyed_memory"].budget == results["last_k_only"].budget == budget


# ---------------------------------------------------------------------------
# Test J: full transcript exceeds smallest benchmark budget
# ---------------------------------------------------------------------------


def test_j_heldout_transcript_exceeds_smallest_budget():
    """For every held-out fixture, the full transcript > 30pct budget.

    Ensures the budget is tight enough to force the strategies to make
    different tradeoff decisions. If the full text always fit, both strategies
    would produce identical dialogue windows.
    """
    for fixture_path, gt_path, name in HELDOUT_FIXTURES:
        fixture = yaml.safe_load(fixture_path.read_text())
        gt = yaml.safe_load(gt_path.read_text())
        full_text = "\n".join(
            f"{role}: {content}" for role, content in fixture["messages"]
        )
        T = estimate_tokens(full_text)
        min_budget = gt["budgets"]["30pct"]
        assert T > min_budget, (
            f"{name}: full transcript ({T} tokens) <= smallest budget ({min_budget}). "
            "The budget must be tight enough to force trimming."
        )


def test_j_dev_transcript_exceeds_smallest_dev_budget():
    """Dev fixture full transcript > smallest dev budget (400)."""
    fixture = yaml.safe_load(DEV_FIXTURE_PATH.read_text())
    full_text = "\n".join(
        f"{role}: {content}" for role, content in fixture["messages"]
    )
    T = estimate_tokens(full_text)
    assert T > min(DEV_BUDGETS), (
        f"Dev fixture ({T} tokens) <= smallest budget ({min(DEV_BUDGETS)})"
    )


# ---------------------------------------------------------------------------
# Test K: JSON output uses context_recall terminology
# ---------------------------------------------------------------------------


def test_k_strategy_to_dict_uses_context_recall():
    """_strategy_to_dict produces 'context_recall', never 'accuracy' or top-level stale_error_rate."""
    result = StrategyResult(
        name="test",
        packet_tokens=100,
        budget=200,
        window_size=5,
        history_size=10,
    )
    d = _strategy_to_dict(result)
    assert "context_recall" in d, "_strategy_to_dict missing 'context_recall'"
    assert "accuracy" not in d, "_strategy_to_dict still uses deprecated 'accuracy'"
    assert "stale_error_rate" not in d, (
        "stale_error_rate was demoted to diagnostic; must not appear at top level"
    )
    assert "diagnostic" in d, "_strategy_to_dict missing 'diagnostic' sub-dict"
    assert "stale_phrase_diagnostic" in d["diagnostic"]


def test_k_sweep_json_uses_context_recall():
    """The saved budget-sweep JSON uses 'context_recall', not 'accuracy'."""
    sweep_json = RESULTS_DIR / "retention_dev_budget_sweep.json"
    if not sweep_json.exists():
        pytest.skip("retention_dev_budget_sweep.json not present — run --all first")
    data = json.loads(sweep_json.read_text())
    for budget_str, strategies in data["results_by_budget"].items():
        for strategy_name, s in strategies.items():
            assert "context_recall" in s, (
                f"budget={budget_str} strategy={strategy_name}: "
                "missing 'context_recall'"
            )
            assert "accuracy" not in s, (
                f"budget={budget_str} strategy={strategy_name}: "
                "deprecated 'accuracy' key still present"
            )
            assert "stale_error_rate" not in s, (
                f"budget={budget_str} strategy={strategy_name}: "
                "stale_error_rate must be in diagnostic sub-dict, not top level"
            )


def test_k_heldout_json_uses_context_recall():
    """The saved held-out JSON uses 'context_recall', not 'accuracy'."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    for fixture_name, budget_data in data["fixtures"].items():
        for budget_label, strategies in budget_data.items():
            for strategy_name, s in strategies.items():
                assert "context_recall" in s, (
                    f"{fixture_name}/{budget_label}/{strategy_name}: "
                    "missing 'context_recall'"
                )
                assert "accuracy" not in s, (
                    f"{fixture_name}/{budget_label}/{strategy_name}: "
                    "deprecated 'accuracy' still present"
                )
                assert "stale_error_rate" not in s, (
                    f"{fixture_name}/{budget_label}/{strategy_name}: "
                    "stale_error_rate must be in diagnostic sub-dict, not top level"
                )


# ---------------------------------------------------------------------------
# Test L: held-out aggregate excludes dev fixture
# ---------------------------------------------------------------------------


def test_l_heldout_aggregate_excludes_dev():
    """retention_heldout.json 'fixtures' dict contains only held-out fixtures."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    fixture_keys = set(data["fixtures"].keys())
    expected_keys = {"heldout_a_arch", "heldout_b_ml", "heldout_c_debug"}
    assert fixture_keys == expected_keys, (
        f"Unexpected fixture keys: {fixture_keys - expected_keys}"
    )


def test_l_aggregate_data_points_count():
    """Aggregate totals must reflect exactly 9 data points (3 fixtures × 3 budgets)."""
    ho_json = RESULTS_DIR / "retention_heldout.json"
    if not ho_json.exists():
        pytest.skip("retention_heldout.json not present — run --all first")
    data = json.loads(ho_json.read_text())
    # 3 fixtures × 3 budgets × 6 questions each = 54 total question evaluations
    for strategy in ("keyed_memory", "last_k_only"):
        total = data["aggregate"][strategy]["overall_context_recall"]["total"]
        assert total == 54, (
            f"aggregate[{strategy}]['overall_context_recall']['total'] = {total}; "
            "expected 54 (3 fixtures × 3 budgets × 6 questions)"
        )


# ---------------------------------------------------------------------------
# Test M: held-out benchmark makes zero network calls
# ---------------------------------------------------------------------------


def test_m_heldout_no_network_calls(monkeypatch):
    """run_benchmark on a held-out fixture must not open any network connection."""
    import socket

    def _no_network(self, *args, **kwargs):
        raise RuntimeError("Network call during held-out benchmark — forbidden")

    monkeypatch.setattr(socket.socket, "__init__", _no_network)

    fixture_path, gt_path, _ = HELDOUT_FIXTURES[0]
    fixture = yaml.safe_load(fixture_path.read_text())
    gt = yaml.safe_load(gt_path.read_text())
    questions = load_questions(gt)
    label, budget = list(gt["budgets"].items())[1]  # 50pct

    run_benchmark(
        budget=budget,
        k=len(fixture["messages"]),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )


# ---------------------------------------------------------------------------
# Test N: held-out benchmark is reproducible
# ---------------------------------------------------------------------------


def test_n_heldout_reproducible_results():
    """Two independent runs of the same held-out benchmark produce identical output."""
    fixture_path, gt_path, name = HELDOUT_FIXTURES[1]  # fixture B (ML)
    fixture = yaml.safe_load(fixture_path.read_text())
    gt = yaml.safe_load(gt_path.read_text())
    questions = load_questions(gt)
    label, budget = list(gt["budgets"].items())[1]  # 50pct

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
        assert r1[strategy].packet_tokens == r2[strategy].packet_tokens, (
            f"{strategy}: token count differed between runs "
            f"({r1[strategy].packet_tokens} vs {r2[strategy].packet_tokens})"
        )
        assert r1[strategy].window_size == r2[strategy].window_size
        assert r1[strategy].context_recall == r2[strategy].context_recall
        for qr1, qr2 in zip(
            r1[strategy].question_results, r2[strategy].question_results
        ):
            assert qr1.hit == qr2.hit, (
                f"{strategy}/{qr1.question_id}: hit differed between runs"
            )
            assert qr1.stale == qr2.stale


# ---------------------------------------------------------------------------
# Test O: PREFERENCE items appear in keyed_memory context
# ---------------------------------------------------------------------------


def test_o_preference_item_in_keyed_memory_packet():
    """PREFERENCE-type memory items render into keyed_memory context.

    Before the Slice 3 fix, ITEM_SECTIONS in builder.py omitted PREFERENCE,
    so response-style preferences were stored but never included in the packet.
    After the fix, they appear under a USER PREFERENCES section.

    This test uses the development fixture GT, which includes a PREFERENCE
    item (response.style) with expected phrase 'bullet'. At budget=800 the
    keyed_memory strategy must hit that question.
    """
    fixture = yaml.safe_load(DEV_FIXTURE_PATH.read_text())
    gt = yaml.safe_load(DEV_GT_PATH.read_text())
    questions = load_questions(gt)

    results = run_benchmark(
        budget=800,
        k=gt.get("k", 60),
        messages=fixture["messages"],
        memory_items_spec=gt["memory_items"],
        questions=questions,
    )

    km = results["keyed_memory"]

    pref_result = next(
        (r for r in km.question_results if r.question_id == "response_style"),
        None,
    )
    assert pref_result is not None, (
        "response_style question not found in results. "
        "Check that the dev GT includes a question with id='response_style'."
    )
    assert pref_result.hit, (
        "PREFERENCE item 'response_style' not found in keyed_memory context at "
        "budget=800. The USER PREFERENCES section may be missing from ITEM_SECTIONS "
        "in relay/context/builder.py."
    )


def test_o_preference_section_header_in_packet():
    """The USER PREFERENCES section header appears in the keyed_memory packet."""
    from relay import db
    from relay.context import builder
    from relay.memory import store
    from relay.models import MemoryItem

    gt = yaml.safe_load(DEV_GT_PATH.read_text())
    fixture = yaml.safe_load(DEV_FIXTURE_PATH.read_text())

    pref_items = [
        item for item in gt["memory_items"] if item["type"] == "PREFERENCE"
    ]
    assert pref_items, "Dev GT has no PREFERENCE memory items — check gt setup"

    conn = db.bootstrap(":memory:")
    project_id = db.create_project(conn, "pref_test", "")
    conv_id = db.create_conversation(conn, project_id, "Test")
    for role, content in fixture["messages"]:
        db.add_message(conn, conv_id, role, content)
    for spec in gt["memory_items"]:
        item = MemoryItem(
            type=spec["type"],
            key=spec["key"],
            title=spec["title"],
            body=spec.get("body", ""),
            rejected_alternatives=spec.get("rejected_alternatives", ""),
            status="ACTIVE",
            importance=int(spec.get("importance", 3)),
        )
        store.upsert(conn, project_id, item, source_message_id=None)

    def _counter(text):
        return estimate_tokens(text), False

    packet = builder.build(conn, conv_id, "", _counter, strategy="last_k", budget=800, k=60)
    conn.close()

    assert "USER PREFERENCES" in packet.rendered_text, (
        "USER PREFERENCES section header not found in keyed_memory packet. "
        "Check ITEM_SECTIONS in relay/context/builder.py."
    )
