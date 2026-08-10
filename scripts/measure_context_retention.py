#!/usr/bin/env python3
"""Offline context-retention benchmark for ContextRelay.

What this measures:
  Given correctly pre-extracted keyed state (oracle memory), does context
  construction under a bounded token budget make the right information
  available to the model?

  This is a CONTEXT RECONSTRUCTION benchmark, not an end-to-end evaluation.
  It answers: "given correct extraction, does the context builder preserve
  the right facts?" It does NOT measure extraction quality or downstream
  model answer accuracy.

Two strategies are compared:
  last_k_only   -- recent-dialogue window only, no memory items.
                   The items budget share cascades into dialogue, giving
                   last_k MORE recent messages — a fair comparison.
  keyed_memory  -- pre-seeded memory items + recent-dialogue window.
                   Items consume part of the budget, leaving less room
                   for dialogue. The tradeoff is visible.

N = 18 unique questions × 3 budget conditions = 54 question-budget evaluations
    (3 held-out fixtures × 6 questions each × 3 budgets: 30%/50%/70% of fixture size)

Usage:
    python scripts/measure_context_retention.py --fixture development
    python scripts/measure_context_retention.py --fixture development --budgets 400,600,800,1000
    python scripts/measure_context_retention.py --heldout
    python scripts/measure_context_retention.py --heldout --audit
    python scripts/measure_context_retention.py --all
    python scripts/measure_context_retention.py --all --audit
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from relay import db  # noqa: E402
from relay.context import builder  # noqa: E402
from relay.memory import store  # noqa: E402
from relay.models import MemoryItem  # noqa: E402
from relay.providers.base import estimate_tokens  # noqa: E402

# ---------------------------------------------------------------------------
# File paths
# ---------------------------------------------------------------------------

RESULTS_DIR = ROOT / "results"

# Development fixture (shared with Slice 1/2 regression tests)
DEV_FIXTURE_PATH = ROOT / "eval" / "reuse_conversation.yaml"
DEV_GT_PATH = ROOT / "experiments" / "retention_ground_truth.yaml"

# Held-out fixtures (created for Slice 3 hardening, not used in dev)
HELDOUT_FIXTURES = [
    (
        ROOT / "experiments" / "heldout_a_arch.yaml",
        ROOT / "experiments" / "gt_heldout_a.yaml",
        "heldout_a_arch",
    ),
    (
        ROOT / "experiments" / "heldout_b_ml.yaml",
        ROOT / "experiments" / "gt_heldout_b.yaml",
        "heldout_b_ml",
    ),
    (
        ROOT / "experiments" / "heldout_c_debug.yaml",
        ROOT / "experiments" / "gt_heldout_c.yaml",
        "heldout_c_debug",
    ),
]

# Budget sweep values for the development fixture
DEV_BUDGETS = [400, 600, 800, 1000]


# ---------------------------------------------------------------------------
# Data types
# ---------------------------------------------------------------------------


@dataclass
class Question:
    id: str
    question: str
    expected_phrases: list[str]
    category: str
    note: str = ""
    superseded_phrases: list[str] = field(default_factory=list)
    memory_key: str = ""


@dataclass
class QuestionResult:
    question_id: str
    category: str
    hit: bool
    matched_phrase: str
    stale: bool = False
    # Provenance: where the matching evidence came from.
    # "structured_memory" = item field (title/body or rejected_alternatives)
    # "recent_dialogue"   = last_k_only rendered text
    # "rendered_text"     = keyed_memory text fallback
    # "none"              = no match found
    evidence_source: str = "none"
    matched_evidence: str = ""  # empty on miss; snippet on hit


@dataclass
class StrategyResult:
    name: str
    packet_tokens: int
    budget: int
    window_size: int
    history_size: int
    # Per-section token attribution from packet (for budget allocation table).
    section_tokens: dict[str, int] = field(default_factory=dict)
    question_results: list[QuestionResult] = field(default_factory=list)
    # DB IDs of memory items included in this packet (empty for last_k_only).
    selected_item_ids: list[int] = field(default_factory=list)

    # --- context recall metrics (NOT "accuracy" — no model call is made) ----

    @property
    def context_recall(self) -> float:
        if not self.question_results:
            return 0.0
        return sum(1 for r in self.question_results if r.hit) / len(self.question_results)

    @property
    def recall_by_category(self) -> dict[str, tuple[int, int]]:
        cats: dict[str, list[bool]] = {}
        for r in self.question_results:
            cats.setdefault(r.category, []).append(r.hit)
        return {cat: (sum(hits), len(hits)) for cat, hits in cats.items()}

    @property
    def current_state_recall(self) -> tuple[int, int]:
        """Aggregate of current_decision + current_after_supersession questions."""
        hits = 0
        total = 0
        for r in self.question_results:
            if r.category in ("current_decision", "current_after_supersession"):
                total += 1
                if r.hit:
                    hits += 1
        return (hits, total)

    @property
    def current_after_supersession_recall(self) -> tuple[int, int]:
        """Questions asking for the current value after a supersession event."""
        return self.recall_by_category.get("current_after_supersession", (0, 0))

    @property
    def superseded_history_recall(self) -> tuple[int, int]:
        """Questions asking for the old replaced value."""
        return self.recall_by_category.get("superseded_history", (0, 0))

    @property
    def long_range_recall(self) -> tuple[int, int]:
        return self.recall_by_category.get("long_range_fact", (0, 0))

    @property
    def stale_phrase_diagnostic(self) -> float:
        """Fraction of current-state questions where the superseded value appears
        without the current value. Diagnostic only — not a headline metric.

        A stale error = the OLD superseded value appears in context AND the
        current-value question was missed. This indicates the context carries
        the superseded state without the correction.

        A simple miss (old value absent from context) is NOT a stale error.
        It means the strategy simply lacks the history, not that it presents
        wrong state.

        In practice this metric tends to be 0 for both strategies under
        end-of-conversation evaluation with a contiguous recent-message window:
        if the supersession event is in the window, the context shows the
        correct final state; if it is outside the window, neither state
        appears. keyed_memory labels old values as 'rejected_alternatives',
        preventing stale even when the old name is technically present.
        """
        candidates = [r for r in self.question_results
                      if r.category in ("current_decision", "current_after_supersession")]
        if not candidates:
            return 0.0
        return sum(1 for r in candidates if r.stale) / len(candidates)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def score_question(
    q: Question,
    available_text: str,
    *,
    strategy: str = "last_k_only",
    memory_items_spec: list[dict] | None = None,
    selected_item_ids: set[int] | None = None,
    key_to_id: dict[str, int] | None = None,
) -> QuestionResult:
    """Deterministic substring match. Case-insensitive. No fuzzy matching.

    For keyed_memory with a mapped memory_key whose item is in selected_item_ids,
    scoring uses structured item fields (title+body for current state,
    rejected_alternatives for superseded history). This prevents false positives
    from phrases that appear in rejection context (e.g. 'We considered X but
    chose Y' should NOT score as a hit for X being current state).

    When the item is not in context or no memory_key is set, falls back to
    substring search on rendered_text (last_k_only always uses this path).
    """
    # --- Structured scoring path (keyed_memory with item in context) ---------
    if (
        q.memory_key
        and key_to_id is not None
        and selected_item_ids is not None
        and memory_items_spec is not None
    ):
        item_id = key_to_id.get(q.memory_key)
        if item_id is not None and item_id in selected_item_ids:
            item_spec = next(
                (s for s in memory_items_spec if s["key"] == q.memory_key), None
            )
            if item_spec is not None:
                if q.category == "superseded_history":
                    search_text = item_spec.get("rejected_alternatives", "").lower()
                else:
                    title = item_spec.get("title", "")
                    body = item_spec.get("body", "")
                    search_text = (title + " " + body).lower()

                for phrase in q.expected_phrases:
                    if phrase.lower() in search_text:
                        evidence = f"{q.memory_key}: {item_spec.get('title', '')}"
                        return QuestionResult(
                            question_id=q.id,
                            category=q.category,
                            hit=True,
                            matched_phrase=phrase,
                            stale=False,
                            evidence_source="structured_memory",
                            matched_evidence=evidence,
                        )
                # Item is in context but phrase not found in its fields — MISS.
                # Do not fall through: the structured state is authoritative for
                # what the model can see in the item section.
                return QuestionResult(
                    question_id=q.id,
                    category=q.category,
                    hit=False,
                    matched_phrase="",
                    stale=False,
                    evidence_source="none",
                    matched_evidence="",
                )

    # --- Text search path (last_k_only, or keyed_memory item not in context) -
    haystack = available_text.lower()
    matched = ""
    hit = False
    for phrase in q.expected_phrases:
        if phrase.lower() in haystack:
            hit = True
            matched = phrase
            break

    stale = (
        not hit
        and bool(q.superseded_phrases)
        and any(p.lower() in haystack for p in q.superseded_phrases)
    )

    evidence_source = "none"
    matched_evidence = ""
    if hit:
        evidence_source = (
            "recent_dialogue" if strategy == "last_k_only" else "rendered_text"
        )
        idx = haystack.find(matched.lower())
        start = max(0, idx - 40)
        end = min(len(available_text), idx + len(matched) + 40)
        matched_evidence = available_text[start:end].strip()

    return QuestionResult(
        question_id=q.id,
        category=q.category,
        hit=hit,
        matched_phrase=matched,
        stale=stale,
        evidence_source=evidence_source,
        matched_evidence=matched_evidence,
    )


# ---------------------------------------------------------------------------
# DB setup helpers
# ---------------------------------------------------------------------------


def _load_messages(
    conn, conversation_id: int, messages: list[tuple[str, str]]
) -> None:
    for role, content in messages:
        db.add_message(conn, conversation_id, role, content)


def _insert_memory_items(
    conn, project_id: int, items_spec: list[dict]
) -> dict[str, int]:
    """Insert pre-defined memory items (oracle / golden memory).

    Returns a mapping of item key → DB row ID so the scorer can look up which
    items made it into the rendered packet via selected_item_ids.

    These represent what a CORRECT extractor would produce. Inserting them
    directly makes the benchmark deterministic and offline: it tests context
    construction quality, not extraction quality.
    """
    key_to_id: dict[str, int] = {}
    for spec in items_spec:
        item = MemoryItem(
            type=spec["type"],
            key=spec["key"],
            title=spec["title"],
            body=spec.get("body", ""),
            rejected_alternatives=spec.get("rejected_alternatives", ""),
            status="ACTIVE",
            importance=int(spec.get("importance", 3)),
        )
        _, item_id = store.upsert(conn, project_id, item, source_message_id=None)
        key_to_id[spec["key"]] = item_id
    return key_to_id


# ---------------------------------------------------------------------------
# Core benchmark runner
# ---------------------------------------------------------------------------


def run_benchmark(
    budget: int,
    k: int,
    messages: list[tuple[str, str]],
    memory_items_spec: list[dict],
    questions: list[Question],
) -> dict[str, StrategyResult]:
    """Run both strategies and return scored results.

    Both strategies share one in-memory database but have isolated projects
    so memory state cannot leak between them.
    """
    conn = db.bootstrap(":memory:")

    km_project = db.create_project(conn, "keyed_memory", "")
    km_conv = db.create_conversation(conn, km_project, "Benchmark")
    _load_messages(conn, km_conv, messages)
    key_to_id = _insert_memory_items(conn, km_project, memory_items_spec)

    lk_project = db.create_project(conn, "last_k_only", "")
    lk_conv = db.create_conversation(conn, lk_project, "Benchmark")
    _load_messages(conn, lk_conv, messages)

    def _counter(text: str) -> tuple[int, bool]:
        return estimate_tokens(text), False

    km_packet = builder.build(
        conn, km_conv, "", _counter, strategy="last_k", budget=budget, k=k
    )
    lk_packet = builder.build(
        conn, lk_conv, "", _counter, strategy="last_k", budget=budget, k=k
    )

    km_selected = set(km_packet.selected_item_ids)

    results: dict[str, StrategyResult] = {}
    for name, packet in [("keyed_memory", km_packet), ("last_k_only", lk_packet)]:
        if name == "keyed_memory":
            qresults = [
                score_question(
                    q,
                    packet.rendered_text,
                    strategy="keyed_memory",
                    memory_items_spec=memory_items_spec,
                    selected_item_ids=km_selected,
                    key_to_id=key_to_id,
                )
                for q in questions
            ]
            sel_ids = list(km_packet.selected_item_ids)
        else:
            qresults = [
                score_question(q, packet.rendered_text, strategy="last_k_only")
                for q in questions
            ]
            sel_ids = []

        results[name] = StrategyResult(
            name=name,
            packet_tokens=packet.token_count,
            budget=budget,
            window_size=packet.window_size,
            history_size=packet.history_size,
            section_tokens=packet.section_tokens or {},
            question_results=qresults,
            selected_item_ids=sel_ids,
        )

    conn.close()
    return results


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------


def _bar(hit: bool) -> str:
    return "✓" if hit else "✗"


def _frac(hits: int, total: int) -> str:
    if total == 0:
        return "—/—"
    return f"{hits}/{total} = {hits/total:.2f}"


def print_budget_allocation(results: dict[str, StrategyResult]) -> None:
    """Show how each strategy spent its token budget."""
    print()
    print("Budget allocation")
    print("-" * 60)
    display_order = [
        "PREAMBLE", "PREFERENCES", "PROJECT", "COVERAGE",
        "ACTIVE DECISIONS", "USER PREFERENCES", "CONSTRAINTS",
        "OPEN QUESTIONS", "CURRENT TASK",
        "ARTIFACTS", "RECENT DIALOGUE",
    ]
    print(f"  {'Section':<28}  {'keyed_memory':>12}  {'last_k_only':>11}")
    print("-" * 60)
    all_sections = set()
    for r in results.values():
        all_sections.update(r.section_tokens.keys())
    for section in display_order:
        if section not in all_sections:
            continue
        km_tok = results["keyed_memory"].section_tokens.get(section, 0)
        lk_tok = results["last_k_only"].section_tokens.get(section, 0)
        print(f"  {section:<28}  {km_tok:>12}  {lk_tok:>11}")
    for section in sorted(all_sections - set(display_order)):
        km_tok = results["keyed_memory"].section_tokens.get(section, 0)
        lk_tok = results["last_k_only"].section_tokens.get(section, 0)
        print(f"  {section:<28}  {km_tok:>12}  {lk_tok:>11}")
    print("-" * 60)
    km_total = results["keyed_memory"].packet_tokens
    lk_total = results["last_k_only"].packet_tokens
    km_budget = results["keyed_memory"].budget
    print(f"  {'TOTAL used':<28}  {km_total:>12}  {lk_total:>11}")
    print(f"  {'BUDGET':<28}  {km_budget:>12}  {km_budget:>11}")


def print_single_result(
    results: dict[str, StrategyResult],
    questions: list[Question],
    fixture_name: str,
    budget: int,
) -> None:
    km = results["keyed_memory"]
    lk = results["last_k_only"]

    print()
    print(f"  Budget {budget:>5}  "
          f"last_k window={lk.window_size} msgs  "
          f"keyed window={km.window_size} msgs")
    print(f"  {'Question':<26}  {'Category':<26}  {'keyed':>5}  {'last_k':>6}")
    print(f"  {'-'*26}  {'-'*26}  {'-----'}  {'------'}")
    for q in questions:
        km_r = next(r for r in km.question_results if r.question_id == q.id)
        lk_r = next(r for r in lk.question_results if r.question_id == q.id)
        print(f"  {q.id:<26}  {q.category:<26}  "
              f"{_bar(km_r.hit):>5}  {_bar(lk_r.hit):>6}")

    km_n = sum(r.hit for r in km.question_results)
    lk_n = sum(r.hit for r in lk.question_results)
    total = len(questions)
    print(f"\n  context_recall:  keyed {km_n}/{total}={km.context_recall:.2f}  "
          f"last_k {lk_n}/{total}={lk.context_recall:.2f}")
    print(f"  context_used:    keyed {km.packet_tokens}  last_k {lk.packet_tokens}")


def print_sweep_report(
    sweep: dict[int, dict[str, StrategyResult]],
    questions: list[Question],
    fixture_name: str,
    label: str = "Development fixture",
) -> None:
    cats = sorted({q.category for q in questions})
    print()
    print(f"{label}: {fixture_name}")
    print("=" * 70)
    print(f"  {'Budget':>6}  "
          f"{'lk_window':>9}  {'km_window':>9}  "
          f"{'keyed_recall':>12}  {'last_k_recall':>13}")
    print("-" * 70)
    for budget, results in sorted(sweep.items()):
        km = results["keyed_memory"]
        lk = results["last_k_only"]
        km_h = sum(r.hit for r in km.question_results)
        lk_h = sum(r.hit for r in lk.question_results)
        total = len(questions)
        print(f"  {budget:>6}  "
              f"{lk.window_size:>9}  {km.window_size:>9}  "
              f"  {km_h}/{total} = {km.context_recall:.2f}  "
              f"   {lk_h}/{total} = {lk.context_recall:.2f}")
    print()

    print(f"  Per-category context recall")
    print(f"  {'Budget':>6}  {'Category':<26}  {'keyed':>10}  {'last_k':>10}")
    print("-" * 70)
    for budget, results in sorted(sweep.items()):
        km = results["keyed_memory"]
        lk = results["last_k_only"]
        for cat in cats:
            km_h, km_t = km.recall_by_category.get(cat, (0, 0))
            lk_h, lk_t = lk.recall_by_category.get(cat, (0, 0))
            print(f"  {budget:>6}  {cat:<26}  "
                  f"{_frac(km_h, km_t):>10}  {_frac(lk_h, lk_t):>10}")
        print()

    middle_budget = sorted(sweep.keys())[len(sweep) // 2]
    print(f"  Example budget allocation at budget={middle_budget}")
    print_budget_allocation(sweep[middle_budget])


def print_heldout_report(
    all_results: list[tuple[str, dict[str, dict[str, StrategyResult]]]],
    all_questions: dict[str, list[Question]],
) -> None:
    """Print held-out results per fixture and aggregate."""
    print()
    print("=" * 70)
    print("HELD-OUT FIXTURES (3 synthetic conversations, never used in dev)")
    print("=" * 70)
    print("Sample: 18 unique questions × 3 budget conditions = 54 question-budget evaluations")
    print("Budget policy: 30%/50%/70% of total fixture estimated size.")
    print("Budgets computed from fixture size BEFORE running any measurement.")
    print()

    for fixture_name, budget_results in all_results:
        questions = all_questions[fixture_name]
        for budget_label, results in budget_results.items():
            km = results["keyed_memory"]
            lk = results["last_k_only"]
            km_h = sum(r.hit for r in km.question_results)
            lk_h = sum(r.hit for r in lk.question_results)
            total = len(questions)
            budget = km.budget
            print(f"  {fixture_name:<22}  budget={budget_label}({budget:>4})  "
                  f"keyed {km_h}/{total}={km.context_recall:.2f}  "
                  f"last_k {lk_h}/{total}={lk.context_recall:.2f}  "
                  f"[km_win={km.window_size}  lk_win={lk.window_size}]")
        print()

    # Aggregate across held-out fixtures only
    agg: dict[str, dict[str, list]] = {
        "keyed_memory": {"total": [], "current": [], "long_range": [],
                         "cas": [], "sup_hist": []},
        "last_k_only":  {"total": [], "current": [], "long_range": [],
                         "cas": [], "sup_hist": []},
    }
    for fixture_name, budget_results in all_results:
        for _label, results in budget_results.items():
            for sname in ("keyed_memory", "last_k_only"):
                r = results[sname]
                qs = r.question_results
                agg[sname]["total"].append((sum(q.hit for q in qs), len(qs)))
                h, t = r.current_state_recall
                agg[sname]["current"].append((h, t))
                h, t = r.recall_by_category.get("long_range_fact", (0, 0))
                agg[sname]["long_range"].append((h, t))
                h, t = r.recall_by_category.get("current_after_supersession", (0, 0))
                agg[sname]["cas"].append((h, t))
                h, t = r.recall_by_category.get("superseded_history", (0, 0))
                agg[sname]["sup_hist"].append((h, t))

    def _agg_frac(pairs: list[tuple[int, int]]) -> str:
        total_h = sum(h for h, _ in pairs)
        total_t = sum(t for _, t in pairs)
        if total_t == 0:
            return "—"
        return f"{total_h}/{total_t} = {total_h/total_t:.2f}"

    print()
    print("Held-out aggregate (18 unique questions × 3 budgets = 54 question-budget evaluations)")
    print("-" * 70)
    print(f"  {'Metric':<40}  {'keyed_memory':>14}  {'last_k_only':>12}")
    print("-" * 70)
    for cat_key, cat_label in [
        ("total", "overall context_recall"),
        ("current", "current_state_recall (decision+after_sup)"),
        ("long_range", "long_range_recall"),
        ("cas", "current_after_supersession_recall"),
        ("sup_hist", "superseded_history_recall"),
    ]:
        km_str = _agg_frac(agg["keyed_memory"][cat_key])
        lk_str = _agg_frac(agg["last_k_only"][cat_key])
        print(f"  {cat_label:<40}  {km_str:>14}  {lk_str:>12}")
    print()
    print("Note: small synthetic sample; do not claim statistical significance.")
    print("These numbers show what happened in this experiment, not what will happen")
    print("in general. See also: synthetic conversations, oracle memory, offline scoring.")


def print_audit_report(
    all_results: list[tuple[str, dict[str, dict[str, StrategyResult]]]],
    all_questions: dict[str, list[Question]],
) -> None:
    """Print 50% budget results with full evidence for each held-out fixture."""
    print()
    print("=" * 70)
    print("AUDIT REPORT — 50% budget results with evidence provenance")
    print("=" * 70)
    print("Evidence sources: structured_memory = item fields; recent_dialogue = last_k text;")
    print("                  rendered_text = keyed_memory text fallback; none = miss")
    for fixture_name, budget_results in all_results:
        results = budget_results.get("50pct")
        if results is None:
            continue
        questions = all_questions[fixture_name]
        print(f"\n{fixture_name}")
        print("-" * 70)
        for strategy_name in ("keyed_memory", "last_k_only"):
            r = results[strategy_name]
            n_hit = sum(qr.hit for qr in r.question_results)
            n_total = len(r.question_results)
            print(f"  [{strategy_name}]  {n_hit}/{n_total}={n_hit/n_total:.2f}  "
                  f"tokens={r.packet_tokens}/{r.budget}")
            for q in questions:
                qr = next(qr for qr in r.question_results if qr.question_id == q.id)
                status = "HIT " if qr.hit else "MISS"
                src = qr.evidence_source
                evid = qr.matched_evidence
                if len(evid) > 55:
                    evid = evid[:55] + "…"
                stale_flag = " [STALE]" if qr.stale else ""
                print(f"    {q.id:<26}  {status}  src={src:<20}  {evid!r}{stale_flag}")
        print()


# ---------------------------------------------------------------------------
# JSON serialisation
# ---------------------------------------------------------------------------


def _strategy_to_dict(r: StrategyResult) -> dict:
    return {
        "context_recall": round(r.context_recall, 4),
        "current_state_recall": _frac(*r.current_state_recall),
        "current_after_supersession_recall": _frac(*r.current_after_supersession_recall),
        "superseded_history_recall": _frac(*r.superseded_history_recall),
        "long_range_recall": _frac(*r.long_range_recall),
        "diagnostic": {
            "stale_phrase_diagnostic": round(r.stale_phrase_diagnostic, 4),
        },
        "context_tokens_used": r.packet_tokens,
        "budget": r.budget,
        "window_messages": r.window_size,
        "history_messages": r.history_size,
        "section_tokens": r.section_tokens,
        "questions": [
            {
                "id": qr.question_id,
                "category": qr.category,
                "hit": qr.hit,
                "matched_phrase": qr.matched_phrase,
                "stale": qr.stale,
                "evidence_source": qr.evidence_source,
                "matched_evidence": qr.matched_evidence,
            }
            for qr in r.question_results
        ],
        "recall_by_category": {
            cat: {"correct": hits, "total": tot}
            for cat, (hits, tot)
            in r.recall_by_category.items()
        },
    }


def to_json(
    results: dict[str, StrategyResult],
    fixture: str,
    budget: int,
) -> dict:
    """Single-budget result for backwards compatibility."""
    return {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fixture": fixture,
        "budget": budget,
        "strategies": {name: _strategy_to_dict(r) for name, r in results.items()},
    }


def sweep_to_json(
    sweep: dict[int, dict[str, StrategyResult]],
    fixture: str,
    fixture_label: str,
) -> dict:
    return {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "fixture": fixture,
        "fixture_label": fixture_label,
        "budgets": sorted(sweep.keys()),
        "results_by_budget": {
            str(budget): {
                name: _strategy_to_dict(r) for name, r in results.items()
            }
            for budget, results in sweep.items()
        },
    }


def heldout_to_json(
    all_results: list[tuple[str, dict[str, dict[str, StrategyResult]]]],
    all_questions: dict[str, list[Question]],
) -> dict:
    """Held-out JSON payload."""
    fixtures_out = {}
    for fixture_name, budget_results in all_results:
        fixture_budgets = {}
        for budget_label, results in budget_results.items():
            fixture_budgets[budget_label] = {
                name: _strategy_to_dict(r) for name, r in results.items()
            }
        fixtures_out[fixture_name] = fixture_budgets

    # Aggregate across all held-out fixtures and budget conditions.
    agg_km: dict[str, list[tuple[int, int]]] = {
        k: [] for k in ("total", "current", "long", "cas", "sup_hist")
    }
    agg_lk: dict[str, list[tuple[int, int]]] = {
        k: [] for k in ("total", "current", "long", "cas", "sup_hist")
    }
    for fixture_name, budget_results in all_results:
        for _label, results in budget_results.items():
            for sname, agg in [("keyed_memory", agg_km), ("last_k_only", agg_lk)]:
                r = results[sname]
                qs = r.question_results
                agg["total"].append((sum(q.hit for q in qs), len(qs)))
                h, t = r.current_state_recall
                agg["current"].append((h, t))
                h, t = r.recall_by_category.get("long_range_fact", (0, 0))
                agg["long"].append((h, t))
                h, t = r.recall_by_category.get("current_after_supersession", (0, 0))
                agg["cas"].append((h, t))
                h, t = r.recall_by_category.get("superseded_history", (0, 0))
                agg["sup_hist"].append((h, t))

    def _sum_pairs(pairs: list[tuple[int, int]]) -> dict:
        total_h = sum(h for h, _ in pairs)
        total_t = sum(t for _, t in pairs)
        return {"correct": total_h, "total": total_t,
                "recall": round(total_h / total_t, 4) if total_t else None}

    # Sample-size metadata: distinguishes unique questions from evaluations.
    unique_q = sum(len(all_questions[name]) for name, _ in all_results)
    n_fixtures = len(all_results)
    n_budgets = len(all_results[0][1]) if all_results else 0
    q_budget_evals = unique_q * n_budgets  # 18 × 3 = 54

    return {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": (
            "Held-out fixtures only. Development fixture excluded from aggregate. "
            f"N = {unique_q} unique questions × {n_budgets} budget conditions "
            f"= {q_budget_evals} question-budget evaluations."
        ),
        "sample_metadata": {
            "heldout_fixture_count": n_fixtures,
            "unique_question_count": unique_q,
            "budget_condition_count": n_budgets,
            "question_budget_evaluations": q_budget_evals,
        },
        "fixtures": fixtures_out,
        "aggregate": {
            "keyed_memory": {
                "overall_context_recall": _sum_pairs(agg_km["total"]),
                "current_state_recall": _sum_pairs(agg_km["current"]),
                "long_range_recall": _sum_pairs(agg_km["long"]),
                "current_after_supersession_recall": _sum_pairs(agg_km["cas"]),
                "superseded_history_recall": _sum_pairs(agg_km["sup_hist"]),
            },
            "last_k_only": {
                "overall_context_recall": _sum_pairs(agg_lk["total"]),
                "current_state_recall": _sum_pairs(agg_lk["current"]),
                "long_range_recall": _sum_pairs(agg_lk["long"]),
                "current_after_supersession_recall": _sum_pairs(agg_lk["cas"]),
                "superseded_history_recall": _sum_pairs(agg_lk["sup_hist"]),
            },
        },
    }


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------


def load_questions(gt: dict) -> list[Question]:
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
        for q in gt["questions"]
    ]


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def run_dev_fixture(
    budgets: Sequence[int],
    verbose: bool = False,
) -> tuple[dict[int, dict[str, StrategyResult]], list[Question]]:
    """Run the development fixture across a budget sweep."""
    fixture = yaml.safe_load(DEV_FIXTURE_PATH.read_text())
    gt = yaml.safe_load(DEV_GT_PATH.read_text())
    messages = fixture["messages"]
    memory_items_spec = gt["memory_items"]
    k = gt.get("k", 60)
    questions = load_questions(gt)

    sweep: dict[int, dict[str, StrategyResult]] = {}
    for budget in budgets:
        sweep[budget] = run_benchmark(
            budget=budget,
            k=k,
            messages=messages,
            memory_items_spec=memory_items_spec,
            questions=questions,
        )
    return sweep, questions


def run_heldout_fixtures() -> tuple[
    list[tuple[str, dict[str, dict[str, StrategyResult]]]],
    dict[str, list[Question]],
]:
    """Run all three held-out fixtures across their budget policies.

    Returns: list of (fixture_name, {budget_label: strategy_results_dict})
    """
    all_results = []
    all_questions: dict[str, list[Question]] = {}

    for fixture_path, gt_path, fixture_name in HELDOUT_FIXTURES:
        fixture = yaml.safe_load(fixture_path.read_text())
        gt = yaml.safe_load(gt_path.read_text())
        messages = fixture["messages"]
        memory_items_spec = gt["memory_items"]
        k = len(messages)
        questions = load_questions(gt)
        all_questions[fixture_name] = questions

        budgets_spec = gt["budgets"]  # {"30pct": N, "50pct": N, "70pct": N}
        budget_results: dict[str, dict[str, StrategyResult]] = {}
        for label, budget in budgets_spec.items():
            result = run_benchmark(
                budget=budget,
                k=k,
                messages=messages,
                memory_items_spec=memory_items_spec,
                questions=questions,
            )
            budget_results[label] = result

        all_results.append((fixture_name, budget_results))

    return all_results, all_questions


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--fixture", choices=["development"], default=None,
                      help="Run only the development fixture (budget sweep)")
    mode.add_argument("--heldout", action="store_true",
                      help="Run only the held-out fixtures")
    mode.add_argument("--all", action="store_true",
                      help="Run development sweep + all held-out fixtures")
    ap.add_argument("--budgets", type=str, default=None,
                    help="Comma-separated budget list for development fixture "
                         "(default: 400,600,800,1000)")
    ap.add_argument("--audit", action="store_true",
                    help="Print 50%% budget results with evidence provenance "
                         "(held-out only; combine with --heldout or --all)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    # Default to development if no mode flag given
    run_dev = args.fixture == "development" or args.all or (
        not args.heldout and not args.all and args.fixture is None
    )
    run_ho = args.heldout or args.all

    RESULTS_DIR.mkdir(exist_ok=True)

    # ---- development fixture ------------------------------------------------
    if run_dev:
        if args.budgets:
            budgets = [int(b.strip()) for b in args.budgets.split(",")]
        else:
            budgets = DEV_BUDGETS

        print()
        print("=" * 70)
        print("DEVELOPMENT FIXTURE (reuse_conversation.yaml — also used in Slice 1/2)")
        print("Budget sweep across:", budgets)
        print("Memory model: oracle/golden pre-seeded — measures context construction,")
        print("not extraction quality.")
        print("=" * 70)

        dev_sweep, dev_questions = run_dev_fixture(budgets)
        print_sweep_report(dev_sweep, dev_questions, DEV_FIXTURE_PATH.name,
                           label="Development fixture")

        # Also emit the current-default single-budget file for backwards compat
        default_budget = 800
        if default_budget in dev_sweep:
            out = RESULTS_DIR / "retention.json"
            out.write_text(json.dumps(
                to_json(dev_sweep[default_budget], DEV_FIXTURE_PATH.name, default_budget),
                indent=2,
            ) + "\n")
            print(f"Written (default budget): {out.relative_to(ROOT)}")

        sweep_out = RESULTS_DIR / "retention_dev_budget_sweep.json"
        sweep_out.write_text(json.dumps(
            sweep_to_json(dev_sweep, DEV_FIXTURE_PATH.name, "development"),
            indent=2,
        ) + "\n")
        print(f"Written (dev sweep):     {sweep_out.relative_to(ROOT)}")

    # ---- held-out fixtures --------------------------------------------------
    if run_ho:
        print()
        print("Running held-out fixtures...")
        ho_results, ho_questions = run_heldout_fixtures()
        print_heldout_report(ho_results, ho_questions)

        if args.audit:
            print_audit_report(ho_results, ho_questions)

        ho_out = RESULTS_DIR / "retention_heldout.json"
        ho_out.write_text(json.dumps(
            heldout_to_json(ho_results, ho_questions),
            indent=2,
        ) + "\n")
        print(f"Written (held-out):      {ho_out.relative_to(ROOT)}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
