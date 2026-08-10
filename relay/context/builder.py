"""Packet assembly.

Slice 0 implements two strategies: `full_transcript` (send everything -- the
control condition later strategies get measured against) and `last_k` (the naive
baseline Slice 3 compares against).

The builder takes a `counter` callable -- `provider.count_tokens` -- and never
imports a provider. That is the seam that keeps this file vendor-free.

Two things here are easy to get wrong and are called out at their definitions:
the dialogue must not be sent twice (see `build`), and token counting must not
cost one API round-trip per section (see `_measure` / `_split_sections`).
"""

from __future__ import annotations

import json
import sqlite3
import time
from typing import Callable

from .. import db
from ..memory import store
from ..models import Message, Packet
from ..providers.base import CHARS_PER_TOKEN, estimate_tokens
from .render import (
    PREAMBLE,
    coverage_line,
    render_artifact,
    render_artifacts,
    render_dialogue,
    render_items,
    render_sections,
    to_provider_turns,
)

Counter = Callable[[str], tuple[int, bool]]

DEFAULT_BUDGET = 24_000
ESTIMATE_MARGIN = 0.15  # inflate counts we could not verify
MIN_K = 2  # never shrink last_k below one exchange

STRATEGIES = ("full_transcript", "last_k")

# Share of the budget per section. Artifacts are reserved but unused until
# Slice 2; their share cascades into more verbatim dialogue in the meantime.
# The 5% slack is not decoration -- fitting decisions are made with the local
# character estimator (free) while the final count comes from the provider
# (authoritative), and the slack absorbs the disagreement between them.
SPLIT = {
    "context": 0.05,    # preamble, preferences, project
    "artifacts": 0.20,
    "dialogue": 0.45,
    "items": 0.25,
    "slack": 0.05,
}

# Which memory types render into which section, in packet order.
# PREFERENCE items were extracted and stored from Slice 1 but had no rendering
# path until this fix. The "USER PREFERENCES" section sits alongside the other
# keyed sections and consumes from the shared items budget.
ITEM_SECTIONS = (
    ("ACTIVE DECISIONS", ("DECISION", "FACT")),
    ("USER PREFERENCES", ("PREFERENCE",)),
    ("CONSTRAINTS", ("CONSTRAINT",)),
    ("OPEN QUESTIONS", ("OPEN_QUESTION",)),
    ("CURRENT TASK", ("TASK",)),
)


def split_budget(budget: int) -> dict[str, int]:
    return {name: int(budget * share) for name, share in SPLIT.items()}


def _fits(text: str, token_allowance: int) -> bool:
    """Local, free check used for fitting decisions only.

    Uses the character estimator rather than the provider's counter because
    fitting is iterative: measuring every candidate window against a counter
    that may be a network round-trip would cost a dozen requests per turn.
    """
    return estimate_tokens(text) * (1 + ESTIMATE_MARGIN) <= token_allowance


def _measure(counter: Counter, text: str) -> int:
    """Token count with a safety margin when the provider could not be exact.

    Budgeting on an unverified estimate as if it were authoritative is how you
    get a 400 back from the API at turn 60. The margin costs a few hundred tokens.

    Call this sparingly. For some adapters `count_tokens` is a network
    round-trip, so a builder that measured every section separately would spend
    six HTTP calls per turn just to fill in an inspector bar chart.
    """
    if not text:
        return 0
    count, exact = counter(text)
    return count if exact else int(count * (1 + ESTIMATE_MARGIN))


def _split_sections(sections: dict[str, str], total: int) -> dict[str, int]:
    """Per-section token attribution for the inspector, derived locally.

    Deliberately *not* one `counter` call per section. This apportions the one
    authoritative total by character share, so the numbers add up to the real
    total and cost nothing. It is a display breakdown, not a budgeting input --
    nothing downstream is allowed to make a decision from it.
    """
    lengths = {name: len(body or "") for name, body in sections.items()}
    chars = sum(lengths.values())
    if not chars:
        return {name: 0 for name in sections}
    return {name: round(total * n / chars) for name, n in lengths.items()}


def build(
    conn: sqlite3.Connection,
    conversation_id: int,
    user_message: str,
    counter: Counter,
    strategy: str = "full_transcript",
    budget: int = DEFAULT_BUDGET,
    k: int = 20,
) -> Packet:
    """Assemble a packet for the next turn. Does not persist it.

    The dialogue is carried in `packet.turns` as native role-tagged turns, and
    is *excluded* from `packet.system`. Providers use role structure for prompt
    caching and attention, so flattening the transcript into the system string
    would both waste it and -- since the turns are sent anyway -- transmit the
    entire conversation twice. `packet.rendered_text` still contains everything,
    because that field is the audit record of what the model saw, not the wire
    format.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; known: {STRATEGIES}")

    started = time.perf_counter()
    history = [Message.from_row(r) for r in db.get_messages(conn, conversation_id)]
    total = len(history)
    allowance = split_budget(budget)

    project = db.query_one(
        conn,
        """SELECT p.id, p.name, p.preferences_text FROM projects p
           JOIN conversations c ON c.project_id = p.id WHERE c.id = ?""",
        (conversation_id,),
    )
    project_id = project["id"] if project else None

    # --- memory sections, selected by importance within their share -----------
    item_sections: dict[str, str] = {}
    selected_ids: list[int] = []
    remaining_items = allowance["items"]
    if project_id is not None:
        for section, types in ITEM_SECTIONS:
            kept = []
            for item in store.active_items(conn, project_id, types=types):
                rendered = render_items(kept + [item])
                if kept and not _fits(rendered, remaining_items):
                    break  # the budget stops here; lower-importance items are dropped
                kept.append(item)
            if kept:
                text = render_items(kept)
                item_sections[section] = text
                selected_ids.extend(int(i.id) for i in kept if i.id)
                remaining_items -= int(estimate_tokens(text) * (1 + ESTIMATE_MARGIN))
                remaining_items = max(remaining_items, 0)

    # --- artifact section, within its own budget share -----------------------
    artifact_section: dict[str, str] = {}
    artifact_ids: list[int] = []
    remaining_artifacts = allowance["artifacts"]
    if project_id is not None:
        focused = db.get_focused_artifacts(conn, project_id)
        kept_artifacts = []
        for a in focused:
            candidate_text = render_artifacts(kept_artifacts + [a])
            if not _fits(candidate_text, remaining_artifacts):
                break  # artifact does not fit; stop adding more
            kept_artifacts.append(a)
        if kept_artifacts:
            art_text = render_artifacts(kept_artifacts)
            artifact_section["ARTIFACTS"] = art_text
            artifact_ids = [int(a.id) for a in kept_artifacts if a.id]
            remaining_artifacts -= int(estimate_tokens(art_text) * (1 + ESTIMATE_MARGIN))
            remaining_artifacts = max(remaining_artifacts, 0)

    context_sections: dict[str, str] = {"PREAMBLE": PREAMBLE}
    if project:
        prefs = (project["preferences_text"] or "").strip()
        if prefs:
            context_sections["PREFERENCES"] = prefs
        context_sections["PROJECT"] = str(project["name"])

    # Cascade unused budget from artifacts and items into dialogue.
    # When no artifacts are focused the full artifact share cascades, preserving
    # the pre-Slice-2 behaviour that test_unused_artifact_share_cascades tests.
    dialogue_allowance = (
        allowance["dialogue"]
        + remaining_artifacts
        + max(remaining_items if project_id else 0, 0)
    )

    def assemble(window: list[Message]) -> tuple[dict[str, str], str, list[dict[str, str]], int]:
        first_id = window[0].id if window else None
        sects = {
            **context_sections,
            "COVERAGE": coverage_line(total, len(window), first_id),
            **item_sections,
            **artifact_section,
        }
        sys_text = render_sections(sects)
        turn_list = to_provider_turns(window, user_message)
        turn_text = "\n".join(t["content"] for t in turn_list)
        return sects, sys_text, turn_list, _measure(counter, sys_text) + _measure(counter, turn_text)

    if strategy == "full_transcript":
        window = history
        sections, system, turns, token_count = assemble(window)
    else:
        # last_k, with real enforcement: shrink the window until it fits.
        # A baseline that silently exceeds the budget is not a baseline, it is
        # a second failure mode competing with the one under measurement.
        #
        # Trimming is decided against the local estimator so the loop is free;
        # only the final window is measured with the provider's counter.
        window = history[-k:] if k else []
        while len(window) > MIN_K and not _fits(
            render_dialogue(window), dialogue_allowance
        ):
            window = window[-(len(window) // 2 or MIN_K):]
        sections, system, turns, token_count = assemble(window)
        while token_count > budget and len(window) > MIN_K:
            window = window[-(len(window) // 2 or MIN_K):]
            sections, system, turns, token_count = assemble(window)

    # rendered_text is the audit record: the same sections plus the dialogue that
    # travelled as turns, in the order the model encountered them.
    audit_sections = dict(sections)
    audit_sections["RECENT DIALOGUE"] = render_dialogue(window)
    rendered = render_sections(audit_sections)

    return Packet(
        conversation_id=conversation_id,
        strategy=strategy,
        budget=budget,
        rendered_text=rendered,
        token_count=token_count,
        section_tokens=_split_sections(audit_sections, token_count),
        selected_item_ids=selected_ids,
        artifact_ids=artifact_ids,
        build_ms=int((time.perf_counter() - started) * 1000),
        turns=turns,
        system=system,
        window_size=len(window),
        history_size=total,
    )


def save(conn: sqlite3.Connection, packet: Packet) -> int:
    """Persist one packet row. One row per turn -- this is the audit trail."""
    packet_id = db.execute(
        conn,
        """INSERT INTO context_packets
           (conversation_id, strategy, budget, rendered_text, token_count,
            section_tokens_json, selected_item_ids_json, artifact_ids_json,
            build_ms, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            packet.conversation_id,
            packet.strategy,
            packet.budget,
            packet.rendered_text,
            packet.token_count,
            json.dumps(packet.section_tokens),
            json.dumps(packet.selected_item_ids),
            json.dumps(packet.artifact_ids),
            packet.build_ms,
            db.now(),
        ),
    )
    packet.id = packet_id
    return packet_id


__all__ = [
    "build",
    "save",
    "DEFAULT_BUDGET",
    "ESTIMATE_MARGIN",
    "MIN_K",
    "STRATEGIES",
    "Counter",
]
