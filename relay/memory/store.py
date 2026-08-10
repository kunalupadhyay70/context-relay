"""Keyed memory: upsert, supersession, resolution.

No model runs here. Everything in this module is pure SQLite over
`memory_items`, which means it can be proven correct before the extractor
exists -- and once it is proven, every later failure is attributable to the
extraction rather than to storage.

The central idea: an item occupies a *slot*, named by `key`. Writing to a slot
that already holds a different value does not overwrite it. The old row stays,
marked SUPERSEDED, pointing forward at its replacement. Nothing is ever deleted,
so "what did we decide, and what did we reject" is answerable at any point.
"""

from __future__ import annotations

import re
import sqlite3

from .. import db
from ..models import ITEM_STATUSES, ITEM_TYPES, MemoryItem

# Slot names: lowercase, dotted, noun-first, most-general segment first.
# datastore.primary, api.endpoint.schedule, ui.framework, deploy.target
KEY_PATTERN = re.compile(r"^[a-z0-9]+(\.[a-z0-9_]+)*$")

RESOLVABLE_TYPES = ("OPEN_QUESTION", "TASK")

_PUNCT_TAIL = re.compile(r"[\s.;,!?]+$")
_WHITESPACE = re.compile(r"\s+")


class MemoryError_(ValueError):
    """Invalid item. Raised before anything is written."""


def normalize_body(text: str) -> str:
    """Comparison form used to decide 'has this actually changed?'.

    Deliberately dumb: collapse whitespace, casefold, drop trailing punctuation.
    Anything cleverer -- stemming, synonym folding, fuzzy ratios -- risks
    treating a real revision as unchanged, and that failure is silent. No error,
    no log line, the decision just quietly never updates. Over-splitting is
    recoverable; over-merging is not.
    """
    return _PUNCT_TAIL.sub("", _WHITESPACE.sub(" ", (text or "").strip()).casefold())


def validate(item: MemoryItem) -> MemoryItem:
    """Reject malformed items before they reach the database."""
    if item.type not in ITEM_TYPES:
        raise MemoryError_(f"unknown type {item.type!r}; expected one of {ITEM_TYPES}")
    if item.status not in ITEM_STATUSES:
        raise MemoryError_(f"unknown status {item.status!r}")
    if not item.key or not KEY_PATTERN.match(item.key):
        raise MemoryError_(
            f"key {item.key!r} is not a dotted lowercase slot name "
            "(e.g. datastore.primary)"
        )
    if not (item.title or "").strip():
        raise MemoryError_(f"item {item.key!r} has no title")
    if not isinstance(item.importance, int) or not 1 <= item.importance <= 5:
        raise MemoryError_(f"importance {item.importance!r} outside 1-5")
    return item


# --- reads ------------------------------------------------------------------


def active_items(
    conn: sqlite3.Connection, project_id: int, types: tuple[str, ...] | None = None
) -> list[MemoryItem]:
    """Current truth for a project, most important first.

    Ordering is the packet's selection order too: importance descending, then
    most recently touched, so a budget that only fits half the items keeps the
    half that matters.
    """
    sql = """SELECT * FROM memory_items
             WHERE project_id = ? AND status = 'ACTIVE'"""
    params: list = [project_id]
    if types:
        sql += f" AND type IN ({','.join('?' * len(types))})"
        params.extend(types)
    sql += " ORDER BY importance DESC, updated_at DESC, id DESC"
    return [MemoryItem.from_row(r) for r in db.query(conn, sql, params)]


def get_active(conn: sqlite3.Connection, project_id: int, key: str) -> MemoryItem | None:
    """The single ACTIVE row occupying a slot, if any.

    There must never be two. `test_one_active_row_per_key` holds that line.
    """
    row = db.query_one(
        conn,
        """SELECT * FROM memory_items
           WHERE project_id = ? AND key = ? AND status = 'ACTIVE'
           ORDER BY id DESC LIMIT 1""",
        (project_id, key),
    )
    return MemoryItem.from_row(row) if row else None


def existing_keys(conn: sqlite3.Connection, project_id: int) -> set[str]:
    """Slots currently occupied. Fed to the extractor so it can reuse them."""
    return {
        r["key"]
        for r in db.query(
            conn,
            "SELECT DISTINCT key FROM memory_items WHERE project_id = ? AND status = 'ACTIVE'",
            (project_id,),
        )
    }


def key_list(conn: sqlite3.Connection, project_id: int) -> list[tuple[str, str, int]]:
    """Every key ever used, with status counts. The key-drift diagnostic.

    When the reuse rate drops, this is what you read: two near-identical keys
    sitting side by side is drift, and it is invisible from anywhere else.
    """
    rows = db.query(
        conn,
        """SELECT key, status, COUNT(*) AS n FROM memory_items
           WHERE project_id = ? GROUP BY key, status ORDER BY key, status""",
        (project_id,),
    )
    return [(r["key"], r["status"], r["n"]) for r in rows]


def history(conn: sqlite3.Connection, project_id: int, key: str) -> list[MemoryItem]:
    """Every revision of a slot, oldest first. Drives the inspector's
    struck-through Superseded list in Slice 2."""
    return [
        MemoryItem.from_row(r)
        for r in db.query(
            conn,
            "SELECT * FROM memory_items WHERE project_id = ? AND key = ? ORDER BY id ASC",
            (project_id, key),
        )
    ]


def superseded_pairs(
    conn: sqlite3.Connection, project_id: int
) -> list[tuple[MemoryItem, MemoryItem]]:
    """(old, replacement) for every supersession. What the inspector renders."""
    out = []
    for row in db.query(
        conn,
        """SELECT * FROM memory_items
           WHERE project_id = ? AND status = 'SUPERSEDED' AND superseded_by IS NOT NULL
           ORDER BY id ASC""",
        (project_id,),
    ):
        replacement = db.query_one(
            conn, "SELECT * FROM memory_items WHERE id = ?", (row["superseded_by"],)
        )
        if replacement:
            out.append((MemoryItem.from_row(row), MemoryItem.from_row(replacement)))
    return out


# --- writes -----------------------------------------------------------------


def _insert(
    conn: sqlite3.Connection,
    project_id: int,
    item: MemoryItem,
    source_message_id: int | None,
    commit: bool = True,
) -> int:
    stamp = db.now()
    return db.execute(
        conn,
        """INSERT INTO memory_items
           (project_id, type, key, title, body, rejected_alternatives, status,
            importance, source_message_id, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (
            project_id,
            item.type,
            item.key,
            item.title.strip(),
            (item.body or "").strip(),
            (item.rejected_alternatives or "").strip(),
            "ACTIVE",
            item.importance,
            source_message_id,
            stamp,
            stamp,
        ),
        commit=commit,
    )


def upsert(
    conn: sqlite3.Connection,
    project_id: int,
    item: MemoryItem,
    source_message_id: int | None = None,
    commit: bool = True,
) -> tuple[str, int]:
    """Write an item into its slot. Returns (action, row_id).

    action is one of:
      "inserted"   -- the slot was empty
      "unchanged"  -- same value already there; nothing written, no churn
      "superseded" -- different value; old row kept and marked, new row is ACTIVE

    The "unchanged" branch is what makes the extraction window overlap free. The
    extractor re-reads three messages it has already seen on every run, and
    re-extracting an identical decision has to cost nothing, or the store fills
    with duplicate revisions of the same fact.
    """
    validate(item)
    existing = get_active(conn, project_id, item.key)

    if existing is None:
        return "inserted", _insert(conn, project_id, item, source_message_id, commit)

    if normalize_body(existing.body) == normalize_body(item.body) and normalize_body(
        existing.title
    ) == normalize_body(item.title):
        return "unchanged", int(existing.id or 0)

    new_id = _insert(conn, project_id, item, source_message_id, commit=False)
    db.execute(
        conn,
        """UPDATE memory_items
           SET status = 'SUPERSEDED', superseded_by = ?, updated_at = ?
           WHERE id = ?""",
        (new_id, db.now(), existing.id),
        commit=commit,
    )
    return "superseded", new_id


def resolve(
    conn: sqlite3.Connection,
    project_id: int,
    key: str,
    resolved_by: int | None = None,
    commit: bool = True,
) -> int | None:
    """Close an OPEN_QUESTION or TASK. Returns the row id, or None if no such
    open slot.

    Reached only through an extracted item's `resolves_key`, never through the
    upsert path -- an answered question is not a revised question, and conflating
    the two would put the answer in the slot where the question used to live.
    """
    existing = get_active(conn, project_id, key)
    if existing is None:
        return None
    if existing.type not in RESOLVABLE_TYPES:
        raise MemoryError_(
            f"{key!r} is a {existing.type}, not resolvable; revise it instead"
        )
    db.execute(
        conn,
        """UPDATE memory_items
           SET status = 'RESOLVED', superseded_by = ?, updated_at = ?
           WHERE id = ?""",
        (resolved_by, db.now(), existing.id),
        commit=commit,
    )
    return int(existing.id or 0)


def retract(conn: sqlite3.Connection, project_id: int, key: str) -> int | None:
    """Withdraw an item without replacing it. Manual escape hatch for a bad
    extraction; nothing calls this automatically."""
    existing = get_active(conn, project_id, key)
    if existing is None:
        return None
    db.execute(
        conn,
        "UPDATE memory_items SET status = 'RETRACTED', updated_at = ? WHERE id = ?",
        (db.now(), existing.id),
    )
    return int(existing.id or 0)


def apply_all(
    conn: sqlite3.Connection,
    project_id: int,
    items: list[MemoryItem],
    resolves: list[str] | None = None,
    source_message_id: int | None = None,
) -> dict[str, int]:
    """Apply one extraction's worth of items atomically.

    All-or-nothing on purpose. A half-applied extraction leaves the store in a
    state no test describes and no reader can reason about -- some slots updated,
    some not, no record of where it stopped.
    """
    counts = {"inserted": 0, "unchanged": 0, "superseded": 0, "resolved": 0}

    # Validate everything before writing anything. Most bad extractions are
    # caught here, with no transaction to unwind.
    for item in items:
        validate(item)

    try:
        # Resolve before upsert: an item may declare resolves_key=its_own_key,
        # meaning "this DECISION closes the OPEN_QUESTION at that slot." If we
        # upsert first the OPEN_QUESTION is already SUPERSEDED when resolve()
        # runs, and it finds a DECISION (not resolvable) instead.
        for key in resolves or []:
            if resolve(conn, project_id, key, commit=False) is not None:
                counts["resolved"] += 1
        for item in items:
            action, _ = upsert(conn, project_id, item, source_message_id, commit=False)
            counts[action] += 1
        conn.commit()
    except Exception:
        # Reachable for failures validation cannot see up front -- resolving a
        # key whose type turns out not to be resolvable, or an integrity error.
        conn.rollback()
        raise
    return counts


def key_reuse_rate(existing: set[str], extracted_keys: list[str]) -> float:
    """Fraction of extracted keys that reused an existing slot.

    The drift alarm. Key drift has no symptom -- nothing errors, supersession
    just silently stops firing and two contradictory rows both stay ACTIVE. This
    number is the only thing that sees it coming, so it gets logged every run
    rather than checked once at the end.
    """
    if not extracted_keys:
        return 1.0
    return sum(1 for k in extracted_keys if k in existing) / len(extracted_keys)


__all__ = [
    "KEY_PATTERN",
    "RESOLVABLE_TYPES",
    "MemoryError_",
    "normalize_body",
    "validate",
    "active_items",
    "get_active",
    "existing_keys",
    "key_list",
    "history",
    "superseded_pairs",
    "upsert",
    "resolve",
    "retract",
    "apply_all",
    "key_reuse_rate",
]
