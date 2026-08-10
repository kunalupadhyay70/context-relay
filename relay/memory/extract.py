"""Turn a window of conversation into keyed memory items.

Takes a `Provider` instance and never imports one, so this module stays vendor-
free and `test_no_provider_leakage` covers it for free.

The mechanism, restated because it is the whole slice: the model is handed the
project's **current ACTIVE items** on every run. Without them it writes a fresh
read of the conversation and mints a new key each time; with them it writes a
diff against what is already known, and reuses the slot names it can see. Key
reuse is what makes supersession fire, so this input is not context-for-flavour
-- it is the mechanism.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass, field

from .. import db
from ..models import ITEM_TYPES, MemoryItem, Message
from . import store

# Extract over [n-13, n] rather than [n-9, n]. The three-message overlap catches
# decisions that straddle a window boundary; the keyed upsert makes re-extracting
# an already-known decision a no-op, so the overlap costs nothing.
WINDOW = 14
EVERY = 10

MAX_ITEMS = 12  # a window of 14 messages yielding more than this is a runaway

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


class ExtractionError(RuntimeError):
    """The model returned something unusable. The whole extraction is dropped."""


@dataclass
class Extraction:
    """One extraction pass. `applied` stays empty until the store accepts it."""

    items: list[MemoryItem] = field(default_factory=list)
    resolves: list[str] = field(default_factory=list)
    reuse_rate: float = 1.0
    new_keys: list[str] = field(default_factory=list)
    reused_keys: list[str] = field(default_factory=list)
    applied: dict[str, int] = field(default_factory=dict)
    raw: str = ""
    window: tuple[int, int] = (0, 0)


KEY_CONVENTION = """Keys name a SLOT, not a value. Rules:
- lowercase, dotted, noun-first, most-general segment first
- The FIRST segment must be a single lowercase word with NO underscore.
  Pattern: ^[a-z0-9]+(\\.[a-z0-9_]+)*$
  ✅ response.style   ✅ datastore.primary   ✅ deploy.target
  ❌ response_style   ❌ packet_builder.algorithm
- examples: datastore.primary, api.endpoint.schedule, ui.framework,
  deploy.target, bug.duplicate_placement, cache.ttl_seconds
- REUSE AN EXISTING KEY VERBATIM if the new statement occupies the same slot,
  even when the value is completely different. Replacing MongoDB with
  PostgreSQL is still datastore.primary.
- When a DECISION answers an existing OPEN_QUESTION, use the OPEN_QUESTION's
  key for the DECISION and set resolves_key to that key.
- mint a new key ONLY when no existing key fits."""

SYSTEM = """You extract durable memory from a software project conversation.

Extract facts, preferences, and decisions about the USER or the PROJECT --
things that are still true and actionable weeks from now. Do NOT extract
technical concepts, algorithms, or system internals that are merely being
explained, discussed, or used as examples inside the conversation. The subject
of an extracted item is always the user or the project itself, not a concept
being talked about.

Return the items that are still worth knowing weeks from now: decisions and
their reasoning, hard constraints, stable facts, stated preferences, open
questions, and current tasks. Ignore pleasantries, thinking-aloud, and anything
already superseded within the window itself -- record only where it landed.

Two additional rules:

CONFIRMATION RULE: If the conversation window contains an explicit confirmation
that an existing fact has not changed ("still X", "nothing has changed",
"confirmed Y", "no change to Z"), you MUST include that item in the output with
its existing key and its existing value. The upsert is idempotent -- re-emitting
an unchanged item costs nothing. Not emitting it silently drops the reuse
signal.

DECISION-CHANGE DISCIPLINE: Do not revise a DECISION or FACT slot because a
related concept is mentioned in passing or used as an example. A slot's value
changes ONLY when the user or assistant explicitly announces a change ("we're
switching to X", "new decision: Y", "change that to Z"). A discussion of
SQLite as an implementation tool is not a change to the primary datastore
decision. A discussion of writing SQL directly is not a change to which
datastore was chosen.

{convention}

Item types: {types}

Output a JSON array and nothing else. No prose, no code fences. Each element:
{{
  "type": "DECISION",
  "key": "datastore.primary",
  "title": "Primary datastore is PostgreSQL",
  "body": "Chosen for relational queries over project and memory tables.",
  "rejected_alternatives": "MongoDB - schema churn during prototyping",
  "importance": 4,
  "resolves_key": null
}}

Preference example -- user says "Keep your answers concise, no preamble":
{{
  "type": "PREFERENCE",
  "key": "response.style",
  "title": "Response style is concise, no preamble",
  "body": "User prefers direct answers without restating the question first.",
  "rejected_alternatives": "",
  "importance": 3,
  "resolves_key": null
}}

- title: one line, states the current value
- body: the reasoning, one or two sentences
- rejected_alternatives: what was considered and dropped, with why. "" if none.
- importance: 1 trivial to 5 load-bearing
- resolves_key: the key of an OPEN_QUESTION or TASK this answers, else null

If the window contains nothing durable, return []."""


def _render_active(items: list[MemoryItem]) -> str:
    if not items:
        return "(none yet -- this is the first extraction for this project)"
    return "\n".join(
        f"- [{i.type}] {i.key}: {i.title}" + (f" | {i.body}" if i.body else "")
        for i in items
    )


def build_prompt(
    messages: list[Message], active: list[MemoryItem]
) -> tuple[str, str]:
    """(system, user). Separated from the call so it is testable without a model."""
    system = SYSTEM.format(convention=KEY_CONVENTION, types=", ".join(ITEM_TYPES))
    transcript = "\n\n".join(f"{m.role.upper()}: {m.content}" for m in messages)
    user = (
        "Memory items already recorded for this project. Reuse these keys where "
        "the new statement occupies the same slot:\n"
        f"{_render_active(active)}\n\n"
        "Conversation window:\n"
        f"{transcript}\n\n"
        "Return the JSON array."
    )
    return system, user


def parse(raw: str) -> list[dict]:
    """Strict JSON array out of a model response.

    Tolerant in exactly one direction: code fences and surrounding prose are
    stripped, because models add them regardless of instructions. Beyond that it
    must be valid JSON. A parser that repairs malformed output hides the very
    drift this slice exists to measure -- it would quietly turn a degrading
    extractor into a working one, right up until the numbers stopped meaning
    anything.
    """
    text = _FENCE.sub("", (raw or "").strip()).strip()

    # If the whole response is valid JSON, take it at its word. A response that
    # parses cleanly as an object is not an array with prose around it -- it is
    # the model answering in a different shape, and digging the inner array out
    # of {"items": []} would report "nothing durable found" when what actually
    # happened was that the output contract broke.
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        # Not valid JSON as a whole: assume prose around an array, which models
        # add regardless of instructions. This is the one repair allowed.
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end == -1 or end < start:
            raise ExtractionError(f"no JSON array in response: {text[:120]!r}") from None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError as e:
            raise ExtractionError(f"malformed JSON: {e}") from e

    if not isinstance(payload, list):
        raise ExtractionError(
            f"expected a JSON array, got {type(payload).__name__}: {text[:120]!r}"
        )
    if len(payload) > MAX_ITEMS:
        raise ExtractionError(f"{len(payload)} items from one window; refusing as runaway")
    return payload


def to_items(payload: list[dict]) -> tuple[list[MemoryItem], list[str]]:
    """Validated items plus the keys they resolve. Raises on the first bad one.

    Validation happens before anything reaches the database, and the caller
    discards the whole extraction on failure -- a partially applied extraction
    leaves the store in a state no test describes.
    """
    items: list[MemoryItem] = []
    resolves: list[str] = []

    for i, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ExtractionError(f"element {i} is {type(entry).__name__}, not an object")
        try:
            item = MemoryItem(
                type=str(entry.get("type", "")).strip().upper(),
                key=str(entry.get("key", "")).strip().lower(),
                title=str(entry.get("title", "")).strip(),
                body=str(entry.get("body", "") or "").strip(),
                rejected_alternatives=str(entry.get("rejected_alternatives", "") or "").strip(),
                status="ACTIVE",
                importance=int(entry.get("importance", 3)),
            )
        except (TypeError, ValueError) as e:
            raise ExtractionError(f"element {i} has unusable fields: {e}") from e

        try:
            store.validate(item)
        except store.MemoryError_ as e:
            raise ExtractionError(f"element {i}: {e}") from e

        items.append(item)

        resolved = entry.get("resolves_key")
        if resolved:
            resolves.append(str(resolved).strip().lower())

    return items, resolves


def window_messages(
    conn: sqlite3.Connection, conversation_id: int, size: int = WINDOW
) -> list[Message]:
    rows = db.query(
        conn,
        "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id DESC LIMIT ?",
        (conversation_id, size),
    )
    return [Message.from_row(r) for r in reversed(rows)]


def should_extract(message_count: int, every: int = EVERY) -> bool:
    """Every `every` messages. Also called on demand before a provider switch."""
    return message_count > 0 and message_count % every == 0


def extract(
    conn: sqlite3.Connection,
    project_id: int,
    conversation_id: int,
    provider,
    apply: bool = True,
) -> Extraction:
    """Run one extraction pass. Raises ExtractionError without writing anything.

    `apply=False` returns what would be written -- used by the golden-fixture
    recorder and by tests that want the parse without the side effects.
    """
    messages = window_messages(conn, conversation_id)
    if not messages:
        return Extraction()

    active = store.active_items(conn, project_id)
    system, user = build_prompt(messages, active)

    # Some smaller models ignore complex structured instructions in the system
    # role. When a provider declares embed_system_in_user=True, fold both
    # prompts into one user message so the model sees them as a single task.
    if getattr(provider, "embed_system_in_user", False):
        content = f"{system}\n\n{user}" if system else user
        raw, _usage = provider.complete([{"role": "user", "content": content}])
    else:
        raw, _usage = provider.complete([{"role": "user", "content": user}], system=system)
    items, resolves = to_items(parse(raw))

    known = store.existing_keys(conn, project_id)
    keys = [i.key for i in items]
    result = Extraction(
        items=items,
        resolves=resolves,
        reuse_rate=store.key_reuse_rate(known, keys),
        new_keys=[k for k in keys if k not in known],
        reused_keys=[k for k in keys if k in known],
        raw=raw,
        window=(messages[0].id or 0, messages[-1].id or 0),
    )

    if apply:
        result.applied = store.apply_all(
            conn, project_id, items, resolves,
            source_message_id=messages[-1].id,
        )
    return result


def extraction_provider(providers_module, name: str):
    """The adapter that runs extraction, honouring RELAY_EXTRACT_MODEL.

    Extraction fires once per ten messages, so pointing it at a stronger model
    than the chat turns costs roughly a tenth of chat spend. What it buys is
    strict-JSON reliability and verbatim key reuse -- the two things a small
    model gets subtly wrong, and the two things this slice depends on.
    """
    override = os.environ.get("RELAY_EXTRACT_MODEL", "").strip()
    return providers_module.get(name, model=override) if override else providers_module.get(name)


__all__ = [
    "WINDOW",
    "EVERY",
    "MAX_ITEMS",
    "KEY_CONVENTION",
    "SYSTEM",
    "ExtractionError",
    "Extraction",
    "build_prompt",
    "parse",
    "to_items",
    "window_messages",
    "should_extract",
    "extract",
    "extraction_provider",
]
