"""Turn orchestration, kept out of the UI so scripts and tests can drive it.

One turn: store the user message, build a packet from the stored history, call
the selected adapter, store the reply and the packet.

The user message is written to `messages` *before* the packet is built, so it
arrives in the packet as the final dialogue turn rather than being appended
separately -- one code path, no chance of it landing twice.
"""

from __future__ import annotations

import logging
import sqlite3

from . import db, providers
from .context import builder
from .memory import extract, store
from .models import Packet, Usage

log = logging.getLogger("relay")


def run_turn(
    conn: sqlite3.Connection,
    conversation_id: int,
    provider,
    user_text: str,
    strategy: str = "full_transcript",
    budget: int = builder.DEFAULT_BUDGET,
    k: int = 20,
) -> tuple[str, Packet, Usage]:
    db.add_message(conn, conversation_id, "user", user_text)

    packet = builder.build(
        conn,
        conversation_id,
        user_message="",  # already the last stored turn
        counter=provider.count_tokens,
        strategy=strategy,
        budget=budget,
        k=k,
    )

    reply, usage = provider.complete(packet.turns, system=packet.system)

    db.add_message(
        conn,
        conversation_id,
        "assistant",
        reply,
        provider=provider.name,
        model=provider.model,
        token_count=usage.completion_tokens,
    )
    builder.save(conn, packet)
    return reply, packet, usage


def message_count(conn: sqlite3.Connection, conversation_id: int) -> int:
    row = db.query_one(
        conn,
        "SELECT COUNT(*) AS n FROM messages WHERE conversation_id = ?",
        (conversation_id,),
    )
    return int(row["n"]) if row else 0


def last_provider(conn: sqlite3.Connection, conversation_id: int) -> str | None:
    row = db.query_one(
        conn,
        """SELECT provider FROM messages
           WHERE conversation_id = ? AND provider IS NOT NULL
           ORDER BY id DESC LIMIT 1""",
        (conversation_id,),
    )
    return row["provider"] if row else None


def maybe_extract(
    conn: sqlite3.Connection,
    project_id: int,
    conversation_id: int,
    provider_name: str,
    force: bool = False,
) -> extract.Extraction | None:
    """Run extraction if it is due. Never lets a bad extraction break a turn.

    Called every ten messages, and forced before a provider switch -- a switch
    is exactly the moment the packet has to carry everything, because the
    incoming model has no other way to know what was decided.

    A failed extraction is logged and swallowed. Chat continuing with slightly
    stale memory is a far better outcome than the conversation dying because a
    model returned prose where JSON was asked for.
    """
    if not force and not extract.should_extract(message_count(conn, conversation_id)):
        return None

    try:
        provider = extract.extraction_provider(providers, provider_name)
        result = extract.extract(conn, project_id, conversation_id, provider)
    except (extract.ExtractionError, providers.ProviderError, store.MemoryError_) as e:
        log.warning("extraction skipped: %s", e)
        return None

    # The drift alarm. Key drift has no symptom of its own -- supersession just
    # stops firing and two contradictory rows both stay ACTIVE -- so this number
    # is logged on every run rather than checked once at the end.
    log.info(
        "extraction: %s | key_reuse_rate=%.2f reused=%s new=%s",
        result.applied, result.reuse_rate, result.reused_keys, result.new_keys,
    )
    if result.new_keys and result.reuse_rate < 0.8:
        log.warning(
            "key reuse %.2f below 0.8; possible key drift. New keys: %s",
            result.reuse_rate, result.new_keys,
        )
    return result


def get_provider(name: str, model: str | None = None):
    """Thin passthrough so callers import one module, not two."""
    return providers.get(name, model=model) if model else providers.get(name)


__all__ = [
    "run_turn",
    "get_provider",
    "maybe_extract",
    "message_count",
    "last_provider",
]
