"""Section ordering and text rendering.

Nothing here knows which provider it is rendering for. The output is a system
string plus a provider-neutral turn list; adapters translate from there.

Section order is load-bearing: stable content first so it stays cacheable across
turns, critical content last so it sits where attention is strongest.
"""

from __future__ import annotations

from ..models import Message

SECTION_ORDER = [
    "PREAMBLE",
    "PREFERENCES",
    "PROJECT",
    "COVERAGE",
    "ARTIFACTS",
    "RECENT DIALOGUE",
    "ACTIVE DECISIONS",
    "USER PREFERENCES",
    "CONSTRAINTS",
    "OPEN QUESTIONS",
    "CURRENT TASK",
]

PREAMBLE = (
    "You are resuming work already in progress. The context below was "
    "reconstructed from an earlier conversation, not carried over verbatim. "
    "Treat it as authoritative for decisions already made. If something you "
    "need is missing, say so rather than guessing."
)


def render_sections(sections: dict[str, str]) -> str:
    """Ordered, labelled concatenation. Empty sections are dropped, not blanked."""
    parts = []
    for name in SECTION_ORDER:
        body = (sections.get(name) or "").strip()
        if body:
            parts.append(f"[{name}]\n{body}")
    # Anything the caller invented that is not in SECTION_ORDER still gets out,
    # after the known sections, so a new section type cannot silently vanish.
    for name, body in sections.items():
        if name not in SECTION_ORDER and (body or "").strip():
            parts.append(f"[{name}]\n{body.strip()}")
    return "\n\n".join(parts)


def render_item(item) -> str:
    """One memory item: what it is now, when it was set, why, and what lost.

    The rejected alternatives are the part that earns its tokens. Without them
    a model re-proposes the thing that was already considered and dropped, and
    the conversation relitigates a settled decision.
    """
    when = (item.updated_at or item.created_at or "")[:10]
    head = f"- {item.key}: {item.title}" + (f"  [{when}]" if when else "")
    lines = [head]
    if item.body:
        lines.append(f"    why: {item.body}")
    if item.rejected_alternatives:
        lines.append(f"    rejected: {item.rejected_alternatives}")
    return "\n".join(lines)


def render_items(items) -> str:
    return "\n".join(render_item(i) for i in items)


def render_dialogue(messages: list[Message]) -> str:
    """Verbatim turns, one labelled block each."""
    return "\n\n".join(f"{m.role.upper()}: {m.content}" for m in messages)


def coverage_line(total: int, included: int, first_included_id: int | None) -> str:
    """An explicit statement of what the model is *not* being shown.

    A model that knows its context is partial asks; a model that assumes its
    context is complete confabulates. This line is cheap insurance.
    """
    if included >= total:
        return f"Full transcript included ({total} messages, nothing omitted)."
    omitted = total - included
    anchor = f" from msg {first_included_id}" if first_included_id else ""
    return (
        f"Verbatim{anchor}; {omitted} earlier message(s) of {total} not included. "
        "Ask if you need something from before that point."
    )


def render_artifact(artifact) -> str:
    """One artifact: a filename header followed by its content.

    The header line makes the boundary unambiguous when multiple artifacts are
    concatenated, and mirrors the format a human would use when pasting a file
    into a prompt.
    """
    return f"--- {artifact.path} ---\n{artifact.content.strip()}"


def render_artifacts(artifacts) -> str:
    """All focused artifacts as a single block separated by blank lines."""
    return "\n\n".join(render_artifact(a) for a in artifacts)


def to_provider_turns(recent: list[Message], user_message: str) -> list[dict[str, str]]:
    """Provider-neutral turn list: recent history plus the new user message."""
    turns = [m.as_turn() for m in recent if m.role in ("user", "assistant")]
    if user_message:
        turns.append({"role": "user", "content": user_message})
    return turns


__all__ = [
    "SECTION_ORDER",
    "PREAMBLE",
    "render_item",
    "render_items",
    "render_artifact",
    "render_artifacts",
    "render_sections",
    "render_dialogue",
    "coverage_line",
    "to_provider_turns",
]
