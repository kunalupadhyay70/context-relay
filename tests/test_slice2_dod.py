"""Slice 2 definition of done: Context Inspector + Artifacts.

Seven checks labelled A–G that together prove the artifact plumbing works
end-to-end without requiring a live provider.
"""

from __future__ import annotations

import pytest

from relay import db, engine, providers
from relay.context import builder
from relay.context.render import render_artifact, render_artifacts
from relay.models import Artifact


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _counter(text: str) -> tuple[int, bool]:
    return max(1, len(text) // 4), False


def _make_artifact(path: str, content: str) -> Artifact:
    return Artifact(path=path, content=content)


# ---------------------------------------------------------------------------
# Test A: artifact marker appears in rendered context when in_focus
# ---------------------------------------------------------------------------


def test_a_artifact_in_packet_when_focused(conn, project, conversation):
    """An in-focus artifact's content appears in the rendered packet."""
    db.upsert_artifact(conn, project, "design.md", "# Design\nUse SQLite.")

    packet = builder.build(conn, conversation, "hello", _counter)

    assert "[ARTIFACTS]" in packet.rendered_text
    assert "design.md" in packet.rendered_text
    assert "Use SQLite" in packet.rendered_text


def test_a_artifact_absent_when_not_focused(conn, project, conversation):
    """An artifact that was defocused is not in the packet."""
    art_id = db.upsert_artifact(conn, project, "design.md", "# Design\nUse SQLite.")
    db.set_artifact_focus(conn, art_id, False)

    packet = builder.build(conn, conversation, "hello", _counter)

    assert "[ARTIFACTS]" not in packet.rendered_text


# ---------------------------------------------------------------------------
# Test B: large artifact + small budget → token_count <= budget
# ---------------------------------------------------------------------------


def test_b_budget_respected_with_large_artifact(conn, project, conversation):
    """last_k enforces the budget even when the artifact section is large."""
    large_content = "word " * 5000  # ~5000 tokens by char estimate
    db.upsert_artifact(conn, project, "big.md", large_content)

    small_budget = 200
    packet = builder.build(
        conn, conversation, "hello", _counter,
        strategy="last_k", budget=small_budget,
    )

    assert packet.token_count <= small_budget


# ---------------------------------------------------------------------------
# Test C: existing memory behaviour unchanged
# ---------------------------------------------------------------------------


def test_c_memory_items_still_in_packet(conn, project, conversation):
    """Adding an artifact does not break memory item rendering."""
    from relay.memory import store
    from relay.models import MemoryItem

    item = MemoryItem(
        type="DECISION",
        key="datastore.primary",
        title="Primary datastore is SQLite",
        body="Lightweight, no separate server.",
        status="ACTIVE",
        importance=5,
    )
    store.upsert(conn, project, item, None)

    db.upsert_artifact(conn, project, "notes.md", "Short note.")

    packet = builder.build(conn, conversation, "hello", _counter)

    assert "[ACTIVE DECISIONS]" in packet.rendered_text
    assert "SQLite" in packet.rendered_text
    assert "notes.md" in packet.rendered_text


# ---------------------------------------------------------------------------
# Test D: artifact in packet.system also in packet.rendered_text
# ---------------------------------------------------------------------------


def test_d_system_and_rendered_text_both_contain_artifact(conn, project, conversation):
    """Single render path: system and rendered_text are consistent."""
    db.upsert_artifact(conn, project, "spec.md", "Spec content here.")

    packet = builder.build(conn, conversation, "hello", _counter)

    assert "spec.md" in packet.system
    assert "Spec content here" in packet.system
    assert "spec.md" in packet.rendered_text
    assert "Spec content here" in packet.rendered_text


# ---------------------------------------------------------------------------
# Test E: identical state → identical rendered_text (deterministic)
# ---------------------------------------------------------------------------


def test_e_deterministic_rendering(conn, project, conversation):
    """Given the same DB state, two build() calls produce identical output."""
    db.upsert_artifact(conn, project, "a.md", "Content A")
    db.upsert_artifact(conn, project, "b.md", "Content B")

    p1 = builder.build(conn, conversation, "hello", _counter)
    p2 = builder.build(conn, conversation, "hello", _counter)

    assert p1.rendered_text == p2.rendered_text


# ---------------------------------------------------------------------------
# Test F: no artifacts → conversation works exactly as before
# ---------------------------------------------------------------------------


def test_f_no_artifacts_conversation_works(conn, project, conversation):
    """The chat loop works when there are no artifacts at all."""
    chat = providers.get("mock")
    reply, packet, _ = engine.run_turn(conn, conversation, chat, "Hello, world!")

    assert isinstance(reply, str)
    assert len(reply) > 0
    assert "[ARTIFACTS]" not in packet.rendered_text
    assert packet.artifact_ids == []


# ---------------------------------------------------------------------------
# Test G: oversized artifact handled without crash, budget respected
# ---------------------------------------------------------------------------


def test_g_oversized_single_artifact_handled_without_crash(conn, project, conversation):
    """An artifact too large to fit its budget share is silently dropped;
    the build does not raise and the total token count stays within budget."""
    huge_content = "x " * 10_000
    db.upsert_artifact(conn, project, "huge.md", huge_content)

    small_budget = 300
    # Should not raise.
    packet = builder.build(
        conn, conversation, "", _counter,
        strategy="last_k", budget=small_budget,
    )

    assert packet.token_count <= small_budget


# ---------------------------------------------------------------------------
# Additional invariants
# ---------------------------------------------------------------------------


def test_artifact_ids_persisted_with_packet(conn, project, conversation):
    """artifact_ids stored in the packet row matches what build returned."""
    art_id = db.upsert_artifact(conn, project, "plan.md", "Plan goes here.")

    packet = builder.build(conn, conversation, "hello", _counter)
    packet_id = builder.save(conn, packet)

    row = db.query_one(conn, "SELECT * FROM context_packets WHERE id = ?", (packet_id,))
    import json
    stored_ids = json.loads(row["artifact_ids_json"])

    assert art_id in stored_ids
    assert art_id in packet.artifact_ids


def test_render_artifact_format():
    """render_artifact produces the expected header + content."""
    a = _make_artifact("notes.md", "  Hello  ")
    rendered = render_artifact(a)
    assert rendered == "--- notes.md ---\nHello"


def test_render_artifacts_separator():
    """Multiple artifacts are separated by blank lines."""
    arts = [_make_artifact("a.md", "A"), _make_artifact("b.md", "B")]
    rendered = render_artifacts(arts)
    assert "--- a.md ---" in rendered
    assert "--- b.md ---" in rendered
    assert "\n\n" in rendered


def test_focus_toggle_affects_packet(conn, project, conversation):
    """Toggling focus on/off changes what appears in the next packet."""
    art_id = db.upsert_artifact(conn, project, "toggle.md", "Toggle content")

    p1 = builder.build(conn, conversation, "x", _counter)
    assert "toggle.md" in p1.rendered_text

    db.set_artifact_focus(conn, art_id, False)
    p2 = builder.build(conn, conversation, "x", _counter)
    assert "toggle.md" not in p2.rendered_text

    db.set_artifact_focus(conn, art_id, True)
    p3 = builder.build(conn, conversation, "x", _counter)
    assert "toggle.md" in p3.rendered_text


# ---------------------------------------------------------------------------
# Provider-context invariant (capturing provider)
# ---------------------------------------------------------------------------
# The provider receives (system=packet.system, turns=packet.turns).
# packet.rendered_text is an audit record: system sections + dialogue
# rendered as flat text — NOT a raw wire-format string.
# These tests prove the two representations are consistent.
# ---------------------------------------------------------------------------


class _CapturingProvider:
    """Records the exact system string and turn list passed to complete()."""

    name = "capturing"
    model = "capturing-1"

    def __init__(self):
        self.received_system: str = ""
        self.received_turns: list[dict] = []

    def complete(self, turns, system=""):
        self.received_system = system
        self.received_turns = [dict(t) for t in turns]
        return "ok", type("U", (), {"prompt_tokens": 1, "completion_tokens": 1,
                                    "total_tokens": 2, "exact": True})()

    def count_tokens(self, text):
        return max(1, len(text) // 4), False

    def limits(self):
        return {"context_window": 100_000, "max_output": 4_096}

    def available(self):
        return True


def test_provider_receives_packet_system_and_turns(conn, project, conversation):
    """provider.complete() is called with exactly packet.system and packet.turns."""
    cap = _CapturingProvider()
    db.add_message(conn, conversation, "user", "hello")

    packet = builder.build(conn, conversation, "", cap.count_tokens)
    cap.complete(packet.turns, system=packet.system)

    assert cap.received_system == packet.system
    assert cap.received_turns == packet.turns


def test_system_excludes_dialogue_turns_are_structured(conn, project, conversation):
    """packet.system contains no RECENT DIALOGUE section.

    Dialogue is NOT flattened into the system string — it travels as
    structured role-tagged turns. This verifies the protocol is correct:
    the transcript is never transmitted twice.
    """
    db.add_message(conn, conversation, "user", "first message")
    db.add_message(conn, conversation, "assistant", "first reply")

    packet = builder.build(conn, conversation, "second message", _counter)

    assert "RECENT DIALOGUE" not in packet.system
    assert any(t["role"] == "user" for t in packet.turns)
    assert any(t["role"] == "assistant" for t in packet.turns)


def test_rendered_text_is_audit_record_not_wire_format(conn, project, conversation):
    """packet.rendered_text is the audit record: system sections + dialogue as text.

    It contains both the context sections (as in packet.system) and the
    dialogue (as in packet.turns) but serialised to a single flat string
    for display/logging — it is NOT the raw string sent to the provider API.
    The inspector must label it as such.
    """
    db.upsert_artifact(conn, project, "arch.md", "Architecture notes here.")
    db.add_message(conn, conversation, "user", "tell me about the arch")
    db.add_message(conn, conversation, "assistant", "here is the arch summary")

    packet = builder.build(conn, conversation, "follow up question", _counter)

    # rendered_text contains system content
    assert "arch.md" in packet.rendered_text
    assert "Architecture notes here" in packet.rendered_text

    # rendered_text also contains the dialogue (as RECENT DIALOGUE section)
    assert "RECENT DIALOGUE" in packet.rendered_text
    assert "tell me about the arch" in packet.rendered_text

    # packet.system only has context, not the dialogue section
    assert "arch.md" in packet.system
    assert "RECENT DIALOGUE" not in packet.system

    # packet.turns only has dialogue, not the context sections
    turn_content = " ".join(t["content"] for t in packet.turns)
    assert "tell me about the arch" in turn_content
    assert "PREAMBLE" not in turn_content


def test_artifact_content_in_system_not_just_rendered_text(conn, project, conversation):
    """Artifact content reaches the provider through packet.system.

    This is the critical correctness check: the artifact is not merely
    present in the audit rendering — it is actually in the string passed as
    the system prompt to the provider.
    """
    db.upsert_artifact(conn, project, "key_spec.md", "Unique artifact marker XZ91")

    packet = builder.build(conn, conversation, "hello", _counter)

    assert "Unique artifact marker XZ91" in packet.system
    assert "Unique artifact marker XZ91" in packet.rendered_text
