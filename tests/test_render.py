"""Section ordering and the coverage line.

The coverage line is the cheapest honesty mechanism in the project: a model told
its context is partial asks a question, a model that assumes it is complete
invents an answer. These tests pin its wording enough that a refactor cannot
quietly drop the omission count.
"""

from __future__ import annotations

import pytest

from relay.context.render import (
    PREAMBLE,
    SECTION_ORDER,
    coverage_line,
    render_dialogue,
    render_sections,
    to_provider_turns,
)
from relay.models import Message


def _msgs(n: int, start_id: int = 1) -> list[Message]:
    return [
        Message(
            id=start_id + i,
            role="user" if i % 2 == 0 else "assistant",
            content=f"body {i}",
        )
        for i in range(n)
    ]


# --- section ordering --------------------------------------------------------


def test_sections_render_in_declared_order():
    filled = {name: f"content for {name}" for name in SECTION_ORDER}
    out = render_sections(filled)
    positions = [out.index(f"[{name}]") for name in SECTION_ORDER]
    assert positions == sorted(positions)


@pytest.mark.parametrize("name", SECTION_ORDER)
def test_each_section_renders_with_its_header(name):
    out = render_sections({name: "payload"})
    assert out.startswith(f"[{name}]")
    assert "payload" in out


@pytest.mark.parametrize("blank", ["", "   ", "\n\n", "\t"])
@pytest.mark.parametrize("name", SECTION_ORDER)
def test_blank_sections_are_dropped_not_emitted_empty(name, blank):
    out = render_sections({name: blank, "PREAMBLE": "real"})
    if name != "PREAMBLE":
        assert f"[{name}]" not in out
    assert "real" in out


def test_unknown_sections_survive_after_the_known_ones():
    """A new section type must not vanish silently just because the order list
    has not been updated yet."""
    out = render_sections({"PREAMBLE": "a", "SOMETHING_NEW": "b"})
    assert "[SOMETHING_NEW]" in out
    assert out.index("[PREAMBLE]") < out.index("[SOMETHING_NEW]")


def test_empty_section_dict_renders_empty_string():
    assert render_sections({}) == ""


def test_preamble_tells_the_model_the_context_was_reconstructed():
    assert "reconstructed" in PREAMBLE
    assert "missing" in PREAMBLE


# --- coverage line -----------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 5, 100])
def test_full_coverage_says_nothing_omitted(n):
    line = coverage_line(total=n, included=n, first_included_id=1)
    assert "nothing omitted" in line
    assert str(n) in line


@pytest.mark.parametrize(
    "total,included,omitted",
    [(10, 4, 6), (100, 20, 80), (187, 1, 186), (3, 2, 1)],
)
def test_partial_coverage_states_the_omission_count(total, included, omitted):
    line = coverage_line(total, included, first_included_id=total - included + 1)
    assert str(omitted) in line
    assert "not included" in line
    assert "Ask if you need" in line


def test_partial_coverage_names_the_anchor_message():
    line = coverage_line(200, 13, first_included_id=188)
    assert "msg 188" in line


def test_partial_coverage_without_an_anchor_still_reports_omissions():
    line = coverage_line(200, 13, first_included_id=None)
    assert "187" in line
    assert "msg None" not in line


# --- dialogue rendering ------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 2, 10])
def test_dialogue_labels_every_turn_with_its_role(n):
    out = render_dialogue(_msgs(n))
    assert out.count("USER:") + out.count("ASSISTANT:") == n
    for i in range(n):
        assert f"body {i}" in out


def test_dialogue_preserves_order():
    out = render_dialogue(_msgs(6))
    positions = [out.index(f"body {i}") for i in range(6)]
    assert positions == sorted(positions)


# --- provider turns ----------------------------------------------------------


@pytest.mark.parametrize("n", [0, 1, 5])
def test_to_provider_turns_appends_the_new_user_message(n):
    turns = to_provider_turns(_msgs(n), "new question")
    assert len(turns) == n + 1
    assert turns[-1] == {"role": "user", "content": "new question"}


@pytest.mark.parametrize("n", [0, 1, 5])
def test_empty_user_message_is_not_appended(n):
    assert len(to_provider_turns(_msgs(n), "")) == n


def test_system_messages_are_not_carried_as_turns():
    history = _msgs(3) + [Message(id=99, role="system", content="internal note")]
    turns = to_provider_turns(history, "q")
    assert all(t["role"] != "system" for t in turns)
    assert all("internal note" != t["content"] for t in turns)


def test_turns_are_plain_dicts_not_model_objects():
    """Adapters translate from a neutral shape; leaking dataclasses here would
    make every adapter depend on relay.models."""
    for turn in to_provider_turns(_msgs(3), "q"):
        assert type(turn) is dict
        assert set(turn) == {"role", "content"}
