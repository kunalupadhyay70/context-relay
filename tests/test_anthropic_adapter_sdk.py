"""Anthropic adapter checked against the real SDK's own types, without network.

Same approach as the Google adapter tests: real response objects from
`anthropic.types`, fake transport. Field renames in a future SDK release fail
here rather than at the first live call.
"""

from __future__ import annotations

import pytest

anthropic_types = pytest.importorskip(
    "anthropic.types", reason="anthropic not installed"
)

from anthropic.types import Message as SDKMessage, TextBlock, Usage as SDKUsage  # noqa: E402

from relay.providers import ProviderError  # noqa: E402
from relay.providers.anthropic_p import AnthropicProvider  # noqa: E402


def _response(text: str, *, input_tokens=10, output_tokens=20, blocks=None):
    content = blocks if blocks is not None else [TextBlock(text=text, type="text")]
    return SDKMessage(
        id="msg_test",
        content=content,
        model="test-model",
        role="assistant",
        type="message",
        usage=SDKUsage(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class _FakeMessages:
    def __init__(self, response=None, error=None):
        self.response, self.error = response, error
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response

    def count_tokens(self, **kwargs):
        self.calls.append({"count": kwargs})

        class _R:
            input_tokens = 77

        return _R()


class _FakeClient:
    def __init__(self, messages):
        self.messages = messages


@pytest.fixture()
def provider():
    return AnthropicProvider(api_key="test-key-not-real")


def _wire(provider, messages):
    provider._client = _FakeClient(messages)
    return messages


# --- request shaping ---------------------------------------------------------


def test_system_prompt_is_a_top_level_parameter(provider):
    msgs = _wire(provider, _FakeMessages(_response("ok")))
    provider.complete([{"role": "user", "content": "q"}], system="BE TERSE")
    call = msgs.calls[0]
    assert call["system"] == "BE TERSE"
    assert all(m["content"] != "BE TERSE" for m in call["messages"])


def test_empty_system_is_sent_as_none_not_empty_string(provider):
    msgs = _wire(provider, _FakeMessages(_response("ok")))
    provider.complete([{"role": "user", "content": "q"}], system="")
    assert msgs.calls[0]["system"] is None


def test_embedded_system_turns_are_lifted_out_of_the_messages(provider):
    msgs = _wire(provider, _FakeMessages(_response("ok")))
    provider.complete(
        [{"role": "system", "content": "EMBEDDED"}, {"role": "user", "content": "q"}],
        system="OUTER",
    )
    call = msgs.calls[0]
    assert "OUTER" in call["system"] and "EMBEDDED" in call["system"]
    assert all(m["role"] != "system" for m in call["messages"])


def test_consecutive_same_role_turns_are_merged(provider):
    msgs = _wire(provider, _FakeMessages(_response("ok")))
    provider.complete(
        [
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
            {"role": "assistant", "content": "three"},
            {"role": "assistant", "content": "four"},
        ],
        system="",
    )
    sent = msgs.calls[0]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant"]
    assert "one" in sent[0]["content"] and "two" in sent[0]["content"]


def test_transcript_opens_with_a_user_turn(provider):
    msgs = _wire(provider, _FakeMessages(_response("ok")))
    provider.complete(
        [{"role": "assistant", "content": "orphan"}, {"role": "user", "content": "q"}],
        system="",
    )
    assert msgs.calls[0]["messages"][0]["role"] == "user"


def test_max_tokens_is_always_supplied(provider):
    """The vendor rejects the request outright without it."""
    msgs = _wire(provider, _FakeMessages(_response("ok")))
    provider.complete([{"role": "user", "content": "q"}], system="")
    assert msgs.calls[0]["max_tokens"] == provider.limits()["max_output"]


def test_model_is_passed_through(provider):
    msgs = _wire(provider, _FakeMessages(_response("ok")))
    provider.complete([{"role": "user", "content": "q"}], system="")
    assert msgs.calls[0]["model"] == provider.model


# --- response parsing --------------------------------------------------------


def test_text_blocks_are_concatenated(provider):
    _wire(
        provider,
        _FakeMessages(
            _response(
                "",
                blocks=[
                    TextBlock(text="part one ", type="text"),
                    TextBlock(text="part two", type="text"),
                ],
            )
        ),
    )
    text, _ = provider.complete([{"role": "user", "content": "q"}], system="")
    assert text == "part one part two"


def test_non_text_blocks_are_ignored(provider):
    """Responses can interleave tool-use and thinking blocks with text. Only
    text belongs in the transcript -- the rest would be stored as if the model
    had said it."""
    from anthropic.types import ToolUseBlock

    tool_block = ToolUseBlock(
        id="toolu_test", input={}, name="some_tool", type="tool_use"
    )
    _wire(
        provider,
        _FakeMessages(
            _response("", blocks=[TextBlock(text="kept", type="text"), tool_block])
        ),
    )
    text, _ = provider.complete([{"role": "user", "content": "q"}], system="")
    assert text == "kept"


def test_thinking_blocks_are_not_stored_as_assistant_text(provider):
    from anthropic.types import ThinkingBlock

    thinking = ThinkingBlock(
        thinking="internal reasoning", signature="sig", type="thinking"
    )
    _wire(
        provider,
        _FakeMessages(
            _response("", blocks=[thinking, TextBlock(text="visible", type="text")])
        ),
    )
    text, _ = provider.complete([{"role": "user", "content": "q"}], system="")
    assert text == "visible"
    assert "internal reasoning" not in text


def test_usage_maps_to_the_neutral_shape(provider):
    _wire(provider, _FakeMessages(_response("x", input_tokens=123, output_tokens=45)))
    _, usage = provider.complete([{"role": "user", "content": "q"}], system="")
    assert usage.prompt_tokens == 123
    assert usage.completion_tokens == 45
    assert usage.total_tokens == 168
    assert usage.exact is True


# --- failure modes -----------------------------------------------------------


def test_transport_errors_are_normalized(provider):
    _wire(provider, _FakeMessages(error=RuntimeError("overloaded_error")))
    with pytest.raises(ProviderError, match="overloaded_error"):
        provider.complete([{"role": "user", "content": "q"}], system="")


def test_no_user_turns_raises_before_any_network_call(provider):
    msgs = _wire(provider, _FakeMessages(_response("ok")))
    with pytest.raises(ProviderError, match="no user turns"):
        provider.complete([{"role": "assistant", "content": "only me"}], system="")
    assert msgs.calls == []


def test_missing_key_raises_provider_error_not_vendor_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    p = AnthropicProvider(api_key="")
    assert p.available() is False
    with pytest.raises(ProviderError, match="ANTHROPIC_API_KEY"):
        p.complete([{"role": "user", "content": "q"}], system="")


def test_empty_string_key_is_not_silently_replaced_by_the_environment(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "env-key-should-not-be-used")
    assert AnthropicProvider(api_key="").available() is False
    assert AnthropicProvider(api_key=None)._api_key == "env-key-should-not-be-used"


# --- token counting ----------------------------------------------------------


def test_count_tokens_uses_the_endpoint_when_configured(provider):
    _wire(provider, _FakeMessages(_response("ok")))
    count, exact = provider.count_tokens("some text")
    assert count == 77 and exact is True


def test_count_tokens_falls_back_to_an_estimate_on_failure(provider):
    class Broken(_FakeMessages):
        def count_tokens(self, **_):
            raise RuntimeError("rate_limit_error")

    _wire(provider, Broken())
    count, exact = provider.count_tokens("some text to measure")
    assert count > 0 and exact is False


def test_limits_are_declared():
    limits = AnthropicProvider(api_key="x").limits()
    assert limits["context_window"] > limits["max_output"] > 0
