"""Google adapter checked against the real SDK's own types, without network.

The response objects here are constructed from `google.genai.types`, not from
hand-rolled stubs, so if the SDK renames a field or changes a shape these tests
fail on the next `pip install -U` rather than at the first live call. Only the
transport is replaced.

Skipped entirely when google-genai is not installed, so the suite still runs on
a machine that only wants the offline adapter.
"""

from __future__ import annotations

import pytest

types = pytest.importorskip("google.genai.types", reason="google-genai not installed")

from relay.providers import ProviderError  # noqa: E402
from relay.providers.google_p import GoogleProvider  # noqa: E402


def _response(text: str | None, *, prompt=10, candidates=20, thoughts=0, finish="STOP"):
    parts = [types.Part(text=text)] if text is not None else []
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(
                content=types.Content(role="model", parts=parts),
                finish_reason=finish,
            )
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt,
            candidates_token_count=candidates,
            thoughts_token_count=thoughts,
        ),
    )


class _FakeModels:
    def __init__(self, response=None, error=None):
        self.response, self.error = response, error
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error:
            raise self.error
        return self.response

    def count_tokens(self, *, model, contents):
        self.calls.append({"count": contents})
        return types.CountTokensResponse(total_tokens=42)


class _FakeClient:
    def __init__(self, models):
        self.models = models


@pytest.fixture()
def provider():
    p = GoogleProvider(api_key="test-key-not-real")
    return p


def _wire(provider, models):
    provider._client = _FakeClient(models)
    return models


# --- request shaping ---------------------------------------------------------


def test_assistant_role_is_renamed_to_model(provider):
    models = _wire(provider, _FakeModels(_response("ok")))
    provider.complete(
        [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ],
        system="ctx",
    )
    roles = [c["role"] for c in models.calls[0]["contents"]]
    assert roles == ["user", "model", "user"], "the vendor has no 'assistant' role"


def test_content_is_wrapped_in_parts(provider):
    models = _wire(provider, _FakeModels(_response("ok")))
    provider.complete([{"role": "user", "content": "hello"}], system="")
    contents = models.calls[0]["contents"]
    assert contents == [{"role": "user", "parts": [{"text": "hello"}]}]


def test_system_prompt_goes_to_system_instruction_not_the_turns(provider):
    models = _wire(provider, _FakeModels(_response("ok")))
    provider.complete([{"role": "user", "content": "q"}], system="BE TERSE")
    call = models.calls[0]
    assert call["config"].system_instruction == "BE TERSE"
    assert all("BE TERSE" not in str(c) for c in call["contents"])


def test_embedded_system_turns_are_lifted_into_system_instruction(provider):
    models = _wire(provider, _FakeModels(_response("ok")))
    provider.complete(
        [{"role": "system", "content": "EMBEDDED"}, {"role": "user", "content": "q"}],
        system="OUTER",
    )
    call = models.calls[0]
    assert "OUTER" in call["config"].system_instruction
    assert "EMBEDDED" in call["config"].system_instruction
    assert len(call["contents"]) == 1


def test_consecutive_user_turns_are_merged(provider):
    models = _wire(provider, _FakeModels(_response("ok")))
    provider.complete(
        [{"role": "user", "content": "one"}, {"role": "user", "content": "two"}],
        system="",
    )
    contents = models.calls[0]["contents"]
    assert len(contents) == 1
    assert "one" in contents[0]["parts"][0]["text"]
    assert "two" in contents[0]["parts"][0]["text"]


def test_leading_assistant_turn_is_dropped(provider):
    models = _wire(provider, _FakeModels(_response("ok")))
    provider.complete(
        [{"role": "assistant", "content": "orphan"}, {"role": "user", "content": "q"}],
        system="",
    )
    assert models.calls[0]["contents"][0]["role"] == "user"


def test_max_output_tokens_is_set(provider):
    models = _wire(provider, _FakeModels(_response("ok")))
    provider.complete([{"role": "user", "content": "q"}], system="")
    assert models.calls[0]["config"].max_output_tokens == provider.limits()["max_output"]


# --- response parsing --------------------------------------------------------


def test_text_is_extracted(provider):
    _wire(provider, _FakeModels(_response("the answer")))
    text, _ = provider.complete([{"role": "user", "content": "q"}], system="")
    assert text == "the answer"


def test_usage_is_reported_as_exact(provider):
    _wire(provider, _FakeModels(_response("x", prompt=11, candidates=22)))
    _, usage = provider.complete([{"role": "user", "content": "q"}], system="")
    assert usage.prompt_tokens == 11
    assert usage.exact is True


def test_thinking_tokens_are_counted_as_completion(provider):
    """2.5-series models bill reasoning separately. Counting only the visible
    answer understates usage, and usage is the denominator in the Slice 3 chart."""
    _wire(provider, _FakeModels(_response("short", candidates=20, thoughts=500)))
    _, usage = provider.complete([{"role": "user", "content": "q"}], system="")
    assert usage.completion_tokens == 520


def test_total_tokens_adds_up(provider):
    _wire(provider, _FakeModels(_response("x", prompt=100, candidates=50, thoughts=25)))
    _, usage = provider.complete([{"role": "user", "content": "q"}], system="")
    assert usage.total_tokens == 175


# --- failure modes -----------------------------------------------------------


@pytest.mark.parametrize(
    "finish", ["MAX_TOKENS", "SAFETY", "RECITATION", "OTHER"]
)
def test_empty_candidate_raises_provider_error_naming_the_reason(provider, finish):
    """A safety block or a token-exhausted thinking budget must not surface as
    an opaque AttributeError three frames up."""
    _wire(provider, _FakeModels(_response(None, finish=finish)))
    with pytest.raises(ProviderError) as exc:
        provider.complete([{"role": "user", "content": "q"}], system="")
    assert finish in str(exc.value)


def test_transport_errors_are_normalized(provider):
    _wire(provider, _FakeModels(error=RuntimeError("connection reset")))
    with pytest.raises(ProviderError, match="connection reset"):
        provider.complete([{"role": "user", "content": "q"}], system="")


def test_no_user_turns_raises_before_any_network_call(provider):
    models = _wire(provider, _FakeModels(_response("ok")))
    with pytest.raises(ProviderError, match="no user turns"):
        provider.complete([{"role": "assistant", "content": "only me"}], system="")
    assert models.calls == [], "adapter called the API with nothing to send"


def test_missing_key_raises_provider_error_not_vendor_error(monkeypatch):
    """Explicit empty key, and the environment cleared, so this test means the
    same thing on a machine that has a key configured."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    p = GoogleProvider(api_key="")
    assert p.available() is False
    with pytest.raises(ProviderError, match="GOOGLE_API_KEY"):
        p.complete([{"role": "user", "content": "q"}], system="")


def test_empty_string_key_is_not_silently_replaced_by_the_environment(monkeypatch):
    """`api_key=""` must mean "no key", not "fall back to the environment".
    The old `api_key or os.environ.get(...)` collapsed the two."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "env-key-should-not-be-used")
    assert GoogleProvider(api_key="").available() is False
    assert GoogleProvider(api_key=None)._api_key == "env-key-should-not-be-used"
    assert GoogleProvider()._api_key == "env-key-should-not-be-used"


@pytest.mark.parametrize("var", ["GOOGLE_API_KEY", "GEMINI_API_KEY"])
def test_either_env_var_name_configures_the_adapter(monkeypatch, var):
    """The vendor's docs use both names. Accepting only one means a user who
    followed the other set of instructions sees the provider greyed out with a
    working key already in their environment."""
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(var, "a-key")
    assert GoogleProvider().available() is True
    assert GoogleProvider()._api_key == "a-key"


def test_google_api_key_wins_when_both_are_set(monkeypatch):
    """Matches the SDK's own precedence, so the adapter and the vendor library
    never disagree about which credential is in play."""
    monkeypatch.setenv("GOOGLE_API_KEY", "primary")
    monkeypatch.setenv("GEMINI_API_KEY", "secondary")
    assert GoogleProvider()._api_key == "primary"


def test_no_key_in_either_variable_is_unconfigured(monkeypatch):
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert GoogleProvider().available() is False


# --- token counting ----------------------------------------------------------


def test_count_tokens_uses_the_endpoint_and_reports_exact(provider):
    _wire(provider, _FakeModels(_response("ok")))
    count, exact = provider.count_tokens("some text")
    assert count == 42 and exact is True


def test_count_tokens_falls_back_to_an_estimate_on_failure(provider):
    class Broken(_FakeModels):
        def count_tokens(self, **_):
            raise RuntimeError("quota exceeded")

    _wire(provider, Broken())
    count, exact = provider.count_tokens("some text to measure")
    assert count > 0 and exact is False, "a counting failure must not fail the turn"


def test_limits_are_declared():
    limits = GoogleProvider(api_key="x").limits()
    assert limits["context_window"] > limits["max_output"] > 0
