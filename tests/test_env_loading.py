"""`.env` loading.

Small surface, disproportionate consequences: if this silently does nothing, a
correctly-configured key looks exactly like a missing one -- every adapter
reports itself unavailable and the UI greys out a provider that was set up
properly.
"""

from __future__ import annotations

import os

import pytest

from relay import load_env


@pytest.fixture()
def clean_env():
    """Snapshot and restore, so a test cannot leak a key into the process."""
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)


def _write(tmp_path, text: str):
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def test_missing_file_is_not_an_error(tmp_path, clean_env):
    assert load_env(tmp_path / "nope.env") == {}


def test_simple_pair_is_loaded(tmp_path, clean_env):
    loaded = load_env(_write(tmp_path, "RELAY_TEST_KEY=abc123"))
    assert loaded == {"RELAY_TEST_KEY": "abc123"}
    assert os.environ["RELAY_TEST_KEY"] == "abc123"


@pytest.mark.parametrize(
    "line,expected",
    [
        pytest.param("K=plain", "plain", id="bare"),
        pytest.param('K="double quoted"', "double quoted", id="double-quotes"),
        pytest.param("K='single quoted'", "single quoted", id="single-quotes"),
        pytest.param("K=  spaced  ", "spaced", id="surrounding-space"),
        pytest.param("export K=exported", "exported", id="export-prefix"),
        pytest.param("  K=indented", "indented", id="indented-line"),
        pytest.param("K=with=equals=inside", "with=equals=inside", id="equals-in-value"),
        pytest.param("K=", "", id="empty-value"),
        pytest.param("K=AIza-Fake_Key.123", "AIza-Fake_Key.123", id="keyish-charset"),
        pytest.param('K="unbalanced', '"unbalanced', id="unbalanced-quote-kept"),
    ],
)
def test_value_parsing(tmp_path, clean_env, line, expected):
    load_env(_write(tmp_path, line))
    assert os.environ["K"] == expected


@pytest.mark.parametrize(
    "line",
    ["# comment", "", "   ", "no_equals_sign_here", "#K=commented"],
)
def test_non_assignments_are_skipped(tmp_path, clean_env, line):
    loaded = load_env(_write(tmp_path, line))
    assert loaded == {}


def test_export_prefix_does_not_eat_key_characters(tmp_path, clean_env):
    """`lstrip("export ")` strips a character set, not a prefix, so it would
    chew the leading letters off keys like OPENAI_ or TOP_. removeprefix does not."""
    load_env(_write(tmp_path, "OPENAI_TEST=v1\nexport TOP_TEST=v2\nREPO_TEST=v3"))
    assert os.environ["OPENAI_TEST"] == "v1"
    assert os.environ["TOP_TEST"] == "v2"
    assert os.environ["REPO_TEST"] == "v3"


def test_real_environment_wins_by_default(tmp_path, clean_env):
    """An exported key should beat a stale line in a file you forgot about."""
    os.environ["RELAY_CONFLICT"] = "from-shell"
    load_env(_write(tmp_path, "RELAY_CONFLICT=from-file"))
    assert os.environ["RELAY_CONFLICT"] == "from-shell"


def test_override_flag_lets_the_file_win(tmp_path, clean_env):
    os.environ["RELAY_CONFLICT"] = "from-shell"
    load_env(_write(tmp_path, "RELAY_CONFLICT=from-file"), override=True)
    assert os.environ["RELAY_CONFLICT"] == "from-file"


def test_multiple_pairs_and_blank_lines(tmp_path, clean_env):
    loaded = load_env(
        _write(tmp_path, "A=1\n\n# note\nB=2\n\nexport C=3\n")
    )
    assert loaded == {"A": "1", "B": "2", "C": "3"}


def test_adapters_see_keys_loaded_from_file(tmp_path, clean_env):
    """The end-to-end point of this module: a key in a file makes an adapter
    report itself available."""
    from relay.providers.google_p import GoogleProvider

    os.environ.pop("GOOGLE_API_KEY", None)
    assert GoogleProvider().available() is False

    load_env(_write(tmp_path, "GOOGLE_API_KEY=fake-key-for-test"), override=True)
    provider = GoogleProvider()
    assert provider._api_key == "fake-key-for-test"


def test_loader_tolerates_binary_junk(tmp_path, clean_env):
    path = tmp_path / ".env"
    path.write_bytes(b"GOOD=1\n\xff\xfe garbage \x00\nALSO_GOOD=2\n")
    loaded = load_env(path)
    assert loaded.get("GOOD") == "1"
    assert loaded.get("ALSO_GOOD") == "2"
