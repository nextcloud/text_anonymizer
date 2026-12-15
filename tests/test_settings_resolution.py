# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""How a task and a file action get their detection settings: the environment layer, the admin values on top."""

import asyncio
import logging
import threading
from types import SimpleNamespace

import pytest
from presidio_analyzer import RecognizerResult

import anonymizer
import config
import main
from config import (
    ADMIN_CONFIG_KEYS,
    ENV_ALLOW_PATTERNS,
    ENV_IGNORED_ENTITY_TYPES,
    ENV_SCORE_THRESHOLD,
    Settings,
    filter_results,
)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """A clean environment layer per test: no TEXT_ANONYMIZER_* variable."""
    for key in ADMIN_CONFIG_KEYS:
        monkeypatch.delenv(key, raising=False)


def make_nc(values=None, error=None):
    """A Nextcloud client whose ``appconfig_ex.get_values`` answers ``values`` ({key: value}) or raises ``error``.

    The sync and the async variants share one counter of the calls, so a test can tell whether the server was
    asked.
    """
    calls = []
    values = dict(values or {})

    def answer():
        calls.append(1)
        if error is not None:
            raise error
        return [SimpleNamespace(key=key, value=value) for key, value in values.items()]

    async def answer_async():
        return answer()

    async_appconfig = SimpleNamespace(get_values=lambda keys: answer_async())
    return SimpleNamespace(
        calls=calls,
        appconfig_ex=SimpleNamespace(get_values=lambda keys: answer()),
        async_appconfig_ex=async_appconfig,
    )


def resolve_task(nc):
    return asyncio.run(main._resolve_task_settings(SimpleNamespace(appconfig_ex=nc.async_appconfig_ex)))


def resolve_action(nc):
    return main._resolve_action_settings(SimpleNamespace(appconfig_ex=nc.appconfig_ex))


def test_an_invalid_threshold_in_the_environment_keeps_the_other_environment_settings(monkeypatch):
    """One bad value hides none of the other environment settings: the allow-list next to it stays."""
    monkeypatch.setenv(ENV_SCORE_THRESHOLD, "0,5")
    monkeypatch.setenv(ENV_ALLOW_PATTERNS, "Jane Doe")
    for resolved in (resolve_task(make_nc()), resolve_action(make_nc())):
        assert resolved.score_threshold is None
        assert resolved.allow_patterns == ("Jane Doe",)

    text = "Jane Doe lives at 10 Downing Street."
    results = [RecognizerResult("PERSON", 0, 8, 0.85), RecognizerResult("LOCATION", 18, 36, 0.85)]
    assert filter_results(results, text, Settings(allow_patterns=("Jane Doe",))) == [results[1]]


def test_a_warning_about_the_environment_is_logged_once_not_on_every_task(monkeypatch, caplog):
    monkeypatch.setenv(ENV_SCORE_THRESHOLD, "0,5")
    monkeypatch.setenv(ENV_ALLOW_PATTERNS, "Jane Doe")
    calls = []
    real_from_env = Settings.from_env.__func__

    def counting_from_env(cls, env=None):
        calls.append(1)
        return real_from_env(cls, env)

    monkeypatch.setattr(Settings, "from_env", classmethod(counting_from_env))
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        nc = make_nc()
        for _ in range(3):
            resolve_task(nc)
            resolve_action(nc)
    assert len(calls) == 1
    assert caplog.text.count(ENV_SCORE_THRESHOLD) == 1
    assert len(nc.calls) == 6  # the admin values are still read for every task and every file action


@pytest.mark.parametrize("resolve", [resolve_task, resolve_action], ids=["task", "action"])
def test_admin_values_are_layered_over_the_environment(resolve, monkeypatch):
    monkeypatch.setenv(ENV_ALLOW_PATTERNS, "Env Corp")
    monkeypatch.setenv(ENV_SCORE_THRESHOLD, "0.7")
    nc = make_nc({ENV_SCORE_THRESHOLD: "0.3", ENV_ALLOW_PATTERNS: "Admin Corp", ENV_IGNORED_ENTITY_TYPES: "URL"})
    assert resolve(nc) == Settings(
        score_threshold=0.3, ignored_entity_types=frozenset({"URL"}), allow_patterns=("Admin Corp",)
    )
    assert len(nc.calls) == 1


@pytest.mark.parametrize("resolve", [resolve_task, resolve_action], ids=["task", "action"])
def test_a_failed_read_keeps_the_environment_values_with_a_warning(resolve, monkeypatch, caplog):
    monkeypatch.setenv(ENV_SCORE_THRESHOLD, "0.7")
    nc = make_nc(error=RuntimeError("server unreachable"))
    with caplog.at_level(logging.WARNING, logger="main"):
        assert resolve(nc) == Settings(score_threshold=0.7)
    assert "Admin detection settings could not be read, environment values stay in force: server unreachable" in caplog.text


@pytest.mark.parametrize("resolve", [resolve_task, resolve_action], ids=["task", "action"])
def test_nothing_set_anywhere_resolves_to_the_built_in_defaults_which_filter_nothing(resolve):
    """The resolvers say what is in force and nothing more: the built-in defaults are what nothing set comes to,
    and the pipeline alone decides that they leave the detections untouched."""
    assert resolve(make_nc()) == Settings()
    text = "Anna Meyer works in Berlin."
    results = [RecognizerResult("PERSON", 0, 10, 0.85), RecognizerResult("LOCATION", 20, 26, 0.85)]
    assert anonymizer._apply_settings(results, text, resolve(make_nc())) == results


@pytest.mark.parametrize("resolve", [resolve_task, resolve_action], ids=["task", "action"])
def test_the_task_and_the_file_action_share_one_layering(resolve, monkeypatch):
    """The two resolvers differ by the await of the read only: the layering is one function."""
    seen = []
    layer = main._resolve_settings
    monkeypatch.setattr(main, "_resolve_settings", lambda records: seen.append([r.value for r in records]) or layer(records))
    assert resolve(make_nc({ENV_SCORE_THRESHOLD: "0.3"})) == Settings(score_threshold=0.3)
    assert seen == [["0.3"]]


def test_an_admin_allow_list_of_which_every_pattern_is_refused_keeps_the_environment_allow_list(monkeypatch, caplog):
    """The environment's allow-list stays in force when every admin pattern is refused.

    The environment lists a name and the administrator saves a pattern that is refused: for a task
    as for a file action the name is not redacted, and one warning names the key after the one that
    says why the pattern was refused.
    """
    monkeypatch.setenv(ENV_ALLOW_PATTERNS, "Nextcloud GmbH")
    expected = Settings(allow_patterns=("Nextcloud GmbH",))
    nc = make_nc({ENV_ALLOW_PATTERNS: "([unclosed"})
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        assert resolve_task(nc) == expected
        assert resolve_action(nc) == expected
    assert "Ignoring invalid allow-list pattern '([unclosed'" in caplog.text
    assert f"Ignoring admin value for {ENV_ALLOW_PATTERNS}" in caplog.text
    text = "Jane Doe met Nextcloud GmbH."
    results = [RecognizerResult("PERSON", 0, 8, 0.85), RecognizerResult("ORGANIZATION", 13, 27, 0.85)]
    assert filter_results(results, text, expected) == [results[0]]


@pytest.mark.parametrize("value", [",", " , ,"])
def test_only_commas_as_admin_ignored_types_keep_the_environment_ignored_types(monkeypatch, caplog, value):
    monkeypatch.setenv(ENV_IGNORED_ENTITY_TYPES, "URL,DATE_TIME")
    expected = Settings(ignored_entity_types=frozenset({"URL", "DATE_TIME"}))
    nc = make_nc({ENV_IGNORED_ENTITY_TYPES: value})
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        assert resolve_task(nc) == expected
        assert resolve_action(nc) == expected
    assert f"Ignoring admin value for {ENV_IGNORED_ENTITY_TYPES}: {value.strip()!r}" in caplog.text


def test_an_admin_allow_list_with_some_valid_patterns_replaces_the_environment_list_with_those(monkeypatch):
    """A value with some valid entries replaces the environment's list as a whole.

    The environment's list gives way to the valid entries alone; nothing is merged from it.
    """
    monkeypatch.setenv(ENV_ALLOW_PATTERNS, "Env Corp")
    nc = make_nc({ENV_ALLOW_PATTERNS: "Admin Corp\n([unclosed"})
    assert resolve_task(nc) == Settings(allow_patterns=("Admin Corp",))
    assert resolve_action(make_nc({ENV_IGNORED_ENTITY_TYPES: "url", ENV_ALLOW_PATTERNS: "Env Corp|Admin Corp"})) == (
        Settings(ignored_entity_types=frozenset({"URL"}), allow_patterns=("Env Corp|Admin Corp",))
    )


def test_a_blank_admin_value_keeps_the_environment_value_without_a_warning(monkeypatch, caplog):
    """Blank is not set: the environment value stays for all three settings and nothing is logged."""
    monkeypatch.setenv(ENV_SCORE_THRESHOLD, "0.7")
    monkeypatch.setenv(ENV_IGNORED_ENTITY_TYPES, "URL")
    monkeypatch.setenv(ENV_ALLOW_PATTERNS, "Env Corp")
    expected = Settings(score_threshold=0.7, ignored_entity_types=frozenset({"URL"}), allow_patterns=("Env Corp",))
    nc = make_nc({ENV_SCORE_THRESHOLD: "   ", ENV_IGNORED_ENTITY_TYPES: " ", ENV_ALLOW_PATTERNS: "\t"})
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        assert resolve_task(nc) == expected
        assert resolve_action(nc) == expected
    assert caplog.text == ""


def test_the_settings_of_a_task_are_layered_off_the_event_loop(monkeypatch):
    """Compiling and trying a new admin pattern can take time, and the engine holds the GIL while it matches.

    So the layering of a task runs in a worker thread, not on the event loop that answers heartbeats and Files
    actions; a Files action runs in a thread of its own already.
    """
    threads = []
    layer = main._resolve_settings
    monkeypatch.setattr(
        main, "_resolve_settings", lambda records: (threads.append(threading.current_thread().name), layer(records))[1]
    )
    nc = make_nc({ENV_SCORE_THRESHOLD: "0.3"})
    assert resolve_task(nc) == Settings(score_threshold=0.3)
    assert len(threads) == 1 and threads[0] != threading.main_thread().name
    assert resolve_action(nc) == Settings(score_threshold=0.3)
    assert len(threads) == 2 and threads[1] == threading.main_thread().name


def test_the_caches_start_empty_whatever_ran_before():
    """The fixture of conftest.py forgets the environment settings and the parsed admin values before every test.

    A test that sets an environment variable or saves an admin value in one test leaves nothing for the next one.
    """
    assert main._env_settings.cache_info().currsize == 0
    caches = (
        config._compile_allow_pattern,
        config._admin_threshold,
        config._admin_ignored_types,
        config._admin_allow_patterns,
    )
    for cached in caches:
        assert cached.cache_info().currsize == 0, cached.__name__
    assert main._env_settings().allow_patterns == () and main._env_settings.cache_info().currsize == 1
    assert config._admin_allow_patterns("Berlin") == ("Berlin",)
    assert config._admin_allow_patterns.cache_info().currsize == 1
