# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Admin configuration tests.

Precedence (default < env < appconfig), parsing fail-soft behavior, the result filter
semantics and the declarative settings form.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from presidio_analyzer import RecognizerResult

import anonymizer
import batch
from config import (
    ADMIN_CONFIG_KEYS,
    DEFAULT_SCORE_THRESHOLD,
    ENV_SCORE_THRESHOLD,
    Settings,
    apply_admin_config,
    filter_results,
)

#: One value per knob per precedence level; the admin value beats env, env beats default.
ENV_LEVEL = {
    ENV_SCORE_THRESHOLD: "0.7",
}
ADMIN_LEVEL = {
    ENV_SCORE_THRESHOLD: "0.3",
}


def test_admin_config_keys_are_the_environment_variable_names() -> None:
    assert ADMIN_CONFIG_KEYS == (
        "TEXT_ANONYMIZER_SCORE_THRESHOLD",
    )


def test_precedence_admin_beats_env_beats_default_per_knob() -> None:
    from_env = Settings.from_env(ENV_LEVEL)
    assert from_env.score_threshold == 0.7
    layered = apply_admin_config(from_env, ADMIN_LEVEL)
    assert layered.score_threshold == 0.3


def test_defaults_apply_without_env_or_admin() -> None:
    settings = Settings.from_env({})
    assert settings == Settings()
    assert settings.score_threshold is None


def test_no_score_threshold_until_the_threshold_itself_is_set() -> None:
    """Only a threshold saved by the admin or set in the environment filters by score.

    Saving an unrelated knob must not silently start dropping low-score detections.
    """
    assert Settings.from_env({}).score_threshold is None
    assert Settings.from_env({ENV_SCORE_THRESHOLD: "0.7"}).score_threshold == 0.7


def test_unset_or_empty_admin_key_keeps_the_env_value() -> None:
    base = Settings.from_env({ENV_SCORE_THRESHOLD: "0.7"})
    assert apply_admin_config(base, {}).score_threshold == 0.7
    assert apply_admin_config(base, {ENV_SCORE_THRESHOLD: ""}).score_threshold == 0.7
    assert apply_admin_config(base, {ENV_SCORE_THRESHOLD: "   "}).score_threshold == 0.7


@pytest.mark.parametrize("bad", ["0,5", "abc", "1.5", "-0.1", "nan", "inf"])
def test_invalid_env_threshold_fails_soft_and_keeps_the_other_settings(caplog, bad: str) -> None:
    """One bad value in the environment hides none of the others: the threshold stays unset and filters nothing."""
    env = {ENV_SCORE_THRESHOLD: bad}
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        settings = Settings.from_env(env)
    assert settings == Settings()
    assert ENV_SCORE_THRESHOLD in caplog.text


@pytest.mark.parametrize("bad", ["abc", "1.5", "-0.1", "nan", "inf"])
def test_invalid_admin_threshold_fails_soft_to_the_lower_level(caplog, bad: str) -> None:
    base = Settings.from_env({ENV_SCORE_THRESHOLD: "0.7"})
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        layered = apply_admin_config(base, {ENV_SCORE_THRESHOLD: bad})
    assert layered.score_threshold == 0.7
    assert ENV_SCORE_THRESHOLD in caplog.text


def _result(entity_type: str, start: int, end: int, score: float) -> RecognizerResult:
    return RecognizerResult(entity_type=entity_type, start=start, end=end, score=score)


def test_filter_results_applies_the_confidence_threshold() -> None:
    results = [
        _result("PERSON", 0, 4, 0.85),
        _result("PHONE_NUMBER", 10, 22, 0.40),
        _result("URL", 30, 48, 0.50),
    ]
    kept = filter_results(results, "some text", Settings(score_threshold=0.5))
    assert [r.entity_type for r in kept] == ["PERSON", "URL"]
    # the boundary itself is kept: "minimum score" semantics, like Presidio's score_threshold
    assert filter_results(results, "some text", Settings(score_threshold=0.85))[0].score == 0.85


def test_filter_results_preserves_order_and_input() -> None:
    results = [_result("PERSON", 0, 4, 0.9), _result("URL", 5, 9, 0.2)]
    kept = filter_results(results, "text", Settings(score_threshold=0.5))
    assert kept == [results[0]]
    assert len(results) == 2  # the input list is not mutated


# --- declarative admin form (the AppAPI admin surface) -----------------------


def _form():
    from main import admin_settings_form

    return admin_settings_form()


def test_admin_form_fields_are_the_appconfig_keys_with_builtin_defaults() -> None:
    form = _form()
    assert form.id == "detection_settings"
    assert form.section_type == "admin"
    assert form.section_id == "declarative_settings"
    assert [f.id for f in form.fields] == list(ADMIN_CONFIG_KEYS)
    assert [f.default for f in form.fields] == [DEFAULT_SCORE_THRESHOLD]


def test_admin_form_threshold_field_is_a_number() -> None:
    from nc_py_api.ex_app.ui.settings import SettingsFieldType

    threshold_field = next(f for f in _form().fields if f.id == ENV_SCORE_THRESHOLD)
    assert threshold_field.type == SettingsFieldType.NUMBER


def test_admin_form_id_survives_the_settings_ui_prefix_strip() -> None:
    """The settings UI submits form.id with the app prefix stripped.

    An id containing the prefix would make every real-UI save address an unregistered
    form (silently dropped).
    """
    assert "text_anonymizer_" not in _form().id


def test_enabled_handler_registers_the_admin_form() -> None:
    from main import ADMIN_SETTINGS_FORM_ID, APP_ENABLED, enabled_handler

    class _FakeTaskProcessing:
        def __init__(self) -> None:
            self.unregistered: list[str] = []

        def register(self, provider, task_type) -> None:
            pass

        def unregister(self, provider_id: str) -> None:
            self.unregistered.append(provider_id)

    class _FakeFilesMenu:
        def register_ex(self, *args, **kwargs) -> None:
            pass

        def unregister(self, name: str) -> None:
            pass

    class _FakeSettingsUI:
        def __init__(self) -> None:
            self.forms: list[object] = []

        def register_form(self, form) -> None:
            self.forms.append(form)

    settings_ui = _FakeSettingsUI()
    nc = SimpleNamespace(
        providers=SimpleNamespace(task_processing=_FakeTaskProcessing()),
        ui=SimpleNamespace(
            files_dropdown_menu=_FakeFilesMenu(),
            settings=settings_ui,
        ),
    )
    try:
        assert enabled_handler(True, nc) == ""
        assert [form.id for form in settings_ui.forms] == [ADMIN_SETTINGS_FORM_ID]
        assert enabled_handler(False, nc) == ""
        assert len(settings_ui.forms) == 1  # disablement keeps the form registered
    finally:
        APP_ENABLED.clear()


@pytest.mark.parametrize(("task_type", "function"), [("detect_pii", "detect_pii"), ("redact_pii", "redact_text")])
def test_task_handlers_pass_the_settings_on(monkeypatch, task_type: str, function: str) -> None:
    """The settings a task resolved reach ``detect_pii`` and ``redact_text`` through the task handlers."""
    import main

    settings = Settings(score_threshold=0.7)
    detect = MagicMock(return_value="done")
    monkeypatch.setattr(main, function, detect)

    assert main.TASK_HANDLERS[f"text_anonymizer:{task_type}"]({"input": "Alice met Bob."}, settings=settings) == {
        "output": "done"
    }
    detect.assert_called_once_with("Alice met Bob.", language="en", on_progress=None, settings=settings)


def test_info_xml_declares_the_environment_fallbacks() -> None:
    """AppAPI only passes declared variable names into the container.

    Every env knob must therefore be declared, and the display names must match the
    admin form field titles.
    """
    tree = ET.parse(Path(__file__).resolve().parents[1] / "appinfo" / "info.xml")
    variables = tree.getroot().find("external-app").find("environment-variables")
    declared = {v.findtext("name"): v.findtext("display-name") for v in variables.findall("variable")}
    assert set(ADMIN_CONFIG_KEYS) <= set(declared)
    by_id = {f.id: f.title for f in _form().fields}
    for key in ADMIN_CONFIG_KEYS:
        assert declared[key] == by_id[key], key


def test_info_xml_declares_no_variable_the_code_does_not_read() -> None:
    """Every declared variable must be a knob the pipeline resolves; extras are dead UI."""
    tree = ET.parse(Path(__file__).resolve().parents[1] / "appinfo" / "info.xml")
    variables = tree.getroot().find("external-app").find("environment-variables")
    declared = {v.findtext("name") for v in variables.findall("variable")}
    # The engine choice and the size limit are read by the code too, so they are no dead UI either.
    assert declared == set(ADMIN_CONFIG_KEYS) | {anonymizer.ENGINE_ENV_VAR, batch.MAX_FILE_BYTES_ENV}


def test_readme_documents_every_admin_setting() -> None:
    """The README configuration list stays in sync with the settings the form exposes."""
    readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    for key in ADMIN_CONFIG_KEYS:
        assert key in readme, key
