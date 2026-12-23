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
import regex
from presidio_analyzer import RecognizerResult

import anonymizer
import batch
import config
from config import (
    ADMIN_CONFIG_KEYS,
    DEFAULT_SCORE_THRESHOLD,
    ENV_ALLOW_PATTERNS,
    ENV_IGNORED_ENTITY_TYPES,
    ENV_SCORE_THRESHOLD,
    Settings,
    apply_admin_config,
    filter_results,
    parse_allow_patterns,
    parse_ignored_entity_types,
)
from nc_py_api import NextcloudException
from nc_py_api.ex_app.ui.settings import SettingsFieldType

#: One value per knob per precedence level; the admin value beats env, env beats default.
ENV_LEVEL = {
    ENV_SCORE_THRESHOLD: "0.7",
    ENV_IGNORED_ENTITY_TYPES: "url, DATE_TIME",
    ENV_ALLOW_PATTERNS: "Env Corp",
}
ADMIN_LEVEL = {
    ENV_SCORE_THRESHOLD: "0.3",
    ENV_IGNORED_ENTITY_TYPES: "URL",
    ENV_ALLOW_PATTERNS: "Admin Corp",
}


def test_admin_config_keys_are_the_environment_variable_names() -> None:
    assert ADMIN_CONFIG_KEYS == (
        "TEXT_ANONYMIZER_SCORE_THRESHOLD",
        "TEXT_ANONYMIZER_IGNORED_ENTITY_TYPES",
        "TEXT_ANONYMIZER_ALLOW_PATTERNS",
    )


def test_precedence_admin_beats_env_beats_default_per_knob() -> None:
    from_env = Settings.from_env(ENV_LEVEL)
    assert from_env.score_threshold == 0.7
    assert from_env.ignored_entity_types == frozenset({"URL", "DATE_TIME"})
    assert from_env.allow_patterns == ("Env Corp",)
    layered = apply_admin_config(from_env, ADMIN_LEVEL)
    assert layered.score_threshold == 0.3
    assert layered.ignored_entity_types == frozenset({"URL"})
    assert layered.allow_patterns == ("Admin Corp",)


def test_defaults_apply_without_env_or_admin() -> None:
    settings = Settings.from_env({})
    assert settings == Settings()
    assert settings.score_threshold is None
    assert settings.ignored_entity_types == frozenset()
    assert settings.allow_patterns == ()


def test_no_score_threshold_until_the_threshold_itself_is_set() -> None:
    """Only a threshold saved by the admin or set in the environment filters by score.

    Saving an unrelated knob must not silently start dropping low-score detections.
    """
    results = [_result("PHONE_NUMBER", 0, 12, 0.40)]
    settings = Settings(allow_patterns=("ZZZ-never-matches",))
    assert filter_results(results, "a phone 555-0134", settings) == results
    settings = Settings(ignored_entity_types=frozenset({"URL"}))
    assert filter_results(results, "a phone 555-0134", settings) == results
    assert Settings.from_env({}).score_threshold is None
    assert Settings.from_env({ENV_SCORE_THRESHOLD: "0.7"}).score_threshold == 0.7


def test_unset_or_empty_admin_key_keeps_the_env_value() -> None:
    base = Settings.from_env(
        {ENV_SCORE_THRESHOLD: "0.7", ENV_IGNORED_ENTITY_TYPES: "URL", ENV_ALLOW_PATTERNS: "Env Corp"}
    )
    for empty in ("", "   "):
        values = {ENV_SCORE_THRESHOLD: empty, ENV_IGNORED_ENTITY_TYPES: empty, ENV_ALLOW_PATTERNS: empty}
        assert apply_admin_config(base, values) == base


def test_admin_form_says_that_an_invalid_value_keeps_the_environment_value() -> None:
    description = _form().description
    assert "keeps the environment value" in description
    assert "holds nothing valid" in description
    assert "removed by removing that variable" in description


@pytest.mark.parametrize("bad", ["0,5", "abc", "1.5", "-0.1", "nan", "inf"])
def test_invalid_env_threshold_fails_soft_and_keeps_the_other_settings(caplog, bad: str) -> None:
    """One bad value in the environment hides none of the others: the threshold stays unset and filters nothing."""
    env = {ENV_SCORE_THRESHOLD: bad, ENV_IGNORED_ENTITY_TYPES: "URL", ENV_ALLOW_PATTERNS: "Jane Doe"}
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        settings = Settings.from_env(env)
    assert settings == Settings(ignored_entity_types=frozenset({"URL"}), allow_patterns=("Jane Doe",))
    assert ENV_SCORE_THRESHOLD in caplog.text


@pytest.mark.parametrize("bad", ["abc", "1.5", "-0.1", "nan", "inf"])
def test_invalid_admin_threshold_fails_soft_to_the_lower_level(caplog, bad: str) -> None:
    base = Settings.from_env({ENV_SCORE_THRESHOLD: "0.7"})
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        layered = apply_admin_config(base, {ENV_SCORE_THRESHOLD: bad})
    assert layered.score_threshold == 0.7
    assert ENV_SCORE_THRESHOLD in caplog.text


def test_ignored_entity_types_are_normalized() -> None:
    assert parse_ignored_entity_types(" url ,  DATE_TIME ,") == frozenset({"URL", "DATE_TIME"})
    assert parse_ignored_entity_types("") == frozenset()
    assert parse_ignored_entity_types(" , ,") == frozenset()


def test_allow_patterns_drop_invalid_lines_with_a_warning(caplog) -> None:
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        patterns = parse_allow_patterns("Valid Corp\n([unclosed\n  \nAlso Valid\n")
    assert tuple(source for source, _ in patterns) == ("Valid Corp", "Also Valid")
    assert "([unclosed" in caplog.text


@pytest.mark.parametrize(
    "pattern",
    [
        "Nextcloud GmbH",
        "Berlin",
        "Nextcloud GmbH|Acme Corp",
        r"[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}",
        r"\+1 \(\d{3}\) \d{3}-\d{4}",
        r"example\.(com|org)",
        r"Apple Inc\.|Nextcloud GmbH",
    ],
)
def test_allow_patterns_accept_ordinary_patterns(pattern) -> None:
    assert tuple(parse_allow_patterns(pattern)) == ((pattern, parse_allow_patterns(pattern)[0][1]),)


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


def test_filter_results_removes_ignored_entity_types() -> None:
    text = "Visit https://example.com or write to jane@example.org."
    results = [
        _result("URL", text.index("https://example.com"), text.index("https://example.com") + 18, 0.8),
        _result("EMAIL_ADDRESS", text.index("jane@example.org"), text.index("jane@example.org") + 16, 0.9),
        _result("PERSON", text.index("jane@example.org"), text.index("jane@example.org") + 4, 0.85),
    ]
    settings = Settings(ignored_entity_types=frozenset({"URL"}))
    assert [r.entity_type for r in filter_results(results, text, settings)] == [
        "EMAIL_ADDRESS",
        "PERSON",
    ]


def test_filter_results_allow_list_prevents_redaction_of_matching_spans() -> None:
    text = "Nextcloud GmbH employs Anna Meyer in Berlin."

    def span(value: str) -> tuple[int, int]:
        start = text.index(value)
        return start, start + len(value)

    results = [
        _result("ORGANIZATION", *span("Nextcloud GmbH"), 0.85),
        _result("PERSON", *span("Anna Meyer"), 0.85),
        _result("LOCATION", *span("Berlin"), 0.85),
    ]
    settings = Settings(allow_patterns=(r"^Nextcloud GmbH$", "Berlin"))
    kept = filter_results(results, text, settings)
    # the company name (anchored pattern) and the city are kept as-is; the person is not
    assert [r.entity_type for r in kept] == ["PERSON"]


def test_filter_results_allow_list_matches_a_pattern_containing_the_drifted_span() -> None:
    """A span truncated at a word boundary still hits an unanchored allow-list pattern.

    The recognizer may bound only "Nextcloud" out of "Nextcloud GmbH"; the pattern's match
    in the text contains the drifted span, so the detection is suppressed.
    """
    text = "Nextcloud GmbH employs Anna Meyer."
    person_start = text.index("Anna Meyer")
    results = [
        _result("ORGANIZATION", 0, len("Nextcloud"), 0.85),
        _result("PERSON", person_start, person_start + len("Anna Meyer"), 0.85),
    ]
    settings = Settings(allow_patterns=("Nextcloud GmbH",))
    assert [r.entity_type for r in filter_results(results, text, settings)] == ["PERSON"]


def test_filter_results_allow_list_widens_a_span_cut_mid_word() -> None:
    """A span cutting an allow-listed word in half is widened to word boundaries before matching."""
    text = "Nextcloud GmbH employs Anna Meyer."
    person_start = text.index("Anna Meyer")
    results = [
        _result("ORGANIZATION", 0, len("Nextcloud Gmb"), 0.85),
        _result("PERSON", person_start, person_start + len("Anna Meyer"), 0.85),
    ]
    settings = Settings(allow_patterns=(r"^Nextcloud GmbH$",))
    assert [r.entity_type for r in filter_results(results, text, settings)] == ["PERSON"]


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
    assert form.section_id == "ai"
    assert [f.id for f in form.fields] == list(ADMIN_CONFIG_KEYS)
    assert [f.default for f in form.fields] == ["", "", ""]


def test_admin_form_shows_the_threshold_as_a_placeholder_and_not_as_a_value() -> None:
    """Nothing is saved and the input shows no value: 0.5 is the placeholder.

    The help text says that no threshold is in force until one is saved here or set in the
    environment.
    """
    threshold_field = next(f for f in _form().fields if f.id == ENV_SCORE_THRESHOLD)
    assert threshold_field.placeholder == "0.5" == str(DEFAULT_SCORE_THRESHOLD)
    assert "placeholder" in threshold_field.description
    assert "pre-filled" not in threshold_field.description
    assert (
        "No threshold is in force until a value is saved here or set in the environment" in threshold_field.description
    )


def test_admin_form_says_which_allow_list_patterns_are_ignored() -> None:
    description = next(f for f in _form().fields if f.id == ENV_ALLOW_PATTERNS).description
    assert "stands for any text" in description
    assert ".+ or \\w+" in description


def test_the_readme_and_the_form_say_what_a_pattern_is_tried_on() -> None:
    """Both say the same about a pattern that stands for a whole kind of personal data.

    That it is tried on a sample text, what that text plants, and what a pattern must do instead.
    """
    root = Path(__file__).resolve().parents[1]
    readme = " ".join((root / "README.md").read_text(encoding="utf-8").replace("`", "").split())
    form = next(f for f in _form().fields if f.id == ENV_ALLOW_PATTERNS).description
    form = " ".join(form.split())
    for text in (readme, form):
        assert "sample text" in text
        assert "made-up names" in text and "card numbers" in text and "IBANs" in text and "phone numbers" in text
        assert "digit runs of six or more" in text
        assert "names what is to be kept" in text


def test_admin_form_threshold_field_is_a_number() -> None:
    threshold_field = next(f for f in _form().fields if f.id == ENV_SCORE_THRESHOLD)
    assert threshold_field.type == SettingsFieldType.NUMBER
    text_fields = [f for f in _form().fields if f.id in (ENV_IGNORED_ENTITY_TYPES, ENV_ALLOW_PATTERNS)]
    assert all(f.type == SettingsFieldType.TEXT for f in text_fields)


def test_admin_form_id_survives_the_settings_ui_prefix_strip() -> None:
    """The settings UI submits form.id with the app prefix stripped.

    An id containing the prefix would make every real-UI save address an unregistered
    form (silently dropped).
    """
    assert "text_anonymizer_" not in _form().id


class _FakeSettingsUI:
    """The settings UI of Nextcloud as the ExApp sees it: it records the forms, and can fail on registering one."""

    def __init__(self, fails_with: Exception | None = None) -> None:
        self.forms: list[object] = []
        self.unregistered: list[str] = []
        self.fails_with = fails_with

    def register_form(self, form) -> None:
        if self.fails_with is not None:
            raise self.fails_with
        self.forms.append(form)

    def unregister_form(self, form_id: str, not_fail: bool = True) -> None:
        self.unregistered.append(form_id)


def _ex_app_ui(settings: _FakeSettingsUI) -> tuple[SimpleNamespace, list[str]]:
    """A Nextcloud client whose task processing, Files menu and log record what the ExApp does with them."""
    calls: list[str] = []

    def record(name: str):
        return lambda *args, **kwargs: calls.append(name)

    nc = SimpleNamespace(
        providers=SimpleNamespace(
            task_processing=SimpleNamespace(register=record("task type"), unregister=record("no task type"))
        ),
        ui=SimpleNamespace(
            files_dropdown_menu=SimpleNamespace(
                register_ex=record("Files action"), unregister=record("no Files action")
            ),
            settings=settings,
        ),
        log=lambda level, message: calls.append(f"log: {message}"),
    )
    return nc, calls


def test_enabled_handler_registers_the_admin_form() -> None:
    from main import ADMIN_SETTINGS_FORM_ID, APP_ENABLED, FILES_ACTIONS, enabled_handler

    settings_ui = _FakeSettingsUI()
    nc, calls = _ex_app_ui(settings_ui)
    try:
        assert enabled_handler(True, nc) == ""
        assert [form.id for form in settings_ui.forms] == [ADMIN_SETTINGS_FORM_ID]
        assert enabled_handler(False, nc) == ""
        assert settings_ui.unregistered == [ADMIN_SETTINGS_FORM_ID]
        after_registrations = 3 + len(FILES_ACTIONS)
        assert calls[after_registrations:] == ["no task type"] * 3 + ["no Files action"] * len(FILES_ACTIONS)
    finally:
        APP_ENABLED.clear()


def test_a_failing_settings_form_costs_the_form_and_not_the_tasks() -> None:
    """The tasks run whatever the settings form does.

    The flag that lets the task loop ask for work is set once the task providers are registered, and the form is
    registered after it: a form call that fails is logged and not returned, since Nextcloud disables an ExApp whose
    enabled handler answers with an error, whatever the flag says.
    """
    from main import APP_ENABLED, FILES_ACTIONS, enabled_handler

    settings_ui = _FakeSettingsUI(fails_with=NextcloudException(503, "OCS temporarily unavailable"))
    nc, calls = _ex_app_ui(settings_ui)
    try:
        assert enabled_handler(True, nc) == ""
        assert APP_ENABLED.is_set()
        assert calls[:3] == ["task type", "task type", "task type"]
        assert calls[3:-1] == ["Files action"] * len(FILES_ACTIONS)
        assert calls[-1].startswith("log: Failed to register the settings form")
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
    detect.assert_called_once_with(
        "Alice met Bob.", language=None, on_progress=None, foreign_identifiers=True, settings=settings
    )


def test_a_pattern_is_compiled_once_per_pattern_text(monkeypatch) -> None:
    """Compiling a pattern and trying it on the samples is the costly part of parsing the settings.

    It happens once per pattern text and process, wherever the text comes from: the environment, an admin value, or
    the settings an analysis filters with.
    """
    compiles: list[str] = []
    real_compile = regex.compile

    def counting_compile(source, *args, **kwargs):
        compiles.append(source)
        return real_compile(source, *args, **kwargs)

    monkeypatch.setattr(config.regex, "compile", counting_compile)
    settings = apply_admin_config(Settings(), {ENV_ALLOW_PATTERNS: "Berlin|Acme Corp"})
    results = [_result("LOCATION", 0, 6, 0.85), _result("ORGANIZATION", 11, 20, 0.85)]
    text = "Berlin and Acme Corp."
    for _ in range(3):
        assert filter_results(results, text, settings) == []
        assert Settings.from_env({"TEXT_ANONYMIZER_ALLOW_PATTERNS": "Berlin\nAcme Corp"}).allow_patterns == (
            "Berlin",
            "Acme Corp",
        )
    assert sorted(compiles) == ["Acme Corp", "Berlin", "Berlin|Acme Corp"]


def test_an_invalid_admin_value_is_logged_once_per_value_and_key(caplog) -> None:
    """Every task layers the admin values again; an invalid value is warned about once, not on every task.

    A changed value is parsed and logged anew.
    """
    invalid = {ENV_ALLOW_PATTERNS: "([unclosed", ENV_IGNORED_ENTITY_TYPES: " , ,", ENV_SCORE_THRESHOLD: "0,5"}
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        for _ in range(4):
            assert apply_admin_config(Settings(), invalid) == Settings()
    assert caplog.text.count("Ignoring invalid allow-list pattern '([unclosed'") == 1
    assert caplog.text.count("holds nothing valid, the lower level stays in force") == 2
    assert caplog.text.count("Ignoring invalid admin value for TEXT_ANONYMIZER_SCORE_THRESHOLD: '0,5'") == 1
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="text_anonymizer.config"):
        apply_admin_config(Settings(), {ENV_ALLOW_PATTERNS: "([another"})
    assert caplog.text.count("Ignoring invalid allow-list pattern '([another'") == 1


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


def test_admin_form_takes_several_patterns_as_one_alternation_on_its_single_line() -> None:
    """The field is a single-line input (AppAPI has no multi-line type), so it cannot take one pattern per line."""
    from main import admin_settings_form

    field = next(f for f in admin_settings_form().fields if f.id == ENV_ALLOW_PATTERNS)
    assert field.type == SettingsFieldType.TEXT
    assert field.placeholder == "Nextcloud GmbH|Acme Corp"
    assert "one per line" not in field.description
    assert "join several patterns with |" in field.description
    assert "longest first" in field.description


def test_readme_and_info_xml_tell_how_the_single_line_form_and_the_variable_take_several_patterns() -> None:
    root = Path(__file__).resolve().parents[1]
    # The README wraps its lines: one space instead of any run of white space, and without the code quotes.
    readme = " ".join((root / "README.md").read_text(encoding="utf-8").replace("`", "").split())
    info = ET.parse(root / "appinfo" / "info.xml").getroot().find("external-app").find("environment-variables")
    description = next(v.findtext("description") for v in info.findall("variable") if v.findtext("name") == ENV_ALLOW_PATTERNS)
    for text in (readme, description):
        assert "one per line" in text
        assert "joined with |" in text
    assert "the admin form takes a single line" in readme
    assert "the admin form takes one line" in description
