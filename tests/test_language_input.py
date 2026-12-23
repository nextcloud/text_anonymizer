# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the language input of the TaskProcessing tasks."""

import sys
from pathlib import Path
from types import SimpleNamespace

from presidio_analyzer import RecognizerResult
from presidio_anonymizer import AnonymizerEngine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ex_app" / "lib"))

import anonymizer  # noqa: E402
import main  # noqa: E402

GERMAN_TEXT = "Anna Müller wohnt seit vielen Jahren in Berlin und arbeitet dort als Lehrerin an einer Schule."


class RecordingAnalyzer:
    """AnalyzerEngine stand-in recording the language of each analyze call, so the language
    forwarded by the task handlers is observable without loading any model."""

    supported_languages = ["en", "de"]
    # _analyze hands over the artifacts of each chunk, which this stand-in does not read.
    nlp_engine = SimpleNamespace(process_text=lambda text, language: None)

    def __init__(self) -> None:
        self.languages: list[str] = []

    def analyze(self, text: str, language: str, nlp_artifacts=None, **_kwargs) -> list[RecognizerResult]:
        self.languages.append(language)
        return []

    def get_supported_entities(self, language: str) -> list[str]:
        # The same entities for every language, so a detected language runs no pass of another one.
        return ["PERSON"]


def _recording_analyzer(monkeypatch) -> RecordingAnalyzer:
    analyzer = RecordingAnalyzer()
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (analyzer, AnonymizerEngine()))
    return analyzer


def test_detect_task_forwards_the_language_input(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    main.TASK_HANDLERS["text_anonymizer:detect_pii"]({"input": "Anna Müller wohnt in Berlin.", "language": "de"})
    assert analyzer.languages == ["de"]


def test_detect_task_takes_the_language_of_the_text_without_a_language(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    main.TASK_HANDLERS["text_anonymizer:detect_pii"]({"input": GERMAN_TEXT})
    assert analyzer.languages == ["de"]


def test_detect_task_takes_the_language_of_the_text_with_auto(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    main.TASK_HANDLERS["text_anonymizer:detect_pii"]({"input": GERMAN_TEXT, "language": "auto"})
    assert analyzer.languages == ["de"]


def test_redact_task_takes_the_language_of_the_text_without_a_language(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": GERMAN_TEXT})
    assert analyzer.languages == ["de"]


def test_reversible_redact_task_takes_the_language_of_the_text_without_a_language(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": GERMAN_TEXT, "mode": "reversible"})
    assert analyzer.languages == ["de"]


def test_explicit_language_wins_over_the_language_of_the_text(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    main.TASK_HANDLERS["text_anonymizer:detect_pii"]({"input": GERMAN_TEXT, "language": "en"})
    assert analyzer.languages == ["en"]


def test_redact_task_forwards_the_language_input(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"](
        {"input": "Anna Müller wohnt in Berlin.", "language": "de"}
    )
    assert analyzer.languages == ["de"]
    assert output == {"output": "Anna Müller wohnt in Berlin."}


def test_redact_task_forwards_the_language_input_in_the_reversible_mode(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"](
        {"input": "Anna Müller wohnt in Berlin.", "language": "de", "mode": "reversible"}
    )
    assert analyzer.languages == ["de"]
    assert output == {"output": "Anna Müller wohnt in Berlin.", "mapping": "{}"}


def test_contains_task_forwards_the_language_input(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    main.TASK_HANDLERS["text_anonymizer:contains_pii"]({"input": "Anna Müller wohnt in Berlin.", "language": "de"})
    assert analyzer.languages == ["de"]


def test_contains_task_takes_the_language_of_the_text_without_a_language(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    output = main.TASK_HANDLERS["text_anonymizer:contains_pii"]({"input": GERMAN_TEXT})
    assert analyzer.languages == ["de"]
    assert output == {"contains_pii": "false"}


def test_text_in_an_unsupported_language_is_analyzed_as_english_without_a_language(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    main.TASK_HANDLERS["text_anonymizer:detect_pii"](
        {"input": "Marie Dupont habite à Lyon et travaille dans une boulangerie près de la gare."}
    )
    assert analyzer.languages == ["en"]


def test_every_task_type_offers_the_language_input() -> None:
    """Every task type declares the selector.

    Nextcloud drops an input a provider does not declare, so without it a task cannot be given a language.
    """
    for provider, _ in main.TASK_PROCESSING_PROVIDERS:
        assert "language" in [descriptor.name for descriptor in provider.optional_input_shape]
        assert provider.optional_input_shape_enum_values["language"] == main.LANGUAGE_ENUM_VALUES["language"]
        assert provider.optional_input_shape_defaults["language"] == "auto"


def test_the_language_input_offers_automatic_detection_first() -> None:
    assert [(value.name, value.value) for value in main.LANGUAGE_ENUM_VALUES["language"]] == [
        ("Detect automatically", "auto"),
        ("English", "en"),
        ("Deutsch", "de"),
    ]


def test_unsupported_task_language_falls_back_to_english(monkeypatch) -> None:
    analyzer = _recording_analyzer(monkeypatch)
    monkeypatch.setattr(analyzer, "supported_languages", ["en"])
    main.TASK_HANDLERS["text_anonymizer:detect_pii"]({"input": "Anna Müller wohnt in Berlin.", "language": "de"})
    assert analyzer.languages == ["en"]
