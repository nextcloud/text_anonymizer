# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""A task whose language is detected also finds the identifiers only another supported language knows.

The Files actions analyze a file this way; a task with a detected language now does too, so a US social
security number in a German text is not left in clear text, as it was before by the German recognizers alone.
"""

import sys
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import pytest
from presidio_analyzer import Pattern, PatternRecognizer, RecognizerResult
from presidio_anonymizer import AnonymizerEngine

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ex_app" / "lib"))

import anonymizer  # noqa: E402
import main  # noqa: E402

SSN = "536-90-4399"
# A German sentence the language detector calls German, with a US social security number in it.
GERMAN_WITH_SSN = (
    f"Die Sozialversicherungsnummer von Herrn Weber in den USA lautet {SSN}, bitte in den Vertrag eintragen."
)


class _Registry:
    """RecognizerRegistry stand-in: a pattern recognizer per entity, so a pass of another language needs no model."""

    def get_recognizers(self, language, entities):
        return [
            PatternRecognizer(
                supported_entity=entity, supported_language=language, patterns=[Pattern("x", r"(?!)", 0.5)]
            )
            for entity in entities
        ]


class _Analyzer:
    """AnalyzerEngine stand-in: English knows US_SSN, German does not; each finds what it knows."""

    supported_languages: ClassVar[list[str]] = ["en", "de"]
    entities: ClassVar[dict[str, list[str]]] = {"en": ["PERSON", "US_SSN"], "de": ["PERSON"]}
    nlp_engine = SimpleNamespace(process_text=lambda text, language: SimpleNamespace(language=language))
    registry = _Registry()

    def get_supported_entities(self, language=None):
        return list(self.entities[language])

    def analyze(self, text, language, entities=None, score_threshold=None, nlp_artifacts=None):
        wanted = entities if entities is not None else self.entities[language]
        if "US_SSN" not in wanted or SSN not in text:
            return []
        start = text.index(SSN)
        return [RecognizerResult("US_SSN", start, start + len(SSN), 0.5)]


@pytest.fixture(autouse=True)
def _engines(monkeypatch):
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (_Analyzer(), AnonymizerEngine()))


def test_the_text_is_german():
    assert anonymizer.detect_language(GERMAN_WITH_SSN, ["en", "de"]) == "de"


@pytest.mark.parametrize("task_input", [{"input": GERMAN_WITH_SSN}, {"input": GERMAN_WITH_SSN, "language": "auto"}])
def test_redact_with_a_detected_language_redacts_an_identifier_of_another_language(task_input):
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"](task_input)["output"]
    assert SSN not in output
    assert "<US_SSN>" in output


def test_reversible_redact_with_a_detected_language_maps_an_identifier_of_another_language():
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": GERMAN_WITH_SSN, "mode": "reversible"})
    assert SSN not in output["output"]
    assert SSN in output["mapping"]


def test_detect_with_a_detected_language_lists_an_identifier_of_another_language():
    output = main.TASK_HANDLERS["text_anonymizer:detect_pii"]({"input": GERMAN_WITH_SSN})["output"]
    assert output == f"US_SSN: {SSN}"


def test_contains_with_a_detected_language_counts_an_identifier_of_another_language():
    # A workflow that gates on this answer must not get "false" for a text that holds a social security number
    output = main.TASK_HANDLERS["text_anonymizer:contains_pii"]({"input": GERMAN_WITH_SSN})
    assert output == {"contains_pii": "true"}


def test_an_explicit_language_runs_its_own_recognizers_only():
    # A caller that names the language gets that language's recognizers, as before
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": GERMAN_WITH_SSN, "language": "de"})["output"]
    assert SSN in output


def _plates(text: str) -> list[str]:
    [kfz] = [r for r in anonymizer.german_recognizers() if r.supported_entities == ["DE_KFZ"]]
    return [text[r.start : r.end] for r in kfz.analyze(text, ["DE_KFZ"], None)]


@pytest.mark.parametrize(
    "sentence",
    [
        "Die Sitzung ist um 10 Uhr zu Ende.",
        "Das Treffen ist am 12 geplant.",
        "Ruf uns um 10 an.",
        "Der Laden ist ab 15 geöffnet.",
    ],
)
def test_ordinary_german_phrases_are_no_licence_plates(sentence):
    assert _plates(sentence) == []


@pytest.mark.parametrize("plate", ["B-AB 1234", "B AB 1234", "M-XY 99E"])
def test_licence_plates_in_capitals_are_found(plate):
    assert _plates(f"Das Auto mit dem Kennzeichen {plate} parkt vor der Tür.") == [plate]
