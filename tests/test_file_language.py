# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the language of a file in the Files action."""

from types import SimpleNamespace

import anonymizer
import main
import pytest
from config import Settings
from nc_py_api import NextcloudException
from presidio_analyzer import EntityRecognizer, Pattern, PatternRecognizer, RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from spacy.util import is_package

# A pattern of the registry stand-in: it exists, and it matches nothing.
NEVER_MATCHES = Pattern("none", r"(?!)", 0.5)

GERMAN = "Bitte prüfen Sie den beigefügten Vertrag vor unserem Termin am Montag."
ENGLISH = "Please review the attached contract before our meeting on Monday."
# An English letter with a German identity block: no detector calls this text German.
LETTER = (
    "Dear Mr Smith,\n\nThank you for your inquiry. We will get back to you next week.\n\n"
    "Best regards,\nAnna Müller\n"
    "Personalausweis: L01X00T44\n"
    "Rentenversicherungsnummer: 15070649C103\n"
)
GERMAN_IDENTIFIERS = ("L01X00T44", "15070649C103")


def test_language_of_a_text_is_detected_deterministically():
    """The detector runs without a download and gives the same answer for the same text."""
    assert anonymizer.detect_language(GERMAN, ["en", "de"]) == "de"
    assert anonymizer.detect_language(ENGLISH, ["en", "de"]) == "en"
    assert anonymizer.detect_language(GERMAN, ["en", "de"]) == "de"


@pytest.mark.parametrize("text", ["Merci beaucoup pour votre commande.", "42", "L01X00T44 15070649C103"])
def test_a_text_in_no_supported_language_has_no_language(text):
    """French, digits and identifiers are not assigned to a language the app supports."""
    assert anonymizer.detect_language(text, ["en", "de"]) is None


def test_german_text_without_the_german_model_has_no_language():
    """Without the German pipeline a text can only be English."""
    assert anonymizer.detect_language(GERMAN, ["en"]) is None


class CountingNlpEngine:
    """NlpEngine stand-in: a call of ``process_text`` is a run of that language's model."""

    def __init__(self):
        self.calls = []

    def process_text(self, text, language):
        self.calls.append(language)
        return SimpleNamespace(language=language)


class Registry:
    """RecognizerRegistry stand-in: a pattern recognizer per entity.

    For ``ner_language`` it adds a recognizer that needs a model.
    """

    def __init__(self, ner_language=None):
        self.ner_language = ner_language

    def get_recognizers(self, language, entities):
        recognizers = [
            PatternRecognizer(supported_entity=entity, supported_language=language, patterns=[NEVER_MATCHES])
            for entity in entities
        ]
        if language == self.ner_language:

            class NerRecognizer(EntityRecognizer):
                def analyze(self, text, entities, nlp_artifacts=None):
                    return []

            recognizers.append(NerRecognizer(supported_entities=["PERSON"], supported_language=language, name="Ner"))
        return recognizers


class IdentifierAnalyzer:
    """AnalyzerEngine stand-in: the entities of the text's language and, when asked, of another.

    Like Presidio, it runs the language's model when a call brings no artifacts.
    """

    supported_languages = ["en", "de"]
    entities = {"en": {"PERSON"}, "de": {"PERSON", "DE_PASSPORT", "DE_SOCIAL_SECURITY"}}
    found = {"L01X00T44": "DE_PASSPORT", "15070649C103": "DE_SOCIAL_SECURITY", "Anna Müller": "PERSON"}

    def __init__(self):
        self.calls = []
        self.nlp_engine = CountingNlpEngine()
        self.registry = Registry()

    def get_supported_entities(self, language=None):
        return sorted(self.entities[language])

    def analyze(self, text, language, entities=None, score_threshold=None, nlp_artifacts=None):
        if nlp_artifacts is None:
            nlp_artifacts = self.nlp_engine.process_text(text, language)
        self.calls.append((language, entities, score_threshold, nlp_artifacts.language))
        return [
            RecognizerResult(kind, text.index(value), text.index(value) + len(value), 1.0)
            for value, kind in self.found.items()
            if value in text and kind in self.entities[language] and (entities is None or kind in entities)
        ]


@pytest.fixture
def analyzer(monkeypatch):
    fake = IdentifierAnalyzer()
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (fake, AnonymizerEngine()))
    return fake


def test_identifiers_of_another_language_are_redacted_in_a_file(analyzer):
    """An English letter with a German identity block: both identifiers go, each with its type."""
    redacted = anonymizer.redact_text(LETTER, language=None, foreign_identifiers=True)

    for identifier in GERMAN_IDENTIFIERS:
        assert identifier not in redacted
    assert "<DE_PASSPORT>" in redacted
    assert "<DE_SOCIAL_SECURITY>" in redacted
    assert "<PERSON>" in redacted
    # The text's language is processed once and its artifacts serve both passes: the other language's model
    # does not run. That pass asks for a minimum score; the text's own language keeps Presidio's default.
    assert analyzer.nlp_engine.calls == ["en"]
    assert analyzer.calls == [
        ("en", None, None, "en"),
        ("de", ["DE_PASSPORT", "DE_SOCIAL_SECURITY"], anonymizer.FOREIGN_MIN_SCORE, "en"),
    ]


def test_without_the_identifiers_of_other_languages_the_letter_keeps_them(analyzer):
    """A text analyzed as English alone, which is what the Files action did before."""
    redacted = anonymizer.redact_text(LETTER, language=None)

    for identifier in GERMAN_IDENTIFIERS:
        assert identifier in redacted
    assert analyzer.calls == [("en", None, None, "en")]


def test_a_recognizer_of_the_other_language_that_needs_a_model_gets_its_own(monkeypatch):
    """A recognizer of the other language that needs a model runs on the model of its own language.

    Patterns read nothing from the model, so they take the artifacts of the text's language.
    """
    fake = IdentifierAnalyzer()
    fake.registry = Registry(ner_language="de")
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (fake, AnonymizerEngine()))

    redacted = anonymizer.redact_text(LETTER, language=None, foreign_identifiers=True)

    assert "<DE_PASSPORT>" in redacted
    assert fake.nlp_engine.calls == ["en", "de"]
    assert [call[:2] for call in fake.calls] == [("en", None), ("de", ["DE_PASSPORT", "DE_SOCIAL_SECURITY"])]
    assert [call[3] for call in fake.calls] == ["en", "de"]


@pytest.mark.spacy
@pytest.mark.skipif(
    not all(is_package(model) for model in anonymizer.LANGUAGE_MODELS.values()),
    reason="the English and German spaCy models are not installed",
)
def test_context_words_of_the_other_language_are_found_in_the_texts_own_language(monkeypatch):
    """A context word of the other language's recognizer is found in the text's own language.

    A weak pattern passes the minimum only next to such a word: "SSN" in German, "Steuernummer" in English.
    """
    monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, anonymizer.ENGINE_SPACY)

    german = anonymizer.redact_text("Ihre SSN: 536-90-4399", language="de", foreign_identifiers=True)
    english = anonymizer.redact_text("Steuernummer: 12/345/67890", language="en", foreign_identifiers=True)

    assert "<US_SSN>" in german
    assert "<DE_TAX_NUMBER>" in english


@pytest.mark.parametrize(
    ("text", "language", "entity", "kept"),
    [
        # Any 8 to 17 digits is a US bank account number for Presidio, at 0.05; a letter and digits a driver's
        # licence at 0.3. Neither is an identifier of the other language in a German text.
        ("Bestellnummer 12345678", "de", "US_BANK_NUMBER", False),
        ("Referenz: 123456789012", "de", "US_BANK_NUMBER", False),
        ("Führerscheinnummer: B1234567", "de", "US_DRIVER_LICENSE", False),
        # A pattern of the strength Presidio calls medium passes at exactly 0.5, and a checksum gives 1.0.
        ("Sozialversicherung 536-90-4399", "de", "US_SSN", True),
        ("Tax ID: 26954327001", "en", "DE_TAX_ID", True),
    ],
)
def test_the_other_languages_identifiers_need_a_minimum_score(monkeypatch, text, language, entity, kept):
    """A number of the other language counts only from a medium pattern or a passed checksum.

    Runs with the real recognizers of both languages and no NLP model.
    """
    from test_engine import build_engines, reset_engine_state

    monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, anonymizer.ENGINE_SPACY)
    build_engines(monkeypatch, german_model=True)
    try:
        redacted = anonymizer.redact_text(text, language=language, foreign_identifiers=True)
    finally:
        reset_engine_state()

    assert (f"<{entity}>" in redacted) is kept


def test_an_identifier_the_text_language_found_keeps_its_type(monkeypatch):
    """A number that German typed as a tax id is not re-typed as a US bank number."""
    tax_id = "26954327001"

    class OverlapAnalyzer(IdentifierAnalyzer):
        entities = {"en": {"PERSON", "US_BANK_NUMBER"}, "de": {"PERSON", "DE_TAX_ID"}}
        found = {tax_id: "US_BANK_NUMBER"}

        def analyze(self, text, language, entities=None, score_threshold=None, nlp_artifacts=None):
            kind = "DE_TAX_ID" if language == "de" else "US_BANK_NUMBER"
            return [RecognizerResult(kind, text.index(tax_id), text.index(tax_id) + len(tax_id), 1.0)]

    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (OverlapAnalyzer(), AnonymizerEngine()))

    redacted = anonymizer.redact_text(f"Steuer-IdNr. {tax_id}.", language="de", foreign_identifiers=True)

    assert "<DE_TAX_ID>" in redacted
    assert "US_BANK_NUMBER" not in redacted


def test_an_identifier_scored_higher_than_what_the_text_language_found_wins(monkeypatch):
    """Asked for every English entity name, the model may type a German ID as a UUID.

    The identifier that passed its checksum has the higher score and the better type.
    """
    identifier = "L01X00T44"

    class GuessingAnalyzer(IdentifierAnalyzer):
        entities = {"en": {"PERSON", "UUID"}, "de": {"PERSON", "DE_PASSPORT"}}

        def analyze(self, text, language, entities=None, score_threshold=None, nlp_artifacts=None):
            if identifier not in text:
                return []
            kind, score = ("UUID", 0.5) if language == "en" else ("DE_PASSPORT", 1.0)
            return [RecognizerResult(kind, text.index(identifier), text.index(identifier) + len(identifier), score)]

    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (GuessingAnalyzer(), AnonymizerEngine()))

    redacted = anonymizer.redact_text(f"Personalausweis: {identifier}", language="en", foreign_identifiers=True)

    assert "<DE_PASSPORT>" in redacted
    assert "UUID" not in redacted


def test_files_action_lets_the_text_decide_the_language(monkeypatch):
    """The file action passes no language and asks for the identifiers of every language."""
    calls, uploaded = [], []
    monkeypatch.setattr(main, "redact_text", lambda text, **kwargs: calls.append(kwargs) or "redacted")
    node = SimpleNamespace(
        name="letter.txt",
        user_path="/letter.txt",
        is_dir=False,
        etag_unquoted="etag-of-the-original",
        info=SimpleNamespace(size=len(LETTER.encode()), fileid=7),
    )
    nc = SimpleNamespace(
        files=SimpleNamespace(
            by_id=lambda file_id: node,
            listdir=lambda path: [node],
            by_path=lambda path: (_ for _ in ()).throw(NextcloudException(404, "Not Found")),
            download=lambda node: LETTER.encode(),
            upload=lambda path, text: uploaded.append((path, text)) or SimpleNamespace(file_id="00000099ocinstance"),
        ),
        appconfig_ex=SimpleNamespace(get_values=lambda keys: [], set_value=lambda key, value: None),
        notifications=SimpleNamespace(create=lambda *args: None),
    )

    main.redact_file(nc, SimpleNamespace(fileId=7, name="letter.txt"))

    assert calls == [{"language": None, "foreign_identifiers": True, "settings": Settings()}]
    assert uploaded == [("/letter (redacted).txt", "redacted")]


@pytest.mark.skipif(
    not all(is_package(model) for model in anonymizer.LANGUAGE_MODELS.values()),
    reason="the English and German spaCy models are not installed",
)
def test_german_identifiers_in_an_english_letter_are_redacted(monkeypatch):
    """End to end with the spaCy engine: neither identifier stays in the redacted letter."""
    monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, anonymizer.ENGINE_SPACY)

    redacted = anonymizer.redact_text(LETTER, language=None, foreign_identifiers=True)

    for identifier in GERMAN_IDENTIFIERS:
        assert identifier not in redacted
