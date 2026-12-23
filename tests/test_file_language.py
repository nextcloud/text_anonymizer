# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the language of a file in the Files action."""

from types import SimpleNamespace

import anonymizer
import batch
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


# The detector ranks the first two as Luxembourgish and the third as having no language.
SHORT_GERMAN = ["Rentenversicherungsnummer: 15070649C103", "Reisepass C01X00T47", "Steuer-IdNr. 86095742719"]


@pytest.mark.parametrize("text", SHORT_GERMAN)
def test_a_short_german_text_ranked_as_a_close_relative_is_german(text):
    """German close behind the top label and well ahead of English makes the text German."""
    assert anonymizer.detect_language(text, ["en", "de"]) == "de"
    assert anonymizer.detect_language(text, ["en"]) is None


@pytest.mark.parametrize(
    "text", ["My name is John Smith", "Meeting at 10am", "Call me at 555-1234", "Thanks!", ENGLISH]
)
def test_a_short_english_text_is_english(text):
    assert anonymizer.detect_language(text, ["en", "de"]) == "en"


@pytest.mark.parametrize("text", ["Passport C01X00T47", "SSN 536-90-4399", "OK"])
def test_german_level_with_english_does_not_make_a_text_german(text):
    """In the flat ranking of a short English text, German being close to the top label is not enough."""
    assert anonymizer.detect_language(text, ["en", "de"]) is None


@pytest.mark.parametrize(
    "text",
    ["Name: Peter Wagner, DOB March 12, 1980", "Jürgen Becker is an American", "Sabine Fischer lives in Boston"],
)
def test_a_german_name_does_not_make_a_short_english_text_german(text):
    """The detector ranks these first as German, but German does not clearly beat English."""
    assert anonymizer.detect_language(text, ["en", "de"]) in {"en", None}


@pytest.mark.parametrize("text", ["Kunde: Anna Müller, Berlin", "Jürgen Becker ist Amerikaner"])
def test_a_short_german_text_with_a_name_is_german(text):
    assert anonymizer.detect_language(text, ["en", "de"]) == "de"


@pytest.mark.parametrize("text", ["Dank je wel voor je bestelling.", "Moien, wéi geet et?"])
def test_a_relative_of_german_with_words_of_its_own_is_not_german(text):
    """Dutch and Luxembourgish sentences rank German far behind their own language."""
    assert anonymizer.detect_language(text, ["en", "de"]) is None


@pytest.mark.parametrize(
    ("text", "entity"),
    [("Reisepass L01X00T44", "DE_PASSPORT"), ("Rentenversicherungsnummer: 15070649C103", "DE_SOCIAL_SECURITY")],
)
def test_a_short_german_text_without_a_language_gets_the_german_recognizers(analyzer, text, entity):
    """A task without a language analyzes a labelled German identifier in German."""
    redacted = anonymizer.redact_text(text, language=None)

    assert f"<{entity}>" in redacted
    assert analyzer.calls == [("de", None, None, "de")]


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
    scores: dict[str, float] = {}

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
        results = []
        for value, kind in self.found.items():
            if value in text and kind in self.entities[language] and (entities is None or kind in entities):
                score = self.scores.get(kind, 1.0)
                if score_threshold is not None and score < score_threshold:
                    continue
                results.append(RecognizerResult(kind, text.index(value), text.index(value) + len(value), score))
        return results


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


def test_identifiers_of_another_language_are_pseudonymized_in_a_file(analyzer):
    """The pseudonymized letter replaces both identifiers too, and the mapping restores them."""
    pseudonymized, mapping = anonymizer.pseudonymize_text(LETTER, language=None, foreign_identifiers=True)

    for identifier in GERMAN_IDENTIFIERS:
        assert identifier not in pseudonymized
    assert mapping == {
        "<PERSON_1>": "Anna Müller",
        "<DE_PASSPORT_1>": "L01X00T44",
        "<DE_SOCIAL_SECURITY_1>": "15070649C103",
    }
    assert analyzer.calls == [
        ("en", None, None, "en"),
        ("de", ["DE_PASSPORT", "DE_SOCIAL_SECURITY"], anonymizer.FOREIGN_MIN_SCORE, "en"),
    ]


def test_a_german_text_is_pseudonymized_with_the_german_recognizers(analyzer):
    """Without a language the pseudonymization detects it, as the redaction does."""
    text = f"{GERMAN} Ihr Personalausweis: L01X00T44"

    pseudonymized, mapping = anonymizer.pseudonymize_text(text, language=None)

    assert mapping == {"<DE_PASSPORT_1>": "L01X00T44"}
    assert pseudonymized == f"{GERMAN} Ihr Personalausweis: <DE_PASSPORT_1>"
    assert analyzer.calls == [("de", None, None, "de")]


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


class DateOverlapAnalyzer(IdentifierAnalyzer):
    """Stand-in where the text's language types the date prefix of a German social security number."""

    entities = {"en": {"PERSON", "DATE_TIME"}, "de": {"PERSON", "DE_PASSPORT", "DE_SOCIAL_SECURITY"}}
    found = {"15070649": "DATE_TIME", "15070649C103": "DE_SOCIAL_SECURITY"}
    scores = {"DATE_TIME": 0.8, "DE_SOCIAL_SECURITY": 0.6}


def test_an_ignored_type_of_the_text_language_does_not_hide_a_foreign_identifier(monkeypatch):
    """A higher-scoring span whose type the settings ignore must not push out an identifier of another language."""
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (DateOverlapAnalyzer(), AnonymizerEngine()))
    settings = Settings(ignored_entity_types=frozenset({"DATE_TIME"}))

    redacted = anonymizer.redact_text(
        "Rentenversicherungsnummer: 15070649C103", language="en", foreign_identifiers=True, settings=settings
    )

    assert redacted == "Rentenversicherungsnummer: <DE_SOCIAL_SECURITY>"
    assert "15070649C103" not in redacted


def test_a_kept_result_of_the_text_language_still_takes_precedence_over_a_foreign_identifier(monkeypatch):
    """A higher-scoring span of the text's language that the settings keep still outranks a foreign one."""
    identifier = "15070649C103"

    class FullOverlapAnalyzer(IdentifierAnalyzer):
        entities = {"en": {"PERSON", "DATE_TIME"}, "de": {"PERSON", "DE_SOCIAL_SECURITY"}}

        def analyze(self, text, language, entities=None, score_threshold=None, nlp_artifacts=None):
            if identifier not in text:
                return []
            kind, score = ("DATE_TIME", 0.8) if language == "en" else ("DE_SOCIAL_SECURITY", 0.6)
            return [RecognizerResult(kind, text.index(identifier), text.index(identifier) + len(identifier), score)]

    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (FullOverlapAnalyzer(), AnonymizerEngine()))

    redacted = anonymizer.redact_text(
        f"Rentenversicherungsnummer: {identifier}",
        language="en",
        foreign_identifiers=True,
        settings=Settings(ignored_entity_types=frozenset({"URL"})),
    )

    assert "<DATE_TIME>" in redacted
    assert "DE_SOCIAL_SECURITY" not in redacted
    assert identifier not in redacted


def test_an_ignored_type_of_another_language_is_still_dropped(analyzer):
    """Ignoring a foreign identifier's entity type leaves that identifier in clear text."""
    settings = Settings(ignored_entity_types=frozenset({"DE_SOCIAL_SECURITY"}))

    redacted = anonymizer.redact_text(LETTER, language=None, foreign_identifiers=True, settings=settings)

    assert "15070649C103" in redacted
    assert "DE_SOCIAL_SECURITY" not in redacted
    assert "<DE_PASSPORT>" in redacted


def test_a_foreign_identifier_respects_the_score_threshold(analyzer):
    """A foreign identifier below the threshold is dropped and one above it is kept when nothing intersects it."""
    analyzer.scores = {"DE_SOCIAL_SECURITY": 0.6, "DE_PASSPORT": 0.9}
    settings = Settings(score_threshold=0.8)

    redacted = anonymizer.redact_text(
        "Personalausweis: L01X00T44\nRentenversicherungsnummer: 15070649C103",
        language="en",
        foreign_identifiers=True,
        settings=settings,
    )

    assert "15070649C103" in redacted
    assert "DE_SOCIAL_SECURITY" not in redacted
    assert "<DE_PASSPORT>" in redacted
    assert "L01X00T44" not in redacted


def test_settings_are_applied_once_per_analysis_not_once_per_chunk(monkeypatch):
    """With foreign identifiers, the settings run once on the whole text, whatever the number of chunks."""
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (DateOverlapAnalyzer(), AnonymizerEngine()))
    settings = Settings(ignored_entity_types=frozenset({"DATE_TIME"}))
    calls = 0
    original = anonymizer._apply_settings

    def counting(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    def redactions(text):
        """The number of calls of the settings during one redaction of ``text``, and its output."""
        nonlocal calls
        calls = 0
        redacted = anonymizer.redact_text(text, language="en", foreign_identifiers=True, settings=settings)
        return calls, redacted

    monkeypatch.setattr(anonymizer, "_apply_settings", counting)
    line = "Rentenversicherungsnummer: 15070649C103\n"
    long_text = "Ordinary text in a long file.\n" * 350 * 6 + line
    assert len(anonymizer._chunk_bounds(long_text, anonymizer.CHUNK_SIZE)) >= 6

    one_chunk, redacted = redactions(line)
    six_chunks, long_redacted = redactions(long_text)

    assert one_chunk == six_chunks == 1
    assert "<DE_SOCIAL_SECURITY>" in redacted
    assert "<DE_SOCIAL_SECURITY>" in long_redacted
    assert "15070649C103" not in long_redacted


class EveryOccurrenceAnalyzer(IdentifierAnalyzer):
    """Stand-in that finds every occurrence of what it knows, in the chunk it is given."""

    found = {"Anna": "PERSON", "L01X00T44": "DE_PASSPORT"}

    def analyze(self, text, language, entities=None, score_threshold=None, nlp_artifacts=None):
        results = []
        for value, kind in self.found.items():
            if kind not in self.entities[language] or (entities is not None and kind not in entities):
                continue
            position = 0
            while (position := text.find(value, position)) != -1:
                results.append(RecognizerResult(kind, position, position + len(value), self.scores.get(kind, 1.0)))
                position += len(value)
        return results


def test_a_candidate_of_another_language_meets_the_results_of_its_own_chunk_only(monkeypatch):
    """Each candidate of another language is compared with the results of its own chunk, not of the whole file."""
    calls = 0
    intersects = RecognizerResult.intersects

    def counting(self, other):
        nonlocal calls
        calls += 1
        return intersects(self, other)

    monkeypatch.setattr(RecognizerResult, "intersects", counting)
    monkeypatch.setattr(anonymizer, "CHUNK_SIZE", 80)
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (EveryOccurrenceAnalyzer(), AnonymizerEngine()))
    # Three chunks of five lines of sixteen characters: 6, 1 and 2 names and 1, 3 and 2 identifiers, none overlapping.
    filler = "...............\n"
    text = (
        "Anna and Anna..\n" * 3
        + "L01X00T44......\n"
        + filler
        + "Anna L01X00T44.\n"
        + "L01X00T44......\n" * 2
        + filler * 2
        + "Anna and Anna..\n"
        + "L01X00T44......\n" * 2
        + filler * 2
    )
    bounds = anonymizer._chunk_bounds(text, anonymizer.CHUNK_SIZE)
    assert len(bounds) == 3
    assert [text[start:end].count("Anna") for start, end in bounds] == [6, 1, 2]
    assert [text[start:end].count("L01X00T44") for start, end in bounds] == [1, 3, 2]

    redacted = anonymizer.redact_text(text, language="en", foreign_identifiers=True)

    assert calls == 6 * 1 + 1 * 3 + 2 * 2
    assert redacted.count("<PERSON>") == 6 + 1 + 2
    assert redacted.count("<DE_PASSPORT>") == 1 + 3 + 2
    assert "Anna" not in redacted
    assert "L01X00T44" not in redacted


class ThreeLanguageAnalyzer(IdentifierAnalyzer):
    """Stand-in with a third language: German reads the first digits of a French social security number as a tax id."""

    supported_languages = ["en", "de", "fr"]
    entities = {"en": {"PERSON"}, "de": {"PERSON", "DE_TAX_ID"}, "fr": {"FR_SOCIAL_SECURITY"}}
    found = {"18412764510": "DE_TAX_ID", "184127645108946": "FR_SOCIAL_SECURITY"}
    scores = {"DE_TAX_ID": 0.9, "FR_SOCIAL_SECURITY": 0.6}


def test_an_ignored_identifier_of_another_language_does_not_hide_one_of_a_third(monkeypatch):
    """A candidate of another language that the settings drop must not push out an identifier of a third one."""
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (ThreeLanguageAnalyzer(), AnonymizerEngine()))
    settings = Settings(ignored_entity_types=frozenset({"DE_TAX_ID"}))

    redacted = anonymizer.redact_text(
        "Numéro de sécurité sociale : 184127645108946", language="en", foreign_identifiers=True, settings=settings
    )

    assert redacted == "Numéro de sécurité sociale : <FR_SOCIAL_SECURITY>"
    assert "184127645108946" not in redacted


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


def test_pseudonymize_action_lets_the_text_decide_the_language(monkeypatch):
    """The pseudonymize action, too, passes no language and asks for the identifiers of every language."""
    calls, uploaded = [], []
    monkeypatch.setattr(
        batch, "pseudonymize_text", lambda text, **kwargs: calls.append(kwargs) or ("pseudonymized", {})
    )
    node = SimpleNamespace(
        name="letter.txt", user_path="/letter.txt", is_dir=False, info=SimpleNamespace(size=len(LETTER.encode()))
    )
    nc = SimpleNamespace(
        files=SimpleNamespace(
            by_id=lambda file_id: node,
            by_path=lambda path: (_ for _ in ()).throw(NextcloudException(404, "Not Found")),
            download=lambda node: LETTER.encode(),
            upload=lambda path, text: uploaded.append((path, text)),
        ),
        appconfig_ex=SimpleNamespace(get_values=lambda keys: []),
        notifications=SimpleNamespace(create=lambda *args: None),
    )

    main.pseudonymize_file(nc, SimpleNamespace(fileId=7, name="letter.txt"))

    assert calls == [{"language": None, "foreign_identifiers": True, "settings": Settings()}]
    assert uploaded == [
        ("/letter (pseudonymized).txt", "pseudonymized"),
        ("/letter (pseudonymized).txt.mapping.json", "{}"),
    ]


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


@pytest.mark.skipif(
    not all(is_package(model) for model in anonymizer.LANGUAGE_MODELS.values()),
    reason="the English and German spaCy models are not installed",
)
def test_german_identifiers_in_an_english_letter_are_pseudonymized(monkeypatch):
    """End to end with the spaCy engine: neither identifier stays in the pseudonymized letter."""
    monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, anonymizer.ENGINE_SPACY)

    pseudonymized, mapping = anonymizer.pseudonymize_text(LETTER, language=None, foreign_identifiers=True)

    for identifier in GERMAN_IDENTIFIERS:
        assert identifier not in pseudonymized
        assert identifier in mapping.values()
