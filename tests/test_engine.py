# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
# ruff: noqa: S101

"""Tests for the detection engine: GLiNER setup and the spaCy fallback.

The NLP engine and the GLiNER model are replaced by fakes so that no spaCy model is loaded
and no model is downloaded. Tests that need real models skip themselves when those are not
installed, and they pin the engine to spaCy so that no network access happens either.
"""

import logging

import anonymizer
import pytest
from presidio_analyzer import RecognizerResult
from presidio_analyzer.nlp_engine import NlpEngineProvider
from spacy.util import is_package

ENGLISH_TEXT = "John Smith called from +1-415-555-0192."

ENGLISH_MODEL_INSTALLED = is_package("en_core_web_lg")


class FakeNlpEngine:
    """Stand-in for the spaCy engine, so that no model is loaded for the tests."""

    def __init__(self, languages):
        self.languages = list(languages)

    def is_loaded(self):
        return True

    def load(self):
        return None

    def get_supported_languages(self):
        return list(self.languages)

    def get_supported_entities(self):
        return ["DATE_TIME", "LOCATION", "NRP", "ORGANIZATION", "PERSON"]

    def process_text(self, text, language):
        return None


class FakeNlpEngineProvider(NlpEngineProvider):
    """Stand-in for NlpEngineProvider that records the configuration it is given and loads no model.

    Its constructor is Presidio's own, so that the configuration is validated and Presidio's default
    configuration is read as in production; only ``create_engine`` is replaced.
    """

    last_configuration = None

    def create_engine(self):
        FakeNlpEngineProvider.last_configuration = self.nlp_configuration
        return FakeNlpEngine([model["lang_code"] for model in self.nlp_configuration["models"]])


def make_fake_gliner(spans_by_language, load_error=None):
    """Build a GLiNERRecognizer stand-in that returns canned spans per language, with no model."""
    from presidio_analyzer import EntityRecognizer

    class FakeGlinerRecognizer(EntityRecognizer):
        def __init__(self, **kwargs):
            super().__init__(
                supported_entities=sorted(
                    {entity_type for spans in spans_by_language.values() for entity_type, _, _ in spans}
                ),
                name="GLiNERRecognizer",
                supported_language=kwargs.get("supported_language", "en"),
                version="0.0.1",
            )
            self.__dict__.update(kwargs)
            self.is_loaded = False
            self.gliner = None

        def load(self):
            if load_error is not None:
                raise load_error
            # Stands in for the loaded model instance.
            self.gliner = object()
            self.is_loaded = True

        def analyze(self, text, entities=None, nlp_artifacts=None):
            results = []
            for entity_type, value, score in spans_by_language.get(self.supported_language, []):
                if value not in text or (entities and entity_type not in entities):
                    continue
                start = text.index(value)
                results.append(
                    RecognizerResult(entity_type=entity_type, start=start, end=start + len(value), score=score)
                )
            return results

    return FakeGlinerRecognizer


def build_engines(monkeypatch, *, gliner=None):
    """Build the engines through the production path, with faked model loading.

    The returned analyzer is also cached as the module engines, so that detect_pii and
    redact_text use it directly.
    """
    monkeypatch.setattr(anonymizer, "NlpEngineProvider", FakeNlpEngineProvider)
    if gliner is not None:
        monkeypatch.setattr(anonymizer, "GLiNERRecognizer", gliner)
    engines = anonymizer._get_engines()
    assert engines is anonymizer._ENGINES
    return engines


@pytest.fixture(autouse=True)
def isolated_engines(monkeypatch):
    """Reset the engine cache and the engine selection around every test."""
    anonymizer._ENGINES = None
    FakeNlpEngineProvider.last_configuration = None
    monkeypatch.delenv(anonymizer.ENGINE_ENV_VAR, raising=False)
    yield
    anonymizer._ENGINES = None


def recognizer_names(analyzer, language=None):
    recognizers = (
        analyzer.registry.recognizers
        if language is None
        else analyzer.registry.get_recognizers(language=language, all_fields=True)
    )
    return [recognizer.name for recognizer in recognizers]


def test_gliner_engine_loads_and_detects_english_pii(monkeypatch):
    """GLiNER is the default engine, replaces the spaCy NER recognizer, and its hits are redacted."""
    fake_gliner = make_fake_gliner({"en": [("PERSON", "John Smith", 0.9)]})
    analyzer, _ = build_engines(monkeypatch, gliner=fake_gliner)

    assert recognizer_names(analyzer).count("GLiNERRecognizer") == 1
    assert "SpacyRecognizer" not in recognizer_names(analyzer)
    assert "PERSON: John Smith" in anonymizer.detect_pii(ENGLISH_TEXT)
    redacted = anonymizer.redact_text(ENGLISH_TEXT)
    assert "<PERSON>" in redacted
    assert "John Smith" not in redacted


def test_gliner_load_failure_falls_back_to_spacy(monkeypatch, caplog):
    """A GLiNER load failure keeps the spaCy NER recognizer and logs a warning."""
    fake_gliner = make_fake_gliner({}, load_error=ImportError("the gliner package is not installed"))
    with caplog.at_level(logging.WARNING, logger="anonymizer"):
        analyzer, _ = build_engines(monkeypatch, gliner=fake_gliner)

    names = recognizer_names(analyzer)
    assert names.count("GLiNERRecognizer") == 0
    assert "SpacyRecognizer" in names
    assert "spaCy detection engine" in caplog.text


def test_gliner_model_download_failure_falls_back_to_spacy(monkeypatch):
    """A model download failure (e.g. no network) is also caught and falls back to spaCy."""
    fake_gliner = make_fake_gliner({}, load_error=OSError("model download failed"))
    analyzer, _ = build_engines(monkeypatch, gliner=fake_gliner)

    names = recognizer_names(analyzer)
    assert names.count("GLiNERRecognizer") == 0
    assert "SpacyRecognizer" in names


def test_engine_env_var_selects_spacy(monkeypatch):
    """TEXT_ANONYMIZER_ENGINE=spacy keeps spaCy NER and never touches GLiNER."""
    monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, anonymizer.ENGINE_SPACY)
    called = []
    fake_gliner = make_fake_gliner({})
    fake_gliner_load = fake_gliner.load

    def spy_load(self):
        called.append(self.supported_language)
        return fake_gliner_load(self)

    fake_gliner.load = spy_load
    analyzer, _ = build_engines(monkeypatch, gliner=fake_gliner)

    names = recognizer_names(analyzer)
    assert "SpacyRecognizer" in names
    assert "GLiNERRecognizer" not in names
    assert called == []


def test_unknown_engine_value_defaults_to_gliner(monkeypatch):
    """An unknown engine value is rejected with a warning and GLiNER stays the default."""
    monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, "transformers")
    fake_gliner = make_fake_gliner({"en": [("PERSON", "John Smith", 0.9)]})
    analyzer, _ = build_engines(monkeypatch, gliner=fake_gliner)

    assert recognizer_names(analyzer).count("GLiNERRecognizer") == 1


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, anonymizer.ENGINE_GLINER),
        ("", anonymizer.ENGINE_GLINER),
        ("gliner", anonymizer.ENGINE_GLINER),
        ("Spacy", anonymizer.ENGINE_SPACY),
        (" GLINER ", anonymizer.ENGINE_GLINER),
        ("nonsense", anonymizer.ENGINE_GLINER),
    ],
)
def test_requested_engine_parsing(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv(anonymizer.ENGINE_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, value)
    assert anonymizer._requested_engine() == expected


@pytest.mark.skipif(not ENGLISH_MODEL_INSTALLED, reason="the English spaCy model is not installed")
def test_spacy_engine_detects_english_pii(monkeypatch):
    """The spaCy engine detects English PII end to end, without GLiNER and without network."""
    monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, anonymizer.ENGINE_SPACY)
    detected = anonymizer.detect_pii(ENGLISH_TEXT)
    assert "PERSON: John Smith" in detected


@pytest.mark.skipif(not ENGLISH_MODEL_INSTALLED, reason="the English spaCy model is not installed")
def test_gliner_failure_falls_back_to_working_spacy_detection(monkeypatch):
    """After a GLiNER load failure, detection still works through the real spaCy pipeline."""
    fake_gliner = make_fake_gliner({}, load_error=ImportError("the gliner package is not installed"))
    monkeypatch.setattr(anonymizer, "GLiNERRecognizer", fake_gliner)

    detected = anonymizer.detect_pii(ENGLISH_TEXT)
    assert "PERSON: John Smith" in detected
