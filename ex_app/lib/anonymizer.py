# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""PII detection and redaction using Presidio.

Entities are detected by the GLiNER model by default, with the spaCy NER recognizer kept as a
fallback engine when GLiNER is disabled or fails to load. English and German are supported;
German adds its own spaCy model and the DE_* recognizer pack.
"""

import copy
import json
import logging
import os
import re
import threading
import time
from collections.abc import Callable, Iterator
from itertools import chain
from pathlib import Path

from config import Settings, filter_results
from presidio_analyzer import AnalyzerEngine, EntityRecognizer, PatternRecognizer, RecognizerResult
from presidio_analyzer.nlp_engine import NlpArtifacts, NlpEngineProvider
from presidio_analyzer.predefined_recognizers import (
    CreditCardRecognizer,
    DeBsnrRecognizer,
    DeFuehrerscheinRecognizer,
    DeHandelsregisterRecognizer,
    DeHealthInsuranceRecognizer,
    DeIdCardRecognizer,
    DeKfzRecognizer,
    DeLanrRecognizer,
    DePassportRecognizer,
    DeSocialSecurityRecognizer,
    DeTaxIdRecognizer,
    DeTaxNumberRecognizer,
    DeVatIdRecognizer,
    GLiNERRecognizer,
    SpacyRecognizer,
)
from presidio_analyzer.recognizer_registry import RecognizerRegistry
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import EngineResult, OperatorConfig, OperatorResult
from py3langid.langid import MODEL_FILE, LanguageIdentifier
from spacy.util import is_package
from tqdm import tqdm

ProgressCallback = Callable[[float], None]

LOGGER = logging.getLogger(__name__)

# Detection engine selection: ENGINE_GLINER (default) or ENGINE_SPACY.
ENGINE_ENV_VAR = "TEXT_ANONYMIZER_ENGINE"
# Whether an unknown value of the engine variable was reported in this process.
_UNKNOWN_ENGINE_REPORTED = False
ENGINE_GLINER = "gliner"
ENGINE_SPACY = "spacy"

# Zero-shot PII model, Apache-2.0, multilingual, runs on CPU. Its entity labels are mapped to
# Presidio types; labels without a Presidio equivalent (e.g. "passport number") are omitted
# because the country-specific regex recognizers with checksums cover those IDs more precisely.
# The labels of NRP and DATE_TIME stand for two types that the spaCy NER delivers as well.
GLINER_MODEL = "urchade/gliner_multi_pii-v1"
GLINER_ENTITY_MAPPING = {
    "person": "PERSON",
    "name": "PERSON",
    "organization": "ORGANIZATION",
    "location": "LOCATION",
    "address": "LOCATION",
    "date of birth": "DATE_TIME",
    "date": "DATE_TIME",
    "time": "DATE_TIME",
    "nationality": "NRP",
    "religion": "NRP",
    "political group": "NRP",
    "phone number": "PHONE_NUMBER",
    "mobile phone number": "PHONE_NUMBER",
    "landline phone number": "PHONE_NUMBER",
    "fax number": "PHONE_NUMBER",
    "email": "EMAIL_ADDRESS",
    "email address": "EMAIL_ADDRESS",
    "iban": "IBAN_CODE",
    "credit card number": "CREDIT_CARD",
    "bank account number": "BANK_ACCOUNT",
    "ip address": "IP_ADDRESS",
    "username": "USERNAME",
    "social media handle": "USERNAME",
    "medication": "MEDICATION",
    "medical condition": "MEDICAL_CONDITION",
    "blood type": "BLOOD_TYPE",
}

LANGUAGE_MODELS = {"en": "en_core_web_lg", "de": "de_core_news_lg"}
# German recognizer pack shipped with Presidio 2.2.363+. DePlzRecognizer is left out: a German
# postal code matches any five digits, and the official Presidio German recipe flags it as a
# false-positive risk unless detection thresholds are tuned.
GERMAN_RECOGNIZERS = (
    DeBsnrRecognizer,
    DeFuehrerscheinRecognizer,
    DeHandelsregisterRecognizer,
    DeHealthInsuranceRecognizer,
    DeIdCardRecognizer,
    DeKfzRecognizer,
    DeLanrRecognizer,
    DePassportRecognizer,
    DeSocialSecurityRecognizer,
    DeTaxIdRecognizer,
    DeTaxNumberRecognizer,
    DeVatIdRecognizer,
)
# The types the spaCy NER keeps delivering next to the GLiNER model, and the languages whose model has the
# labels behind them: en_core_web_lg emits NORP, DATE and TIME. de_core_news_lg emits PER, LOC, ORG and MISC
# only, so German gets both types from the GLiNER model alone.
GLINER_SPACY_ENTITIES = ("NRP", "DATE_TIME")
GLINER_SPACY_LANGUAGES = ("en",)
# Presidio's default configuration registers the credit card recognizer for en, es, it and pl.
# Presidio matches the German licence plate pattern regardless of case, so ordinary German phrases such as
# "ist um 10" or "uns um 10" count as plates. Plates are written in capitals, so the pattern is matched with the
# case it has: lowercase plates are no longer found.
KFZ_REGEX_FLAGS = re.DOTALL | re.MULTILINE
GERMAN_CARD_CONTEXT = [
    "kreditkarte",
    "kreditkartennummer",
    "kartennummer",
    "ec-karte",
    "girocard",
    "maestro",
    "visa",
    "mastercard",
    "amex",
]

# Seconds to wait before the GLiNER model is loaded again after a failed attempt; the last
# value then repeats.
GLINER_RETRY_DELAYS = (60, 300, 1800, 3600)

_LOCK = threading.Lock()
# Held for as long as a download of the model runs. It is always taken before ``_LOCK`` and never after it:
# ``download_model`` takes no other lock.
_DOWNLOAD_LOCK = threading.Lock()
_ENGINES: tuple[AnalyzerEngine, AnonymizerEngine] | None = None
# The engine in use and, while GLiNER is the requested engine but could not be loaded, the error.
_ENGINE_STATE: tuple[str, str | None] = (ENGINE_SPACY, None)
# When the GLiNER model is loaded again, and how many attempts have failed so far.
_NEXT_GLINER_ATTEMPT: tuple[float, int] | None = None
_GLINER_RETRY_RUNNING = False
# The language detector is loaded once, under a lock of its own.
_IDENTIFIER_LOCK = threading.Lock()
_IDENTIFIER: LanguageIdentifier | None = None
# The detector's label for text without linguistic content, such as a line of digits.
NO_LANGUAGE = "zxx"
# When the top label is not a supported language, the most probable supported language is taken only if it is at
# least this fraction as probable as the top label and this many times as probable as every other supported language.
RUNNER_UP_CLOSENESS = 0.5
RUNNER_UP_LEAD = 2.5
_KEEP_OPERATORS = {"DEFAULT": OperatorConfig("keep")}
# Entity types that turn up in ordinary sentences without identifying anyone, so contains_pii does not count them.
NON_IDENTIFYING_TYPES = frozenset({"DATE_TIME", "URL"})
# Analysis time grows faster than text length, and spaCy rejects texts over 1,000,000 characters.
CHUNK_SIZE = 10_000
# The lowest score at which a match of the other language's recognizers counts. Presidio scores a pattern
# with its strength and returns everything above 0, so any 8 to 17 digits is a US bank account number at
# 0.05. A pattern of the other language counts from the strength Presidio calls "medium" on, or when a
# context word of its recognizer lifts it there; a checksum gives 1.0. The text's own language keeps
# Presidio's default, as its context words are in the text.
FOREIGN_MIN_SCORE = 0.5


def _requested_engine() -> str:
    """Read the detection engine choice from the environment, defaulting to GLiNER. An empty value is no choice."""
    global _UNKNOWN_ENGINE_REPORTED
    engine = os.environ.get(ENGINE_ENV_VAR, "").strip().lower()
    if not engine:
        return ENGINE_GLINER
    if engine not in (ENGINE_GLINER, ENGINE_SPACY):
        if not _UNKNOWN_ENGINE_REPORTED:
            _UNKNOWN_ENGINE_REPORTED = True
            LOGGER.warning("Unknown %s value %r, using the %s engine", ENGINE_ENV_VAR, engine, ENGINE_GLINER)
        return ENGINE_GLINER
    return engine


def _supported_languages() -> list[str]:
    """List the languages that have an installed spaCy model, always including English."""
    languages = ["en"]
    if is_package(LANGUAGE_MODELS["de"]):
        languages.append("de")
    else:
        LOGGER.warning(
            "The %s model is not installed, German texts are analyzed with the English pipeline",
            LANGUAGE_MODELS["de"],
        )
    return languages


def model_cache_dir() -> str | None:
    """The persistent storage of the app, which survives updates, or None for huggingface_hub's cache.

    AppAPI mounts the storage and passes its path in the environment; without it, for example in
    a development setup, the model is cached where huggingface_hub puts it by default.
    """
    return os.environ.get("APP_PERSISTENT_STORAGE")


def _tokenizer_name(model_dir: str) -> str:
    """The repository of the tokenizer, which the configuration of the model names."""
    config = Path(model_dir, "gliner_config.json")
    return json.loads(config.read_text(encoding="utf-8"))["model_name"]


def _hub_api() -> tuple[Callable, type]:
    """huggingface_hub's ``snapshot_download`` and transformers' ``AutoTokenizer``.

    Only the download needs the two packages, so they are imported here and not with the module: the spaCy
    engine and its fallback start without them.
    """
    from huggingface_hub import snapshot_download  # pylint: disable=import-outside-toplevel
    from transformers import AutoTokenizer  # pylint: disable=import-outside-toplevel

    return snapshot_download, AutoTokenizer


def _model_in_storage(cache_dir: str | None) -> bool:
    """Whether the model and its tokenizer are complete in the storage; this asks the Hub nothing."""
    snapshot_download, tokenizer_class = _hub_api()
    try:
        model_dir = snapshot_download(GLINER_MODEL, cache_dir=cache_dir, local_files_only=True)
        tokenizer_class.from_pretrained(_tokenizer_name(model_dir), cache_dir=cache_dir, local_files_only=True)
    except Exception:
        return False
    return True


def download_model(on_progress: Callable[[float], None]) -> bool:
    """Download the GLiNER model and its tokenizer into the persistent storage of the app.

    Only what is missing is downloaded: a model that is complete in the storage is left alone and costs no
    network. A later load of the model then needs none either. ``on_progress`` gets the percentage of the
    model's bytes that are on disk, each percent once, so it never drops back. Nothing is downloaded when the
    spaCy engine is selected.
    """
    if _requested_engine() != ENGINE_GLINER:
        return False
    snapshot_download, tokenizer_class = _hub_api()
    # One download at a time: the init, the start of the app and a retry may ask for the model together.
    with _DOWNLOAD_LOCK:
        cache_dir = model_cache_dir()
        if not _model_in_storage(cache_dir):
            # A dry run tells the size of every file, which the bars cannot: their totals grow as files start.
            files = snapshot_download(GLINER_MODEL, cache_dir=cache_dir, dry_run=True)
            total = sum(file.file_size or 0 for file in files)
            bytes_seen = 0
            reported = -1

            class DownloadProgress(tqdm):
                """The bars huggingface_hub draws for the download; the two of them counted in bytes are read."""

                def __init__(self, *args, **kwargs):
                    self._counts_bytes = kwargs.get("unit") == "B"
                    super().__init__(*args, **kwargs)

                def display(self, msg=None, pos=None):
                    super().display(msg, pos)
                    nonlocal bytes_seen, reported
                    if self._counts_bytes and total:
                        bytes_seen = max(bytes_seen, self.n)
                        percent = int(bytes_seen / total * 100)
                        if percent > reported:
                            reported = percent
                            on_progress(percent)

            model_dir = snapshot_download(GLINER_MODEL, cache_dir=cache_dir, tqdm_class=DownloadProgress)
            # The tokenizer is a repository of its own, named in the model's configuration.
            tokenizer_class.from_pretrained(_tokenizer_name(model_dir), cache_dir=cache_dir)
    return True


def _build_gliner_recognizers(languages: list[str]) -> list[GLiNERRecognizer]:
    """One GLiNER recognizer per language. The first loads the model, the others share it.

    The constructor of every recognizer loads the model itself (``EntityRecognizer.__init__`` calls
    ``load()``), so the other languages are shallow copies of the first recognizer: apart from the
    language all of their attributes are equal, and they share the loaded model.

    The model is read from the storage only, so that no request and no load waits for a download.
    ``download_model`` fetches what is missing from the Hub.
    """
    first = GLiNERRecognizer(
        supported_language=languages[0],
        model_name=GLINER_MODEL,
        entity_mapping=GLINER_ENTITY_MAPPING,
        flat_ner=False,
        multi_label=True,
        map_location="cpu",
        cache_dir=model_cache_dir(),
        local_files_only=True,
    )
    recognizers = [first]
    for language in languages[1:]:
        recognizer = copy.copy(first)
        recognizer.supported_language = language
        recognizers.append(recognizer)
    return recognizers


def _use_gliner(analyzer: AnalyzerEngine, recognizers: list[GLiNERRecognizer]) -> None:
    """Register the GLiNER recognizers and reduce the spaCy NER of English to NRP and DATE_TIME.

    The spaCy pipeline runs for every engine, so its spans of these two types come at no cost as a
    second source next to the labels of the model.
    """
    registry = analyzer.registry
    registry.remove_recognizer("SpacyRecognizer")
    for language in GLINER_SPACY_LANGUAGES:
        registry.add_recognizer(SpacyRecognizer(supported_language=language, supported_entities=list(GLINER_SPACY_ENTITIES)))
    for recognizer in recognizers:
        registry.add_recognizer(recognizer)


def _warn_gliner_failed() -> None:
    """Log the failed load of the GLiNER model that is being handled, with its traceback."""
    LOGGER.warning(
        "The GLiNER model %s could not be loaded, using the spaCy detection engine", GLINER_MODEL, exc_info=True
    )


def _enable_gliner(analyzer: AnalyzerEngine, languages: list[str]) -> bool:
    """Switch the analyzer to the GLiNER engine: one recognizer per language, sharing one loaded model.

    If loading fails (the model is missing or cannot be loaded), the spaCy recognizers are kept as the
    fallback engine and the load is tried again later. Without the gliner package no attempt can succeed,
    so none is made.
    """
    try:
        recognizers = _build_gliner_recognizers(languages)
    except Exception as error:
        _warn_gliner_failed()
        # This load read the storage only: a model that is not there is fetched at once.
        _schedule_gliner_retry(error, immediate=isinstance(error, FileNotFoundError))
        return False

    _use_gliner(analyzer, recognizers)
    return True


def _nlp_configuration(languages: list[str]) -> dict:
    """The configuration of the spaCy engine for ``languages``, built on Presidio's default one.

    A configuration given to ``NlpEngineProvider`` takes the place of Presidio's ``default.yaml`` as a whole,
    the file ``AnalyzerEngine()`` reads. Its NER settings are kept: the labels with many false positives are
    ignored and the others are mapped to Presidio's types. MISC is ignored as well: ``de_core_news_lg`` emits it
    for events, products, languages and the like, and it has no Presidio type.
    """
    configuration = NlpEngineProvider().nlp_configuration
    configuration["models"] = [
        {"lang_code": language, "model_name": LANGUAGE_MODELS[language]} for language in languages
    ]
    labels_to_ignore = configuration["ner_model_configuration"]["labels_to_ignore"]
    if "MISC" not in labels_to_ignore:
        labels_to_ignore.append("MISC")
    return configuration


def german_recognizers() -> list[EntityRecognizer]:
    """The recognizers added for German: Presidio's German pack, licence plates matched by case, and credit cards."""
    recognizers: list[EntityRecognizer] = []
    for recognizer_class in GERMAN_RECOGNIZERS:
        recognizer = recognizer_class(supported_language="de")
        if recognizer_class is DeKfzRecognizer:
            # The recognizer takes no flags; Presidio compiles its patterns with these when it matches.
            recognizer.global_regex_flags = KFZ_REGEX_FLAGS
        recognizers.append(recognizer)
    recognizers.append(CreditCardRecognizer(supported_language="de", context=GERMAN_CARD_CONTEXT))
    return recognizers


def _build_engines() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    """Create the analyzer and anonymizer with the recognizer set for every supported language."""
    global _ENGINE_STATE
    languages = _supported_languages()
    nlp_engine = NlpEngineProvider(nlp_configuration=_nlp_configuration(languages)).create_engine()
    analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=languages)
    if "de" in languages:
        for recognizer in german_recognizers():
            analyzer.registry.add_recognizer(recognizer)
    # The spaCy engine keeps the recognizer configuration built above: the German recognizers
    # stay active whenever the German spaCy model is installed, so it differs from the GLiNER
    # engine only by the missing zero-shot model.
    engine = ENGINE_SPACY
    if _requested_engine() == ENGINE_GLINER and _enable_gliner(analyzer, languages):
        engine = ENGINE_GLINER
        _ENGINE_STATE = (ENGINE_GLINER, None)
    LOGGER.info("Detection engine: %s (languages: %s)", engine, languages)
    return analyzer, AnonymizerEngine()


def _schedule_gliner_retry(error: Exception, immediate: bool = False) -> None:
    """Remember a failed GLiNER load and when to try again. Called with ``_LOCK`` held.

    With ``immediate``, the load that failed read the storage only and found no model: fetching it is the
    first attempt, which is due at once. Every failed attempt then waits longer, whatever its error. The
    class tells the two apart only on the storage-only load: huggingface_hub raises a FileNotFoundError
    for a model that is not in the storage and for a Hub that cannot be reached alike.
    """
    global _NEXT_GLINER_ATTEMPT, _ENGINE_STATE
    error_class = type(error).__name__
    recorded = _ENGINE_STATE[1]
    if recorded is None or recorded.split(":", 1)[0] != error_class:
        _ENGINE_STATE = (ENGINE_SPACY, f"{error_class}: {error}")
    if isinstance(error, ImportError):
        # Without the gliner package no attempt can succeed.
        _NEXT_GLINER_ATTEMPT = None
        return
    if immediate:
        _NEXT_GLINER_ATTEMPT = (time.monotonic(), 0)
        return
    failures = 0 if _NEXT_GLINER_ATTEMPT is None else _NEXT_GLINER_ATTEMPT[1]
    delay = GLINER_RETRY_DELAYS[min(failures, len(GLINER_RETRY_DELAYS) - 1)]
    _NEXT_GLINER_ATTEMPT = (time.monotonic() + delay, failures + 1)
    LOGGER.warning("The GLiNER model will be loaded again in %d s", delay)


def _get_engines() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    """The Presidio engines, built on first use as loading the models takes several seconds."""
    global _ENGINES
    with _LOCK:
        if _ENGINES is None:
            _ENGINES = _build_engines()
        engines = _ENGINES
        _start_gliner_retry()
    return engines


def _start_gliner_retry() -> None:
    """Load the GLiNER model in the background if a failed load is due. Called with ``_LOCK`` held."""
    global _GLINER_RETRY_RUNNING
    if _NEXT_GLINER_ATTEMPT is None or _GLINER_RETRY_RUNNING or time.monotonic() < _NEXT_GLINER_ATTEMPT[0]:
        return
    _GLINER_RETRY_RUNNING = True
    threading.Thread(target=_retry_gliner, args=(_ENGINES,), daemon=True).start()


def _retry_gliner(fallback: tuple[AnalyzerEngine, AnonymizerEngine]) -> None:
    """Load the GLiNER model while requests keep using the fallback, then replace it in one step.

    ``download_model`` fetches the model under the download lock, as the init does: a retry that starts
    while the init still downloads waits for it and then finds the model in the storage.
    """
    global _NEXT_GLINER_ATTEMPT, _ENGINE_STATE, _GLINER_RETRY_RUNNING, _ENGINES
    fallback_analyzer, anonymizer_engine = fallback
    languages = fallback_analyzer.supported_languages
    try:
        download_model(lambda percent: None)
        recognizers = _build_gliner_recognizers(languages)
        # A new analyzer over the loaded spaCy models: a request that already holds the fallback
        # analyzer finishes with it, and no recognizer is removed from an analyzer in use.
        registry = RecognizerRegistry(
            recognizers=[r for r in fallback_analyzer.registry.recognizers if r.name != "SpacyRecognizer"],
            supported_languages=languages,
        )
        analyzer = AnalyzerEngine(nlp_engine=fallback_analyzer.nlp_engine, registry=registry, supported_languages=languages)
        _use_gliner(analyzer, recognizers)
    except Exception as error:
        _warn_gliner_failed()
        with _LOCK:
            _schedule_gliner_retry(error)
    else:
        LOGGER.info("The GLiNER model %s is loaded, using the GLiNER detection engine", GLINER_MODEL)
        with _LOCK:
            _ENGINES = (analyzer, anonymizer_engine)
            _NEXT_GLINER_ATTEMPT = None
            _ENGINE_STATE = (ENGINE_GLINER, None)
    finally:
        with _LOCK:
            _GLINER_RETRY_RUNNING = False


def engine_state() -> tuple[str, str | None]:
    """The engine in use and, while GLiNER could not be loaded, the error of its first failed load."""
    return _ENGINE_STATE


def _resolve_language(language: str, supported: list[str]) -> str:
    """Fall back to English for languages without an installed model, so requests never fail."""
    if language not in supported:
        LOGGER.warning(
            "Language %r is not supported (installed: %s), analyzing the text as English",
            language,
            supported,
        )
        return "en"
    return language


def _chunk_bounds(text: str, max_size: int) -> list[tuple[int, int]]:
    """Split ``text`` into ``(start, end)`` ranges of at most ``max_size`` characters.

    Ranges end after the last line break in the window, or after the last space or tab if there is none, so that
    entities are rarely cut in two.
    """
    bounds = []
    start = 0
    while len(text) - start > max_size:
        window = text[start : start + max_size]
        cut = window.rfind("\n") + 1 or max(window.rfind(" "), window.rfind("\t")) + 1 or max_size
        bounds.append((start, start + cut))
        start += cut
    bounds.append((start, len(text)))
    return bounds


def _analyze_chunks(
    analyzer: AnalyzerEngine,
    text: str,
    language: str,
    on_progress: ProgressCallback | None,
    foreign_identifiers: bool = False,
) -> Iterator[tuple[int, int, list[RecognizerResult], dict[str, list[RecognizerResult]]]]:
    """Yield ``(start, end, results, foreign_results)`` for each chunk ``text[start:end]``.

    The results of the text's language and the uncompared candidates per other language are
    positioned in the chunk. Calls ``on_progress`` with the percentage of the text analyzed after
    each chunk.
    """
    language = _resolve_language(language, analyzer.supported_languages)
    foreign = _foreign_passes(analyzer, language) if foreign_identifiers else {}
    bounds = _chunk_bounds(text, CHUNK_SIZE)
    for i, (start, end) in enumerate(bounds, 1):
        chunk = text[start:end]
        artifacts = analyzer.nlp_engine.process_text(chunk, language)
        results = analyzer.analyze(text=chunk, language=language, nlp_artifacts=artifacts)
        candidates = _foreign_results(analyzer, chunk, artifacts, foreign) if foreign else {}
        if on_progress:
            on_progress(i / len(bounds) * 100)
        yield start, end, results, candidates


def detect_language(text: str, supported: list[str]) -> str | None:
    """The language of ``text`` if it is one of ``supported``, else None.

    A file has no language input, so its text decides which recognizers analyze it. The detector
    knows 139 languages: a text in a language the app does not support gets None like a text
    without words, and is analyzed as English.

    A short text is often ranked as a close relative first, such as a German identifier with its
    label as Luxembourgish, or as having no language when digits outweigh its words. The label for
    no language is skipped, and when the first label left is not supported, the most probable
    supported language is taken if it is close behind that label and clearly ahead of every other
    supported language (see ``RUNNER_UP_CLOSENESS`` and ``RUNNER_UP_LEAD``).
    """
    global _IDENTIFIER
    with _IDENTIFIER_LOCK:
        if _IDENTIFIER is None:
            _IDENTIFIER = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
        ranking = [(label, p) for label, p in _IDENTIFIER.rank(text) if label != NO_LANGUAGE]
    top, top_probability = ranking[0]
    if top in supported:
        return top
    candidates = [(label, p) for label, p in ranking if label in supported]
    if not candidates:
        return None
    (language, probability), others = candidates[0], candidates[1:]
    close = probability >= RUNNER_UP_CLOSENESS * top_probability
    ahead = all(probability >= RUNNER_UP_LEAD * p for _, p in others)
    return language if close and ahead else None


def _language_of(analyzer: AnalyzerEngine, text: str, language: str | None) -> str:
    """``language``, or with None the language of ``text`` itself, English when the analyzer does not support it."""
    if language is None:
        return detect_language(text, analyzer.supported_languages) or "en"
    return language


def _patterns_only(analyzer: AnalyzerEngine, language: str, entities: list[str]) -> bool:
    """Whether every recognizer ``language`` has for ``entities`` is a pattern recognizer.

    Patterns read nothing from the NLP model, so they can run on the artifacts of another language.
    """
    recognizers = analyzer.registry.get_recognizers(language=language, entities=entities)
    return all(type(recognizer).analyze is PatternRecognizer.analyze for recognizer in recognizers)


def _foreign_passes(analyzer: AnalyzerEngine, language: str) -> dict[str, tuple[list[str], bool]]:
    """Per other supported language, the entities only its recognizers know and whether patterns find them.

    The entities are those the text's language does not serve. The flag says whether every recognizer the
    language has for them is a pattern, which needs no model of its own.
    """
    own_entities = set(analyzer.get_supported_entities(language))
    passes = {}
    for other in analyzer.supported_languages:
        entities = [entity for entity in analyzer.get_supported_entities(other) if entity not in own_entities]
        if other != language and entities:
            passes[other] = (entities, _patterns_only(analyzer, other, entities))
    return passes


def _foreign_results(
    analyzer: AnalyzerEngine,
    chunk: str,
    artifacts: NlpArtifacts,
    foreign: dict[str, tuple[list[str], bool]],
) -> dict[str, list[RecognizerResult]]:
    """Run the passes of the other languages on ``chunk`` and return their candidates per language."""
    # A recognizer that needs a model gets no artifacts here, and Presidio runs the model of its own
    # language.
    return {
        other: analyzer.analyze(
            text=chunk,
            language=other,
            entities=entities,
            score_threshold=FOREIGN_MIN_SCORE,
            nlp_artifacts=artifacts if patterns_only else None,
        )
        for other, (entities, patterns_only) in foreign.items()
    }


def _kept_foreign_results(
    found: list[RecognizerResult],
    candidates: dict[str, list[RecognizerResult]],
) -> dict[str, list[RecognizerResult]]:
    """Per other language, the identifiers that stay over the kept results of the text's language.

    A result of another language is kept unless an intersecting span was found already, by the text's language
    or by a language before it, at least as confidently. ``found`` and the candidates lie in one chunk, so a
    candidate meets only what lies there.
    """
    kept: dict[str, list[RecognizerResult]] = {}
    known = list(found)
    for other, other_results in candidates.items():
        kept[other] = [
            result
            for result in other_results
            if all(result.score > own.score for own in known if result.intersects(own))
        ]
        known.extend(kept[other])
    return kept


def _shift_results(results: list[RecognizerResult], offset: int) -> list[RecognizerResult]:
    """Shift every result's start and end by ``offset`` and return the list."""
    for result in results:
        result.start += offset
        result.end += offset
    return results


def _analyze(  # pylint: disable=too-many-positional-arguments
    analyzer: AnalyzerEngine,
    text: str,
    language: str,
    on_progress: ProgressCallback | None,
    foreign_identifiers: bool = False,
    settings: Settings | None = None,
) -> list[RecognizerResult]:
    """Analyze ``text`` chunk by chunk, returning the results with their positions in the whole text.

    The language is resolved against the analyzer's supported languages, so a request for an
    unsupported language falls back to English instead of failing the task. With
    ``foreign_identifiers``, every other supported language adds the identifiers that only its
    recognizers know, from ``FOREIGN_MIN_SCORE`` on, except over a span that the text's own language
    found, among those ``settings`` keep, at least as confidently. They are patterns, which run on
    the artifacts of the text's language, so no model of another language runs.

    Given ``settings``, they are applied once, to the whole text, over the results of the text's
    language together with the candidates of the other languages, and what they keep is compared
    chunk by chunk: the returned results are final, the kept identifiers of the other languages
    included. Without ``settings``, the results are raw and the caller filters them.
    """
    chunks = [
        (
            _shift_results(chunk_results, start),
            {other: _shift_results(other_results, start) for other, other_results in chunk_foreign.items()},
        )
        for start, _, chunk_results, chunk_foreign in _analyze_chunks(
            analyzer, text, language, on_progress, foreign_identifiers
        )
    ]
    everything = [result for own, foreign in chunks for result in chain(own, *foreign.values())]
    kept = set(map(id, _apply_settings(everything, text, settings)))
    return _settled_results(chunks, kept)


def _among(results: list[RecognizerResult], kept: set[int]) -> list[RecognizerResult]:
    """The results of ``results`` that are among ``kept``, by identity.

    ``kept`` holds the identities of the results the settings kept. The filter builds new lists and returns the
    very objects it was given, so identity tells a kept result from a dropped one.
    """
    return [result for result in results if id(result) in kept]


def _settled_results(
    chunks: list[tuple[list[RecognizerResult], dict[str, list[RecognizerResult]]]],
    kept: set[int],
) -> list[RecognizerResult]:
    """Return what remains of ``chunks`` once the candidates are compared.

    Each chunk holds the results of the text's language and the candidates per other language, positioned in the
    whole text; only those among ``kept`` remain. A candidate that remains is compared within its own chunk only.
    Chunks do not overlap, so it meets exactly what it would meet over the whole text. The results of the text's
    language come first, then each language's kept identifiers.
    """
    results: list[RecognizerResult] = []
    added: dict[str, list[RecognizerResult]] = {}
    for own, foreign in chunks:
        kept_own = _among(own, kept)
        results.extend(kept_own)
        kept_foreign = {other: _among(candidates, kept) for other, candidates in foreign.items()}
        for other, stayed in _kept_foreign_results(kept_own, kept_foreign).items():
            added.setdefault(other, []).extend(stayed)
    for stayed in added.values():
        results.extend(stayed)
    return results


def _anonymize(
    anonymizer: AnonymizerEngine,
    text: str,
    results: list[RecognizerResult],
    operators: dict[str, OperatorConfig] | None = None,
) -> EngineResult:
    """Return the Presidio pass the tasks share: the overlaps in ``results`` resolved, then the operators run.

    ``operators`` defaults to the replace operators of the redaction; the keep operators leave the text of every
    entity in place. The entities are the same for both. With the keep operators the text of the result is what
    the operators rebuild: ``text`` itself unless two of the entities overlap, as their shared part is written
    twice then and the offsets are counted from the rebuilt text.
    """
    return anonymizer.anonymize(text=text, analyzer_results=results, operators=operators)


def _resolve_overlaps(
    anonymizer: AnonymizerEngine, text: str, results: list[RecognizerResult]
) -> list[OperatorResult]:
    """Return the entities the redaction replaces in ``results``, each with the text it has in ``text``.

    They come out of the resolution ``redact_text`` runs, through :func:`_anonymize` with the keep operators: a
    match contained in another is dropped, matches of one type that intersect become one, and so do neighbours of
    one type that only spaces separate. Their offsets address the text the keep operators rebuild, which is not
    ``text`` once two of the entities overlap (see :func:`_anonymize`).
    """
    return _anonymize(anonymizer, text, results, _KEEP_OPERATORS).items


def _drop_outscored_urls(results: list[RecognizerResult]) -> list[RecognizerResult]:
    """Leave out the URL matches that hold an entity of an identifying type with a higher score than the URL's.

    The Presidio resolution drops a match contained in another whatever the scores, so such a URL would hide the
    entity. A URL holding only weaker matches, e.g. an order number in its path, stays and keeps hiding them.
    """
    return [
        result
        for result in results
        if result.entity_type != "URL"
        or not any(
            inner.entity_type not in NON_IDENTIFYING_TYPES and inner.contained_in(result) and inner.score > result.score
            for inner in results
        )
    ]


def _apply_settings(
    results: list[RecognizerResult], text: str, settings: Settings | None
) -> list[RecognizerResult]:
    """Filter raw analyzer results by ``settings``; ``None`` or the built-in defaults leave
    the results untouched, so an unconfigured deployment runs the same unfiltered analysis
    with or without the settings layer."""
    if settings is None or settings == Settings():
        return results
    return filter_results(results, text, settings)


def detect_pii(
    text: str,
    language: str | None = "en",
    on_progress: ProgressCallback | None = None,
    foreign_identifiers: bool = False,
    settings: Settings | None = None,
) -> str:
    """List each distinct PII entity in ``text`` as a ``TYPE: value`` line, in order of first appearance.

    Overlapping entities are resolved the same way as in :func:`redact_text`, so the list matches what would be
    redacted. Returns an empty string if no PII was found. ``language=None`` takes the language of the text itself.
    ``language`` and ``foreign_identifiers`` choose the recognizers as in :func:`redact_text`.
    """
    analyzer, anonymizer = _get_engines()
    language = _language_of(analyzer, text, language)
    results = _analyze(analyzer, text, language, on_progress, foreign_identifiers, settings)
    items = _resolve_overlaps(anonymizer, text, results)
    entities = dict.fromkeys((item.entity_type, item.text) for item in sorted(items, key=lambda item: item.start))
    return "\n".join(f"{entity_type}: {value}" for entity_type, value in entities)


def contains_pii(
    text: str,
    language: str | None = "en",
    on_progress: ProgressCallback | None = None,
    foreign_identifiers: bool = False,
    settings: Settings | None = None,
) -> bool:
    """Return whether ``text`` holds an entity that can identify a person.

    The results that ``settings`` suppress are left out first, as in :func:`detect_pii`. Overlapping entities are
    resolved as in :func:`detect_pii` before ``NON_IDENTIFYING_TYPES`` are left out, so the answer agrees with what
    the other tasks report, with one difference: a URL match holding an identifying entity with a higher score is
    left out of the resolution first, as the Presidio resolution would otherwise let the URL hide that entity, e.g.
    an email address in the link's query, which the other tasks report and replace only as part of the URL. The
    chunks after the first one holding a counted entity are not analyzed, and the progress is reported as complete.
    ``language=None`` takes the language of the text itself. With ``foreign_identifiers``, the identifiers of the
    other supported languages count as well, compared with the results of the text's language as in
    :func:`redact_text`, chunk by chunk.
    """
    analyzer, anonymizer = _get_engines()
    language = _language_of(analyzer, text, language)
    for start, end, chunk_results, chunk_foreign in _analyze_chunks(
        analyzer, text, language, on_progress, foreign_identifiers
    ):
        chunk = text[start:end]
        everything = list(chain(chunk_results, *chunk_foreign.values()))
        kept_ids = set(map(id, _apply_settings(everything, chunk, settings)))
        kept = _settled_results([(chunk_results, chunk_foreign)], kept_ids)
        items = _resolve_overlaps(anonymizer, chunk, _drop_outscored_urls(kept))
        if any(item.entity_type not in NON_IDENTIFYING_TYPES for item in items):
            # The chunks after this one are left out; the last chunk has reported 100 already.
            if on_progress and end < len(text):
                on_progress(100)
            return True
    return False


def pseudonymize_text(
    text: str,
    language: str | None = "en",
    on_progress: ProgressCallback | None = None,
    foreign_identifiers: bool = False,
    settings: Settings | None = None,
) -> tuple[str, dict[str, str]]:
    """Replace every PII entity with a numbered placeholder per unique entity, e.g. ``<PERSON_1>``.

    Each distinct pair of entity type and value is numbered per type in order of first appearance, so the same
    value always resolves to the same placeholder. Returns the pseudonymized text and a mapping of each
    placeholder, e.g. ``<PERSON_1>``, to its original value, to be kept by the data controller for
    re-identification.

    A placeholder the text already holds is never assigned, so no key of the mapping occurs in the input and
    the original text is restored by replacing each key in the output by its value. An entity that ``settings``
    suppress stays in the text and out of the mapping. ``language`` and ``foreign_identifiers`` choose the
    recognizers as in :func:`redact_text`.
    """
    analyzer, anonymizer = _get_engines()
    language = _language_of(analyzer, text, language)
    results = _analyze(analyzer, text, language, on_progress, foreign_identifiers, settings)
    # Every bracketed token of the text, so it holds each placeholder the text already has.
    taken = set(re.findall(r"<[^<>]*>", text))
    placeholders: dict[tuple[str, str], str] = {}
    counters: dict[str, int] = {}
    for item in sorted(_resolve_overlaps(anonymizer, text, results), key=lambda item: item.start):
        key = (item.entity_type, item.text)
        if key not in placeholders:
            number = counters.get(item.entity_type, 0) + 1
            while f"<{item.entity_type}_{number}>" in taken:
                number += 1
            counters[item.entity_type] = number
            placeholders[key] = f"<{item.entity_type}_{number}>"

    def assign(entity_type: str) -> Callable[[str], str]:
        def replace(value: str) -> str:
            return placeholders[(entity_type, value)]

        return replace

    operators = {
        entity_type: OperatorConfig("custom", {"lambda": assign(entity_type)})
        for entity_type in {result.entity_type for result in results}
    }
    return (
        _anonymize(anonymizer, text, results, operators).text,
        {placeholder: value for (_, value), placeholder in placeholders.items()},
    )


def redact_text(
    text: str,
    language: str | None = "en",
    on_progress: ProgressCallback | None = None,
    foreign_identifiers: bool = False,
    settings: Settings | None = None,
) -> str:
    """Replace every PII entity in ``text`` with a placeholder naming its type, e.g. ``<PERSON>``.

    ``language=None`` takes the language of the text itself, for a text that comes without one.
    With ``foreign_identifiers``, the identifiers of the other supported languages are replaced
    as well. The analysis applies ``settings`` itself, once and to the whole text, over the entities
    of the text's language and the identifiers of the other languages alike, so what they suppress
    is left out here whatever the language that found it.
    """
    analyzer, anonymizer = _get_engines()
    language = _language_of(analyzer, text, language)
    results = _analyze(analyzer, text, language, on_progress, foreign_identifiers, settings)
    return _anonymize(anonymizer, text, results).text
