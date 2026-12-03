# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""PII detection and redaction using Presidio."""

import re
import threading
from collections.abc import Callable, Iterator

from presidio_analyzer import AnalyzerEngine, RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig, OperatorResult

ProgressCallback = Callable[[float], None]

_LOCK = threading.Lock()
_ENGINES: tuple[AnalyzerEngine, AnonymizerEngine] | None = None
_KEEP_OPERATORS = {"DEFAULT": OperatorConfig("keep")}
# Entity types that turn up in ordinary sentences without identifying anyone, so contains_pii does not count them.
NON_IDENTIFYING_TYPES = frozenset({"DATE_TIME", "URL"})
# Analysis time grows faster than text length, and spaCy rejects texts over 1,000,000 characters.
CHUNK_SIZE = 10_000


def _get_engines() -> tuple[AnalyzerEngine, AnonymizerEngine]:
    """Create the Presidio engines on first use, as loading the spaCy model takes several seconds."""
    global _ENGINES
    with _LOCK:
        if _ENGINES is None:
            _ENGINES = (AnalyzerEngine(), AnonymizerEngine())
        return _ENGINES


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
    analyzer: AnalyzerEngine, text: str, language: str, on_progress: ProgressCallback | None
) -> Iterator[tuple[int, int, list[RecognizerResult]]]:
    """Yield ``(start, end, results)`` for each chunk ``text[start:end]``, the results positioned in the chunk.

    Calls ``on_progress`` with the percentage of the text analyzed after each chunk.
    """
    bounds = _chunk_bounds(text, CHUNK_SIZE)
    for i, (start, end) in enumerate(bounds, 1):
        results = analyzer.analyze(text=text[start:end], language=language)
        if on_progress:
            on_progress(i / len(bounds) * 100)
        yield start, end, results


def _analyze(
    analyzer: AnalyzerEngine, text: str, language: str, on_progress: ProgressCallback | None
) -> list[RecognizerResult]:
    """Analyze ``text`` chunk by chunk, returning the results with their positions in the whole text."""
    results = []
    for start, _, chunk_results in _analyze_chunks(analyzer, text, language, on_progress):
        for result in chunk_results:
            result.start += start
            result.end += start
        results.extend(chunk_results)
    return results


def _resolve_overlaps(
    anonymizer: AnonymizerEngine, text: str, results: list[RecognizerResult]
) -> list[OperatorResult]:
    """Return the entities left after the overlaps in ``results`` are resolved as ``redact_text`` resolves them.

    The same Presidio resolution, with keep operators.
    """
    return anonymizer.anonymize(text=text, analyzer_results=results, operators=_KEEP_OPERATORS).items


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


def detect_pii(text: str, language: str = "en", on_progress: ProgressCallback | None = None) -> str:
    """List each distinct PII entity in ``text`` as a ``TYPE: value`` line, in order of first appearance.

    Overlapping entities are resolved the same way as in :func:`redact_text`, so the list matches what would be
    redacted. Returns an empty string if no PII was found.
    """
    analyzer, anonymizer = _get_engines()
    items = _resolve_overlaps(anonymizer, text, _analyze(analyzer, text, language, on_progress))
    entities = dict.fromkeys((item.entity_type, item.text) for item in sorted(items, key=lambda item: item.start))
    return "\n".join(f"{entity_type}: {value}" for entity_type, value in entities)


def contains_pii(text: str, language: str = "en", on_progress: ProgressCallback | None = None) -> bool:
    """Return whether ``text`` holds an entity that can identify a person.

    Overlapping entities are resolved as in :func:`detect_pii` before ``NON_IDENTIFYING_TYPES`` are left out, so
    the answer agrees with what the other tasks report, with one difference: a URL match holding an identifying
    entity with a higher score is left out of the resolution first, as the Presidio resolution would otherwise let
    the URL hide that entity, e.g. an email address in the link's query, which the other tasks report and replace
    only as part of the URL. The chunks after the first one holding a counted entity are not analyzed, and the
    progress is reported as complete.
    """
    analyzer, anonymizer = _get_engines()
    for start, end, chunk_results in _analyze_chunks(analyzer, text, language, on_progress):
        items = _resolve_overlaps(anonymizer, text[start:end], _drop_outscored_urls(chunk_results))
        if any(item.entity_type not in NON_IDENTIFYING_TYPES for item in items):
            # The chunks after this one are left out; the last chunk has reported 100 already.
            if on_progress and end < len(text):
                on_progress(100)
            return True
    return False


def pseudonymize_text(
    text: str, language: str = "en", on_progress: ProgressCallback | None = None
) -> tuple[str, dict[str, str]]:
    """Replace every PII entity with a numbered placeholder per unique entity, e.g. ``<PERSON_1>``.

    Each distinct pair of entity type and value is numbered per type in order of first appearance, so the same
    value always resolves to the same placeholder. Returns the pseudonymized text and a mapping of each
    placeholder, e.g. ``<PERSON_1>``, to its original value, to be kept by the data controller for
    re-identification.

    A placeholder the text already holds is never assigned, so no key of the mapping occurs in the input and
    the original text is restored by replacing each key in the output by its value.
    """
    analyzer, anonymizer = _get_engines()
    results = _analyze(analyzer, text, language, on_progress)
    items = _resolve_overlaps(anonymizer, text, results)
    # Every bracketed token of the text, so it holds each placeholder the text already has.
    taken = set(re.findall(r"<[^<>]*>", text))
    placeholders: dict[tuple[str, str], str] = {}
    counters: dict[str, int] = {}
    for item in sorted(items, key=lambda item: item.start):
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
    pseudonymized = anonymizer.anonymize(text=text, analyzer_results=results, operators=operators).text
    return pseudonymized, {placeholder: value for (_, value), placeholder in placeholders.items()}


def redact_text(text: str, language: str = "en", on_progress: ProgressCallback | None = None) -> str:
    """Replace every PII entity in ``text`` with a placeholder naming its type, e.g. ``<PERSON>``."""
    analyzer, anonymizer = _get_engines()
    results = _analyze(analyzer, text, language, on_progress)
    return anonymizer.anonymize(text=text, analyzer_results=results).text
