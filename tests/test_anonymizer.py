# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

import importlib.util
import itertools
import re

import anonymizer
import pytest
from fakes import FakeAnalyzer, set_engines


@pytest.fixture
def analyzer(monkeypatch):
    return set_engines(
        monkeypatch,
        ("PERSON", r"John Smith", 0.85),
        ("EMAIL_ADDRESS", r"[\w.]+@example\.com", 1.0),
    )


@pytest.mark.parametrize(
    ("text", "max_size", "expected"),
    [
        ("", 10, [(0, 0)]),
        ("short", 10, [(0, 5)]),
        ("exactly 10", 10, [(0, 10)]),
        ("line one\nline two", 10, [(0, 9), (9, 17)]),
        ("word word word", 10, [(0, 10), (10, 14)]),
        ("tab\tseparated", 10, [(0, 4), (4, 13)]),
        ("abcdefghijklmnop", 10, [(0, 10), (10, 16)]),
        ("a b\ncd efgh ijk", 10, [(0, 4), (4, 12), (12, 15)]),
    ],
)
def test_chunk_bounds(text, max_size, expected):
    assert anonymizer._chunk_bounds(text, max_size) == expected


@pytest.mark.parametrize("max_size", [1, 3, 7, 50])
def test_chunk_bounds_cover_text_contiguously(max_size):
    text = "Lorem ipsum dolor sit amet,\nconsectetur adipiscing elit.\tSed do eiusmod tempor."
    bounds = anonymizer._chunk_bounds(text, max_size)
    assert bounds[0][0] == 0
    assert bounds[-1][1] == len(text)
    for (_, end), (start, _) in itertools.pairwise(bounds):
        assert end == start
    assert all(0 < end - start <= max_size for start, end in bounds)


def test_analyze_offsets_results_and_reports_progress(monkeypatch):
    monkeypatch.setattr(anonymizer, "CHUNK_SIZE", 20)
    fake = FakeAnalyzer(("PERSON", r"John Smith", 0.85))
    text = "Hello John Smith.\nBye John Smith.\nNothing here."
    progress = []

    results = anonymizer._analyze(fake, text, "en", progress.append)

    assert len(fake.calls) == 3
    assert [text[r.start : r.end] for r in results] == ["John Smith", "John Smith"]
    assert progress == pytest.approx([100 / 3, 200 / 3, 100])


def test_detect_pii_lists_distinct_entities_in_order(analyzer):
    text = "Mail john.smith@example.com. I am John Smith. Again: John Smith, john.smith@example.com."
    assert anonymizer.detect_pii(text) == "EMAIL_ADDRESS: john.smith@example.com\nPERSON: John Smith"


def test_detect_pii_returns_empty_string_without_pii(analyzer):
    assert anonymizer.detect_pii("Nothing to see here.") == ""


def test_detect_pii_resolves_overlaps_like_redact_text(monkeypatch):
    set_engines(monkeypatch, ("PERSON", r"John Smith", 0.85), ("LOCATION", r"Smith", 0.4))
    text = "I am John Smith."

    assert anonymizer.detect_pii(text) == "PERSON: John Smith"
    assert anonymizer.redact_text(text) == "I am <PERSON>."


def test_contains_pii_returns_true_for_pii_text(monkeypatch):
    set_engines(
        monkeypatch, ("PERSON", "Alice", 0.85), ("PERSON", "Bob", 0.85), ("EMAIL_ADDRESS", r"bob@example\.com", 1.0)
    )
    assert anonymizer.contains_pii("Alice met Bob at bob@example.com.") is True


def test_contains_pii_returns_false_for_clean_text(monkeypatch):
    set_engines(monkeypatch)
    assert anonymizer.contains_pii("Just a perfectly ordinary sentence.") is False


def test_contains_pii_does_not_count_dates_or_urls(monkeypatch):
    cases = [
        ("The weather is fine today.", "DATE_TIME", "today"),
        ("The meeting is on Monday.", "DATE_TIME", "Monday"),
        ("See https://example.com/report for details.", "URL", r"https://example\.com/report"),
    ]
    for whole, entity_type, pattern in cases:
        set_engines(monkeypatch, (entity_type, pattern, 0.9))
        assert anonymizer.contains_pii(whole) is False, whole


def test_contains_pii_counts_locations(monkeypatch):
    set_engines(monkeypatch, ("LOCATION", "Springfield", 0.9))
    assert anonymizer.contains_pii("Our office is in Springfield.") is True


def test_contains_pii_resolves_overlaps_like_the_other_tasks(monkeypatch):
    cases = [
        # The date wins the overlap, so the other tasks report nothing identifying.
        ("June was a busy month.", [("DATE_TIME", "June", 0.9), ("PERSON", "June", 0.5)], False),
        ("Geburtsdatum: 03.04.1985", [("DATE_TIME", "03.04.1985", 0.6), ("PHONE_NUMBER", "03.04.1985", 0.4)], False),
        # The identifying entity wins the overlap.
        ("June was a busy month.", [("PERSON", "June", 0.9), ("DATE_TIME", "June", 0.5)], True),
    ]
    for whole, results, expected in cases:
        set_engines(monkeypatch, *((entity_type, re.escape(value), score) for entity_type, value, score in results))
        reported = [line for line in anonymizer.detect_pii(whole).splitlines() if not line.startswith("DATE_TIME:")]
        assert bool(reported) is expected, whole
        assert anonymizer.contains_pii(whole) is expected, whole


def test_contains_pii_counts_an_identifier_a_url_hides(monkeypatch):
    # Presidio drops a match contained in another whatever the scores, so a URL would hide the entity it holds.
    cases = [
        # The entity scores higher than the URL, so the URL is left out of the resolution and the entity counts.
        # With a context word before it Presidio lifts the phone to 0.75.
        ("https://example.com/call/555-123-4567", "PHONE_NUMBER", "555-123-4567", 0.75, True),
        ("https://example.com/users/jane.doe", "PERSON", "jane.doe", 0.85, True),
        # The entity scores lower than the URL, as a weak match on an order number does: the URL keeps hiding it.
        ("https://example.com/orders/123456789", "US_BANK_NUMBER", "123456789", 0.05, False),
        # A phone at its base score of 0.40 does not outscore the URL: the limit of the gate, as a 10-digit order
        # number scores the same.
        ("https://example.com/call/555-123-4567", "PHONE_NUMBER", "555-123-4567", 0.40, False),
        # A type that does not identify never takes the URL out of the resolution.
        ("https://example.com/posts/2023/05/12", "DATE_TIME", "2023/05/12", 0.85, False),
        # An entity on the same span as the URL: the higher score wins, as for the other tasks.
        ("https://example.com/Alice", "PERSON", "https://example.com/Alice", 0.5, False),
        ("https://example.com/Alice", "PERSON", "https://example.com/Alice", 0.9, True),
    ]
    for url, entity_type, value, score, expected in cases:
        whole = f"See {url} for details."
        set_engines(monkeypatch, ("URL", re.escape(url), 0.6), (entity_type, re.escape(value), score))
        assert anonymizer.contains_pii(whole) is expected, (url, entity_type)


def test_contains_pii_stops_at_the_first_chunk_with_pii(monkeypatch):
    monkeypatch.setattr(anonymizer, "CHUNK_SIZE", 50)
    lines = [f"Line {i} of an ordinary text.\n" for i in range(4)]
    cases = [
        # The line holding the name and the progress reported until the answer is known. The chunks left out count
        # as analyzed, so the progress ends at 100 whether the name is found early or not at all.
        (0, [25.0, 100.0]),
        (2, [25.0, 50.0, 75.0, 100.0]),
        (3, [25.0, 50.0, 75.0, 100.0]),
        (None, [25.0, 50.0, 75.0, 100.0]),
    ]
    for line_number, progress in cases:
        chunked = list(lines)
        if line_number is not None:
            chunked[line_number] = "Alice can be reached at bob@example.com.\n"
        text = "".join(chunked)
        analyzer = set_engines(monkeypatch, ("PERSON", "Alice", 0.9))
        reported = []
        assert anonymizer.contains_pii(text, on_progress=reported.append) is (line_number is not None), line_number
        assert reported == progress, line_number
        # Every chunk ends at a line break, so the chunk holding the name is the last one analyzed.
        analyzed = text if line_number is None else "".join(chunked[: line_number + 1])
        assert "".join(analyzer.calls) == analyzed, line_number


def test_detect_pii_and_redact_text_reach_every_chunk(monkeypatch):
    monkeypatch.setattr(anonymizer, "CHUNK_SIZE", 50)
    analyzer = set_engines(monkeypatch, ("PERSON", "Alice", 0.9))
    text = "".join(f"Line {i} of an ordinary text.\n" for i in range(4))
    text = text[:56] + "Alice can be reached at bob@example.com.\n" + text[84:]
    assert anonymizer.detect_pii(text) == "PERSON: Alice"
    assert len(analyzer.calls) == 4
    analyzer.calls.clear()
    assert anonymizer.redact_text(text) == text.replace("Alice", "<PERSON>")
    assert len(analyzer.calls) == 4


def test_redact_text_replaces_entities(analyzer):
    text = "I am John Smith, write to john.smith@example.com."
    assert anonymizer.redact_text(text) == "I am <PERSON>, write to <EMAIL_ADDRESS>."


def test_redact_text_across_chunks(analyzer, monkeypatch):
    monkeypatch.setattr(anonymizer, "CHUNK_SIZE", 30)
    text = "First line with John Smith.\nSecond: john.smith@example.com\nThird."
    progress = []

    assert anonymizer.redact_text(text, on_progress=progress.append) == (
        "First line with <PERSON>.\nSecond: <EMAIL_ADDRESS>\nThird."
    )
    assert len(analyzer.calls) == 3
    assert progress[-1] == 100


@pytest.mark.spacy
@pytest.mark.skipif(importlib.util.find_spec("en_core_web_lg") is None, reason="en_core_web_lg is not installed")
class TestWithSpacyModel:
    TEXT = "My name is John Smith and my email address is john.smith@example.com."

    @pytest.fixture(autouse=True)
    def spacy_engine(self, monkeypatch):
        """GLiNER is the default engine here: the spaCy model is asked for explicitly and built anew."""
        monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, anonymizer.ENGINE_SPACY)
        monkeypatch.setattr(anonymizer, "_ENGINES", None)

    def test_detect_pii(self):
        lines = anonymizer.detect_pii(self.TEXT).splitlines()
        assert "PERSON: John Smith" in lines
        assert "EMAIL_ADDRESS: john.smith@example.com" in lines

    def test_redact_text(self):
        redacted = anonymizer.redact_text(self.TEXT)
        assert "<PERSON>" in redacted
        assert "<EMAIL_ADDRESS>" in redacted
        assert "John Smith" not in redacted
        assert "john.smith@example.com" not in redacted

    def test_contains_pii(self):
        # The URL does not hide the email address Presidio is more confident of, but keeps hiding a weak match.
        assert anonymizer.contains_pii("Profile: https://crm.example.com/contact?email=jane.doe@corp.com") is True
        assert anonymizer.contains_pii("See https://example.com/orders/123456789 now.") is False
        # A phone at its base score of 0.40 does not outscore the URL: the limit of the gate, as a 10-digit order
        # number scores the same.
        assert anonymizer.contains_pii("Ring https://example.com/call/555-123-4567") is False
        assert anonymizer.contains_pii("The report of 12 May 2023 is at https://example.com/report.") is False
        assert anonymizer.contains_pii("Alice went to the market.") is True
