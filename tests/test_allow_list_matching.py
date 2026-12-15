# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""What an allow-list pattern keeps: a detection whose whole text it matches, or one inside its match in the text."""

import logging
import random
import time
from types import SimpleNamespace

import pytest
import regex
from presidio_analyzer import RecognizerResult
from presidio_anonymizer import AnonymizerEngine

import anonymizer
import config
from config import ENV_ALLOW_PATTERNS, Settings, filter_results, parse_allow_patterns

LOGGER_NAME = "text_anonymizer.config"


class FixedAnalyzer:
    """Stand-in for Presidio's analyzer: one detection of 0.85 per ``(entity type, text)`` rule."""

    supported_languages = ["en"]
    # The analysis hands over the artifacts of each chunk, which this stand-in does not read.
    nlp_engine = SimpleNamespace(process_text=lambda text, language: None)

    def __init__(self, *rules):
        self.rules = rules

    def analyze(self, text, language, nlp_artifacts=None):
        return [
            RecognizerResult(entity_type, text.index(value), text.index(value) + len(value), 0.85)
            for entity_type, value in self.rules
        ]


@pytest.fixture
def engines(monkeypatch):
    """Make redact_text run the real AnonymizerEngine on the detections of a stand-in analyzer."""

    def install(*rules):
        monkeypatch.setattr(anonymizer, "_get_engines", lambda: (FixedAnalyzer(*rules), AnonymizerEngine()))

    return install


LINE = "Anna Meyer grew up in Berlin.\n"


def _result(entity_type, text, value, start=None):
    start = text.index(value) if start is None else start
    return RecognizerResult(entity_type, start, start + len(value), 0.85)


def _long_text(lines):
    """``lines`` lines of ``LINE``, with a detection of "Anna Meyer" and one of "Berlin" per line."""
    text = LINE * lines
    results = []
    for index in range(lines):
        offset = index * len(LINE)
        for entity_type, value in (("PERSON", "Anna Meyer"), ("LOCATION", "Berlin")):
            start = offset + LINE.index(value)
            results.append(_result(entity_type, text, value, start))
    return text, results


def _kept_by_scanning(pattern, results, text):
    """The rule of the allow-list followed to the letter: kept when the pattern matches the whole text of the
    detection, or that text widened to word boundaries, or when the detection lies inside a match of the
    pattern in the text, looked for among every match."""
    regions = [match.span() for match in pattern.finditer(text) if match.end() > match.start()]
    kept = set()
    for index, result in enumerate(results):
        start, end = config._name_bounds(text, result.start, result.end)
        if end <= start:
            continue
        if pattern.fullmatch(text[start:end]) is not None or pattern.fullmatch(config._widened_span(text, start, end)):
            kept.add(index)
        elif any(region_start <= start and end <= region_end for region_start, region_end in regions):
            kept.add(index)
    return kept


@pytest.mark.parametrize(
    ("text", "detection", "pattern", "redacted"),
    [
        pytest.param(
            "Paris Hilton attended the premiere.",
            "Paris Hilton",
            "Paris",
            "<PERSON> attended the premiere.",
            id="part-of-a-name",
        ),
        pytest.param("Nextcloud GmbH employs Anna Meyer.", "Nextcloud GmbH", "Nextcloud", "<PERSON> employs Anna Meyer.", id="company"),
        pytest.param("Berlin was founded in 1237.", "Berlin", "erli", "<PERSON> was founded in 1237.", id="inside-a-word"),
    ],
)
def test_a_pattern_that_is_only_part_of_a_name_does_not_keep_it(engines, text, detection, pattern, redacted):
    """A pattern that names only a part of a name keeps nothing.

    Neither the name nor what the pattern matches inside it.
    """
    engines(("PERSON", detection))
    assert anonymizer.redact_text(text, settings=Settings(allow_patterns=(pattern,))) == redacted


def test_a_detection_is_kept_when_its_whole_text_is_the_pattern():
    text = "Paris Hilton attended the premiere in Berlin."
    results = [_result("PERSON", text, "Paris Hilton"), _result("LOCATION", text, "Berlin")]
    settings = Settings(allow_patterns=("Paris Hilton", r"^Berlin$"))
    assert filter_results(results, text, settings) == []


def test_a_drifted_detection_inside_an_allow_listed_phrase_is_kept():
    """A detector may bound only part of "Nextcloud GmbH": what it cut mid-word is widened, what it cut at a
    word boundary sits inside the match of the pattern in the text."""
    text = "Nextcloud GmbH employs Anna Meyer."
    settings = Settings(allow_patterns=("Nextcloud GmbH",))
    assert filter_results([_result("ORGANIZATION", text, "Nextcloud Gmb", 0)], text, settings) == []
    assert filter_results([_result("ORGANIZATION", text, "Nextcloud", 0)], text, settings) == []
    assert filter_results([_result("ORGANIZATION", text, "GmbH")], text, settings) == []


def test_overlapping_detections_of_an_allow_listed_phrase_are_both_kept():
    """The filter runs before the anonymizer resolves overlaps, so every detection inside the phrase goes."""
    text = "Contact Nextcloud GmbH today."
    results = [_result("ORGANIZATION", text, "Nextcloud GmbH"), _result("PERSON", text, "Nextcloud")]
    assert filter_results(results, text, Settings(allow_patterns=("Nextcloud GmbH",))) == []


@pytest.mark.parametrize("ending", ["'s", "\N{RIGHT SINGLE QUOTATION MARK}s"])
def test_a_detection_that_carries_a_possessive_is_the_name(engines, ending):
    """The recognizer bounds the PERSON as "Anna Meyer's" (seen live with the spaCy model): the possessive is
    grammar, not part of the name, so the pattern of the name keeps the detection."""
    text = f"It is Anna Meyer{ending} office in Berlin."
    engines(("PERSON", f"Anna Meyer{ending}"), ("LOCATION", "Berlin"))
    assert anonymizer.redact_text(text, settings=Settings(allow_patterns=("Anna Meyer",))) == (
        f"It is Anna Meyer{ending} office in <LOCATION>."
    )


def test_spaces_a_detection_carries_around_a_name_are_not_part_of_it():
    text = "It is Anna Meyer's office."
    padded = RecognizerResult("PERSON", 6, 18, 0.85)  # " Anna Meyer's "
    assert filter_results([padded], text, Settings(allow_patterns=("Anna Meyer",))) == []


def test_a_possessive_on_its_own_is_not_a_name():
    bare = RecognizerResult("PERSON", 10, 12, 0.85)  # "'s"
    assert filter_results([bare], "It is Anna Meyer's office.", Settings(allow_patterns=(r"['\u2019]s",))) == [bare]


def test_a_detection_longer_than_the_pattern_is_not_kept():
    text = "Nextcloud GmbH & Co. KG employs Anna Meyer."
    results = [_result("ORGANIZATION", text, "Nextcloud GmbH & Co. KG")]
    assert filter_results(results, text, Settings(allow_patterns=("Nextcloud GmbH",))) == results


@pytest.mark.parametrize("pattern", [r"(Inc\.)?", ".*", "Acme Corp|", "a*", "x?", r"(?:Acme Corp)*"])
def test_a_pattern_that_can_match_nothing_is_refused(caplog, pattern):
    """Such a pattern is a mistake (an optional group or a trailing bar); in force, it would keep every detection."""
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert parse_allow_patterns(pattern) == ()
    assert repr(pattern) in caplog.text and "it can match nothing" in caplog.text


@pytest.mark.parametrize("pattern", [r"Nextcloud( GmbH)?", "Acme Corp", "Berlin", "Anna Meyer", r"\d{4}"])
def test_a_pattern_that_needs_at_least_one_character_is_accepted(pattern):
    assert parse_allow_patterns(pattern)[0][0] == pattern


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param(".+", id="anything"),
        pytest.param(r"\w+", id="a-word"),
        pytest.param(r"\S+", id="a-run-without-a-space"),
        pytest.param(r"[^,]+", id="anything-but-a-comma"),
        pytest.param(r"\D+", id="anything-but-a-digit"),
        pytest.param(r"[A-Z][a-z]+", id="a-capitalised-word"),
        pytest.param(r"\w+ \w+", id="two-words"),
        pytest.param(r"\d+", id="a-number"),
        pytest.param("(?i)abc", id="a-sample-case-insensitively"),
    ],
)
def test_a_pattern_that_matches_a_sample_string_is_refused(caplog, pattern):
    """Such a pattern stands for any text and would keep every detection, or nearly.

    A pattern is tried on a few strings of ordinary words and numbers, and one that matches one of
    them is ignored.
    """
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert parse_allow_patterns(pattern) == ()
    assert repr(pattern) in caplog.text and "it would stand for any text" in caplog.text


@pytest.mark.parametrize(
    "pattern",
    [
        pytest.param(r"[^\n]{8,}", id="anything-on-a-line"),
        pytest.param(r"\w{4,}", id="a-run-of-letters"),
        pytest.param(r"\d{6,}", id="a-run-of-digits"),
        pytest.param(r"[a-z]{5,}", id="lowercase-letters"),
        pytest.param(r"[A-Z]{4,}", id="uppercase-letters"),
        pytest.param(r"[A-Za-z]{9,}", id="mixed-case-letters"),
        pytest.param(r"[A-Za-z]{12}", id="an-exact-run-of-letters"),
        pytest.param(r"[^,]{9,}", id="anything-but-a-comma"),
        pytest.param(r"\D{9,}", id="anything-but-a-digit"),
        pytest.param(r".{9,}", id="any-characters"),
        pytest.param(r"(?:[a-z]|[0-9]){6,}", id="an-alternation-of-classes"),
        pytest.param(r"(?:.{2}){5,}", id="the-dot-with-quantifiers"),
        pytest.param(r"[\w.-]{8,}", id="a-class-with-escapes"),
        pytest.param(r"[0-9]{16}", id="an-exact-run-of-digits"),
        pytest.param(r".{4999}", id="an-exact-run-of-characters"),
        pytest.param(r"[^\x00-\x7F]{3,}", id="non-ascii-characters"),
        pytest.param(r"[\u0400-\u04FF]+", id="cyrillic-letters"),
        pytest.param(r".+\.", id="a-sentence"),
        pytest.param(r'"[^"]+"', id="a-quoted-span"),
        pytest.param(r"\([^)]+\)", id="a-parenthesised-span"),
        pytest.param(r"Dear [^,]+", id="a-salutation"),
        pytest.param(r"\d{4} \d{4} \d{4} \d{4}", id="card-numbers-with-spaces"),
        pytest.param(r"3[47]\d{13}", id="amex-card-numbers"),
        pytest.param(r"[A-Z]{2}\d{2}[A-Z0-9]{12,30}", id="ibans"),
        pytest.param(r"\+49 \d+ \d+", id="german-phone-numbers"),
        pytest.param(r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", id="ip-addresses"),
    ],
)
def test_a_pattern_that_would_keep_a_whole_kind_of_personal_data_is_refused(caplog, pattern):
    """Such a pattern keeps every name, every card number or everything on a line of text.

    It stands for a kind of personal data, not for what the administrator meant to keep. The pattern is tried on a
    sample text with made-up names, card numbers, IBANs, phone numbers, IP addresses and runs of digits planted in
    it, the way an analysis tries it; one that keeps any of them is ignored. The sample text is described by
    ``test_the_sample_text_plants_what_a_pattern_must_not_keep``.
    """
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert parse_allow_patterns(pattern) == ()
    assert repr(pattern) in caplog.text and "it would keep" in caplog.text


@pytest.mark.parametrize(
    "pattern", [r"\d{2}", r"\d{4}", r"\d{5}", r"\d{2}\.\d{2}\.\d{4}", r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"]
)
def test_a_pattern_for_a_short_run_of_digits_is_accepted(pattern):
    """A run of at most five digits is a year, a code or a postal code, not an account, a card or a phone number.

    A longer run is one of those, so from six digits on such a pattern is refused, in the tests above and below.
    """
    assert parse_allow_patterns(pattern)[0][0] == pattern


@pytest.mark.parametrize("length", [6, 9, 10, 12, 15, 16, 19, 20, 32], ids=str)
def test_a_pattern_for_a_run_of_digits_of_that_length_is_refused(length):
    """A run of six or more digits is refused at any length up to the longest that occurs, an IBAN's."""
    assert parse_allow_patterns(rf"\d{{{length}}}") == ()


def test_the_sample_text_plants_what_a_pattern_must_not_keep():
    """The sample text of the refusals above: two texts with made-up detections planted as a recognizer finds them.

    One has a line per planted detection, each in one of the surroundings of ordinary text (a salutation, a quotation,
    ...); the other is one line of exactly ``CHUNK_SIZE`` characters, the longest a chunk of an analysis holds, so that
    a pattern needing more characters than a chunk can never match inside one. Every planted value is a detection.
    """
    multi_line, long_line = config._ALLOW_PATTERN_PROBE
    assert len(long_line[0]) == anonymizer.CHUNK_SIZE and "\n" not in long_line[0]
    assert "\n" in multi_line[0]
    assert len(multi_line[1]) == len(config._PROBE_CANARIES) * len(config._PROBE_CONTEXTS)
    planted = set()
    for text, detections in config._ALLOW_PATTERN_PROBE:
        for result in detections:
            value = text[result.start : result.end]
            planted.add(value)
            assert value.strip() == value
    kinds = {result.entity_type for _, detections in config._ALLOW_PATTERN_PROBE for result in detections}
    assert {"PERSON", "CREDIT_CARD", "IBAN_CODE", "PHONE_NUMBER", "IP_ADDRESS", "ID"} <= kinds
    for length in range(6, 33):
        assert any(len(value) == length and value.isdigit() for value in planted), length
    assert any(any(ord(char) > 0x7F for char in value) for value in planted)  # a name in another script
    assert not any("@" in value for value in planted), "no e-mail address: the README's e-mail regex must stay accepted"


def test_a_refused_wildcard_keeps_nothing_unredacted(engines):
    text = "Anna Meyer works at Acme Corp in Berlin."
    engines(("PERSON", "Anna Meyer"), ("ORGANIZATION", "Acme Corp"), ("LOCATION", "Berlin"))
    assert anonymizer.redact_text(text, settings=Settings(allow_patterns=(".+",))) == (
        "<PERSON> works at <ORGANIZATION> in <LOCATION>."
    )


def test_a_sample_the_pattern_takes_too_long_on_is_refused(monkeypatch, caplog):
    """The samples are tried under the cap of one call.

    A pattern that cannot answer on a string of a few characters in time is ignored, not left to
    every task to run out of time.
    """
    monkeypatch.setattr(config, "_ALLOW_PATTERN_SAMPLES", ("a" * 40 + "b",), raising=False)
    monkeypatch.setattr(config, "ALLOW_PATTERN_CALL_TIME_CAP", 0.05)
    assert regex.compile(r"(?:a|aa)+$").fullmatch("a" * 40) is not None  # a match is quick: it is the b that takes long
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert parse_allow_patterns(r"(?:a|aa)+$") == ()
    assert "it takes too long" in caplog.text


def test_a_pattern_with_zero_length_matches_keeps_nothing(engines):
    """Word boundaries and lookaheads match no text, so no detection has the text of such a match."""
    text = "Anna Meyer works in Berlin."
    engines(("PERSON", "Anna Meyer"), ("LOCATION", "Berlin"))
    settings = Settings(allow_patterns=(r"\b", r"(?=Anna)", r"(?<=A)"))
    assert anonymizer.redact_text(text, settings=settings) == "<PERSON> works in <LOCATION>."


def test_a_detection_without_text_is_never_suppressed_by_the_allow_list():
    text = "Anna Meyer works in Berlin."
    empty = RecognizerResult("PERSON", 5, 5, 0.85)
    for pattern in (r"\b", r"(?=M)", r"Berlin", r"M*"):
        assert filter_results([empty], text, Settings(allow_patterns=(pattern,))) == [empty]


def test_an_optional_group_leaves_the_redacted_copy_redacted(engines):
    r"""(Inc\.)? would match the empty string at the start of every entity, so the copy would be the original."""
    text = "Anna Meyer works at Acme Corp in Berlin."
    engines(("PERSON", "Anna Meyer"), ("ORGANIZATION", "Acme Corp"), ("LOCATION", "Berlin"))
    assert anonymizer.redact_text(text, settings=Settings(allow_patterns=(r"(Inc\.)?",))) == (
        "<PERSON> works at <ORGANIZATION> in <LOCATION>."
    )


def test_an_alternation_on_one_line_behaves_like_several_patterns_longest_first():
    """The admin form takes one line: several patterns go in as an alternation. The match of the pattern in the
    text starts with the first alternative that fits, so a shorter one placed first hides the longer ones."""
    text = "Contact Nextcloud GmbH today."
    whole = _result("ORGANIZATION", text, "Nextcloud GmbH")
    part = _result("ORGANIZATION", text, "Nextcloud")
    tail = _result("ORGANIZATION", text, "GmbH")
    assert filter_results([whole, part, tail], text, Settings(allow_patterns=("Nextcloud GmbH|Nextcloud",))) == []
    assert filter_results([whole, part], text, Settings(allow_patterns=("Nextcloud|Nextcloud GmbH",))) == []
    assert filter_results([tail], text, Settings(allow_patterns=("Nextcloud|Nextcloud GmbH",))) == [tail]


def test_a_value_saved_with_an_alternation_is_one_pattern():
    from config import apply_admin_config

    layered = apply_admin_config(Settings(), {ENV_ALLOW_PATTERNS: "Nextcloud GmbH|Acme Corp"})
    assert layered.allow_patterns == ("Nextcloud GmbH|Acme Corp",)


def test_line_breaks_are_still_separators_for_the_environment_variable():
    sources = tuple(source for source, _ in parse_allow_patterns("Nextcloud GmbH\nAcme Corp\n"))
    assert sources == ("Nextcloud GmbH", "Acme Corp")


def test_a_literal_pattern_keeps_its_detections_on_a_long_text(caplog):
    """A 230 KB text with 15,000 detections and the pattern Berlin takes under a second.

    Every Berlin is kept, and nothing is logged.
    """
    text, results = _long_text(7500)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        started = time.perf_counter()
        assert filter_results(results, text, Settings(allow_patterns=("Berlin",))) == results[0::2]
        assert time.perf_counter() - started < 1.0
    assert caplog.text == ""


def test_the_enclosing_region_is_found_as_by_looking_through_every_one():
    """The regions of a pattern do not overlap and come in order, so the one with the greatest start at or
    before a detection is the only one that can enclose it. That lookup must answer as a look through every
    region does, whatever the pattern and the detections."""
    shapes = ["a", "ab", "a+?", "a+?b*", r"(?=a)|ab", r"\b|ab", r"(?<=a)b|ab", "a(?:b|)a", r"^a|b$", r"\ba\b", "b+a?"]
    generator = random.Random(31)
    for _ in range(300):
        pattern = regex.compile(generator.choice(shapes))
        text = "".join(generator.choice("aab ") for _ in range(generator.randrange(0, 14)))
        results = []
        for _ in range(generator.randrange(0, 6)):
            start = generator.randrange(0, len(text) + 1)
            results.append(RecognizerResult("PERSON", start, start + generator.randrange(0, 4), 0.85))
        assert config._allow_listed(pattern, results, text) == _kept_by_scanning(pattern, results, text), (
            pattern.pattern,
            text,
            [(result.start, result.end) for result in results],
        )


@pytest.mark.parametrize(
    ("pattern", "text", "rules", "redacted"),
    [
        pytest.param(r"\N{EM DASH}x", "The code\u2014x\u2014marks it.", (("PERSON", "x"), ("LOCATION", "it")),
                     "The code\u2014x\u2014marks <LOCATION>.", id="named-escape"),
        pytest.param("(?x)Acme # {note}", "Anna Meyer works at Acme.", (("PERSON", "Anna Meyer"), ("LOCATION", "Acme")),
                     "<PERSON> works at Acme.", id="brace-in-a-comment"),
        pytest.param(r"(?# a {note})Acme", "Anna Meyer works at Acme.",
                     (("PERSON", "Anna Meyer"), ("LOCATION", "Acme")),
                     "<PERSON> works at Acme.", id="brace-in-a-group"),
        pytest.param(r"Anna\N{EM DASH}Marie", "Anna\u2014Marie works in Berlin.",
                     (("PERSON", "Anna\u2014Marie"), ("LOCATION", "Berlin")), "Anna\u2014Marie works in <LOCATION>.",
                     id="named-escape-in-a-name"),
        pytest.param("{note}", "Anna Meyer saw {note} in Berlin.",
                     (("ORGANIZATION", "{note}"), ("PERSON", "Anna Meyer")), "<PERSON> saw {note} in Berlin.",
                     id="braces-around-a-word"),
        pytest.param("Ann{e<=1}", "Ann{e<=1} works in Berlin.", (("PERSON", "Ann{e<=1}"), ("LOCATION", "Berlin")),
                     "Ann{e<=1} works in <LOCATION>.", id="a-fuzzy-match-constraint"),

    ],
)
def test_a_pattern_with_a_brace_or_a_named_escape_keeps_what_re_says_it_names(engines, pattern, text, rules, redacted):
    """Named escapes of Unicode and braces in a comment or a group mean what re says they mean.

    The names these patterns cover are kept.
    """
    engines(*rules)
    assert anonymizer.redact_text(text, settings=Settings(allow_patterns=(pattern,))) == redacted


def test_an_allow_listed_entity_of_the_text_language_does_not_hide_a_foreign_identifier(monkeypatch):
    """An allow-listed span over part of a foreign identifier must not push out that identifier."""
    from test_file_language import IdentifierAnalyzer

    class AllowListOverlapAnalyzer(IdentifierAnalyzer):
        entities = {"en": {"PERSON", "DATE_TIME"}, "de": {"PERSON", "DE_PASSPORT", "DE_SOCIAL_SECURITY"}}
        found = {"15070649": "DATE_TIME", "15070649C103": "DE_SOCIAL_SECURITY"}
        scores = {"DATE_TIME": 0.8, "DE_SOCIAL_SECURITY": 0.6}

        def analyze(self, text, language, entities=None, score_threshold=None, nlp_artifacts=None):
            if nlp_artifacts is None:
                nlp_artifacts = self.nlp_engine.process_text(text, language)
            results = []
            for value, kind in self.found.items():
                if kind not in self.entities[language] or (entities is not None and kind not in entities):
                    continue
                score = self.scores.get(kind, 1.0)
                if score_threshold is not None and score < score_threshold:
                    continue
                start = 0
                while (pos := text.find(value, start)) != -1:
                    results.append(RecognizerResult(kind, pos, pos + len(value), score))
                    start = pos + len(value)
            return results

    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (AllowListOverlapAnalyzer(), AnonymizerEngine()))
    text = "Issued 15070649, Rentenversicherungsnummer: 15070649C103"
    settings = Settings(allow_patterns=("15070649",))

    redacted = anonymizer.redact_text(text, language="en", foreign_identifiers=True, settings=settings)

    assert redacted == "Issued 15070649, Rentenversicherungsnummer: <DE_SOCIAL_SECURITY>"
    assert "15070649C103" not in redacted


def test_a_timed_out_allow_pattern_warns_once_over_a_multi_chunk_file(monkeypatch, caplog):
    """In the Files redaction with foreign identifiers, a pattern that runs out of time warns once, not per chunk.

    The file holds an identifier of another language too: the German pass finds a candidate, and the settings still
    run once, on the whole file.
    """
    from test_file_language import IdentifierAnalyzer

    class MultiChunkAnalyzer(IdentifierAnalyzer):
        found = {"Anna Meyer": "PERSON", "L01X00T44": "DE_PASSPORT"}

        def analyze(self, text, language, entities=None, score_threshold=None, nlp_artifacts=None):
            results = []
            for value, kind in self.found.items():
                if kind not in self.entities[language] or (entities is not None and kind not in entities):
                    continue
                start = 0
                while (pos := text.find(value, start)) != -1:
                    results.append(RecognizerResult(kind, pos, pos + len(value), 0.9))
                    start = pos + len(value)
            return results

    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (MultiChunkAnalyzer(), AnonymizerEngine()))
    monkeypatch.setattr(config, "_ALLOW_PATTERN_PROBE", ())
    monkeypatch.setattr(config, "ALLOW_PATTERN_TIME_BUDGET", 0.0)
    monkeypatch.setattr(config, "ALLOW_PATTERN_SECONDS_PER_CHARACTER", 0.0)
    texts = []
    original = anonymizer._apply_settings

    def recording(results, text, settings):
        texts.append(text)
        return original(results, text, settings)

    monkeypatch.setattr(anonymizer, "_apply_settings", recording)
    text = ("Anna Meyer grew up in Berlin and works with Acme on open source software. " * 140 + "\n") * 6
    text += "Personalausweis: L01X00T44\n"
    assert len(anonymizer._chunk_bounds(text, anonymizer.CHUNK_SIZE)) >= 6

    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        redacted = anonymizer.redact_text(
            text, language="en", foreign_identifiers=True, settings=Settings(allow_patterns=("Anna Meyer",))
        )

    assert caplog.text.count("Ignoring allow-list pattern") == 1
    assert texts == [text]
    assert "<DE_PASSPORT>" in redacted
