# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The time bound on allow-list patterns: no administrator's pattern can hold the task worker."""

import inspect
import itertools
import logging
import random
import re
import threading
import time
import warnings

import pytest
import regex
from presidio_analyzer import RecognizerResult

import config
from config import Settings, filter_results, parse_allow_patterns

LOGGER_NAME = "text_anonymizer.config"


def _result(start, end, score=0.85):
    return RecognizerResult(entity_type="PERSON", start=start, end=end, score=score)


def _text_with_detections(lines):
    """``lines`` lines of "Anna Meyer grew up in Berlin.": a detection of "Anna Meyer", then one of "Berlin",
    per line, so that ``results[0::2]`` are the ones a pattern Berlin does not keep."""
    text = "Anna Meyer grew up in Berlin.\n" * lines
    return text, [_result(match.start(), match.end()) for match in re.finditer("Anna Meyer|Berlin", text)]


class Around:
    """A pattern for ``_allow_listed`` that answers as the ``inner`` pattern does.

    ``before(name)`` runs before every call of the engine, and every ``timeout`` the scan was given
    is kept in ``limits``.
    """

    def __init__(self, inner, before):
        self.inner = inner
        self.before = before
        self.calls = []
        self.limits = []

    def finditer(self, text, pos=None, timeout=None, concurrent=None):
        self.calls.append("finditer")
        self.limits.append(timeout)
        self.before("finditer")
        return self.inner.finditer(text, pos, timeout=timeout, concurrent=concurrent)

    def fullmatch(self, string, timeout=None, concurrent=None):
        self.calls.append("fullmatch")
        self.limits.append(timeout)
        self.before("fullmatch")
        return self.inner.fullmatch(string, timeout=timeout, concurrent=concurrent)


class Ticks:
    """A thread that wakes about a thousand times a second while ``hold_during`` runs a call.

    Each pause between two wakings is counted in the processor time of the thread that runs the call, so
    the longest is the longest the interpreter was held by that thread, and a busy machine that keeps the
    thread waiting for a processor does not lengthen it.
    """

    def __init__(self):
        self.stop = threading.Event()
        self.pauses = []
        self.clock = None
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        last = time.clock_gettime(self.clock)
        while not self.stop.is_set():
            time.sleep(0.001)
            now = time.clock_gettime(self.clock)
            self.pauses.append(now - last)
            last = now

    def hold_during(self, call):
        """Run ``call`` and return its result and the longest pause, in seconds of processor time."""
        self.clock = time.pthread_getcpuclockid(threading.get_ident())
        self.thread.start()
        try:
            time.sleep(0.05)
            return call(), max(self.pauses)
        finally:
            self.stop.set()
            self.thread.join()


@pytest.mark.parametrize(
    ("pattern", "text"),
    [
        pytest.param(r"(a|aa)+$", "a" * 33 + "b", id="quantified-alternation"),
        pytest.param(r"(?=(a+)+b)", "a" * 30, id="nested-quantifier-in-a-lookahead"),
        pytest.param(r"(a+)+$", "a" * 30 + "b", id="nested-quantifier"),
        pytest.param(r"\s+$", " " * 20000 + "x", id="one-quantifier-quadratic-over-a-long-text"),
    ],
)
def test_no_pattern_holds_the_worker(pattern, text):
    """The shapes that never end answer within the budget and leave the entity as not allow-listed."""
    started = time.perf_counter()
    kept = filter_results([_result(0, len(text))], text, Settings(allow_patterns=(pattern,)))
    assert time.perf_counter() - started < config._time_budget(text) * 4
    assert kept == [_result(0, len(text))]


def test_a_pattern_that_runs_out_of_time_is_dropped_whole_and_logged_every_time(monkeypatch, caplog):
    """No verdict of the pattern survives, and every analysis that loses it says so: a skip that is logged
    once per process leaves an administrator who reads the log later without a word about it."""
    monkeypatch.setattr(config, "ALLOW_PATTERN_TIME_BUDGET", 0.0)
    monkeypatch.setattr(config, "ALLOW_PATTERN_SECONDS_PER_CHARACTER", 0.0)
    monkeypatch.setattr(config, "_ALLOW_PATTERN_PROBE", ())  # the admission of the pattern is not what is measured
    text = "Anna Meyer works in Berlin."
    results = [_result(0, 10), _result(20, 26)]
    settings = Settings(allow_patterns=("Berlin",))
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        for _ in range(2):
            assert filter_results(results, text, settings) == results
    assert caplog.text.count("Ignoring allow-list pattern 'Berlin'") == 2
    assert "on a text of 27 characters with 2 detections" in caplog.text
    assert "0.00 s" in caplog.text
    assert "backtrack" not in caplog.text


def test_a_sound_pattern_is_unaffected_by_the_budget(caplog):
    """The budget is never spent on a pattern that names what it keeps."""
    text = "Nextcloud GmbH employs Anna Meyer in Berlin."
    results = [_result(0, 14, 0.9), _result(23, 33), _result(37, 43)]
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        kept = filter_results(results, text, Settings(allow_patterns=("Berlin", "Nextcloud GmbH")))
    assert kept == [results[1]]
    assert caplog.text == ""


def test_the_patterns_run_under_an_engine_that_bounds_the_time():
    assert isinstance(parse_allow_patterns("Berlin")[0][1], regex.Pattern)


@pytest.mark.parametrize(
    ("pattern", "text"),
    [
        pytest.param("Ann{e<=1}", "Anm", id="errors"),
        pytest.param("Acme{i<=2}", "Acmeee", id="insertions"),
        pytest.param("Nextcloud {d<=1}GmbH", "NextcloudGmbH", id="deletions"),
        pytest.param("a{e}", "x", id="unbounded"),
        pytest.param("a{e<=0}", "a", id="a-constraint-that-permits-nothing"),
        pytest.param("(?x)a{ e}", "a", id="a-space-in-the-constraint"),
        pytest.param("(?x)a{1, 2}", "a", id="a-spaced-counted-repeat"),
    ],
)
def test_a_brace_that_is_no_counted_repeat_is_a_literal_for_the_engine_too(pattern, text):
    """re reads the brace as a literal. Read by the engine as written, it would be a fuzzy match or a
    repeat, which keeps texts the pattern does not name; so the engine gets the brace escaped."""
    assert re.compile(pattern).fullmatch(text) is None
    assert regex.compile(pattern).fullmatch(text) is not None
    ((source, compiled),) = parse_allow_patterns(pattern)
    assert source == pattern
    assert compiled.fullmatch(text) is None
    plain = re.compile(pattern)
    assert [compiled.fullmatch(letter) is not None for letter in ("a", "b", "x", "{", "}")] == [
        plain.fullmatch(letter) is not None for letter in ("a", "b", "x", "{", "}")
    ]


def _strings():
    """Every string of at most four characters from "ab", and of at most three from "ab{}"."""
    for letters, length in (("ab", 4), ("ab{}", 3)):
        for size in range(length + 1):
            for characters in itertools.product(letters, repeat=size):
                yield "".join(characters)


def _reads_the_same(compiled, plain):
    return all(
        (compiled.fullmatch(string) is not None) == (plain.fullmatch(string) is not None) for string in _strings()
    )


def test_an_accepted_pattern_is_read_by_the_engine_as_re_reads_it(monkeypatch):
    """What the engine is given must mean what Python's re says it means, over patterns put together at
    random: braces, escapes, classes, groups, flags, comments, counted repeats and fuzzy constraints.

    The sample text is left out here: it would refuse many of these patterns for what they keep, which is not
    what is compared, and a pattern that backtracks on a text that long would hold ``re``, which has no timeout. What
    the sample text refuses is pinned by ``test_allow_list_matching.py``.
    """
    monkeypatch.setattr(config, "_ALLOW_PATTERN_PROBE", ())
    tokens = ["a", "b", r"\N{LATIN SMALL LETTER A}", "[ab]", "[{]", "[^{]", r"\{", "}", "{", "e", "i", "s", "d",
              "<=", "<", "1", "2", ",", "(", ")", "(?:", "(?x)", "(?x:", "(?-x:", "(?#c)", "#", " ", "*", "+", "?",
              "|", "^", "$", r"\b", "\\"]
    generator = random.Random(31)
    accepted = 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)  # what re says of a nested set is its own reading
        for _ in range(3000):
            source = "".join(generator.choice(tokens) for _ in range(generator.randrange(1, 7))).strip()
            if not source:
                continue
            try:
                plain = re.compile(source)
            except re.error:
                continue
            parsed = parse_allow_patterns(source)
            stands_for_any_text = plain.fullmatch("") is not None or any(
                plain.fullmatch(sample) for sample in config._ALLOW_PATTERN_SAMPLES
            )
            if stands_for_any_text:  # refused before it comes to what the engine reads
                assert parsed == (), source
                continue
            assert len(parsed) == 1, source
            assert _reads_the_same(parsed[0][1], plain), source
            accepted += 1
    assert accepted > 1000


@pytest.mark.parametrize(
    ("pattern", "reason"),
    [
        pytest.param(r"[[:alpha:]]+", "POSIX class", id="posix-class"),
        pytest.param(r"[^[:digit:]]x", "POSIX class", id="negated-posix-class"),
        pytest.param(r"[a-z[:alpha:]]", "POSIX class", id="posix-class-among-members"),
        pytest.param("(?x) Anna \u3000Marie", "Unicode space", id="verbose-mode"),
        pytest.param("(?x: Acme\u3000GmbH )", "Unicode space", id="scoped-verbose-mode"),
    ],
)
def test_what_the_engine_reads_wider_than_re_is_refused(caplog, pattern, reason):
    """Two constructs mean one thing to the engine and another to re, and no rewriting can mend that."""
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert parse_allow_patterns(pattern) == ()
    assert repr(pattern) in caplog.text
    assert reason in caplog.text


@pytest.mark.parametrize(
    "pattern",
    ["[[]", "[a[b]]", "[a&&b]", "[a||b]", "[a~~b]", "[:alpha:]", "Acme\u3000GmbH"],
)
def test_what_both_engines_read_alike_is_accepted(pattern):
    assert parse_allow_patterns(pattern)[0][0] == pattern


@pytest.mark.parametrize(
    "pattern",
    [
        "a{1,3}",
        "a{2,}",
        "a{,3}b",
        "a{,}b",
        "a{}",
        r"\{2}",
        "[{]",
        "[{]x",
        r"[\]]{2}",
        "x{2,3}?",
        "(?:ab|cd){2}",
        "Nextcloud GmbH",
    ],
)
def test_counted_repeats_and_braces_in_classes_are_accepted(pattern):
    assert parse_allow_patterns(pattern)[0][0] == pattern


def test_a_pattern_the_engine_refuses_is_ignored_with_a_warning(monkeypatch, caplog):
    """re decides the syntax; should the engine refuse a pattern all the same, it is ignored and never a failure."""

    def refuse(_source):
        raise regex.error("unterminated character set")

    monkeypatch.setattr(config.regex, "compile", refuse)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert parse_allow_patterns("Nextcloud GmbH") == ()
    assert "Ignoring invalid allow-list pattern 'Nextcloud GmbH'" in caplog.text


def test_no_private_module_of_re_is_read():
    source = inspect.getsource(config)
    assert "re._parser" not in source
    assert "_sre_parse" not in source


def test_the_budget_grows_with_the_text_and_stops_at_its_cap():
    assert config._time_budget("") == config.ALLOW_PATTERN_TIME_BUDGET
    assert config._time_budget("x" * 100_000) == pytest.approx(config.ALLOW_PATTERN_TIME_BUDGET + 1.0)
    assert config._time_budget("x" * 10_000_000) == config.ALLOW_PATTERN_TIME_CAP


def test_a_sound_pattern_gets_the_time_a_long_text_needs(monkeypatch):
    """A literal needs tens of milliseconds on a long text with many detections: with a budget that does not
    grow with the text it is skipped there and all the names it covers are redacted."""
    monkeypatch.setattr(config, "ALLOW_PATTERN_TIME_BUDGET", 0.0)
    text, results = _text_with_detections(10_000)
    assert filter_results(results, text, Settings(allow_patterns=("Berlin",))) == results[0::2]


def test_a_pattern_of_the_engine_alone_is_refused_by_re(caplog):
    """(?r) searches from the end, so the matches would not come in order; re does not know the flag."""
    assert regex.compile(r"(?r)Berlin").search("Berlin") is not None
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert parse_allow_patterns(r"(?r)Berlin") == ()
    assert "Ignoring invalid allow-list pattern '(?r)Berlin'" in caplog.text


def test_the_budget_counts_the_processor_time_of_the_thread_not_the_wall_clock():
    """A file action and a task worker wait on each other for the GIL: waiting is not work. A pattern whose
    matches wait is not skipped, where the wall clock made it run out of its budget."""
    pause = 0.15  # the pass makes three engine calls, and this text has less than three pauses in its budget
    berlin = regex.compile("Berlin")
    around = Around(berlin, before=lambda name: time.sleep(pause))
    text = "Anna Meyer works in Berlin."
    results = [_result(0, 10), _result(20, 26)]
    assert config._time_budget(text) < pause * 3
    assert config._allow_listed(around, results, text) == {1}


def test_a_match_the_engine_stops_for_the_work_of_other_threads_is_started_again():
    """The engine counts the processor time of the whole process, so work that other threads do without the
    GIL can stop a match on which this thread spent little: that match is run again, not treated as slow."""
    berlin = regex.compile("Berlin")
    text = "Anna Meyer works in Berlin."
    results = [_result(0, 10), _result(20, 26)]

    def stop_once(_name):
        if around.calls == ["finditer"]:
            raise TimeoutError

    around = Around(berlin, before=stop_once)
    assert config._allow_listed(around, results, text) == {1}
    assert around.calls.count("finditer") == 2


def test_a_match_that_keeps_stopping_is_given_up_after_a_few_starts():
    def stop_always(_name):
        raise TimeoutError

    around = Around(regex.compile("Berlin"), before=stop_always)
    with pytest.raises(TimeoutError):
        config._allow_listed(around, [_result(20, 26)], "Anna Meyer works in Berlin.")
    assert len(around.calls) == config._ENGINE_ATTEMPTS


def _burn_the_gil(stop):
    while not stop.is_set():
        sum(i * i for i in range(1000))


def test_a_sound_pattern_is_not_skipped_next_to_threads_that_work_at_the_same_time(caplog):
    """A file action and a task worker can run CPU-heavy work at the same time without a skip.

    Waiting is not work: the budget counts the processor time of the thread, and the engine keeps
    the GIL during a match instead of queuing to take it back, so the sound pattern is kept and the
    pass stays short.
    """
    text, results = _text_with_detections(4000)
    settings = Settings(allow_patterns=("Berlin",))
    assert filter_results(results, text, settings) == results[0::2]
    stop = threading.Event()
    threads = [threading.Thread(target=_burn_the_gil, args=(stop,), daemon=True) for _ in range(3)]
    for thread in threads:
        thread.start()
    try:
        time.sleep(0.1)
        with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
            started = time.perf_counter()
            assert filter_results(results, text, settings) == results[0::2]
            assert time.perf_counter() - started < 2.0
    finally:
        stop.set()
        for thread in threads:
            thread.join()
    assert caplog.text == ""


#: A pattern that is slow in one search and names nothing the sample strings hold: on a text of words,
#: every start position fails after trying the partitions of the words up to the next dot, and the text
#: has thousands of them.
SLOW_IN_ONE_MATCH = r"(\w+\s?)+[.;]$"


def _text_of_words(lines):
    return "Anna Meyer grew up in Berlin and works with Acme on open source software. " * lines


def test_no_call_of_the_engine_gets_more_than_the_cap():
    """The budget of a long text is larger than the cap, and no call of the engine gets more.

    The scans of the text and the full matches alike.
    """
    text, results = _text_with_detections(4000)
    assert config._time_budget(text) > config.ALLOW_PATTERN_CALL_TIME_CAP
    around = Around(regex.compile("Berlin"), before=lambda name: None)
    assert config._allow_listed(around, results, text) == set(range(1, len(results), 2))
    assert len(around.limits) == 1 + 3 * 4000  # one scan, two full matches per name and one per Berlin
    assert max(around.limits) <= config.ALLOW_PATTERN_CALL_TIME_CAP


def test_a_pattern_that_is_slow_in_one_search_holds_nothing_longer_than_the_cap(monkeypatch, caplog):
    """While the engine searches, nothing else in the process runs.

    Not the event loop that answers a heartbeat or a file action. With the budget for its limit the
    slow search holds everything for as long as it needs, the better part of a second; limited to
    the cap it is stopped, the pattern is dropped with a warning, and the hold stays near the cap. The
    hold is counted in the processor time of the searching thread, the unit the cap is enforced in.
    """
    text = _text_of_words(2800)
    results = [_result(match.start(), match.end()) for match in re.finditer("Anna Meyer|Berlin", text)]
    settings = Settings(allow_patterns=(SLOW_IN_ONE_MATCH,))
    assert config._time_budget(text) > 0.5

    monkeypatch.setattr(config, "_ALLOW_PATTERN_PROBE", ())  # what the sample text refuses is not what is measured
    monkeypatch.setattr(config, "ALLOW_PATTERN_CALL_TIME_CAP", config._time_budget(text), raising=False)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        assert filter_results(results, text, settings) == results
    assert caplog.text == ""
    _, longest = Ticks().hold_during(lambda: filter_results(results, text, settings))
    assert longest >= 0.5

    monkeypatch.setattr(config, "ALLOW_PATTERN_CALL_TIME_CAP", 0.05)
    with caplog.at_level(logging.WARNING, logger=LOGGER_NAME):
        kept, longest = Ticks().hold_during(lambda: filter_results(results, text, settings))
    assert kept == results
    assert "Ignoring allow-list pattern" in caplog.text and "0.05 s" in caplog.text
    assert longest < 0.05 * 3 + 0.1


def _cut_after(pattern, count):
    """A pattern whose scan raises ``TimeoutError`` after every ``count`` matches that stand for progress.

    The empty match a scan finds again at ``pos`` is passed over by ``_regions`` and is not counted.
    """

    class Cut:
        def finditer(self, text, pos=None, timeout=None, concurrent=None):
            def matches():
                index = 0
                for match in pattern.finditer(text, pos, timeout=timeout, concurrent=concurrent):
                    yield match
                    if index == 0 and match.span() == (pos, pos):
                        continue
                    index += 1
                    if index == count:
                        raise TimeoutError

            return matches()

    return Cut()


def test_a_scan_that_is_stopped_goes_on_from_its_last_match():
    """A scan that is stopped goes on from its last match and finds the matches of one scan.

    The limit of the engine covers the whole scan, and a scan that runs out of it goes on from the
    end of its last match, not from the start; an empty match at the position it goes on from is
    found again and passed over. The texts are every string of at most four characters over
    "a", "b", a space and a line break.
    """
    shapes = [r"(?=a)|ab", r"\b|ab", r"(?<=a)b|ab", "a(?:b|)a", r"^a|b$", r"\ba\b", "b+a?", "a|", r"b|a?", r"$|^|a"]
    for shape in shapes:
        plain = regex.compile(shape)
        for size in range(5):
            for letters in itertools.product("ab \n", repeat=size):
                text = "".join(letters)
                expected = [match.span() for match in plain.finditer(text) if match.end() > match.start()]
                for count in (1, 2, 3):
                    assert config._regions(_cut_after(plain, count), text, lambda: 30.0) == expected, (
                        shape,
                        text,
                        count,
                    )


def test_a_search_that_is_slow_by_itself_is_not_started_again(monkeypatch):
    """A call that was slow by itself is not started again.

    A call the engine stopped and on which this thread spent nearly the whole limit raises at once;
    one on which it spent little is started again.
    """
    monkeypatch.setattr(config, "ALLOW_PATTERN_CALL_TIME_CAP", 0.05)
    results = [_result(20, 26)]

    def burn_then_stop(_name):
        end = time.thread_time() + around.limits[-1] * config._OWN_SHARE
        while time.thread_time() < end:
            pass
        raise TimeoutError

    around = Around(regex.compile("Berlin"), before=burn_then_stop)
    with pytest.raises(TimeoutError):
        config._allow_listed(around, results, "Anna Meyer works in Berlin.")
    assert len(around.calls) == 1
