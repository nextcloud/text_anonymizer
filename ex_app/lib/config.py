# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Detection settings: built-in defaults, environment overrides and admin appconfig overrides.

Values are resolved lowest to highest: built-in default (no threshold, nothing ignored,
nothing allow-listed), ``TEXT_ANONYMIZER_*`` environment variable, admin value saved
through the declarative settings form (``oc_appconfig_ex``). An admin value that is empty
or holds nothing valid keeps the level below. The declarative form stores
by field id, so the form field ids and the appconfig keys are the environment variable
names (see :data:`ADMIN_CONFIG_KEYS`).

:func:`filter_results` applies a resolved :class:`Settings` to analyzer results, so the
detection pipeline (anonymizer module) and any task wiring share one predicate for the
three knobs.
"""

from __future__ import annotations

import functools
import logging
import os
import re
import time
import warnings
from bisect import bisect_right
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, TypeVar

import regex

if TYPE_CHECKING:
    from presidio_analyzer import RecognizerResult

T = TypeVar("T")

LOGGER = logging.getLogger("text_anonymizer.config")

#: Processor seconds of its own that one allow-list pattern may spend on one analysis of a short
#: text. It is the time of the thread and not of the clock, so that a file action and a task
#: worker working at the same time do not make a sound pattern run out of it. A sound pattern
#: needs microseconds; one that needs more, such as a quantified group that backtracks on long
#: text, is ignored for that analysis, so its entities are treated as not allow-listed.
ALLOW_PATTERN_TIME_BUDGET = 0.25

#: What that budget grows by per character of the text: the engine scans the whole text once,
#: close to 2 µs a character for an alternation of five hundred names, and a long text has many
#: detections to match. The analysis itself takes about 20 µs a character.
ALLOW_PATTERN_SECONDS_PER_CHARACTER = 1e-5

#: What the budget of one pattern on one analysis never exceeds, whatever the length of the text.
ALLOW_PATTERN_TIME_CAP = 5.0

#: Processor seconds that one call of the engine may take at the most, whatever is left of the budget.
#: The engine keeps the GIL during a call, so while it searches nothing else in the process runs, not
#: the event loop that answers a heartbeat or a file action. A sound pattern needs tens of milliseconds
#: for one call on a long text; this is well under the three seconds Nextcloud allows a request to an
#: ExApp and the five of its setup check.
ALLOW_PATTERN_CALL_TIME_CAP = 0.5

#: How many times at the most a match that the engine stopped is started again (see :func:`_match`).
_ENGINE_ATTEMPTS = 3

#: The share of its limit that the thread of a stopped call must have spent itself for the call to
#: count as slow by itself: the engine counts the processor time of the whole process, and next to a
#: call that is slow by itself the event loop and the other threads use a little of it too.
_OWN_SHARE = 0.9

#: The confidence threshold suggested in the settings form. No threshold is in force until
#: the administrator saves one or the environment sets ``TEXT_ANONYMIZER_SCORE_THRESHOLD``;
#: this value is what the form shows as a placeholder, not an implicit filter.
DEFAULT_SCORE_THRESHOLD = 0.5

ENV_SCORE_THRESHOLD = "TEXT_ANONYMIZER_SCORE_THRESHOLD"
ENV_IGNORED_ENTITY_TYPES = "TEXT_ANONYMIZER_IGNORED_ENTITY_TYPES"
ENV_ALLOW_PATTERNS = "TEXT_ANONYMIZER_ALLOW_PATTERNS"

#: The oc_appconfig_ex keys the declarative settings form writes (one per knob).
ADMIN_CONFIG_KEYS = (ENV_SCORE_THRESHOLD, ENV_IGNORED_ENTITY_TYPES, ENV_ALLOW_PATTERNS)


def _parse_score_threshold(raw: str) -> float | None:
    """Parse a threshold string, returning None for anything outside ``[0.0, 1.0]`` or unparseable."""
    try:
        value = float(raw)
    except ValueError:
        return None
    if not 0.0 <= value <= 1.0:
        return None
    return value


def _parse_layered_threshold(raw: str, owner: str) -> float | None:
    """The threshold in ``raw``, or None after a warning that names ``owner`` (the environment or
    the admin form) when it is invalid: the lower level then stays in force."""
    threshold = _parse_score_threshold(raw)
    if threshold is None:
        LOGGER.warning("Ignoring invalid %s value for %s: %r (expected 0.0 to 1.0)", owner, ENV_SCORE_THRESHOLD, raw)
    return threshold


def parse_ignored_entity_types(raw: str) -> frozenset[str]:
    """Split a comma-separated entity-type list, dropping empty items.

    Presidio entity types are uppercase by convention (``PERSON``, ``URL``, ...), so items
    are normalized; whitespace around separators is ignored.
    """
    return frozenset(item.strip().upper() for item in raw.split(",") if item.strip())


#: A counted repeat as Python's ``re`` reads one: ``{m}``, ``{m,}``, ``{,n}``, ``{m,n}`` or ``{,}``.
#: Any other brace is a literal to ``re`` and the start of a fuzzy-match constraint to the engine.
_COUNTED_REPEAT = re.compile(r"\{(?:[0-9]+|[0-9]*,[0-9]*)\}")

#: A POSIX class in a character class, ``[[:alpha:]]``: a class of its own to the engine, a set of
#: those characters to ``re``.
_POSIX_CLASS = re.compile(r"\[:\^?[A-Za-z]+:\]")

#: A group that sets the verbose mode: ``(?x)`` or ``(?ix)`` at the start, ``(?x:...)`` anywhere.
_VERBOSE_GROUP = re.compile(r"\(\?[aiLmsux-]*x[aiLmsux-]*[:)]")

#: The whitespace ``re`` passes over in verbose mode. The engine passes over every Unicode space.
_ASCII_SPACE = " \t\n\r\v\f"


def _braces_escaped(source: str) -> str:
    """``source`` with every ``{`` that ``re`` reads as a literal written as ``\\{``.

    To the engine that runs the allow-list a brace that opens no counted repeat starts a
    fuzzy-match constraint, which keeps texts the pattern does not name; ``\\{`` is a literal brace
    to both. The brace of a named character, ``\\N{EM DASH}``, belongs to the escape and stays.
    """
    escaped = []
    pos = 0
    while pos < len(source):
        if source.startswith("\\N{", pos):
            closing = source.find("}", pos + 3)
            end = len(source) if closing < 0 else closing + 1
            escaped.append(source[pos:end])
        elif source[pos] == "\\":
            escaped.append(source[pos : pos + 2])
            end = pos + 2
        elif source[pos] == "{" and not _COUNTED_REPEAT.match(source, pos):
            escaped.append("\\{")
            end = pos + 1
        else:
            escaped.append(source[pos])
            end = pos + 1
        pos = end
    return "".join(escaped)


def _reads_wider(source: str) -> str | None:
    """What the engine would read into ``source`` beyond what ``re`` does, or None when nothing.

    Two constructs cannot be rewritten instead: a POSIX class in a character class, and a space
    that is not ASCII in verbose mode, which ``re`` reads as a character and the engine passes over.
    """
    if _VERBOSE_GROUP.search(source) and any(char.isspace() and char not in _ASCII_SPACE for char in source):
        return "in verbose mode the engine passes over every Unicode space, and re only over the ASCII ones"
    pos = 0
    while pos < len(source):
        char = source[pos]
        if char == "\\":
            pos += 2
        elif char == "[":
            member = pos + 1 + (source[pos + 1 : pos + 2] == "^")
            member += source[member : member + 1] == "]"  # a leading ] is a member of the class, not its end
            end = member
            while end < len(source) and source[end] != "]":
                end += 2 if source[end] == "\\" else 1
            if _POSIX_CLASS.search(source, member, end + 1):
                return (
                    "the engine reads a POSIX class such as [[:alpha:]] in a character class, and re a set"
                    " of those characters"
                )
            pos = end + 1
        else:
            pos += 1
    return None


#: Strings of ordinary words and numbers that an allow-list pattern is tried on. One that matches any of
#: them stands for any text, as .+ or \w+ does, and keeps every detection, or nearly.
_ALLOW_PATTERN_SAMPLES = ("abc", "XYZ", "123", "Abc", "Abc Xyz")


@functools.lru_cache(maxsize=256)
def _compile_allow_pattern(source: str) -> regex.Pattern | None:
    """``source`` compiled for the engine that bounds the match time, or None when it is ignored.

    Compiled and tried once per pattern text and process, and remembered: a refused pattern is
    warned about once then. Python's ``re`` decides what is a valid pattern and what it means, so
    the syntax is the documented one and the engine's own extensions cannot give a pattern another
    meaning: a brace that ``re`` reads as a literal reaches the engine escaped, and what cannot be
    rewritten is refused. A pattern that stands for any text is refused too: one that can match
    nothing, one that matches a string of :data:`_ALLOW_PATTERN_SAMPLES`, or one that would keep a
    value planted in :data:`_ALLOW_PATTERN_PROBE` (see :func:`_keeps_planted`), which stands for a
    whole kind of personal data.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # what re suspects of a nested set is settled here
            re.compile(source)
        if wider := _reads_wider(source):
            LOGGER.warning("Ignoring allow-list pattern %r: %s", source, wider)
            return None
        compiled = regex.compile(_braces_escaped(source))
        if compiled.fullmatch("") is not None:
            LOGGER.warning(
                "Ignoring allow-list pattern %r: it can match nothing, so it would stand for any text", source
            )
            return None
        try:
            sample = _sample_matched(compiled)
        except TimeoutError:
            LOGGER.warning("Ignoring allow-list pattern %r: it takes too long on a string of a few characters", source)
            return None
        if sample is not None:
            LOGGER.warning(
                "Ignoring allow-list pattern %r: it matches %r, so it would stand for any text", source, sample
            )
            return None
        try:
            planted = _keeps_planted(compiled)
        except TimeoutError:
            LOGGER.warning("Ignoring allow-list pattern %r: it takes too long on the sample text", source)
            return None
        if planted is not None:
            LOGGER.warning(
                "Ignoring allow-list pattern %r: it would keep %r of the sample text, so it would keep a whole kind of"
                " personal data",
                source,
                planted,
            )
            return None
        return compiled
    except (re.error, regex.error) as e:
        LOGGER.warning("Ignoring invalid allow-list pattern %r: %s", source, e)
        return None


def _sample_matched(compiled: regex.Pattern) -> str | None:
    """The string of :data:`_ALLOW_PATTERN_SAMPLES` that ``compiled`` matches the whole of, or None.

    Raises ``TimeoutError`` once a sample takes more than :data:`ALLOW_PATTERN_CALL_TIME_CAP`.
    """
    for sample in _ALLOW_PATTERN_SAMPLES:
        if compiled.fullmatch(sample, timeout=ALLOW_PATTERN_CALL_TIME_CAP, concurrent=False) is not None:
            return sample
    return None


def _digit_run(length: int) -> str:
    """A run of ``length`` digits, fixed for the length."""
    return "".join(str((length * 7919 + position * 104729) % 10) for position in range(length))


#: What the sample texts of :data:`_ALLOW_PATTERN_PROBE` plant, all made up: names in a Latin, an accented, a Cyrillic
#: and a Chinese script, in lower case, in capitals and in mixed case; card numbers as Presidio finds them, apart, with
#: spaces and with hyphens; IBANs; phone numbers with a country code and without; an IP address; and a run of digits of
#: every length from six to thirty-two, the longest that a card number or an IBAN has. A pattern that keeps one of them
#: would keep every one of its kind. There is no e-mail address and no URL: a pattern for those is left to the
#: administrator.
_PROBE_CANARIES: tuple[tuple[str, str], ...] = (
    ("PERSON", "Zorvek Plimstad"),
    ("PERSON", "Plimstad"),
    ("PERSON", "plimstad"),
    ("PERSON", "PLIMSTAD"),
    ("PERSON", "Nastrom"),
    ("PERSON", "Velquist"),
    ("PERSON", "Jürgen Ölbrecht"),
    ("PERSON", "Zorvek Ostergardsvik"),
    ("PERSON", "Ostergardsvik"),
    ("PERSON", "Ostergardvik"),
    ("PERSON", "Osterlingsborg"),
    ("PERSON", "zorvekflandsmark"),
    ("PERSON", "OSTERLINGSBORG"),
    ("PERSON", "Зоряна Пликова"),
    ("PERSON", "Пликова"),
    ("PERSON", "郑晓明"),
    ("CREDIT_CARD", "4111111111111111"),
    ("CREDIT_CARD", "4111 1111 1111 1111"),
    ("CREDIT_CARD", "4111-1111-1111-1111"),
    ("CREDIT_CARD", "378282246310005"),
    ("CREDIT_CARD", "6011111111111117"),
    ("CREDIT_CARD", "6011 1111 1111 1117"),
    ("IBAN_CODE", "DE89370400440532013000"),
    ("IBAN_CODE", "DE89 3704 0044 0532 0130 00"),
    ("IBAN_CODE", "GB82WEST12345698765432"),
    ("PHONE_NUMBER", "+49 30 9182736"),
    ("PHONE_NUMBER", "030 918273 46"),
    ("IP_ADDRESS", "172.16.254.1"),
    *(("ID", _digit_run(length)) for length in range(6, 33)),
)

#: The surroundings of ordinary text that every planted value is put in: alone, in a salutation, at the end of a
#: sentence, in parentheses, in quotation marks, after a title, at the end of a line, and as a labelled value.
_PROBE_CONTEXTS = ("{}", "Dear {},", "We met {}.", "({})", '"{}"', "Mr {} wrote:", "\t{}\r\n", "name: {}; ok")

#: The characters of the one line of the second sample text: the chunk size of ``anonymizer.py``, the longest line a
#: chunk of an analysis holds. A pattern that needs more characters than a chunk can never match inside one.
_PROBE_LINE_LENGTH = 10_000

_PROBE_FILLER = "The weekly report was sent on time and nobody raised any question about it"


@dataclass(frozen=True)
class _Planted:
    """A detection planted in a sample text: what :func:`_allow_listed` reads of a detection."""

    entity_type: str
    start: int
    end: int


def _prose(words: list[str], count: int) -> str:
    """The first ``count`` of the ``words`` of the filler sentence, with a space after."""
    return " ".join(words[:count]) + " "


def _probe_texts() -> tuple[tuple[str, tuple[_Planted, ...]], ...]:
    """Two sample texts with every value of :data:`_PROBE_CANARIES` planted in them as a detection.

    In the first, a line per detection, each value in one of the :data:`_PROBE_CONTEXTS` after a line of prose of a
    varying length. The second is one line of :data:`_PROBE_LINE_LENGTH` characters with the values spread over it; a
    value cut by the end of the line is left in the text and is no detection.
    """
    words = _PROBE_FILLER.split()

    def lines():
        for index, (kind, value) in enumerate(_PROBE_CANARIES):
            for context_index, context in enumerate(_PROBE_CONTEXTS):
                before, after = context.split("{}")
                yield f"{_prose(words, (index * 7 + context_index * 13) % 6)}\n{before}", kind, value, after + " "

    def one_line():
        unit = 0
        length = 0
        while length < _PROBE_LINE_LENGTH:
            before = _prose(words, unit % 12 + 1)
            kind, value = _PROBE_CANARIES[unit % len(_PROBE_CANARIES)]
            yield before, kind, value, " "
            length += len(before) + len(value) + 1
            unit += 1

    texts = []
    for units, limit in ((lines(), None), (one_line(), _PROBE_LINE_LENGTH)):
        parts, planted, position = [], [], 0
        for before, kind, value, after in units:
            parts.append(before)
            position += len(before)
            planted.append(_Planted(kind, position, position + len(value)))
            parts += [value, after]
            position += len(value) + len(after)
        text = "".join(parts)[:limit]
        planted = [one for one in planted if one.end <= len(text)]
        texts.append((text, tuple(planted)))
    return tuple(texts)


#: The sample texts an allow-list pattern is tried on as an analysis tries it (see :func:`_keeps_planted`), each with
#: the detections planted in it.
_ALLOW_PATTERN_PROBE = _probe_texts()


def parse_allow_patterns(raw: str) -> tuple[tuple[str, regex.Pattern], ...]:
    """Split a newline-separated regular-expression list into ``(source, compiled)`` pairs.

    Patterns are validated here and dropped with a warning instead of failing every
    later analysis: an invalid one, and one that stands for any text (see
    :func:`_compile_allow_pattern`); the remaining patterns stay in force. The patterns are
    compiled for the ``regex`` engine because it bounds the time of a match (see
    :data:`ALLOW_PATTERN_TIME_BUDGET`).
    """
    patterns = []
    for line in raw.splitlines():
        source = line.strip()
        if source and (compiled := _compile_allow_pattern(source)) is not None:
            patterns.append((source, compiled))
    return tuple(patterns)


@dataclass(frozen=True)
class Settings:
    """Resolved detection knobs; see the module docstring for the precedence order.

    ``score_threshold`` is ``None`` until the threshold itself is set through the
    environment or by the administrator: other knobs being active must not silently
    start dropping low-score detections.
    """

    score_threshold: float | None = None
    ignored_entity_types: frozenset[str] = frozenset()
    allow_patterns: tuple[str, ...] = ()

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``env`` (defaults to the process environment).

        Each setting is read on its own and an invalid one falls back to its default with a
        warning naming the variable, like the admin layering: a bad value in the environment
        never hides the other settings. An invalid threshold leaves the threshold unset, so
        it filters nothing instead of silently dropping detections.
        """
        env = os.environ if env is None else env
        raw = env.get(ENV_SCORE_THRESHOLD)
        return cls(
            score_threshold=_parse_layered_threshold(raw, "environment") if raw else None,
            ignored_entity_types=parse_ignored_entity_types(env.get(ENV_IGNORED_ENTITY_TYPES, "")),
            allow_patterns=tuple(source for source, _ in parse_allow_patterns(env.get(ENV_ALLOW_PATTERNS, ""))),
        )


def _admin_value(values: Mapping[str, str], key: str) -> str:
    """The value the administrator saved for ``key``, without the whitespace around it.

    An absent or blank value is the empty string, which keeps the lower level.
    """
    return (values.get(key) or "").strip()


def _warn_yields_nothing(key: str, raw: str) -> None:
    """Log that the admin value ``raw`` of ``key`` holds nothing valid, so the lower level stays."""
    LOGGER.warning("Ignoring admin value for %s: %r holds nothing valid, the lower level stays in force", key, raw)


@functools.lru_cache(maxsize=256)
def _admin_threshold(raw: str) -> float | None:
    """The threshold in the admin value ``raw``, parsed once per value and process."""
    return _parse_layered_threshold(raw, "admin")


@functools.lru_cache(maxsize=256)
def _admin_ignored_types(raw: str) -> frozenset[str]:
    """The entity types in the admin value ``raw``, parsed once per value and process.

    An empty set when the value holds none: the warning is logged once per value then.
    """
    types = parse_ignored_entity_types(raw)
    if not types and raw:
        _warn_yields_nothing(ENV_IGNORED_ENTITY_TYPES, raw)
    return types


@functools.lru_cache(maxsize=256)
def _admin_allow_patterns(raw: str) -> tuple[str, ...]:
    """The valid pattern sources in the admin value ``raw``, parsed once per value and process.

    An empty tuple when the value holds none: the warning is logged once per value then, as is that of every
    refused pattern (see :func:`_compile_allow_pattern`).
    """
    sources = tuple(source for source, _ in parse_allow_patterns(raw))
    if not sources and raw:
        _warn_yields_nothing(ENV_ALLOW_PATTERNS, raw)
    return sources


def forget_cached() -> None:
    """Forget the patterns compiled and the admin values parsed so far: the next use parses them anew."""
    for cached in (_compile_allow_pattern, _admin_threshold, _admin_ignored_types, _admin_allow_patterns):
        cached.cache_clear()


def apply_admin_config(base: Settings, values: Mapping[str, str]) -> Settings:
    """Layer admin-saved appconfig values over ``base``.

    A value set on the server replaces the lower level as a whole: a list with some valid entries
    replaces the lower list with those entries alone. An unset, empty or blank key keeps the lower
    level, and so does a value that holds nothing valid, such as only commas or only refused
    patterns: a warning names the key then, once per value, so an admin typo can never break task
    processing or drop the settings of the environment. Each value is parsed once per value and
    process, so that no task repeats the work or the warnings of the one before.
    """
    overrides: dict[str, object] = {}
    raw = _admin_value(values, ENV_SCORE_THRESHOLD)
    if raw and (threshold := _admin_threshold(raw)) is not None:
        overrides["score_threshold"] = threshold
    if types := _admin_ignored_types(_admin_value(values, ENV_IGNORED_ENTITY_TYPES)):
        overrides["ignored_entity_types"] = types
    if sources := _admin_allow_patterns(_admin_value(values, ENV_ALLOW_PATTERNS)):
        overrides["allow_patterns"] = sources
    return replace(base, **overrides) if overrides else base


#: A possessive at the end of a detection, "Anna Meyer's", which a recognizer counts as part of the name.
_POSSESSIVE = re.compile(r"['\u2019]s$", re.IGNORECASE)


def _name_bounds(text: str, start: int, end: int) -> tuple[int, int]:
    """The part of a detection that is the name itself: without the spaces around it and without a
    possessive at its end."""
    start, end = max(0, start), min(len(text), end)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end - start > 2 and _POSSESSIVE.search(text, start, end):
        end -= 2
    return start, end


def _widened_span(text: str, start: int, end: int) -> str:
    """The span extended to the surrounding word boundaries (apostrophes and hyphens count
    as word-internal), so a detection cutting a word in half still hits allow-list patterns
    written for the full word. Spans outside the text are returned unsliced."""
    if not 0 <= start < end <= len(text):
        return text[start:end]
    while start > 0 and (text[start - 1].isalnum() or text[start - 1] in "'-"):
        start -= 1
    while end < len(text) and (text[end].isalnum() or text[end] in "'-"):
        end += 1
    return text[start:end]


def _time_budget(text: str) -> float:
    """Processor seconds of its own that one allow-list pattern may spend on ``text``:
    :data:`ALLOW_PATTERN_TIME_BUDGET` for a short text, :data:`ALLOW_PATTERN_SECONDS_PER_CHARACTER`
    more per character, and :data:`ALLOW_PATTERN_TIME_CAP` at the most."""
    return min(ALLOW_PATTERN_TIME_CAP, ALLOW_PATTERN_TIME_BUDGET + ALLOW_PATTERN_SECONDS_PER_CHARACTER * len(text))


def _call_limit(seconds_left: Callable[[], float]) -> float:
    """The seconds one call of the engine gets.

    What is left of the budget of the pattern (it raises ``TimeoutError`` once nothing is), and
    :data:`ALLOW_PATTERN_CALL_TIME_CAP` at the most.
    """
    return min(seconds_left(), ALLOW_PATTERN_CALL_TIME_CAP)


def _slow_by_itself(started: float, limit: float) -> bool:
    """Whether a call of the engine that was stopped was slow by itself.

    The call began at ``started`` (``time.thread_time()``) and spent :data:`_OWN_SHARE` of its
    ``limit`` in the thread that made it: slow by itself, then, and not stopped by the processor
    time other threads used.
    """
    return time.thread_time() - started >= _OWN_SHARE * limit


def _match(call: Callable[[float], T], seconds_left: Callable[[], float]) -> T:
    """``call(limit)``: one call of the engine, limited as :func:`_call_limit` says.

    The engine counts the processor time of the whole process, not of this thread: work that
    other threads do without the GIL can stop a call on which this thread spent little. Such a
    call is started again, at most :data:`_ENGINE_ATTEMPTS` times in all; the result of a call does
    not depend on when it runs. A call that was slow by itself (see :func:`_slow_by_itself`) raises.
    """
    for _ in range(_ENGINE_ATTEMPTS):
        limit = _call_limit(seconds_left)
        started = time.thread_time()
        try:
            return call(limit)
        except TimeoutError:
            if _slow_by_itself(started, limit):
                raise
    raise TimeoutError


def _regions(pattern: regex.Pattern, text: str, seconds_left: Callable[[], float]) -> list[tuple[int, int]]:
    """The spans of the matches of ``pattern`` in ``text`` that hold at least one character.

    The engine keeps the GIL during a call (concurrent=False): while it searches, nothing else in
    the process runs, not the event loop and not a file action. No call gets more than the time of
    :func:`_call_limit`, so that is the longest the others wait, and they run between two matches.

    The limit of the engine covers the whole scan from the call on, and the scan of a long text
    with many matches can need more than one limit in all: a scan that is stopped after it found
    a match goes on from the end of that match instead of from the start, and finds the matches
    of one scan; an empty match is found again at the position it goes on from and is passed
    over. A scan that is stopped before it found a match is treated as :func:`_match` treats a
    call: started again, unless it was slow by itself.

    The engine finds the matches from left to right and never inside the one before, so the
    regions are in the order of their start and do not overlap; (?r), which would reverse that,
    is the engine's own syntax and re refuses the pattern before it comes here.
    """
    found = []
    position, last = 0, None
    stalled = 0
    while True:
        limit = _call_limit(seconds_left)
        started = time.thread_time()
        resumed_at = (position, last)
        try:
            for match in pattern.finditer(text, position, timeout=limit, concurrent=False):
                if match.span() == last:
                    continue
                last = match.span()
                if match.end() > match.start():
                    found.append(last)
                position = match.end()
            return found
        except TimeoutError:
            if (position, last) != resumed_at:
                stalled = 0
            elif _slow_by_itself(started, limit) or stalled == _ENGINE_ATTEMPTS - 1:
                raise
            else:
                stalled += 1


def _matches(pattern: regex.Pattern, candidate: str, seconds_left: Callable[[], float]) -> bool:
    """Whether ``pattern`` matches the whole of ``candidate``."""
    return _match(lambda limit: pattern.fullmatch(candidate, timeout=limit, concurrent=False), seconds_left) is not None


def _warn_timed_out(source: str, text: str, detections: int, budget: float) -> None:
    """Log that ``source`` was ignored on ``text``, so none of its names is kept there.

    One call of the engine needed more than :data:`ALLOW_PATTERN_CALL_TIME_CAP`, or the pattern
    spent the processor time ``budget`` it may use on one analysis.
    """
    LOGGER.warning(
        "Ignoring allow-list pattern %r on a text of %d characters with %d detections: one match needed more"
        " than its %.2f s, or the pattern used up its budget of %.2f s of processor time, so none of its names"
        " is kept there. A group with a quantifier that can match the same text in several ways needs time"
        " that grows fast with the length of the text.",
        source,
        len(text),
        detections,
        ALLOW_PATTERN_CALL_TIME_CAP,
        budget,
    )


def _allow_listed(pattern: regex.Pattern, results: list[RecognizerResult], text: str) -> set[int]:
    """The indexes of the ``results`` that ``pattern`` keeps as-is.

    Raises ``TimeoutError`` once the pattern has spent its time budget (see :func:`_time_budget`)
    on this call or one call of the engine needed more than :data:`ALLOW_PATTERN_CALL_TIME_CAP`, so
    the caller drops every verdict of the pattern at once instead of keeping the entities it had
    matched before running out of time.
    """
    budget = _time_budget(text)
    started = time.thread_time()

    def seconds_left() -> float:
        left = budget - (time.thread_time() - started)
        if left <= 0:
            raise TimeoutError
        return left

    regions = _regions(pattern, text, seconds_left)
    starts = [start for start, _ in regions]
    listed = set()
    for index, result in enumerate(results):
        start, end = _name_bounds(text, result.start, result.end)
        if end <= start:
            continue
        span = text[start:end]
        widened = _widened_span(text, start, end)
        if _matches(pattern, span, seconds_left):
            listed.add(index)
        elif _matches(pattern, widened, seconds_left):
            listed.add(index)
        else:
            # The region with the greatest start at or before the detection is the only one that
            # can enclose it; a binary search finds it whatever the number of regions.
            enclosing = bisect_right(starts, start) - 1
            if enclosing >= 0 and end <= regions[enclosing][1]:
                listed.add(index)
    return listed


def _keeps_planted(compiled: regex.Pattern) -> str | None:
    """The value planted in :data:`_ALLOW_PATTERN_PROBE` that ``compiled`` keeps, or None.

    The texts are tried as an analysis tries a pattern, by :func:`_allow_listed` and under its budget; a
    ``TimeoutError`` means that the pattern is too slow on a text as long as a chunk.
    """
    for text, planted in _ALLOW_PATTERN_PROBE:
        kept = _allow_listed(compiled, list(planted), text)
        if kept:
            value = planted[min(kept)]
            return text[value.start : value.end]
    return None


def filter_results(results: list[RecognizerResult], text: str, settings: Settings) -> list[RecognizerResult]:
    """Drop results the settings suppress, keeping order.

    A result is dropped when its entity type is ignored, or when its matched text is
    allow-listed (e.g. a public company name that must never be redacted); a score
    threshold drops low-scoring results only when the threshold itself is set (see
    :class:`Settings`). An allow-list pattern suppresses a result when the pattern
    matches the whole span text, the whole span text widened to word boundaries, or
    when the span lies inside a match of the pattern in the analyzed text; the last
    two tolerate recognizer boundary drift around an allow-listed phrase, such as a
    detector bounding only "Nextcloud" inside "Nextcloud GmbH", and a possessive or a space
    a detector adds to a name is not part of it. A pattern that matches only part of a
    longer name does not keep that name.

    Each pattern gets a time budget per call, :data:`ALLOW_PATTERN_TIME_BUDGET` for a short
    text and more for a long one (see :func:`_time_budget`), counted in the processor time of
    the thread; and no single call of the engine takes more than
    :data:`ALLOW_PATTERN_CALL_TIME_CAP`, because nothing else in the process runs while one does.
    A pattern that spends its budget or needs more than the cap for one match is ignored for the
    whole call, so its entities stay redacted and no administrator's pattern can hold the app.
    """
    kept = []
    for result in results:
        if settings.score_threshold is not None and result.score < settings.score_threshold:
            continue
        if result.entity_type in settings.ignored_entity_types:
            continue
        kept.append(result)
    if not settings.allow_patterns or not kept:
        return kept
    suppressed = set()
    for source, pattern in parse_allow_patterns("\n".join(settings.allow_patterns)):
        try:
            suppressed |= _allow_listed(pattern, kept, text)
        except TimeoutError:
            _warn_timed_out(source, text, len(kept), _time_budget(text))
    return [result for index, result in enumerate(kept) if index not in suppressed]
