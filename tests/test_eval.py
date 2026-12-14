# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Evaluation harness tests: dataset validity, matching semantics, metric math and a live run.

The live test needs the spaCy model (en_core_web_lg) and is skipped when it is not
installed, e.g. in lint-only environments; the metric and dataset tests always run.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import os
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import anonymizer
import pytest
from config import Settings, _parse_score_threshold, parse_allow_patterns
from presidio_analyzer import RecognizerResult
from presidio_analyzer.predefined_recognizers.nlp_engine_recognizers.spacy_recognizer import SpacyRecognizer
from presidio_analyzer.recognizer_registry.recognizer_registry_provider import RecognizerRegistryProvider
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import EngineResult

EVALS_DIR = Path(__file__).resolve().parents[1] / "evals"


def _load_runner():
    """The runner under a name of its own: a module named ``run`` loaded already must not stand in for it."""
    spec = importlib.util.spec_from_file_location("evals_run", EVALS_DIR / "run.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


eval_run = _load_runner()

#: The ten entity types the starter dataset must cover.
REQUIRED_TYPES = {
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "LOCATION",
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_SSN",
    "URL",
    "IP_ADDRESS",
    "DATE_TIME",
}


def test_starter_dataset_is_valid_and_covers_all_required_types() -> None:
    samples = eval_run.load_dataset(eval_run.DEFAULT_DATASET)
    assert len(samples) >= 25
    annotated = {entity.type for sample in samples for entity in sample.truth}
    assert annotated >= REQUIRED_TYPES
    traps = [sample for sample in samples if not sample.truth]
    assert len(traps) >= 5, "the set must keep false-positive traps (no-PII texts)"


def test_starter_dataset_spans_slice_to_the_annotated_text() -> None:
    """Every stored span must slice to the exact annotated value (annotation rot guard)."""
    with eval_run.DEFAULT_DATASET.open(encoding="utf-8") as fp:
        records = [json.loads(line) for line in fp if line.strip()]
    for record in records:
        for entity in record["entities"]:
            assert record["text"][entity["start"] : entity["end"]] == entity["text"]


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ('{"text": "abc", "entities": [{"type": "X", "start": 0, "end": 99}]}', "span out of range"),
        ('{"text": "abc", "entities": [{"type": "X", "start": 2, "end": 1}]}', "start after end"),
        (
            '{"text": "abcd", "entities": [{"type": "X", "start": 0, "end": 3},'
            ' {"type": "Y", "start": 2, "end": 4}]}',
            "overlapping spans",
        ),
        ('{"entities": []}', "missing text key"),
        ("not json", "malformed json"),
    ],
)
def test_malformed_records_are_rejected(tmp_path: Path, line: str, reason: str) -> None:
    dataset = tmp_path / "bad.jsonl"
    dataset.write_text(line + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        eval_run.load_dataset(dataset)


def test_empty_dataset_is_rejected(tmp_path: Path) -> None:
    dataset = tmp_path / "empty.jsonl"
    dataset.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no records"):
        eval_run.load_dataset(dataset)


GOOD_RECORD = {
    "text": "Call Maria Schmidt.",
    "entities": [{"type": "PERSON", "start": 5, "end": 18, "text": "Maria Schmidt"}],
}
GOOD_LINE = json.dumps(GOOD_RECORD)


def _run_main(tmp_path: Path, capsys, record: object) -> tuple[int, str]:
    """``main`` on a dataset of one valid line and ``record``: its exit code and its stderr."""
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(GOOD_LINE + "\n" + json.dumps(record) + "\n", encoding="utf-8")
    code = eval_run.main(["--dataset", str(dataset)])
    return code, capsys.readouterr().err


def _run_main_on(capsys, dataset: Path, *extra: str) -> tuple[int, str, str]:
    """``main`` on ``dataset`` with ``extra`` flags: its exit code, its stderr and its stdout."""
    code = eval_run.main(["--dataset", str(dataset), *extra])
    captured = capsys.readouterr()
    return code, captured.err, captured.out


def _assert_clean_error(capsys, dataset: Path, expected: str, *extra: str) -> None:
    """The run ends with ``error: <expected>`` on stderr and the exit code 2; nothing is printed before it."""
    code, error, out = _run_main_on(capsys, dataset, *extra)

    assert code == 2
    assert error == f"error: {expected}\n"
    assert out == ""


def test_a_missing_dataset_is_an_error_without_a_traceback(tmp_path: Path, capsys) -> None:
    dataset = tmp_path / "no-such-file.jsonl"

    _assert_clean_error(capsys, dataset, f"[Errno 2] No such file or directory: '{dataset}'")


def test_a_directory_as_the_dataset_is_an_error_without_a_traceback(tmp_path: Path, capsys) -> None:
    dataset = tmp_path / "a-directory"
    dataset.mkdir()

    _assert_clean_error(capsys, dataset, f"[Errno 21] Is a directory: '{dataset}'")


def test_a_dataset_without_read_permission_is_an_error_without_a_traceback(tmp_path: Path, capsys) -> None:
    dataset = tmp_path / "unreadable.jsonl"
    dataset.write_text(GOOD_LINE + "\n", encoding="utf-8")
    dataset.chmod(0)
    if os.access(dataset, os.R_OK):
        pytest.skip("the tests run as root, where mode 000 does not keep a file from being read")

    _assert_clean_error(capsys, dataset, f"[Errno 13] Permission denied: '{dataset}'")


def test_a_report_path_in_a_missing_directory_is_an_error_before_the_tables(tmp_path: Path, capsys) -> None:
    """The path of ``--json`` is checked before the analysis: the tables are not printed, then lost with it."""
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(GOOD_LINE + "\n", encoding="utf-8")
    report = tmp_path / "no-such-directory" / "report.json"

    _assert_clean_error(capsys, dataset, f"[Errno 2] No such file or directory: '{report}'", "--json", str(report))
    assert not report.exists()


def test_a_directory_as_the_report_path_is_an_error_before_the_tables(tmp_path: Path, capsys) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(GOOD_LINE + "\n", encoding="utf-8")
    report = tmp_path / "a-directory"
    report.mkdir()

    _assert_clean_error(capsys, dataset, f"[Errno 21] Is a directory: '{report}'", "--json", str(report))


def test_an_earlier_report_stays_when_the_run_fails_after_its_path_was_checked(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Checking the path opens it for appending, not for writing: a run that fails later does not wipe it."""

    def no_model():
        raise OSError("Can't find model 'en_core_web_lg'")

    monkeypatch.setattr(eval_run, "_get_engines", no_model)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(GOOD_LINE + "\n", encoding="utf-8")
    report = tmp_path / "report.json"
    report.write_text("the report of an earlier run\n", encoding="utf-8")

    code, error, out = _run_main_on(capsys, dataset, "--json", str(report))

    assert code == 2
    assert error == "error: Can't find model 'en_core_web_lg'\n"
    assert "Exact span match" not in out
    assert report.read_text(encoding="utf-8") == "the report of an earlier run\n"


def test_a_run_without_a_scorable_text_leaves_no_report_file(tmp_path: Path, capsys, monkeypatch) -> None:
    """The check of the path opens the file for appending, which creates it: a run that then fails takes it away."""
    _use_fake_analyzer(monkeypatch, *OVERLAP_RULES)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(json.dumps(UNSCORABLE_RECORD) + "\n", encoding="utf-8")
    report = tmp_path / "report.json"

    code = eval_run.main(["--dataset", str(dataset), "--json", str(report)])

    assert code == 2
    assert capsys.readouterr().err.endswith("error: none of the 1 texts could be scored\n")
    assert not report.exists()


def test_a_run_whose_engine_fails_to_load_leaves_no_report_file(tmp_path: Path, capsys, monkeypatch) -> None:
    def no_model():
        raise OSError("Can't find model 'en_core_web_lg'")

    monkeypatch.setattr(eval_run, "_get_engines", no_model)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(GOOD_LINE + "\n", encoding="utf-8")
    report = tmp_path / "report.json"

    code = eval_run.main(["--dataset", str(dataset), "--json", str(report)])

    assert code == 2
    assert capsys.readouterr().err == "error: Can't find model 'en_core_web_lg'\n"
    assert not report.exists()


def test_an_interrupted_run_leaves_no_report_file_and_an_earlier_report_stays(tmp_path: Path, monkeypatch) -> None:
    """Ctrl-C during the analysis goes on as before; the file the check created goes, an earlier report stays."""

    def interrupted(text: str, settings: Settings):
        raise KeyboardInterrupt

    monkeypatch.setattr(eval_run, "_get_engines", lambda: (None, None))
    monkeypatch.setattr(eval_run, "detect", interrupted)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(GOOD_LINE + "\n", encoding="utf-8")
    created, earlier = tmp_path / "created.json", tmp_path / "earlier.json"
    earlier.write_text("the report of an earlier run\n", encoding="utf-8")

    with pytest.raises(KeyboardInterrupt):
        eval_run.main(["--dataset", str(dataset), "--json", str(created)])
    with pytest.raises(KeyboardInterrupt):
        eval_run.main(["--dataset", str(dataset), "--json", str(earlier)])

    assert not created.exists()
    assert earlier.read_text(encoding="utf-8") == "the report of an earlier run\n"


@pytest.mark.parametrize("allow", [".*", ".*\n([unclosed", ""], ids=["one-refused", "two-refused", "empty"])
def test_an_allow_flag_without_a_valid_pattern_is_an_error(tmp_path: Path, capsys, monkeypatch, allow: str) -> None:
    """Every pattern refused, or none given: the run would measure no allow list at all, so it does not run."""
    _use_fake_analyzer(monkeypatch, *MAIL_RULES)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(GOOD_LINE + "\n", encoding="utf-8")

    code = eval_run.main(["--dataset", str(dataset), "--allow", allow])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.err == "error: --allow holds no valid pattern\n"
    assert captured.out == ""


def test_an_allow_flag_with_one_valid_pattern_among_refused_ones_runs(tmp_path: Path, capsys, monkeypatch) -> None:
    _use_fake_analyzer(monkeypatch, *MAIL_RULES)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(GOOD_LINE + "\n", encoding="utf-8")

    code = eval_run.main(["--dataset", str(dataset), "--allow", ".*\nJane"])

    assert code == 0
    assert "Settings: threshold=None ignored=- allow=('Jane',)\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("0.5", 0.5), ("1.5", None), ("-0", -0.0), ("nan", None), ("inf", None), ("1e-1", 0.1)],
)
def test_the_threshold_flag_is_parsed_by_the_parser_of_the_settings(raw: str, expected: float | None) -> None:
    """``build_settings`` and ``config._parse_score_threshold`` accept and refuse the same values."""
    assert _parse_score_threshold(raw) == expected
    try:
        accepted = eval_run.build_settings(eval_run.parse_args(["--threshold", raw])).score_threshold
    except ValueError:
        accepted = None

    assert accepted == expected


BAD_RECORDS = [
    ("string-start", {"text": "abc", "entities": [{"type": "X", "start": "0", "end": 3}]}),
    ("string-end", {"text": "abc", "entities": [{"type": "X", "start": 0, "end": "3"}]}),
    ("null-start", {"text": "abc", "entities": [{"type": "X", "start": None, "end": 3}]}),
    ("null-end", {"text": "abc", "entities": [{"type": "X", "start": 0, "end": None}]}),
    ("float-offsets", {"text": "abc", "entities": [{"type": "X", "start": 0.0, "end": 3.0}]}),
    ("boolean-offset", {"text": "abc", "entities": [{"type": "X", "start": True, "end": 3}]}),
    ("text-a-number", {"text": 12345, "entities": []}),
    ("text-null", {"text": None, "entities": []}),
    ("text-a-list", {"text": ["abc"], "entities": []}),
    ("type-a-number", {"text": "abc", "entities": [{"type": 5, "start": 0, "end": 3}]}),
    ("type-empty", {"text": "abc", "entities": [{"type": "", "start": 0, "end": 3}]}),
    ("entities-a-dict", {"text": "abc", "entities": {}}),
    ("entity-a-string", {"text": "abc", "entities": ["X"]}),
]


@pytest.mark.parametrize("record", [record for _, record in BAD_RECORDS], ids=[name for name, _ in BAD_RECORDS])
def test_a_field_of_the_wrong_type_stops_the_run_with_a_clean_error(tmp_path: Path, capsys, record) -> None:
    """A string or null offset, a text that is not a string: a message naming the record, exit code 2."""
    code, error = _run_main(tmp_path, capsys, record)

    assert code == 2
    assert error.startswith(f"error: {tmp_path / 'dataset.jsonl'}:2: ")
    assert "Traceback" not in error


@pytest.mark.parametrize("shift", [-1, 1], ids=["one-to-the-left", "one-to-the-right"])
def test_a_span_that_is_not_its_annotated_text_stops_the_run(tmp_path: Path, capsys, shift: int) -> None:
    """Offsets shifted by one character are refused: the message names the record and the two texts."""
    shifted = {"type": "PERSON", "start": 5 + shift, "end": 18 + shift, "text": "Maria Schmidt"}

    code, error = _run_main(tmp_path, capsys, {"text": "Call Maria Schmidt.", "entities": [shifted]})

    assert code == 2
    start = f"error: {tmp_path / 'dataset.jsonl'}:2: entity 0: span PERSON {5 + shift}-{18 + shift} is "
    assert error.startswith(start)
    assert error.endswith(", not its annotated text 'Maria Schmidt'\n")


def test_a_span_without_annotated_text_loads(tmp_path: Path) -> None:
    """Only a span that names its text is checked against it."""
    dataset = tmp_path / "dataset.jsonl"
    span = {"type": "PERSON", "start": 5, "end": 18}
    dataset.write_text(json.dumps({"text": "Call Maria Schmidt.", "entities": [span]}) + "\n", encoding="utf-8")

    assert eval_run.load_dataset(dataset) == [
        eval_run.Sample("Call Maria Schmidt.", (eval_run.Entity("PERSON", 5, 18),))
    ]


def test_exact_matching_counts_duplicates_one_for_one() -> None:
    truth = [eval_run.Entity("PERSON", 0, 4), eval_run.Entity("URL", 10, 14)]
    detected = [
        eval_run.Entity("PERSON", 0, 4),
        eval_run.Entity("PERSON", 0, 4),  # same span twice: one match, one false positive
        eval_run.Entity("PERSON", 20, 24),  # no matching truth: false positive
    ]
    matched, missed = eval_run.match_exact(detected, truth)
    assert matched == [eval_run.Entity("PERSON", 0, 4)]
    assert missed == [eval_run.Entity("URL", 10, 14)]


def test_partial_matching_prefers_the_largest_overlap() -> None:
    truth = [eval_run.Entity("LOCATION", 10, 30)]
    detected = [eval_run.Entity("LOCATION", 28, 40), eval_run.Entity("LOCATION", 10, 18)]
    matched, missed = eval_run.match_partial(detected, truth)
    assert matched == [eval_run.Entity("LOCATION", 10, 18)]
    assert missed == []
    # the wide-overlap detection was consumed by the only truth; a different type never matches
    matched, missed = eval_run.match_partial(detected, [eval_run.Entity("PERSON", 10, 30)])
    assert matched == []
    assert missed == [eval_run.Entity("PERSON", 10, 30)]


def _assert_legal_pairs(
    detected: list[eval_run.Entity], truth: list[eval_run.Entity], pairs: list[tuple[int, int]]
) -> None:
    """Every pair is of one entity type and overlaps, and no span is in two pairs."""
    detections, truths = [i for i, _ in pairs], [j for _, j in pairs]
    assert len(detections) == len(set(detections))
    assert len(truths) == len(set(truths))
    for i, j in pairs:
        assert detected[i].type == truth[j].type
        assert min(detected[i].end, truth[j].end) > max(detected[i].start, truth[j].start)


def _largest_pairing(detected: list[eval_run.Entity], truth: list[eval_run.Entity]) -> int:
    """The largest number of pairs, by exhaustive search: for the small cases of the tests."""
    best = 0

    def walk(frm: int, taken: frozenset[int], total: int) -> None:
        nonlocal best
        best = max(best, total)
        for i in range(frm, len(detected)):
            for j, t in enumerate(truth):
                overlaps = min(detected[i].end, t.end) > max(detected[i].start, t.start)
                if j not in taken and detected[i].type == t.type and overlaps:
                    walk(i + 1, taken | {j}, total + 1)

    walk(0, frozenset(), 0)
    return best


def test_partial_matching_pairs_as_many_as_the_spans_allow() -> None:
    """The greedy took the only truth another detection could match.

    D1 [0,10] took T1 [2,12] for its overlap of 8, and D2 [10,13] was left without a truth: one true positive,
    one false positive and one false negative. The largest pairing gives T0 to D1 and T1 to D2: two true
    positives and nothing else.
    """
    detected = [eval_run.Entity("PERSON", 0, 10), eval_run.Entity("PERSON", 10, 13)]
    truth = [eval_run.Entity("PERSON", 0, 2), eval_run.Entity("PERSON", 2, 12)]

    counts = _score(eval_run.match_partial, "", detected, truth)

    assert (counts.tp, counts.fp, counts.fn) == (2, 0, 0)
    pairs = eval_run._pair_by_overlap(detected, truth)
    _assert_legal_pairs(detected, truth, pairs)
    assert len(pairs) == 2
    matched, missed = eval_run.match_partial(detected, truth)
    assert matched == detected
    assert missed == []


def test_an_augmenting_path_moves_two_detections() -> None:
    """D takes the truth B holds, B takes the one A holds, and A the one that is free: two detections move."""
    detected = [eval_run.Entity("X", 0, 10), eval_run.Entity("X", 11, 14), eval_run.Entity("X", 14, 17)]
    truth = [eval_run.Entity("X", 0, 2), eval_run.Entity("X", 2, 12), eval_run.Entity("X", 12, 15)]

    counts = _score(eval_run.match_partial, "", detected, truth)

    assert (counts.tp, counts.fp, counts.fn) == (3, 0, 0)
    pairs = eval_run._pair_by_overlap(detected, truth)
    _assert_legal_pairs(detected, truth, pairs)
    assert sorted(pairs) == [(0, 0), (1, 1), (2, 2)]


def test_an_augmenting_path_longer_than_the_recursion_limit() -> None:
    """A chain of 1,500 moves: the greedy gave every detection the truth of the one after it."""
    length = 1_500
    # Truth k lies on 4k to 4k+3 and detection k on 4k+2 to 4k+6: it shares one character with truth k and two
    # with truth k+1, so the greedy pairs it with truth k+1; the last detection shares one with the last truth.
    truth = [eval_run.Entity("X", 4 * k, 4 * k + 3) for k in range(length + 1)]
    detected = [eval_run.Entity("X", 4 * k + 2, 4 * k + 6) for k in range(length + 1)]

    matched, missed = eval_run.match_partial(detected, truth)

    assert len(matched) == length + 1
    assert missed == []


def test_the_partial_matching_keeps_the_types_apart() -> None:
    """Two types on the same span pair with their own, and a detection without a truth stays alone."""
    detected = [eval_run.Entity("LOCATION", 0, 5), eval_run.Entity("PERSON", 0, 5), eval_run.Entity("URL", 50, 60)]
    truth = [eval_run.Entity("PERSON", 0, 5), eval_run.Entity("LOCATION", 0, 5)]

    matched, missed = eval_run.match_partial(detected, truth)

    assert matched == detected[:2]
    assert missed == []


TYPES = ("PERSON", "LOCATION")


def _spans(case: int, part: int) -> list[eval_run.Entity]:
    """Up to five spans of two entity types over the first 26 characters, fixed by ``case`` and ``part``.

    A digest of the two numbers gives the count, the starts, the types and the lengths, so the cases of a test
    are the same at every run without a generator of random numbers.
    """
    drawn = hashlib.shake_256(f"{case}:{part}".encode()).digest(16)
    spans = [
        eval_run.Entity(TYPES[kind % 2], start % 21, start % 21 + 1 + length % 6)
        for start, kind, length in zip(drawn[1:6], drawn[6:11], drawn[11:16], strict=True)
    ]
    return spans[: drawn[0] % 6]


def test_partial_matching_is_always_a_largest_pairing() -> None:
    """Three hundred fixed small cases against the exhaustive largest pairing: as many pairs, every one legal."""
    for case in range(300):
        detected = _spans(case, 0)
        truth = _spans(case, 1)

        pairs = eval_run._pair_by_overlap(detected, truth)

        _assert_legal_pairs(detected, truth, pairs)
        assert len(pairs) == _largest_pairing(detected, truth), (detected, truth, pairs)


def _score(matcher, text: str, detected: list[eval_run.Entity], truth: list[eval_run.Entity]) -> eval_run.Counts:
    """The overall counts of one sample, as a run collects them."""
    table = {eval_run.OVERALL: eval_run.Counts()}
    examples = {"missed (FN)": {}, "spurious (FP)": {}}
    eval_run.accumulate(table, matcher, detected, truth, eval_run.Sample(text, tuple(truth)), examples, 3)
    return table[eval_run.OVERALL]


@pytest.mark.parametrize("matcher", [eval_run.match_exact, eval_run.match_partial])
def test_every_detection_is_a_hit_or_a_false_positive(matcher) -> None:
    """A second copy of a matched span is consumed by no annotation: it is a false positive."""
    text = "I am John Smith."
    truth = [eval_run.Entity("PERSON", 5, 15)]
    detected = [
        eval_run.Entity("PERSON", 5, 15, 0.9),
        eval_run.Entity("PERSON", 5, 15, 0.9),  # the same span a second time
        eval_run.Entity("LOCATION", 0, 3, 0.4),  # no annotation of that type
    ]

    counts = _score(matcher, text, detected, truth)

    assert (counts.detected, counts.tp, counts.fp, counts.fn) == (3, 1, 2, 0)


def test_an_address_split_into_street_and_city_scores_one_hit_and_one_false_positive() -> None:
    """The annotation policy of the README: both matchings are one-to-one."""
    text = "The package should be delivered to 221B Baker Street, London before the weekend."
    truth = [eval_run.Entity("LOCATION", 35, 60)]
    split = [eval_run.Entity("LOCATION", 35, 52, 0.85), eval_run.Entity("LOCATION", 54, 60, 0.85)]

    exact = _score(eval_run.match_exact, text, split, truth)
    partial = _score(eval_run.match_partial, text, split, truth)

    assert (exact.tp, exact.fp, exact.fn) == (0, 2, 1)
    assert (partial.tp, partial.fp, partial.fn) == (1, 1, 0)


FOUR_NAMES = "Anna Berta Carla Dora"
FOUR_SPANS = ((0, 4), (5, 10), (11, 16), (17, 21))


def _recorded_examples(samples: list[tuple[str, list, list]], limit: int) -> dict[str, dict[str, list[str]]]:
    """The examples the exact pass records for ``(text, truth, detected)`` triples, in order."""
    table = {eval_run.OVERALL: eval_run.Counts()}
    examples = {"missed (FN)": {}, "spurious (FP)": {}}
    for text, truth, detected in samples:
        sample = eval_run.Sample(text, tuple(truth))
        eval_run.accumulate(table, eval_run.match_exact, detected, truth, sample, examples, limit)
    return examples


def _bracketed(entries: list[str]) -> list[str]:
    return [entry.partition("[")[2].partition("]")[0] for entry in entries]


@pytest.mark.parametrize("limit", [1, 3])
def test_examples_of_one_sample_are_capped_not_lost(limit: int) -> None:
    """A sample with four misses, or four spurious detections, still yields the first ones up to the limit."""
    four = [eval_run.Entity("PERSON", start, end) for start, end in FOUR_SPANS]

    missed = _recorded_examples([(FOUR_NAMES, four, [])], limit)["missed (FN)"]["PERSON"]
    spurious = _recorded_examples([(FOUR_NAMES, [], four)], limit)["spurious (FP)"]["PERSON"]

    assert _bracketed(missed) == ["Anna", "Berta", "Carla", "Dora"][:limit]
    assert _bracketed(spurious) == ["Anna", "Berta", "Carla", "Dora"][:limit]


def test_examples_of_a_later_sample_use_the_room_the_earlier_ones_left() -> None:
    four = [eval_run.Entity("PERSON", start, end) for start, end in FOUR_SPANS]
    later = [eval_run.Entity("PERSON", start, end) for start, end in ((0, 5), (6, 11), (12, 18), (19, 24))]

    samples = [(FOUR_NAMES, four[:2], []), ("Erich Frank Gustav Heinz", later, [])]
    missed = _recorded_examples(samples, 3)["missed (FN)"]["PERSON"]

    assert _bracketed(missed) == ["Anna", "Berta", "Erich"]


def test_main_prints_the_examples_up_to_the_limit(monkeypatch, tmp_path: Path, capsys) -> None:
    """``--examples 1`` on a sample with four misses prints one example of them, not none."""
    monkeypatch.setattr(eval_run, "_get_engines", lambda: (None, None))
    monkeypatch.setattr(eval_run, "detect", lambda text, settings: [])
    dataset = tmp_path / "four.jsonl"
    entities = [{"type": "PERSON", "start": start, "end": end} for start, end in FOUR_SPANS]
    dataset.write_text(json.dumps({"text": FOUR_NAMES, "entities": entities}) + "\n", encoding="utf-8")

    assert eval_run.main(["--dataset", str(dataset), "--examples", "1"]) == 0

    printed = [line for line in capsys.readouterr().out.splitlines() if line.startswith("  missed (FN)")]
    assert printed == ["  missed (FN) PERSON: ...[Anna] Berta Carla Dora..."]


def test_precision_recall_favors_recall_in_f2() -> None:
    counts = eval_run.Counts(truth=3, detected=4, tp=2, fp=2, fn=1)
    precision, recall, f1, f2 = eval_run.precision_recall(counts)
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(2 / 3)
    assert f1 == pytest.approx(4 / 7)
    assert f2 == pytest.approx(5 * 0.5 * (2 / 3) / (4 * 0.5 + 2 / 3))
    assert f2 > f1  # recall-weighted


def test_precision_recall_zero_guards() -> None:
    for precision, recall, f1, f2 in (
        eval_run.precision_recall(eval_run.Counts()),
        eval_run.precision_recall(eval_run.Counts(truth=2, detected=3)),
    ):
        assert (precision, recall, f1, f2) == (0.0, 0.0, 0.0, 0.0)


def test_build_settings_resolves_flags_through_the_config_parsers() -> None:
    assert eval_run.build_settings(eval_run.parse_args([])) == Settings()
    args = eval_run.parse_args(["--threshold", "0.7", "--ignore", "url, date", "--allow", "Nextcloud GmbH"])
    settings = eval_run.build_settings(args)
    assert settings.score_threshold == 0.7
    assert settings.ignored_entity_types == frozenset({"URL", "DATE"})
    assert settings.allow_patterns == ("Nextcloud GmbH",)


def test_build_settings_rejects_out_of_range_threshold() -> None:
    args = eval_run.parse_args(["--threshold", "1.5"])
    with pytest.raises(ValueError, match="threshold"):
        eval_run.build_settings(args)


class FakeAnalyzer:
    """Reports every match of the given ``(entity_type, pattern, score)`` rules."""

    supported_languages = ["en"]
    # The analysis hands over the artifacts of each chunk, which this stand-in does not read.
    nlp_engine = SimpleNamespace(process_text=lambda text, language: None)

    def __init__(self, *rules: tuple[str, str, float]) -> None:
        self.rules = rules

    def analyze(self, text: str, language: str, nlp_artifacts=None) -> list[RecognizerResult]:
        assert language == "en"
        return [
            RecognizerResult(entity_type, match.start(), match.end(), score)
            for entity_type, pattern, score in self.rules
            for match in re.finditer(pattern, text)
        ]


def _use_fake_analyzer(monkeypatch, *rules: tuple[str, str, float]) -> None:
    """Give the benchmark and the app the same fake analyzer, with a real anonymizer."""
    engines = (FakeAnalyzer(*rules), AnonymizerEngine())
    monkeypatch.setattr(eval_run, "_get_engines", lambda: engines)
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: engines)


MAIL_RULES = (
    ("EMAIL_ADDRESS", r"[\w.]+@example\.com", 1.0),
    ("URL", r"example\.com", 0.5),
    ("PERSON", r"Jane", 0.85),
)
MAIL_TEXT = "Mail Jane.Doe@example.com from Jane."

OVERLAP_RULES = (
    ("PERSON", r"Anna Berlin", 0.85),
    ("LOCATION", r"Berlin Street", 0.6),
    ("EMAIL_ADDRESS", r"a@b\.com", 1.0),
)
OVERLAP_TEXT = "Anna Berlin Street, mail a@b.com"
# The PERSON and the LOCATION of OVERLAP_TEXT overlap partly: the run cannot score the text by offsets.
UNSCORABLE_RECORD = {
    "text": OVERLAP_TEXT,
    "entities": [{"type": "EMAIL_ADDRESS", "start": 25, "end": 32, "text": "a@b.com"}],
}
MAIL_RECORD = {
    "text": "Mail a@b.com.",
    "entities": [{"type": "EMAIL_ADDRESS", "start": 5, "end": 12, "text": "a@b.com"}],
}


def test_detect_scores_the_entities_the_app_reports(monkeypatch) -> None:
    """A detection the app's overlap resolution drops, such as a URL inside an e-mail address, is not scored."""
    _use_fake_analyzer(monkeypatch, *MAIL_RULES)

    detected = eval_run.detect(MAIL_TEXT, Settings())

    assert [(e.type, MAIL_TEXT[e.start : e.end], e.score) for e in detected] == [
        ("EMAIL_ADDRESS", "Jane.Doe@example.com", 1.0),
        ("PERSON", "Jane", 0.85),
    ]
    assert anonymizer.detect_pii(MAIL_TEXT) == "EMAIL_ADDRESS: Jane.Doe@example.com\nPERSON: Jane"


def test_detect_applies_the_settings_before_the_overlap_resolution(monkeypatch) -> None:
    """As in the app: an ignored e-mail address leaves visible the entities that were hidden inside it."""
    _use_fake_analyzer(monkeypatch, *MAIL_RULES)
    settings = Settings(ignored_entity_types=frozenset({"EMAIL_ADDRESS"}))

    detected = eval_run.detect(MAIL_TEXT, settings)

    assert [(e.type, MAIL_TEXT[e.start : e.end]) for e in detected] == [
        ("PERSON", "Jane"),
        ("URL", "example.com"),
        ("PERSON", "Jane"),
    ]
    assert anonymizer.detect_pii(MAIL_TEXT, settings=settings) == "PERSON: Jane\nURL: example.com"


def test_detect_merges_entities_of_one_type_as_the_app_does(monkeypatch) -> None:
    """Intersecting entities of one type and neighbours of one type separated by spaces become one span."""
    _use_fake_analyzer(
        monkeypatch,
        ("PERSON", r"John Sm", 0.85),
        ("PERSON", r"Smith", 0.4),
        ("LOCATION", r"New", 0.6),
        ("LOCATION", r"York", 0.9),
    )
    text = "John Smith lives in New York."

    detected = eval_run.detect(text, Settings())

    assert [(e.type, text[e.start : e.end]) for e in detected] == [("PERSON", "John Smith"), ("LOCATION", "New York")]


def test_detect_refuses_a_text_where_two_entity_types_overlap_partly(monkeypatch) -> None:
    """After a partial overlap of two types, the offsets Presidio reports do not address the text."""
    _use_fake_analyzer(monkeypatch, *OVERLAP_RULES)

    with pytest.raises(eval_run.UnscorableText, match="do not address the text"):
        eval_run.detect(OVERLAP_TEXT, Settings())


PARTLY_OVERLAPPING_TEXT = "Mail to john@example.com/path"
PARTLY_OVERLAPPING_RESULTS = (
    RecognizerResult("EMAIL_ADDRESS", 8, 24, 1.0),
    RecognizerResult("URL", 13, 29, 0.5),
)


def test_partly_overlapping_entities_are_listed_and_redacted_whole(monkeypatch) -> None:
    """An e-mail address followed by a path is an e-mail address and a URL that overlap partly.

    The detect task lists both, in the order of the text, and the redaction replaces their whole span. After
    the pair, the keep run reports the URL at offsets shifted by the length of the overlap, its text right,
    so the benchmark cannot score the text by offsets and refuses it: the known limitation, pinned here.
    """
    engines = (None, AnonymizerEngine())
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: engines)
    monkeypatch.setattr(anonymizer, "_analyze", lambda *args: list(PARTLY_OVERLAPPING_RESULTS))

    assert anonymizer.detect_pii(PARTLY_OVERLAPPING_TEXT) == "EMAIL_ADDRESS: john@example.com\nURL: example.com/path"
    assert anonymizer.redact_text(PARTLY_OVERLAPPING_TEXT) == "Mail to <EMAIL_ADDRESS><URL>"
    kept = anonymizer._resolve_overlaps(engines[1], PARTLY_OVERLAPPING_TEXT, list(PARTLY_OVERLAPPING_RESULTS))
    assert sorted((item.entity_type, item.start, item.end) for item in kept) == [
        ("EMAIL_ADDRESS", 8, 24),
        ("URL", 24, 40),  # 13 to 29 in the text: shifted by the 11 characters the two share
    ]
    with pytest.raises(eval_run.UnscorableText, match=r"URL 'example\.com/path'"):
        eval_run._located_items(engines[1], PARTLY_OVERLAPPING_TEXT, list(PARTLY_OVERLAPPING_RESULTS))


JOHN_SMITH_BERLIN_RESULTS = (
    RecognizerResult("PERSON", 0, 10, 0.85),
    RecognizerResult("LOCATION", 5, 17, 0.6),
)


@pytest.mark.parametrize(
    ("between", "second_phone", "kept_phones", "listed", "placeholders"),
    [
        (
            " or ",
            (45, 62),
            [(24, 41), (45, 62)],
            ["+1 (212) 555-0100", "+1 (212) 555-0101"],
            "<PHONE_NUMBER> or <PHONE_NUMBER>",
        ),
        (
            " ",
            (42, 59),
            [(24, 59)],
            ["+1 (212) 555-0100 +1 (212) 555-0101"],
            "<PHONE_NUMBER>",
        ),
        (
            "\u00a0",
            (42, 59),
            [(24, 41), (42, 59)],
            ["+1 (212) 555-0100", "+1 (212) 555-0101"],
            "<PHONE_NUMBER>\u00a0<PHONE_NUMBER>",
        ),
    ],
    ids=["a-word-between", "one-space", "a-no-break-space"],
)
def test_two_phone_numbers_after_a_partly_overlapping_pair_are_listed_as_the_redaction_takes_them(
    monkeypatch, between, second_phone, kept_phones, listed, placeholders
) -> None:
    """His second case of the fifth review round, pinned.

    After PERSON ``John Smith`` and LOCATION ``Smith Berlin`` overlap partly, the keep pass counts the offsets of
    everything that follows from the text it rebuilds, five characters longer: shifted by five, the texts right.
    Two phone numbers stay two entities unless only spaces separate them: Presidio merges such neighbours of one
    type before the operators run, the redaction replaces them with one placeholder, and the list names them as
    one value. Every value listed is in the text.
    """
    text = f"John Smith Berlin. Call +1 (212) 555-0100{between}+1 (212) 555-0101."
    phone_results = (RecognizerResult("PHONE_NUMBER", start, end, 0.4) for start, end in ((24, 41), second_phone))
    results = [*JOHN_SMITH_BERLIN_RESULTS, *phone_results]
    engines = (None, AnonymizerEngine())
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: engines)
    monkeypatch.setattr(anonymizer, "_analyze", lambda *args: list(results))

    assert anonymizer.detect_pii(text) == "\n".join(
        ["PERSON: John Smith", "LOCATION: Smith Berlin", *(f"PHONE_NUMBER: {value}" for value in listed)]
    )
    assert anonymizer.redact_text(text) == f"<PERSON><LOCATION>. Call {placeholders}."
    assert all(value in text for value in listed)
    kept = sorted(_keep_pass(engines[1], text, tuple(results)).items, key=lambda item: item.start)
    assert [(item.entity_type, item.text) for item in kept] == [
        ("PERSON", "John Smith"),
        ("LOCATION", "Smith Berlin"),
        *(("PHONE_NUMBER", text[start:end]) for start, end in kept_phones),
    ]
    shifted_phones = [(start + 5, end + 5) for start, end in kept_phones]
    assert [(item.start, item.end) for item in kept] == [(0, 10), (10, 22), *shifted_phones]


REPETITIVE_TEXT = "abababab abababab"
REPETITIVE_RESULTS = (
    RecognizerResult("PERSON", 0, 3, 0.85),
    RecognizerResult("LOCATION", 1, 4, 0.6),
)
REPETITIVE_RULES = (
    ("PERSON", r"^aba", 0.85),
    ("LOCATION", r"(?<=\Aa)bab", 0.6),
)


def test_a_repetitive_text_where_every_slice_reads_the_same_is_refused(monkeypatch) -> None:
    """LOCATION 1-4 ``bab`` is reported at 3-6, where the text reads ``bab`` too: the slices cannot tell.

    The text the keep operators rebuild repeats the shared ``ab`` and is two characters longer than the input,
    so that comparison refuses the text where the comparison of each slice passes.
    """
    engines = (None, AnonymizerEngine())
    monkeypatch.setattr(eval_run, "_get_engines", lambda: engines)
    monkeypatch.setattr(anonymizer, "_analyze", lambda *args: list(REPETITIVE_RESULTS))

    with pytest.raises(eval_run.UnscorableText, match="text rebuilt with the keep operators differs from the input"):
        eval_run._located_items(engines[1], REPETITIVE_TEXT, list(REPETITIVE_RESULTS))

    kept = _keep_pass(engines[1], REPETITIVE_TEXT, REPETITIVE_RESULTS)
    assert sorted((item.entity_type, item.start, item.end, item.text) for item in kept.items) == [
        ("LOCATION", 3, 6, "bab"),
        ("PERSON", 0, 3, "aba"),
    ]
    assert kept.text == "ababababab abababab"


def _keep_pass(engine: AnonymizerEngine, text: str, results: tuple[RecognizerResult, ...]) -> EngineResult:
    """The benchmark's pass on ``text``: the shared Presidio pass with the keep operators."""
    return anonymizer._anonymize(engine, text, list(results), anonymizer._KEEP_OPERATORS)


def test_the_redaction_the_list_and_the_benchmark_run_one_presidio_pass(monkeypatch) -> None:
    """The three go through the same call, so the entities of one cannot drift from those of another.

    The redaction runs it with the replace operators, the list and the benchmark with the keep operators.
    """
    engines = (None, AnonymizerEngine())
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: engines)
    monkeypatch.setattr(eval_run, "_get_engines", lambda: engines)
    monkeypatch.setattr(anonymizer, "_analyze", lambda *args: list(PARTLY_OVERLAPPING_RESULTS))
    passes = []
    real = anonymizer._anonymize

    def recording(anonymizer_engine, text, results, operators=None):
        passes.append(operators)
        return real(anonymizer_engine, text, results, operators)

    monkeypatch.setattr(anonymizer, "_anonymize", recording)
    monkeypatch.setattr(eval_run, "_anonymize", recording)  # the runner imports the pass by name

    assert anonymizer.redact_text(PARTLY_OVERLAPPING_TEXT) == "Mail to <EMAIL_ADDRESS><URL>"
    assert anonymizer.detect_pii(PARTLY_OVERLAPPING_TEXT) == "EMAIL_ADDRESS: john@example.com\nURL: example.com/path"
    with pytest.raises(eval_run.UnscorableText):
        eval_run._located_items(engines[1], PARTLY_OVERLAPPING_TEXT, list(PARTLY_OVERLAPPING_RESULTS))

    assert passes == [None, anonymizer._KEEP_OPERATORS, anonymizer._KEEP_OPERATORS]


def test_a_repetitive_text_is_skipped_with_the_rebuilt_text_as_the_reason(tmp_path: Path, capsys, monkeypatch) -> None:
    """Through the run: the text is skipped, the other texts are scored, and the warning says why."""
    _use_fake_analyzer(monkeypatch, *REPETITIVE_RULES)
    dataset = _skip_dataset(
        tmp_path,
        {"text": REPETITIVE_TEXT, "entities": [{"type": "PERSON", "start": 0, "end": 3, "text": "aba"}]},
        MAIL_RECORD,
    )

    code = eval_run.main(["--dataset", str(dataset)])

    captured = capsys.readouterr()
    assert code == 3
    assert captured.err == (
        f"warning: {dataset}:2: skipped: the text rebuilt with the keep operators differs from the input, so the"
        " offsets do not address the text\n"
    )
    assert "Skipped: 1 of 3 texts; the tables cover 2 texts and 2 of the 3 annotated entities\n" in captured.out


CONTAINED_TEXT = "abcdefg hijklm"
CONTAINED_RESULTS = (
    RecognizerResult("PHONE_NUMBER", 0, 5, 0.9),
    RecognizerResult("LOCATION", 1, 9, 0.5),
    RecognizerResult("PHONE_NUMBER", 2, 7, 0.9),
    RecognizerResult("PHONE_NUMBER", 8, 12, 0.9),
)
NEIGHBOURS_TEXT = "Call +1 (212) 555-0100 +1 (212) 555-0101."


def test_an_entity_left_inside_another_by_a_merge_of_neighbours_shifts_the_offsets_too(monkeypatch) -> None:
    """The merging of neighbours of one type runs after the entities inside another were dropped.

    PHONE_NUMBER 0-5 and 2-7 are merged into one that comes after LOCATION 1-9; the neighbour 8-12, separated
    from it by a space, extends it to 0-12, and the LOCATION is left inside it. The keep pass counts the offsets
    of the LOCATION from the rebuilt text. What the redaction makes of the text is not pinned here.
    """
    engines = (None, AnonymizerEngine())
    monkeypatch.setattr(eval_run, "_get_engines", lambda: engines)

    kept = _keep_pass(engines[1], CONTAINED_TEXT, CONTAINED_RESULTS)

    assert sorted((item.entity_type, item.start, item.end, item.text) for item in kept.items) == [
        ("LOCATION", 12, 20, "bcdefg h"),
        ("PHONE_NUMBER", 0, 12, "abcdefg hijk"),
    ]
    assert kept.text == "abcdefg hijkbcdefg hijklm"
    with pytest.raises(eval_run.UnscorableText, match="offsets of LOCATION 'bcdefg h' do not address the text"):
        eval_run._located_items(engines[1], CONTAINED_TEXT, list(CONTAINED_RESULTS))


@pytest.mark.parametrize(
    ("text", "results", "scorable"),
    [
        ("Nothing here.", (), True),
        (MAIL_TEXT, (RecognizerResult("PERSON", 5, 9, 0.85),), True),
        # neighbours of one type that only a space separates become one entity, at the offsets of the text
        (
            NEIGHBOURS_TEXT,
            (RecognizerResult("PHONE_NUMBER", 5, 22, 0.4), RecognizerResult("PHONE_NUMBER", 23, 40, 0.4)),
            True,
        ),
        # an entity inside another is dropped before the operators run
        (
            NEIGHBOURS_TEXT,
            (RecognizerResult("PHONE_NUMBER", 5, 22, 0.4), RecognizerResult("LOCATION", 5, 6, 0.4)),
            True,
        ),
        (PARTLY_OVERLAPPING_TEXT, PARTLY_OVERLAPPING_RESULTS, False),
        (REPETITIVE_TEXT, REPETITIVE_RESULTS, False),
        (CONTAINED_TEXT, CONTAINED_RESULTS, False),
    ],
    ids=["no-entity", "one-entity", "neighbours-merged", "inside-another", "overlap", "repetitive", "contained"],
)
def test_a_text_is_refused_exactly_when_the_keep_operators_do_not_rebuild_it(monkeypatch, text, results, scorable):
    """The entities the resolution keeps overlap in none of the scorable texts and in every refused one."""
    engines = (None, AnonymizerEngine())
    monkeypatch.setattr(eval_run, "_get_engines", lambda: engines)

    kept = _keep_pass(engines[1], text, tuple(results))

    assert (kept.text == text) is scorable
    if scorable:
        located = eval_run._located_items(engines[1], text, list(results))
        assert all(text[item.start : item.end] == item.text for item in located)
    else:
        with pytest.raises(eval_run.UnscorableText):
            eval_run._located_items(engines[1], text, list(results))


def _skip_dataset(tmp_path: Path, *records: dict) -> Path:
    """A dataset of the given records on lines 2 to N+1, behind one that scores."""
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("".join(json.dumps(record) + "\n" for record in (GOOD_RECORD, *records)), encoding="utf-8")
    return dataset


def test_a_text_that_cannot_be_scored_is_skipped_with_a_warning_naming_its_line(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """A text that cannot be scored does not stop the run: the other texts are scored, and the exit code is 3."""
    _use_fake_analyzer(monkeypatch, *OVERLAP_RULES)
    dataset = _skip_dataset(tmp_path, UNSCORABLE_RECORD, MAIL_RECORD)

    code = eval_run.main(["--dataset", str(dataset)])

    captured = capsys.readouterr()
    assert code == 3
    assert captured.err == (
        f"warning: {dataset}:2: skipped: the offsets of LOCATION 'Berlin Street' do not address the text\n"
    )
    assert "Skipped: 1 of 3 texts; the tables cover 2 texts and 2 of the 3 annotated entities\n" in captured.out
    assert "== Exact span match" in captured.out
    assert "== Partial span match" in captured.out


def test_the_json_report_counts_the_skipped_texts(tmp_path: Path, capsys, monkeypatch) -> None:
    """Exit code 3 still writes the report: it names the lines that were skipped and how many texts were scored."""
    _use_fake_analyzer(monkeypatch, *OVERLAP_RULES)
    dataset = _skip_dataset(tmp_path, UNSCORABLE_RECORD, MAIL_RECORD)
    report = tmp_path / "report.json"

    code = eval_run.main(["--dataset", str(dataset), "--json", str(report)])

    captured = capsys.readouterr()
    assert code == 3
    assert f"JSON report written to {report}" in captured.out
    written = json.loads(report.read_text(encoding="utf-8"))
    assert (written["samples"], written["scored"], written["skipped"]) == (3, 2, [2])


def test_a_dataset_none_of_whose_texts_could_be_scored_is_an_error(tmp_path: Path, capsys, monkeypatch) -> None:
    """When no text is left to score there is nothing to report: a warning per line, then the error and exit code 2."""
    _use_fake_analyzer(monkeypatch, *OVERLAP_RULES)
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(2 * (json.dumps(UNSCORABLE_RECORD) + "\n"), encoding="utf-8")

    code = eval_run.main(["--dataset", str(dataset)])

    captured = capsys.readouterr()
    assert code == 2
    reason = "skipped: the offsets of LOCATION 'Berlin Street' do not address the text\n"
    assert captured.err == (
        f"warning: {dataset}:1: {reason}warning: {dataset}:2: {reason}error: none of the 2 texts could be scored\n"
    )
    assert "== Exact span match" not in captured.out


def test_another_error_during_the_detection_still_stops_the_run(tmp_path: Path, capsys, monkeypatch) -> None:
    """Only the known limitation is skipped: any other error of the detection keeps its error and the exit code 2."""

    def broken(text: str, settings: Settings):
        raise ValueError("the analyzer broke")

    monkeypatch.setattr(eval_run, "_get_engines", lambda: (None, None))
    monkeypatch.setattr(eval_run, "detect", broken)
    dataset = _skip_dataset(tmp_path)

    code = eval_run.main(["--dataset", str(dataset)])

    captured = capsys.readouterr()
    assert code == 2
    assert captured.err == "error: the analyzer broke\n"
    assert "skipped" not in captured.err


def test_run_returns_the_samples_it_skipped_with_their_reasons(tmp_path: Path, monkeypatch) -> None:
    """The tables count the scored texts only; the skipped ones are returned with why they were skipped."""
    _use_fake_analyzer(monkeypatch, *OVERLAP_RULES)
    samples = eval_run.load_dataset(_skip_dataset(tmp_path, UNSCORABLE_RECORD, MAIL_RECORD))

    result = eval_run.run(samples, Settings(), 3)

    assert [(sample.text, reason) for sample, reason in result["skipped"]] == [
        (OVERLAP_TEXT, "the offsets of LOCATION 'Berlin Street' do not address the text")
    ]
    assert result["by_exact"][eval_run.OVERALL].truth == 2


def test_a_sample_knows_its_line_in_the_dataset(tmp_path: Path) -> None:
    """Blank lines are not records: the line of a sample is the line of the file, not its rank in the dataset."""
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text("\n" + GOOD_LINE + "\n\n" + GOOD_LINE + "\n", encoding="utf-8")

    assert [sample.line for sample in eval_run.load_dataset(dataset)] == [2, 4]


@pytest.mark.spacy
def test_the_starter_dataset_is_scored_to_the_last_text(capsys) -> None:
    """With the real engine no text of the shipped dataset is skipped, so the run exits with 0."""
    _require_spacy_model()
    assert eval_run.main([]) == 0
    assert "Skipped:" not in capsys.readouterr().out


def test_detect_filters_the_results_through_the_helper_of_the_app(monkeypatch) -> None:
    """The settings apply through ``anonymizer._apply_settings``, the helper the task types use."""
    _use_fake_analyzer(monkeypatch, *MAIL_RULES)
    applied = []

    def spy(_results, _text, settings):
        applied.append(settings)
        return []

    monkeypatch.setattr(eval_run, "_apply_settings", spy)
    settings = Settings(score_threshold=0.5)

    assert eval_run.detect(MAIL_TEXT, settings) == []
    assert applied == [settings]


def test_the_runner_keeps_the_line_limit_of_the_repository() -> None:
    """CI lints ex_app/lib only, so the limit of 120 characters is checked here for the runner."""
    lines = (EVALS_DIR / "run.py").read_text(encoding="utf-8").splitlines()
    assert [number for number, line in enumerate(lines, 1) if len(line) > 120] == []


def _docstrings_of_the_runner() -> list[str]:
    """The docstring of the runner, of its classes and of its functions, as they are written."""
    tree = ast.parse((EVALS_DIR / "run.py").read_text(encoding="utf-8"))
    docstrings = []
    holders = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    for node in ast.walk(tree):
        if isinstance(node, holders) and (docstring := ast.get_docstring(node, clean=False)) is not None:
            docstrings.append(docstring)
    return docstrings


def test_every_docstring_of_the_runner_opens_with_a_summary_on_its_own_line() -> None:
    """The shape the pre-commit hook's ruff asks (D205, D209, D212) and CI does not check.

    A one-line summary first; when more follows, a blank line, the description, and the closing quotes on a
    line of their own.
    """
    docstrings = _docstrings_of_the_runner()

    assert len(docstrings) > 10
    for docstring in docstrings:
        summary, newline, description = docstring.partition("\n")
        assert summary.strip(), docstring
        if newline:
            assert description.startswith("\n"), docstring
            assert docstring.rpartition("\n")[2].strip() == "", docstring


def test_the_ignore_examples_name_entity_types_presidio_knows() -> None:
    """``DATE`` would ignore nothing of the dates: the type Presidio gives them is ``DATE_TIME``."""
    source = (EVALS_DIR / "run.py").read_text(encoding="utf-8")
    examples = [example.split(",") for example in re.findall(r"--ignore ([A-Z_,]+)", source)]
    known = _presidio_entity_types()

    assert examples
    for entity_types in examples:
        unknown = set(entity_types) - known
        assert not unknown, f"--ignore {','.join(entity_types)} names {sorted(unknown)}, which Presidio does not give"


def _presidio_entity_types() -> set[str]:
    """Every entity type the analyzer can report in English, with or without the model of the NLP engine."""
    registry = RecognizerRegistryProvider().create_recognizer_registry()
    return set(registry.get_supported_entities(languages=["en"])) | set(SpacyRecognizer.ENTITIES)


def test_the_allow_example_allow_lists_what_it_shows() -> None:
    """The usage as ``--help`` prints it: the example must match ``Apple Inc.`` once the benchmark compiles it."""
    example = re.search(r"--allow '([^']*)'", eval_run.__doc__).group(1)

    patterns = parse_allow_patterns(example)

    assert any(compiled.search("Apple Inc.") for _, compiled in patterns), [source for source, _ in patterns]
    assert any(compiled.search("Nextcloud GmbH") for _, compiled in patterns)


def test_the_runner_is_loaded_under_a_name_of_its_own(monkeypatch) -> None:
    """A module named ``run`` loaded earlier does not stand in for the runner when the file is imported.

    A plugin or a helper of another test file can be named ``run``: the file is imported again with one loaded.
    """
    other_run = types.ModuleType("run")
    monkeypatch.setitem(sys.modules, "run", other_run)
    monkeypatch.syspath_prepend(str(EVALS_DIR))
    # The import below registers the runner again under its name; that is undone with the test.
    monkeypatch.setitem(sys.modules, "evals_run", sys.modules.get("evals_run"))

    spec = importlib.util.spec_from_file_location("test_eval_imported_again", Path(__file__))
    imported = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported)

    assert imported.eval_run is not other_run
    assert imported.eval_run.__file__ == str(EVALS_DIR / "run.py")
    assert callable(imported.eval_run.load_dataset)


def _require_spacy_model() -> None:
    try:
        import en_core_web_lg  # noqa: F401
    except ImportError:
        pytest.skip("spaCy model en_core_web_lg is not installed")


@pytest.mark.spacy
def test_live_run_on_the_starter_dataset_produces_metrics() -> None:
    """The harness end to end: real analyzer, real chunking, numbers out."""
    _require_spacy_model()
    samples = eval_run.load_dataset(eval_run.DEFAULT_DATASET)
    result = eval_run.run(samples, Settings(), 0)
    truth_total = sum(len(sample.truth) for sample in samples)
    overall = result["by_exact"][eval_run.OVERALL]
    assert overall.truth == truth_total
    assert overall.detected > 0
    assert 0 < overall.tp <= min(overall.detected, overall.truth)
    for counts in result["by_exact"].values():
        precision, recall, f1, f2 = eval_run.precision_recall(counts)
        assert all(0.0 <= value <= 1.0 for value in (precision, recall, f1, f2))
    # partial match can only equal or beat exact match on the same detections
    assert result["by_partial"][eval_run.OVERALL].tp >= overall.tp


@pytest.mark.spacy
def test_live_detection_applies_the_admin_filter_path() -> None:
    """A tuned settings object must flow through the same filter the admin knobs use."""
    _require_spacy_model()
    samples = eval_run.load_dataset(eval_run.DEFAULT_DATASET)
    sensitive = next(sample for sample in samples if any(e.type == "CREDIT_CARD" for e in sample.truth))
    baseline = eval_run.detect(sensitive.text, Settings())
    assert any(e.type == "CREDIT_CARD" for e in baseline)
    ignored = eval_run.detect(sensitive.text, Settings(ignored_entity_types=frozenset({"CREDIT_CARD"})))
    assert not any(e.type == "CREDIT_CARD" for e in ignored)
    assert len(ignored) < len(baseline)


@pytest.mark.spacy
def test_live_detect_scores_what_the_detect_task_lists() -> None:
    """On every sample of the dataset, the benchmark scores the entities the detect task lists."""
    _require_spacy_model()
    for sample in eval_run.load_dataset(eval_run.DEFAULT_DATASET):
        detected = eval_run.detect(sample.text, Settings())
        scored = {f"{entity.type}: {sample.text[entity.start : entity.end]}" for entity in detected}
        assert scored == set(anonymizer.detect_pii(sample.text).splitlines())
