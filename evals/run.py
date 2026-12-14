#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

r"""Benchmark runner: precision, recall and F-scores of the PII detector against a labeled dataset.

The dataset is JSONL, one ``{"text": ..., "entities": [{"type", "start", "end", "text"}, ...]}``
object per line. Each text is run through the app's own detection pipeline (the same Presidio
engine, settings filtering, chunking and overlap resolution the task types use) and the entities
left are compared with the annotated ground truth:

* exact match: same entity type and identical offsets
* partial match: same entity type and overlapping spans (preserves credit when the detector
  bounds an entity slightly differently)

Results are reported per entity type and overall, as precision, recall, F1 and F2 (recall
weighted higher, the metric recommended for redaction). ``--threshold``, ``--ignore`` and
``--allow`` apply the same filtering the admin settings apply (see ex_app/lib/config.py), so
configuration changes can be measured before they are deployed; until ``--threshold`` is
given, no score threshold filters, exactly as in the app until the threshold is set.

Usage: ``python evals/run.py [--dataset evals/dataset.jsonl] [--threshold 0.4] [--ignore URL,DATE_TIME]
[--allow 'Nextcloud GmbH|Apple Inc\.'] [--json out.json]``
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

from presidio_analyzer import RecognizerResult
from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorResult

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "ex_app" / "lib"))

# The public detect/redact API returns text without offsets, but a span-based benchmark needs the
# entities of the app's own pipeline, analysis and overlap resolution included, as spans.
from anonymizer import _KEEP_OPERATORS, _analyze, _anonymize, _apply_settings, _get_engines  # noqa: E402
from config import Settings, _parse_score_threshold, parse_allow_patterns, parse_ignored_entity_types  # noqa: E402

DEFAULT_DATASET = Path(__file__).resolve().parent / "dataset.jsonl"
OVERALL = "OVERALL"


@dataclass(frozen=True)
class Entity:
    """One annotated or detected entity span.

    ``score`` is the confidence Presidio gives a detected entity after the overlap resolution, ``None`` on an
    annotation.
    """

    type: str
    start: int
    end: int
    score: float | None = None


@dataclass(frozen=True)
class Sample:
    """One dataset line: a text and its annotated ground-truth entities.

    ``line`` is the number of the line in the dataset file, ``None`` for a sample made without a file; it takes
    no part in the equality of two samples.
    """

    text: str
    truth: tuple[Entity, ...]
    line: int | None = field(default=None, compare=False)


@dataclass
class Counts:
    """Confusion counts for one entity type (or the overall row)."""

    truth: int = 0
    detected: int = 0
    tp: int = 0
    fp: int = 0
    fn: int = 0


def load_dataset(path: Path) -> list[Sample]:
    """Load and validate a JSONL dataset, raising ``ValueError`` on any malformed record.

    Validation catches annotation rot at benchmark time: every field must have its type, spans must be
    in range and must not overlap, and a span must slice to the text it annotates.
    """
    samples = []
    with path.open(encoding="utf-8") as fp:
        for line_no, line in enumerate(fp, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: malformed record: {e}") from e
            samples.append(_load_sample(record, line_no, f"{path}:{line_no}"))
    if not samples:
        raise ValueError(f"{path}: no records found")
    return samples


def _load_sample(record: object, line: int, where: str) -> Sample:
    """One record of line ``line`` as a :class:`Sample`; a malformed one raises ``ValueError`` naming ``where``."""
    try:
        text, raw_entities = record["text"], record["entities"]
    except (KeyError, TypeError) as e:
        raise ValueError(f"{where}: malformed record: {e}") from e
    if not isinstance(text, str):
        raise ValueError(f"{where}: text must be a string, not {type(text).__name__}")
    if not isinstance(raw_entities, list):
        raise ValueError(f"{where}: entities must be a list, not {type(raw_entities).__name__}")
    entities = [
        _load_entity(entity, text, f"{where}: entity {index}") for index, entity in enumerate(raw_entities)
    ]
    previous_end = -1
    for entity in sorted(entities, key=lambda e: e.start):
        if entity.start < previous_end:
            raise ValueError(f"{where}: overlapping ground-truth spans at {entity.start}")
        previous_end = entity.end
    return Sample(text=text, truth=tuple(sorted(entities, key=lambda e: e.start)), line=line)


def _load_entity(entity: object, text: str, where: str) -> Entity:
    """One annotated entity of a record, checked against ``text``.

    Its type is a non-empty string, its offsets are integers inside ``text``, and the slice between them is the
    ``text`` the entity names, if it names one.
    """
    if not isinstance(entity, dict):
        raise ValueError(f"{where}: must be an object, not {type(entity).__name__}")
    try:
        entity_type, start, end = entity["type"], entity["start"], entity["end"]
    except KeyError as e:
        raise ValueError(f"{where}: missing {e}") from e
    if not isinstance(entity_type, str) or not entity_type:
        raise ValueError(f"{where}: type must be a non-empty string, not {entity_type!r}")
    if not all(isinstance(offset, int) and not isinstance(offset, bool) for offset in (start, end)):
        raise ValueError(f"{where}: start and end must be integers, not {start!r} and {end!r}")
    if not 0 <= start < end <= len(text):
        raise ValueError(f"{where}: span {entity_type} {start}-{end} out of range (length {len(text)})")
    annotated = entity.get("text")
    if annotated is not None and text[start:end] != annotated:
        raise ValueError(
            f"{where}: span {entity_type} {start}-{end} is {text[start:end]!r}, not its annotated text {annotated!r}"
        )
    return Entity(type=entity_type, start=start, end=end)


class UnscorableText(ValueError):
    """A text the benchmark cannot score by offsets: an entity's offsets do not address the text."""


def _located_items(anonymizer: AnonymizerEngine, text: str, results: list[RecognizerResult]) -> list[OperatorResult]:
    """The entities the app keeps for ``text``, in the order of the text, each checked against its place.

    Raises :class:`UnscorableText` when an entity's offsets do not address ``text``: with the keep operators,
    Presidio counts the offsets from the text it builds, which repeats the shared part of two entities that
    overlap, so a text with such entities cannot be scored by offsets. The entity is named when the text at its
    offsets reads other than its own; on a repetitive text every slice reads the same, and only the text the
    keep operators rebuild, which differs from ``text``, tells then.
    """
    kept = _anonymize(anonymizer, text, results, _KEEP_OPERATORS)
    items = sorted(kept.items, key=lambda item: item.start)
    shifted = next((item for item in items if text[item.start : item.end] != item.text), None)
    if shifted is not None:
        raise UnscorableText(f"the offsets of {shifted.entity_type} {shifted.text!r} do not address the text")
    if kept.text != text:
        raise UnscorableText(
            "the text rebuilt with the keep operators differs from the input, so the offsets do not address the text"
        )
    return items


def detect(text: str, settings: Settings) -> list[Entity]:
    """Run the app's detection pipeline on ``text`` and return the entities it leaves, as spans.

    The analyzer, the configured filters and the overlap resolution of :func:`anonymizer.detect_pii` run in
    that order, so the entities returned are the ones the app reports and redacts.
    """
    analyzer, anonymizer = _get_engines()
    results = _apply_settings(_analyze(analyzer, text, "en", None), text, settings)
    items = _located_items(anonymizer, text, results)
    return [Entity(type=item.entity_type, start=item.start, end=item.end, score=item.score) for item in items]


def match_exact(detected: list[Entity], truth: list[Entity]) -> tuple[list[Entity], list[Entity]]:
    """Greedy one-to-one exact matching; returns (matched detections, missed truths).

    Detections and truths match when type, start and end are all equal. Duplicate spans on
    one side are consumed one-for-one, so a name detected twice against one annotation
    counts one match plus one false positive.
    """
    remaining = Counter((e.type, e.start, e.end) for e in truth)
    matched = []
    for entity in detected:
        key = (entity.type, entity.start, entity.end)
        if remaining[key] > 0:
            remaining[key] -= 1
            matched.append(entity)
    missed = []
    for entity in truth:
        key = (entity.type, entity.start, entity.end)
        if remaining[key] > 0:
            remaining[key] -= 1
            missed.append(entity)
    return matched, missed


def _pair_by_overlap(detected: list[Entity], truth: list[Entity]) -> list[tuple[int, int]]:
    """Pair detections with truths by span overlap, as many pairs as the spans allow; returns their indexes.

    A detection and a truth can pair when they share an entity type and their spans overlap. An unpaired
    detection is given a truth by an augmenting path: it takes a truth, and the detection that held it takes
    another, in turn, until one is free. The pairs are tried by the largest overlap first. Which of the largest
    pairings comes out changes no count, as every pair is of one type.
    """
    candidates = sorted(
        (
            max(d.start, t.start) - min(d.end, t.end),
            i,
            j,
        )
        for i, d in enumerate(detected)
        for j, t in enumerate(truth)
        if d.type == t.type and min(d.end, t.end) > max(d.start, t.start)
    )
    choices: list[list[int]] = [[] for _ in detected]
    for _, i, j in candidates:
        choices[i].append(j)
    holder_of: dict[int, int] = {}  # a truth and the detection holding it
    held: list[int | None] = [None] * len(detected)  # a detection and the truth it holds
    attempted: set[int] = set()
    # The truths a failed attempt reached lead nowhere until a pairing changes.
    dead_ends: set[int] = set()
    for _, i, _ in candidates:
        if held[i] is None and i not in attempted:
            attempted.add(i)
            _augment(i, choices, holder_of, held, dead_ends)
    return [(i, j) for i, j in enumerate(held) if j is not None]


def _augment(
    root: int, choices: list[list[int]], holder_of: dict[int, int], held: list[int | None], dead_ends: set[int]
) -> None:
    """Give the unpaired detection ``root`` a truth, moving the detections in its way to other truths.

    The search is iterative: the chain of moves can be longer than the recursion limit. When no truth is free,
    the truths the attempt reached are added to ``dead_ends`` until a pairing changes: as long as none does,
    they lead nowhere for any detection.
    """
    via: dict[int, int] = {}  # a truth and the detection that reached it in this attempt
    stack = [root]
    while stack:
        i = stack.pop()
        for j in choices[i]:
            if j in via or j in dead_ends:
                continue
            via[j] = i
            if j not in holder_of:
                while True:
                    displaced = held[i]
                    held[i], holder_of[j] = j, i
                    if displaced is None:
                        dead_ends.clear()
                        return
                    j, i = displaced, via[displaced]
            stack.append(holder_of[j])
    dead_ends.update(via)


def match_partial(detected: list[Entity], truth: list[Entity]) -> tuple[list[Entity], list[Entity]]:
    """Match detections with truths by span overlap, as many pairs as the spans allow; returns (matched, missed).

    A detection and a truth match when they share an entity type and their spans overlap, and each span is in
    one pair at the most. The pairing is of the largest size, so no count depends on the order the pairs are
    made in: a detection never takes a truth that another detection alone could match while a truth only it
    could match stays free.
    """
    pairs = _pair_by_overlap(detected, truth)
    paired = {j for _, j in pairs}
    matched = [detected[i] for i, _ in pairs]
    missed = [truth[j] for j in range(len(truth)) if j not in paired]
    return matched, missed


def precision_recall(counts: Counts) -> tuple[float, float, float, float]:
    """Compute precision, recall, F1 and F2 (recall weighted double) with zero guards."""

    def f_beta(beta: int) -> float:
        denominator = beta**2 * precision + recall
        return (1 + beta**2) * precision * recall / denominator if denominator else 0.0

    precision = counts.tp / (counts.tp + counts.fp) if counts.tp + counts.fp else 0.0
    recall = counts.tp / (counts.tp + counts.fn) if counts.tp + counts.fn else 0.0
    return precision, recall, f_beta(1), f_beta(2)


def accumulate(
    table: dict[str, Counts],
    matcher,
    detected: list[Entity],
    truth: list[Entity],
    sample: Sample,
    examples: dict[str, dict[str, list[str]]],
    example_limit: int,
) -> None:
    """Update the per-type and overall counts; on the exact pass, record mismatch examples.

    Every detection is either matched or spurious, a duplicate of a matched span included. Examples
    are capped per entity type and category; the exact pass is the one that feeds them because
    partial-match mismatches are dominated by boundary drift.
    """
    matched, missed = matcher(detected, list(truth))
    # The matchers return the detections they consume, so the detections left over are the spurious ones.
    spurious = list((Counter(detected) - Counter(matched)).elements())
    for entity_type in {e.type for e in detected} | {e.type for e in truth}:
        counts = table.setdefault(entity_type, Counts())
        matched_here = [e for e in matched if e.type == entity_type]
        missed_here = [e for e in missed if e.type == entity_type]
        spurious_here = [e for e in spurious if e.type == entity_type]
        if matcher is match_exact:
            # The cap counts what earlier samples recorded; what is left of it is this sample's room.
            _record_examples(
                examples, "missed (FN)", entity_type, sample.text, missed_here, room=example_limit - counts.fn
            )
            _record_examples(
                examples, "spurious (FP)", entity_type, sample.text, spurious_here, room=example_limit - counts.fp
            )
        counts.truth += sum(1 for e in truth if e.type == entity_type)
        counts.detected += sum(1 for e in detected if e.type == entity_type)
        counts.tp += len(matched_here)
        counts.fp += len(spurious_here)
        counts.fn += len(missed_here)
    overall = table.setdefault(OVERALL, Counts())
    overall.truth += len(truth)
    overall.detected += len(detected)
    overall.tp += len(matched)
    overall.fp += len(spurious)
    overall.fn += len(missed)


def _record_examples(
    examples: dict[str, dict[str, list[str]]],
    category: str,
    entity_type: str,
    text: str,
    entities: list[Entity],
    *,
    room: int,
) -> None:
    """Add the first ``room`` of ``entities`` to the ``category`` examples of ``entity_type``.

    Each is added in its context and with its score when it has one; nothing is added when ``room`` is not
    positive.
    """
    if room > 0:
        examples[category].setdefault(entity_type, []).extend(
            _context(text, e) + (f" (score {e.score:.2f})" if e.score is not None else "") for e in entities[:room]
        )


def _context(text: str, entity: Entity, width: int = 24) -> str:
    """The entity rendered in its surrounding text, for mismatch examples."""
    left = text[max(0, entity.start - width) : entity.start]
    right = text[entity.end : entity.end + width]
    return f"...{left}[{text[entity.start:entity.end]}]{right}...".replace("\n", " ")


def format_table(title: str, by_type: dict[str, Counts]) -> list[str]:
    """Render one metric table: per-type rows sorted by support, then the overall row."""
    lines = [f"== {title} =="]
    header = f"{'type':<18}{'truth':>7}{'detected':>10}{'TP':>6}{'FP':>6}{'FN':>6}{'P':>8}{'R':>8}{'F1':>8}{'F2':>8}"
    lines.append(header)
    lines.append("-" * len(header))
    rows = [entry for entry in by_type.items() if entry[0] != OVERALL and (entry[1].truth or entry[1].detected)]
    for entity_type, counts in sorted(rows, key=lambda item: (-item[1].truth, item[0])):
        lines.append(_format_row(entity_type, counts))
    lines.append("-" * len(header))
    lines.append(_format_row(OVERALL, by_type[OVERALL]))
    return lines


def _format_row(label: str, counts: Counts) -> str:
    precision, recall, f1, f2 = precision_recall(counts)
    return (
        f"{label:<18}{counts.truth:>7}{counts.detected:>10}{counts.tp:>6}{counts.fp:>6}{counts.fn:>6}"
        f"{precision:>8.3f}{recall:>8.3f}{f1:>8.3f}{f2:>8.3f}"
    )


def run(samples: list[Sample], settings: Settings, example_limit: int) -> dict:
    """Detect every sample and aggregate the metric tables and mismatch examples.

    A sample that cannot be scored is left out of the counts and returned in ``"skipped"`` with the reason;
    every other error of the detection ends the run.
    """
    by_exact: dict[str, Counts] = {OVERALL: Counts()}
    by_partial: dict[str, Counts] = {OVERALL: Counts()}
    examples: dict[str, dict[str, list[str]]] = {"missed (FN)": {}, "spurious (FP)": {}}
    skipped: list[tuple[Sample, str]] = []
    started = time.perf_counter()
    for sample in samples:
        try:
            detected = detect(sample.text, settings)
        except UnscorableText as e:
            skipped.append((sample, str(e)))
            continue
        accumulate(by_exact, match_exact, detected, list(sample.truth), sample, examples, example_limit)
        accumulate(by_partial, match_partial, detected, list(sample.truth), sample, examples, example_limit)
    return {
        "by_exact": by_exact,
        "by_partial": by_partial,
        "examples": examples,
        "skipped": skipped,
        "analysis_seconds": time.perf_counter() - started,
    }


def build_settings(args: argparse.Namespace) -> Settings:
    """Resolve CLI flags into Settings through the same parsers the config module uses.

    A threshold outside 0.0 to 1.0 and an ``--allow`` that holds no valid pattern are errors: the last would
    measure no allow list at all.
    """
    settings = Settings()
    if args.threshold is not None:
        threshold = _parse_score_threshold(args.threshold)
        if threshold is None:
            raise ValueError("--threshold must be between 0.0 and 1.0")
        settings = replace(settings, score_threshold=threshold)
    if args.ignore is not None:
        settings = replace(settings, ignored_entity_types=parse_ignored_entity_types(args.ignore))
    if args.allow is not None:
        patterns = tuple(s for s, _ in parse_allow_patterns(args.allow))
        if not patterns:
            raise ValueError("--allow holds no valid pattern")
        settings = replace(settings, allow_patterns=patterns)
    return settings


def dump_json(path: Path, dataset: Path, samples: list[Sample], settings: Settings, result: dict) -> None:
    """Write the machine-readable report, for CI regression gates and trend tracking.

    ``skipped`` holds the lines of the dataset that were not scored, ``scored`` the number of texts the counts
    are over.
    """
    payload = {
        "dataset": str(dataset),
        "samples": len(samples),
        "scored": len(samples) - len(result["skipped"]),
        "skipped": [sample.line for sample, _ in result["skipped"]],
        "settings": {
            "score_threshold": settings.score_threshold,
            "ignored_entity_types": sorted(settings.ignored_entity_types),
            "allow_patterns": list(settings.allow_patterns),
        },
        "analysis_seconds": round(result["analysis_seconds"], 3),
        "exact": {k: vars(v) for k, v in result["by_exact"].items()},
        "partial": {k: vars(v) for k, v in result["by_partial"].items()},
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command line surface; every flag is optional so a bare ``python evals/run.py`` works."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="JSONL dataset path")
    parser.add_argument(
        "--threshold",
        default=None,
        help="confidence threshold; no score threshold applies until one is given (the settings form suggests 0.5)",
    )
    parser.add_argument("--ignore", default=None, help="comma-separated entity types to ignore, e.g. URL,DATE_TIME")
    parser.add_argument("--allow", default=None, help="newline-separated regex; matches are never redacted")
    parser.add_argument("--examples", type=int, default=3, help="mismatch examples per type (default 3)")
    parser.add_argument("--json", type=Path, default=None, help="write the full result as JSON here")
    return parser.parse_args(argv)


def _check_writable(path: Path | None) -> None:
    """Open ``path`` for appending and close it again, when a path is given.

    The open fails where the write of the report at the end would, on a missing directory, a directory as the
    path or a missing permission, so a report path that cannot be used is an error before the analysis runs.
    An earlier report at the path is left as it is until the new one is written.
    """
    if path is not None:
        with path.open("a", encoding="utf-8"):
            pass


@contextlib.contextmanager
def _created_file_removed(path: Path | None) -> Iterator[None]:
    """Remove ``path`` when the block raises and no file was there before it.

    The check of a report path creates the file; a run that then does not end well, an interrupt included,
    leaves nothing behind, while a report that was there before stays.
    """
    existed = path is not None and path.exists()
    try:
        yield
    except BaseException:
        if not existed and path is not None:
            path.unlink(missing_ok=True)
        raise


def main(argv: list[str] | None = None) -> int:
    """Run the benchmark on ``argv``.

    The exit code is 0 when every text was scored, 3 when some were skipped and 2 when the run could not be
    made: a dataset or a report path that cannot be used, a flag that cannot be used, or no text that could be
    scored. A run that does not write its report leaves no report file behind.
    """
    args = parse_args(argv)
    try:
        with _created_file_removed(args.json):
            return _report(args)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


def _warn_skipped(dataset: Path, skipped: list[tuple[Sample, str]]) -> None:
    """Name every skipped record on stderr: its line in ``dataset`` and the reason.

    stdout is flushed first: piped, it is written by blocks, and the tables it holds would land in a merged
    log after the warnings.
    """
    sys.stdout.flush()
    for sample, reason in skipped:
        print(f"warning: {dataset}:{sample.line}: skipped: {reason}", file=sys.stderr)


def _report(args: argparse.Namespace) -> int:
    """Run the benchmark on the parsed arguments and print it, with the report file when one is asked for."""
    settings = build_settings(args)
    samples = load_dataset(args.dataset)
    _check_writable(args.json)
    print("Loading the analyzer (the spaCy model load takes a few seconds)...")
    engine_started = time.perf_counter()
    _get_engines()
    engine_seconds = time.perf_counter() - engine_started
    result = run(samples, settings, max(0, args.examples))
    skipped = result["skipped"]
    if len(skipped) == len(samples):
        _warn_skipped(args.dataset, skipped)
        raise ValueError(f"none of the {len(samples)} texts could be scored")
    truth_total = sum(len(sample.truth) for sample in samples)
    skipped_truth = sum(len(sample.truth) for sample, _ in skipped)
    print()
    print(f"Dataset: {args.dataset} ({len(samples)} texts, {truth_total} annotated entities)")
    if skipped:
        print(
            f"Skipped: {len(skipped)} of {len(samples)} texts; the tables cover {len(samples) - len(skipped)} texts"
            f" and {truth_total - skipped_truth} of the {truth_total} annotated entities"
        )
    print(
        f"Settings: threshold={settings.score_threshold}"
        f" ignored={','.join(sorted(settings.ignored_entity_types)) or '-'}"
        f" allow={settings.allow_patterns or '-'}"
    )
    print(f"Engine load: {engine_seconds:.1f}s, analysis: {result['analysis_seconds']:.1f}s")
    print()
    for line in format_table("Exact span match (type + identical offsets)", result["by_exact"]):
        print(line)
    print()
    for line in format_table("Partial span match (type + any overlap)", result["by_partial"]):
        print(line)
    if args.examples > 0:
        print()
        print("== Mismatch examples (exact match) ==")
        for category, per_type in result["examples"].items():
            for entity_type, entries in sorted(per_type.items()):
                for entry in entries:
                    print(f"  {category} {entity_type}: {entry}")
    if args.json:
        dump_json(args.json, args.dataset, samples, settings, result)
        print(f"\nJSON report written to {args.json}")
    _warn_skipped(args.dataset, skipped)
    return 3 if skipped else 0


if __name__ == "__main__":
    raise SystemExit(main())
