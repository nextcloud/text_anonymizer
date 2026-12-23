# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the TaskProcessing task types and their output formats."""

import asyncio
import json
import re

import pytest
from fakes import make_async_nc, set_engines
from nc_py_api.ex_app.providers.task_processing import ShapeType

import anonymizer
import main

TEXT = "Alice met Bob at bob@example.com."
TEXT_RULES = (("PERSON", "Alice", 0.85), ("PERSON", "Bob", 0.85), ("EMAIL_ADDRESS", r"bob@example\.com", 1.0))


def test_redact_handler_reports_output_slot(monkeypatch) -> None:
    set_engines(monkeypatch, *TEXT_RULES)
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": TEXT})
    assert output == {"output": anonymizer.redact_text(TEXT)}
    assert output["output"] == "<PERSON> met <PERSON> at <EMAIL_ADDRESS>."


def test_detect_handler_reports_output_slot(monkeypatch) -> None:
    set_engines(monkeypatch, *TEXT_RULES)
    output = main.TASK_HANDLERS["text_anonymizer:detect_pii"]({"input": TEXT})
    assert output == {"output": anonymizer.detect_pii(TEXT)}
    assert output["output"] == "PERSON: Alice\nPERSON: Bob\nEMAIL_ADDRESS: bob@example.com"


@pytest.mark.parametrize(
    ("text", "rules", "expected"),
    [
        (TEXT, TEXT_RULES, "true"),
        ("Nothing to see.", (), "false"),
        ("The weather is fine today.", (("DATE_TIME", "today", 0.9),), "false"),
        ("See https://example.com/report for details.", (("URL", r"https://example\.com/report", 0.9),), "false"),
        ("Our office is in Springfield.", (("LOCATION", "Springfield", 0.9),), "true"),
    ],
)
def test_contains_pii_handler_reports_true_or_false(monkeypatch, text, rules, expected) -> None:
    set_engines(monkeypatch, *rules)
    assert main.TASK_HANDLERS["text_anonymizer:contains_pii"]({"input": text}) == {"contains_pii": expected}


def test_process_task_reports_handler_output_unwrapped(monkeypatch) -> None:
    set_engines(monkeypatch)
    nc = make_async_nc()
    task = {"id": 42, "type": "text_anonymizer:contains_pii", "input": {"input": "Nothing to see."}}
    asyncio.run(main.process_task(nc, task))
    nc.providers.task_processing.report_result.assert_awaited_once_with(42, {"contains_pii": "false"})


def test_process_task_reports_a_failing_handler(monkeypatch) -> None:
    analyzer = set_engines(monkeypatch)

    def fail(text, language, nlp_artifacts=None):
        raise RuntimeError("model failed")

    monkeypatch.setattr(analyzer, "analyze", fail)
    nc = make_async_nc()
    task = {"id": 42, "type": "text_anonymizer:contains_pii", "input": {"input": "Nothing to see."}}
    asyncio.run(main.process_task(nc, task))
    nc.log.assert_awaited_once()
    nc.providers.task_processing.report_result.assert_awaited_once_with(
        42, error_message="model failed", user_facing_error_message="The text could not be processed."
    )


def test_task_types_are_registered() -> None:
    assert {task_type.id for _, task_type in main.TASK_PROCESSING_PROVIDERS} == {
        "text_anonymizer:detect_pii",
        "text_anonymizer:redact_pii",
        "text_anonymizer:contains_pii",
    }
    assert set(main.TASK_HANDLERS) == {task_type.id for _, task_type in main.TASK_PROCESSING_PROVIDERS}
    for provider, task_type in main.TASK_PROCESSING_PROVIDERS:
        assert provider.id == task_type.id
        assert provider.task_type == task_type.id


def test_contains_pii_task_shape() -> None:
    assert [(d.name, d.shape_type) for d in main.CONTAINS_PII_TASK_TYPE.input_shape] == [("input", ShapeType.TEXT)]
    assert [(d.name, d.shape_type) for d in main.CONTAINS_PII_TASK_TYPE.output_shape] == [
        ("contains_pii", ShapeType.TEXT)
    ]


def test_task_type_descriptions_say_what_tells_the_tasks_apart() -> None:
    detect, contains = main.DETECT_PII_TASK_TYPE.description, main.CONTAINS_PII_TASK_TYPE.description
    assert detect != contains
    assert "list" in detect.lower()
    assert "Dates and URLs do not count" in contains


def test_pseudonymize_mode_numbers_unique_entities(monkeypatch) -> None:
    set_engines(monkeypatch, *TEXT_RULES)
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": TEXT, "mode": "reversible"})
    assert output["output"] == "<PERSON_1> met <PERSON_2> at <EMAIL_ADDRESS_1>."
    assert json.loads(output["mapping"]) == {
        "<PERSON_1>": "Alice",
        "<PERSON_2>": "Bob",
        "<EMAIL_ADDRESS_1>": "bob@example.com",
    }


def restore(pseudonymized: str, mapping: dict[str, str]) -> str:
    """Replace each key by its value, the way ``pseudonymize_text`` says the original is restored."""
    for placeholder, value in mapping.items():
        pseudonymized = pseudonymized.replace(placeholder, value)
    return pseudonymized


def test_pseudonymize_mode_keys_are_the_placeholders_of_the_text(monkeypatch) -> None:
    names = ["Alice", "Bob", "Carol", "Dave", "Erin", "Frank", "Grace", "Heidi", "Ivan", "Judy", "Mallory", "Niaj"]
    text = " ".join(f"{name} was there." for name in names)
    set_engines(monkeypatch, ("PERSON", "|".join(names), 0.9))
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": text, "mode": "reversible"})
    mapping = json.loads(output["mapping"])

    assert list(mapping) == [f"<PERSON_{number}>" for number in range(1, 13)]
    assert restore(output["output"], mapping) == text


def test_pseudonymize_mode_skips_a_placeholder_the_text_holds(monkeypatch) -> None:
    text = "Template uses <PERSON_1>; contact Alice."
    set_engines(monkeypatch, ("PERSON", "Alice", 0.9))
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": text, "mode": "reversible"})

    assert output["output"] == "Template uses <PERSON_1>; contact <PERSON_2>."
    assert json.loads(output["mapping"]) == {"<PERSON_2>": "Alice"}
    assert restore(output["output"], json.loads(output["mapping"])) == text


ONLY_ALICE = [("PERSON", "Alice")]


@pytest.mark.parametrize(
    ("text", "entities", "expected"),
    [
        # The numbering takes the numbers the text leaves free, whatever their length.
        (
            "Template uses <PERSON_1> and <PERSON_3>; contact Alice, Bob and Carol.",
            [("PERSON", "Alice"), ("PERSON", "Bob"), ("PERSON", "Carol")],
            {"<PERSON_2>": "Alice", "<PERSON_4>": "Bob", "<PERSON_5>": "Carol"},
        ),
        ("Contact <PERSON_999999999> or <PERSON_1000000000>. Alice knows.", ONLY_ALICE, {"<PERSON_1>": "Alice"}),
        # A value that holds a placeholder of the text.
        (
            "Meet Alice and Bob <PERSON_1>.",
            [("PERSON", "Alice"), ("LOCATION", "Bob <PERSON_1>")],
            {"<PERSON_2>": "Alice", "<LOCATION_1>": "Bob <PERSON_1>"},
        ),
        # Other types and other spellings, which the task never writes.
        ("Call <PHONE_NUMBER_1> now. This is Alice.", ONLY_ALICE, {"<PERSON_1>": "Alice"}),
        ("Template uses <FOO_1>; contact Alice.", ONLY_ALICE, {"<PERSON_1>": "Alice"}),
        ("Template uses <PERSON_01>; contact Alice.", ONLY_ALICE, {"<PERSON_1>": "Alice"}),
        ("Template uses [PERSON_1]; contact Alice.", ONLY_ALICE, {"<PERSON_1>": "Alice"}),
        ("Template uses <person_1>; contact Alice.", ONLY_ALICE, {"<PERSON_1>": "Alice"}),
    ],
)
def test_pseudonymize_mode_restores_a_text_that_holds_placeholders(monkeypatch, text, entities, expected) -> None:
    set_engines(monkeypatch, *((entity_type, re.escape(value), 0.9) for entity_type, value in entities))
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": text, "mode": "reversible"})
    mapping = json.loads(output["mapping"])

    assert mapping == expected
    assert not any(placeholder in text for placeholder in mapping)
    for keys in (list(mapping), list(reversed(mapping))):
        assert restore(output["output"], {key: mapping[key] for key in keys}) == text


def test_pseudonymize_mode_skips_fifty_thousand_placeholders(monkeypatch) -> None:
    text = " ".join(f"<PERSON_{number}>" for number in range(1, 50_001)) + " Alice"
    set_engines(monkeypatch, ("PERSON", "Alice", 0.9))
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": text, "mode": "reversible"})

    assert json.loads(output["mapping"]) == {"<PERSON_50001>": "Alice"}
    assert restore(output["output"], json.loads(output["mapping"])) == text


def test_pseudonymize_mode_reuses_placeholders_for_repeated_values(monkeypatch) -> None:
    text = "Bob met Alice. Bob left."
    set_engines(monkeypatch, ("PERSON", "Bob|Alice", 0.9))
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": text, "mode": "reversible"})
    assert output["output"] == "<PERSON_1> met <PERSON_2>. <PERSON_1> left."
    assert json.loads(output["mapping"]) == {"<PERSON_1>": "Bob", "<PERSON_2>": "Alice"}


def test_pseudonymize_mode_resolves_overlapping_entities(monkeypatch) -> None:
    text = "John Smith"
    set_engines(monkeypatch, ("LOCATION", "John", 0.8), ("PERSON", "John Smith", 0.9))
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": text, "mode": "reversible"})
    assert output["output"] == "<PERSON_1>"
    assert json.loads(output["mapping"]) == {"<PERSON_1>": "John Smith"}


def test_pseudonymize_mode_resolves_overlaps_with_the_shared_helper(monkeypatch) -> None:
    set_engines(monkeypatch, *TEXT_RULES)
    resolve_overlaps = anonymizer._resolve_overlaps
    resolved = []

    def spy(anonymizer_engine, text, results):
        items = resolve_overlaps(anonymizer_engine, text, results)
        resolved.append([(item.entity_type, item.start, item.end) for item in items])
        return items

    monkeypatch.setattr(anonymizer, "_resolve_overlaps", spy)
    main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": TEXT, "mode": "reversible"})

    assert len(resolved) == 1
    assert sorted(resolved[0]) == [("EMAIL_ADDRESS", 17, 32), ("PERSON", 0, 5), ("PERSON", 10, 13)]


def test_pseudonymize_mode_without_pii_reports_empty_mapping(monkeypatch) -> None:
    set_engines(monkeypatch)
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": "Nothing here.", "mode": "reversible"})
    assert output == {"output": "Nothing here.", "mapping": "{}"}


def test_redact_handler_with_explicit_mode_reports_no_mapping(monkeypatch) -> None:
    set_engines(monkeypatch, *TEXT_RULES)
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": TEXT, "mode": "simple"})
    assert output == {"output": "<PERSON> met <PERSON> at <EMAIL_ADDRESS>."}


def test_redact_task_mode_and_mapping_shapes() -> None:
    provider = main.REDACT_PII_PROVIDER
    assert [(d.name, d.description, d.shape_type) for d in provider.optional_input_shape] == [
        ("language", "Language of the text", ShapeType.ENUM),
        ("mode", "Redaction mode", ShapeType.ENUM),
    ]
    assert [(v.name, v.value) for v in provider.optional_input_shape_enum_values["mode"]] == [
        ("Simple", "simple"),
        ("Reversible", "reversible"),
    ]
    assert provider.optional_input_shape_defaults == {"language": "auto", "mode": "simple"}
    assert [(d.name, d.description, d.shape_type) for d in provider.optional_output_shape] == [
        ("mapping", "JSON object mapping", ShapeType.TEXT),
    ]
    assert [(d.name, d.shape_type) for d in main.REDACT_PII_TASK_TYPE.output_shape] == [("output", ShapeType.TEXT)]
    assert [(d.name, d.shape_type) for d in main.REDACT_PII_TASK_TYPE.input_shape] == [("input", ShapeType.TEXT)]
