# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the TaskProcessing task types and their output formats."""

import asyncio
from types import SimpleNamespace

import pytest
from fakes import set_engines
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


class FakeTaskProcessing:
    def __init__(self) -> None:
        self.results: list[dict] = []

    async def set_progress(self, task_id: int, progress: float) -> None:
        pass

    async def report_result(self, task_id: int, output=None, error_message=None) -> None:
        self.results.append({"task_id": task_id, "output": output, "error_message": error_message})


class FakeNc:
    def __init__(self) -> None:
        self.providers = SimpleNamespace(task_processing=FakeTaskProcessing())

    async def log(self, level: int, message: str) -> None:
        pass


def test_process_task_reports_handler_output_unwrapped(monkeypatch) -> None:
    set_engines(monkeypatch)
    nc = FakeNc()
    task = {"id": 42, "type": "text_anonymizer:contains_pii", "input": {"input": "Nothing to see."}}
    asyncio.run(main.process_task(nc, task))
    assert nc.providers.task_processing.results == [
        {"task_id": 42, "output": {"contains_pii": "false"}, "error_message": None}
    ]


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
