# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stand-ins shared by the test modules: an analyzer that loads no spaCy model, and a Nextcloud app."""

import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from nc_py_api import NextcloudException
from presidio_analyzer import RecognizerResult
from presidio_anonymizer import AnonymizerEngine

import anonymizer


class FakeAnalyzer:
    """Reports every match of the given ``(entity_type, pattern, score)`` rules, recording each analyzed text."""

    supported_languages = ["en"]
    # _analyze_chunks hands over the artifacts of each chunk, which this stand-in does not read.
    nlp_engine = SimpleNamespace(process_text=lambda text, language: None)

    def __init__(self, *rules: tuple[str, str, float]):
        self.rules = rules
        self.calls: list[str] = []

    def get_supported_entities(self, language: str) -> list[str]:
        return list(dict.fromkeys(entity_type for entity_type, _, _ in self.rules))

    def analyze(self, text: str, language: str, nlp_artifacts=None) -> list[RecognizerResult]:
        assert language == "en"
        self.calls.append(text)
        return [
            RecognizerResult(entity_type, m.start(), m.end(), score)
            for entity_type, pattern, score in self.rules
            for m in re.finditer(pattern, text)
        ]


def set_engines(monkeypatch: pytest.MonkeyPatch, *rules: tuple[str, str, float]) -> FakeAnalyzer:
    """Make ``anonymizer`` analyze with a ``FakeAnalyzer`` holding ``rules``, and return that analyzer."""
    fake = FakeAnalyzer(*rules)
    monkeypatch.setattr(anonymizer, "_get_engines", lambda: (fake, AnonymizerEngine()))
    return fake


def make_async_nc() -> MagicMock:
    """Return a mocked ``AsyncNextcloudApp`` whose task processing and log record their calls."""
    nc = MagicMock()
    nc.providers.task_processing.set_progress = AsyncMock()
    nc.providers.task_processing.report_result = AsyncMock()
    nc.providers.task_processing.next_task = AsyncMock()
    nc.log = AsyncMock()
    return nc


def find_the_root_folder(path: str):
    """``files.by_path`` for a stand-in whose file lies in the root: the root is found and allows a copy."""
    if path == "/":
        return SimpleNamespace(is_creatable=True)
    raise NextcloudException(404, "Not Found")
