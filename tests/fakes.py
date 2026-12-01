# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Stand-ins shared by the test modules, so no spaCy model is loaded."""

import re

import pytest
from presidio_analyzer import RecognizerResult
from presidio_anonymizer import AnonymizerEngine

import anonymizer


class FakeAnalyzer:
    """Reports every match of the given ``(entity_type, pattern, score)`` rules, recording each analyzed text."""

    def __init__(self, *rules: tuple[str, str, float]):
        self.rules = rules
        self.calls: list[str] = []

    def analyze(self, text: str, language: str) -> list[RecognizerResult]:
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
