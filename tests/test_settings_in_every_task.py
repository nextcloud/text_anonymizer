# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The detection settings reach every task and both Files actions, the reversible mode and contains_pii too."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fakes import set_engines
from nc_py_api import NextcloudException
from nc_py_api.files import ActionFileInfo

import anonymizer
import main
from config import ADMIN_CONFIG_KEYS, ENV_IGNORED_ENTITY_TYPES, ENV_SCORE_THRESHOLD, Settings

TEXT = "Alice met Bob."
# Alice scores below the threshold of the tests, Bob above it.
RULES = (("PERSON", "Alice", 0.4), ("PERSON", "Bob", 0.9))
THRESHOLD = Settings(score_threshold=0.5)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    """No TEXT_ANONYMIZER_* variable: the settings of a test are the ones it passes or saves."""
    for key in ADMIN_CONFIG_KEYS:
        monkeypatch.delenv(key, raising=False)


def contains(text, settings=None):
    return main.TASK_HANDLERS["text_anonymizer:contains_pii"]({"input": text}, settings=settings)


def test_contains_pii_does_not_count_an_entity_below_the_threshold(monkeypatch):
    set_engines(monkeypatch, ("PERSON", "Alice", 0.4))
    assert contains("Alice went home.") == {"contains_pii": "true"}
    assert contains("Alice went home.", THRESHOLD) == {"contains_pii": "false"}


def test_contains_pii_applies_the_threshold_in_every_chunk(monkeypatch):
    """A chunk whose only entity is below the threshold does not stop the analysis: the next chunks are read."""
    monkeypatch.setattr(anonymizer, "CHUNK_SIZE", 50)
    lines = [f"Line {i} of an ordinary text.\n" for i in range(4)]
    lines[0] = "Alice can be reached at the office.\n"
    lines[2] = "Bob can be reached at the office too.\n"
    analyzer = set_engines(monkeypatch, *RULES)
    reported = []

    assert anonymizer.contains_pii("".join(lines), on_progress=reported.append, settings=THRESHOLD) is True

    assert "".join(analyzer.calls) == "".join(lines[:3])
    assert reported == [25.0, 50.0, 75.0, 100.0]


def test_the_reversible_mode_leaves_an_entity_below_the_threshold_in_the_text_and_out_of_the_mapping(monkeypatch):
    set_engines(monkeypatch, *RULES)
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"]({"input": TEXT, "mode": "reversible"}, settings=THRESHOLD)
    assert output["output"] == "Alice met <PERSON_1>."
    assert json.loads(output["mapping"]) == {"<PERSON_1>": "Bob"}


def test_the_pseudonymize_action_detects_with_the_settings_of_the_action(monkeypatch):
    set_engines(monkeypatch, *RULES)
    nc = MagicMock()
    nc.appconfig_ex.get_values.return_value = [SimpleNamespace(key=ENV_SCORE_THRESHOLD, value="0.5")]
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "notes.txt"
    node.user_path = "/notes.txt"
    node.info.size = len(TEXT)
    nc.files.download.return_value = TEXT.encode()
    nc.files.by_path.side_effect = NextcloudException(404, "Not Found")
    info = ActionFileInfo(
        fileId=42,
        name="notes.txt",
        directory="/",
        etag="",
        mime="text/plain",
        fileType="file",
        size=len(TEXT),
        favorite="false",
        permissions=27,
        mtime=0,
        userId="admin",
    )

    main.pseudonymize_file(nc, info)

    nc.appconfig_ex.get_values.assert_called_once_with(list(ADMIN_CONFIG_KEYS))
    assert [call.args for call in nc.files.upload.call_args_list] == [
        ("/notes (pseudonymized).txt", "Alice met <PERSON_1>."),
        ("/notes (pseudonymized).txt.mapping.json", json.dumps({"<PERSON_1>": "Bob"}, indent=2)),
    ]


IGNORED_PERSON = Settings(ignored_entity_types=frozenset({"PERSON"}))


def test_contains_pii_does_not_count_an_ignored_entity_type(monkeypatch):
    set_engines(monkeypatch, ("PERSON", "Alice", 0.9))
    assert contains("Alice went home.") == {"contains_pii": "true"}
    assert contains("Alice went home.", IGNORED_PERSON) == {"contains_pii": "false"}


def test_an_ignored_url_no_longer_hides_the_entity_inside_it(monkeypatch):
    """The settings drop the ignored URL before a URL is compared with the entities inside it."""
    text = "Call https://example.com/call/555-123-4567 now."
    set_engines(monkeypatch, ("URL", r"https://example\.com/call/[\d-]+", 0.6), ("PHONE_NUMBER", r"555-123-4567", 0.4))
    assert contains(text) == {"contains_pii": "false"}
    assert contains(text, Settings(ignored_entity_types=frozenset({"URL"}))) == {"contains_pii": "true"}


def test_the_reversible_mode_leaves_an_ignored_entity_type_in_the_text_and_out_of_the_mapping(monkeypatch):
    set_engines(monkeypatch, ("PERSON", "Alice", 0.9), ("EMAIL_ADDRESS", r"alice@example\.com", 1.0))
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"](
        {"input": "Alice wrote from alice@example.com.", "mode": "reversible"}, settings=IGNORED_PERSON
    )
    assert output["output"] == "Alice wrote from <EMAIL_ADDRESS_1>."
    assert json.loads(output["mapping"]) == {"<EMAIL_ADDRESS_1>": "alice@example.com"}


def test_the_pseudonymize_action_leaves_an_ignored_entity_type_in_the_file_and_out_of_the_mapping(monkeypatch):
    text = "Alice wrote from alice@example.com."
    set_engines(monkeypatch, ("PERSON", "Alice", 0.9), ("EMAIL_ADDRESS", r"alice@example\.com", 1.0))
    nc = MagicMock()
    nc.appconfig_ex.get_values.return_value = [SimpleNamespace(key=ENV_IGNORED_ENTITY_TYPES, value="PERSON")]
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "notes.txt"
    node.user_path = "/notes.txt"
    node.info.size = len(text)
    nc.files.download.return_value = text.encode()
    nc.files.by_path.side_effect = NextcloudException(404, "Not Found")
    info = ActionFileInfo(
        fileId=42,
        name="notes.txt",
        directory="/",
        etag="",
        mime="text/plain",
        fileType="file",
        size=len(text),
        favorite="false",
        permissions=27,
        mtime=0,
        userId="admin",
    )

    main.pseudonymize_file(nc, info)

    nc.appconfig_ex.get_values.assert_called_once_with(list(ADMIN_CONFIG_KEYS))
    assert [call.args for call in nc.files.upload.call_args_list] == [
        ("/notes (pseudonymized).txt", "Alice wrote from <EMAIL_ADDRESS_1>."),
        ("/notes (pseudonymized).txt.mapping.json", json.dumps({"<EMAIL_ADDRESS_1>": "alice@example.com"}, indent=2)),
    ]


ALLOW_ACME = Settings(allow_patterns=("Acme Corp",))


def test_contains_pii_does_not_count_an_allow_listed_entity_in_any_chunk(monkeypatch):
    """The allow-list matches the text of the chunk, where the positions of the chunk's results point."""
    monkeypatch.setattr(anonymizer, "CHUNK_SIZE", 50)
    lines = [f"Line {i} of an ordinary text.\n" for i in range(4)]
    lines[1] = "Acme Corp sent the parcel on time.\n"
    text = "".join(lines)
    set_engines(monkeypatch, ("PERSON", "Acme Corp", 0.9))
    assert anonymizer.contains_pii(text) is True
    assert anonymizer.contains_pii(text, settings=ALLOW_ACME) is False
    lines[3] = "Jane Doe signed for it.\n"
    set_engines(monkeypatch, ("PERSON", "Acme Corp|Jane Doe", 0.9))
    assert anonymizer.contains_pii("".join(lines), settings=ALLOW_ACME) is True


def test_the_reversible_mode_leaves_an_allow_listed_entity_in_the_text_and_out_of_the_mapping(monkeypatch):
    set_engines(monkeypatch, ("PERSON", "Acme Corp|Jane Doe", 0.9))
    output = main.TASK_HANDLERS["text_anonymizer:redact_pii"](
        {"input": "Acme Corp hired Jane Doe.", "mode": "reversible"}, settings=ALLOW_ACME
    )
    assert output["output"] == "Acme Corp hired <PERSON_1>."
    assert json.loads(output["mapping"]) == {"<PERSON_1>": "Jane Doe"}
