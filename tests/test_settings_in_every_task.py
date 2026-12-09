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
from config import ADMIN_CONFIG_KEYS, ENV_SCORE_THRESHOLD, Settings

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
