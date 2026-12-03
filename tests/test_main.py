# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

import asyncio
import json
import logging
from unittest.mock import AsyncMock, MagicMock

import main
import pytest
from fakes import make_async_nc
from nc_py_api import NextcloudException
from nc_py_api.files import ActionFileInfo


def make_nc(existing_paths=()):
    """Return a mocked ``NextcloudApp`` whose ``files.by_path`` only finds ``existing_paths``."""
    nc = MagicMock()

    def by_path(path):
        if path not in existing_paths:
            raise NextcloudException(404, "Not Found")
        return MagicMock()

    nc.files.by_path.side_effect = by_path
    return nc


def make_file_info(file_id=42, name="notes.txt"):
    return ActionFileInfo(
        fileId=file_id,
        name=name,
        directory="/",
        etag="",
        mime="text/plain",
        fileType="file",
        size=10,
        favorite="false",
        permissions=27,
        mtime=0,
        userId="admin",
    )


@pytest.fixture
def events(monkeypatch):
    """Replace the module-level events, as asyncio events must not be shared between event loops."""
    monkeypatch.setattr(main, "TRIGGER", asyncio.Event())
    monkeypatch.setattr(main, "SHUTDOWN", asyncio.Event())
    monkeypatch.setattr(main, "APP_ENABLED", main.threading.Event())


def test_path_exists():
    nc = make_nc({"/a.txt"})
    assert main.path_exists(nc, "/a.txt")
    assert not main.path_exists(nc, "/b.txt")


def test_path_exists_reraises_other_errors():
    nc = MagicMock()
    nc.files.by_path.side_effect = NextcloudException(500, "Server Error")
    with pytest.raises(NextcloudException):
        main.path_exists(nc, "/a.txt")


@pytest.mark.parametrize(
    ("user_path", "existing", "expected"),
    [
        ("/notes.txt", (), "/notes (redacted).txt"),
        ("/dir/notes.md", (), "/dir/notes (redacted).md"),
        ("/README", (), "/README (redacted)"),
        ("/notes.txt", ("/notes (redacted).txt",), "/notes (redacted 2).txt"),
        (
            "/notes.txt",
            ("/notes (redacted).txt", "/notes (redacted 2).txt"),
            "/notes (redacted 3).txt",
        ),
        ("/notes (redacted).txt", ("/notes (redacted).txt",), "/notes (redacted 2).txt"),
        (
            "/notes (redacted 2).txt",
            ("/notes (redacted).txt", "/notes (redacted 2).txt"),
            "/notes (redacted 3).txt",
        ),
    ],
)
def test_redacted_copy_path(user_path, existing, expected):
    assert main.redacted_copy_path(make_nc(existing), user_path) == expected


@pytest.mark.parametrize(
    ("user_path", "existing", "expected"),
    [
        ("/notes.txt", (), ("/notes (pseudonymized).txt", "/notes (pseudonymized).mapping.json")),
        ("/dir/notes.md", (), ("/dir/notes (pseudonymized).md", "/dir/notes (pseudonymized).mapping.json")),
        ("/README", (), ("/README (pseudonymized)", "/README (pseudonymized).mapping.json")),
        (
            "/notes.txt",
            ("/notes (pseudonymized).txt",),
            ("/notes (pseudonymized 2).txt", "/notes (pseudonymized 2).mapping.json"),
        ),
        # A mapping without its copy moves the pair to the next number, so the two always belong together.
        (
            "/notes.txt",
            ("/notes (pseudonymized).mapping.json",),
            ("/notes (pseudonymized 2).txt", "/notes (pseudonymized 2).mapping.json"),
        ),
        (
            "/notes.txt",
            ("/notes (pseudonymized).txt", "/notes (pseudonymized).mapping.json", "/notes (pseudonymized 2).txt"),
            ("/notes (pseudonymized 3).txt", "/notes (pseudonymized 3).mapping.json"),
        ),
        ("/notes (pseudonymized 3).txt", (), ("/notes (pseudonymized).txt", "/notes (pseudonymized).mapping.json")),
        # The copy of a redacted copy keeps the redaction in its name.
        (
            "/notes (redacted).txt",
            ("/notes (redacted).txt",),
            ("/notes (redacted) (pseudonymized).txt", "/notes (redacted) (pseudonymized).mapping.json"),
        ),
    ],
)
def test_pseudonymized_copy_paths(user_path, existing, expected):
    assert main.pseudonymized_copy_paths(make_nc(existing), user_path) == expected


def make_pseudonymize_nc(monkeypatch, content=b"Hi John", mapping=None):
    """Return a mocked ``NextcloudApp`` whose file ``/dir/notes.txt`` holds ``content`` and a pseudonymizer."""
    if mapping is None:
        mapping = {"<PERSON_1>": "John"}
    monkeypatch.setattr(main, "pseudonymize_text", lambda text: (text.replace("John", "<PERSON_1>"), mapping))
    nc = make_nc()
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "notes.txt"
    node.user_path = "/dir/notes.txt"
    nc.files.download.return_value = content
    return nc


def test_pseudonymize_file_uploads_copy_and_mapping(monkeypatch):
    nc = make_pseudonymize_nc(monkeypatch)

    main.pseudonymize_file(nc, make_file_info())

    nc.files.by_id.assert_called_once_with(42)
    assert [call.args for call in nc.files.upload.call_args_list] == [
        ("/dir/notes (pseudonymized).txt", "Hi <PERSON_1>"),
        ("/dir/notes (pseudonymized).mapping.json", json.dumps({"<PERSON_1>": "John"}, ensure_ascii=False, indent=2)),
    ]
    nc.files.delete.assert_not_called()
    nc.notifications.create.assert_called_once_with(
        "Pseudonymized copy of notes.txt saved as notes (pseudonymized).txt",
        "The original values are in notes (pseudonymized).mapping.json. Do not share it with the copy.",
    )


def test_pseudonymize_file_writes_the_mapping_as_utf8_json(monkeypatch):
    nc = make_pseudonymize_nc(monkeypatch, "Bonjour José".encode(), {"<PERSON_1>": "José"})

    main.pseudonymize_file(nc, make_file_info())

    assert nc.files.upload.call_args_list[1].args[1] == '{\n  "<PERSON_1>": "José"\n}'


def test_pseudonymize_file_removes_the_copy_when_the_mapping_fails(monkeypatch):
    nc = make_pseudonymize_nc(monkeypatch)
    nc.files.upload.side_effect = [None, NextcloudException(500, "Server Error")]

    main.pseudonymize_file(nc, make_file_info())

    nc.files.delete.assert_called_once_with("/dir/notes (pseudonymized).txt")
    nc.log.assert_called_once()
    nc.notifications.create.assert_called_once_with("Could not pseudonymize notes.txt", "An unexpected error occurred.")


def test_pseudonymize_file_when_the_copy_cannot_be_removed(monkeypatch, caplog):
    nc = make_pseudonymize_nc(monkeypatch)
    nc.files.upload.side_effect = [None, NextcloudException(500, "Server Error")]
    nc.files.delete.side_effect = NextcloudException(403, "Forbidden")

    with caplog.at_level(logging.WARNING):
        main.pseudonymize_file(nc, make_file_info())

    nc.files.delete.assert_called_once_with("/dir/notes (pseudonymized).txt")
    assert "Could not remove" in caplog.text
    nc.notifications.create.assert_called_once_with("Could not pseudonymize notes.txt", "An unexpected error occurred.")


def test_pseudonymize_file_writes_no_mapping_when_the_copy_fails(monkeypatch):
    nc = make_pseudonymize_nc(monkeypatch)
    nc.files.upload.side_effect = NextcloudException(403, "Forbidden")

    main.pseudonymize_file(nc, make_file_info())

    assert nc.files.upload.call_count == 1
    nc.files.delete.assert_not_called()
    nc.notifications.create.assert_called_once_with("Could not pseudonymize notes.txt", "An unexpected error occurred.")


@pytest.mark.parametrize("is_dir", [None, True])
def test_pseudonymize_file_missing_file(is_dir):
    nc = make_nc()
    if is_dir is None:
        nc.files.by_id.return_value = None
    else:
        nc.files.by_id.return_value.is_dir = True

    main.pseudonymize_file(nc, make_file_info())

    nc.files.upload.assert_not_called()
    nc.notifications.create.assert_called_once_with("Could not pseudonymize notes.txt", "The file could not be found.")


def test_pseudonymize_file_non_utf8(monkeypatch):
    nc = make_pseudonymize_nc(monkeypatch, b"\xff\xfe\x00")

    main.pseudonymize_file(nc, make_file_info())

    nc.files.upload.assert_not_called()
    nc.notifications.create.assert_called_once_with(
        "Could not pseudonymize notes.txt", "The file is not a UTF-8 encoded text file."
    )


def test_redact_file_uploads_redacted_copy(monkeypatch):
    monkeypatch.setattr(main, "redact_text", lambda text: text.replace("John", "<PERSON>"))
    nc = make_nc()
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "notes.txt"
    node.user_path = "/dir/notes.txt"
    nc.files.download.return_value = b"Hi John"

    main.redact_file(nc, make_file_info())

    nc.files.by_id.assert_called_once_with(42)
    nc.files.upload.assert_called_once_with("/dir/notes (redacted).txt", "Hi <PERSON>")
    nc.notifications.create.assert_called_once_with("Redacted copy of notes.txt saved as notes (redacted).txt")


@pytest.mark.parametrize("is_dir", [None, True])
def test_redact_file_missing_file(is_dir):
    nc = make_nc()
    if is_dir is None:
        nc.files.by_id.return_value = None
    else:
        nc.files.by_id.return_value.is_dir = True

    main.redact_file(nc, make_file_info())

    nc.files.upload.assert_not_called()
    nc.notifications.create.assert_called_once_with("Could not redact notes.txt", "The file could not be found.")


def test_redact_file_non_utf8():
    nc = make_nc()
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "image.txt"
    nc.files.download.return_value = b"\xff\xfe\x00"

    main.redact_file(nc, make_file_info(name="image.txt"))

    nc.files.upload.assert_not_called()
    nc.notifications.create.assert_called_once_with(
        "Could not redact image.txt", "The file is not a UTF-8 encoded text file."
    )


def test_redact_file_unexpected_error():
    nc = make_nc()
    nc.files.by_id.side_effect = RuntimeError("boom")

    main.redact_file(nc, make_file_info())

    nc.log.assert_called_once()
    nc.notifications.create.assert_called_once_with("Could not redact notes.txt", "An unexpected error occurred.")


def test_enabled_handler_registers_features(events):
    nc = MagicMock()

    assert main.enabled_handler(True, nc) == ""

    registered = [call.args[0].id for call in nc.providers.task_processing.register.call_args_list]
    assert registered == [
        "text_anonymizer:detect_pii",
        "text_anonymizer:redact_pii",
        "text_anonymizer:contains_pii",
    ]
    actions = nc.ui.files_dropdown_menu.register_ex.call_args_list
    assert [
        (call.args[0], call.args[1], call.args[2], call.kwargs["mime"], call.kwargs["order"]) for call in actions
    ] == [
        ("redact_pii_file", "Redact text", "/redact_file", "text/", 31),
        ("pseudonymize_pii_file", "Pseudonymize text", "/pseudonymize_file", "text/", 32),
    ]
    assert main.APP_ENABLED.is_set()


def test_enabled_handler_unregisters_features(events):
    main.APP_ENABLED.set()
    nc = MagicMock()

    assert main.enabled_handler(False, nc) == ""

    unregistered = [call.args[0] for call in nc.providers.task_processing.unregister.call_args_list]
    assert unregistered == [
        "text_anonymizer:detect_pii",
        "text_anonymizer:redact_pii",
        "text_anonymizer:contains_pii",
    ]
    assert [call.args[0] for call in nc.ui.files_dropdown_menu.unregister.call_args_list] == [
        "redact_pii_file",
        "pseudonymize_pii_file",
    ]
    assert not main.APP_ENABLED.is_set()


def test_enabled_handler_returns_error(events):
    nc = MagicMock()
    nc.providers.task_processing.register.side_effect = RuntimeError("boom")

    assert main.enabled_handler(True, nc) == "boom"
    assert not main.APP_ENABLED.is_set()


def test_wait_for_trigger(events):
    async def run():
        assert not await main.wait_for_trigger(0.01)
        main.TRIGGER.set()
        assert await main.wait_for_trigger(10)

    asyncio.run(run())


def test_process_task_reports_output_and_progress(monkeypatch):
    def handler(task_input, on_progress):
        on_progress(50.0)
        on_progress(100.0)
        return {"output": task_input["input"].upper()}

    monkeypatch.setitem(main.TASK_HANDLERS, "text_anonymizer:redact_pii", handler)
    nc = make_async_nc()
    task = {"id": 7, "type": "text_anonymizer:redact_pii", "input": {"input": "hello"}}

    asyncio.run(main.process_task(nc, task))

    assert [call.args for call in nc.providers.task_processing.set_progress.await_args_list] == [(7, 50.0), (7, 100.0)]
    nc.providers.task_processing.report_result.assert_awaited_once_with(7, {"output": "HELLO"})


def test_process_task_reports_error(monkeypatch):
    def handler(text, on_progress):
        raise ValueError("bad input")

    monkeypatch.setitem(main.TASK_HANDLERS, "text_anonymizer:detect_pii", handler)
    nc = make_async_nc()
    task = {"id": 7, "type": "text_anonymizer:detect_pii", "input": {"input": "hello"}}

    asyncio.run(main.process_task(nc, task))

    nc.log.assert_awaited_once()
    nc.providers.task_processing.report_result.assert_awaited_once_with(
        7, error_message="bad input", user_facing_error_message="The text could not be processed."
    )


def test_process_tasks_fetches_and_processes_until_shutdown(monkeypatch, events):
    nc = make_async_nc()
    task = {"id": 1, "type": "text_anonymizer:detect_pii", "input": {"input": "hello"}}

    async def next_task(provider_ids, task_types):
        expected = ["text_anonymizer:detect_pii", "text_anonymizer:redact_pii", "text_anonymizer:contains_pii"]
        assert provider_ids == expected
        assert task_types == expected
        if nc.providers.task_processing.next_task.await_count == 1:
            return {"task": task}
        main.SHUTDOWN.set()
        main.TRIGGER.set()
        return None

    nc.providers.task_processing.next_task.side_effect = next_task
    process_task = AsyncMock()
    monkeypatch.setattr(main, "AsyncNextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "process_task", process_task)
    main.APP_ENABLED.set()

    asyncio.run(asyncio.wait_for(main.process_tasks(), 5))

    process_task.assert_awaited_once_with(nc, task)
    assert nc.providers.task_processing.next_task.await_count == 2
