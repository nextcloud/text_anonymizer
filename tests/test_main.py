# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

import asyncio
import json
import logging
import posixpath
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import batch
import main
import pytest
from config import ADMIN_CONFIG_KEYS, ENV_SCORE_THRESHOLD, Settings
from fastapi import BackgroundTasks
from fakes import make_async_nc
from nc_py_api import NextcloudException
from nc_py_api.ex_app import LogLvl
from nc_py_api.files import ActionFileInfo, ActionFileInfoEx


def make_nc(existing_paths=(), folder=None):
    """Return a mocked ``NextcloudApp`` whose ``files.by_path`` finds ``existing_paths`` and the folder of its file.

    The lookup of the folder of the file ``files.by_id`` answers ``folder``, a folder that allows a copy unless a
    test gives one that allows none, or the error the lookup raises.
    """
    nc = MagicMock()

    def by_path(path):
        file = nc.files.by_id.return_value
        if file is not None and path == posixpath.dirname(file.user_path):
            if isinstance(folder, Exception):
                raise folder
            return MagicMock() if folder is None else folder
        if path not in existing_paths:
            raise NextcloudException(404, "Not Found")
        return MagicMock()

    nc.files.by_path.side_effect = by_path
    return nc


class FolderNc:
    """A stand-in for ``NextcloudApp`` whose folder is a dict.

    ``by_path`` finds what ``upload`` wrote, and ``upload`` overwrites, as a WebDAV PUT does. ``before_upload`` runs
    before the content is stored.
    """

    def __init__(self, files: dict[str, bytes]):
        self.store = dict(files)
        self.nodes = {
            file_id: SimpleNamespace(
                is_dir=False,
                name=path.rsplit("/", 1)[-1],
                user_path=path,
                content=content,
                info=SimpleNamespace(size=len(content)),
            )
            for file_id, (path, content) in enumerate(files.items(), start=1)
        }
        #: The folders ``by_path`` finds besides the files; the root allows a copy unless a test says otherwise.
        self.folders = {"/": SimpleNamespace(is_creatable=True)}
        self.uploads = []
        self.sent = []
        self.logs = []
        self.before_upload = None
        self.files = SimpleNamespace(
            by_path=self.by_path, by_id=self.nodes.get, download=lambda node: node.content, upload=self.upload
        )
        self.notifications = SimpleNamespace(create=lambda subject, message="": self.sent.append((subject, message)))
        self.log = lambda level, content: self.logs.append(content)

    def by_path(self, path):
        if path in self.folders:
            return self.folders[path]
        if path not in self.store:
            raise NextcloudException(404, "Not Found")
        return path

    def upload(self, path, content):
        self.uploads.append(path)
        if self.before_upload is not None:
            self.before_upload(path)
        self.store[path] = content


def make_file_info(file_id=42, name="notes.txt", directory="/", file_type="file"):
    return ActionFileInfo(
        fileId=file_id,
        name=name,
        directory=directory,
        etag="",
        mime="httpd/unix-directory" if file_type == "dir" else "text/plain",
        fileType=file_type,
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


@pytest.mark.parametrize(
    ("user_path", "existing", "expected"),
    [
        ("/notes.txt", (), ("/notes (pseudonymized).txt", "/notes (pseudonymized).txt.mapping.json")),
        ("/dir/notes.md", (), ("/dir/notes (pseudonymized).md", "/dir/notes (pseudonymized).md.mapping.json")),
        ("/README", (), ("/README (pseudonymized)", "/README (pseudonymized).mapping.json")),
        (
            "/notes.txt",
            ("/notes (pseudonymized).txt",),
            ("/notes (pseudonymized 2).txt", "/notes (pseudonymized 2).txt.mapping.json"),
        ),
        # A mapping without its copy moves the pair to the next number, so the two always belong together.
        (
            "/notes.txt",
            ("/notes (pseudonymized).txt.mapping.json",),
            ("/notes (pseudonymized 2).txt", "/notes (pseudonymized 2).txt.mapping.json"),
        ),
        (
            "/notes.txt",
            ("/notes (pseudonymized).txt", "/notes (pseudonymized).txt.mapping.json", "/notes (pseudonymized 2).txt"),
            ("/notes (pseudonymized 3).txt", "/notes (pseudonymized 3).txt.mapping.json"),
        ),
        ("/notes (pseudonymized 3).txt", (), ("/notes (pseudonymized).txt", "/notes (pseudonymized).txt.mapping.json")),
        (
            "/notes (pseudonymized).txt",
            ("/notes (pseudonymized).txt", "/notes (pseudonymized).txt.mapping.json"),
            ("/notes (pseudonymized 2).txt", "/notes (pseudonymized 2).txt.mapping.json"),
        ),
        # The copy of a redacted copy keeps the redaction in its name.
        (
            "/notes (redacted).txt",
            ("/notes (redacted).txt",),
            ("/notes (redacted) (pseudonymized).txt", "/notes (redacted) (pseudonymized).txt.mapping.json"),
        ),
        # Files with one stem get a pair each: the extension tells their copies apart.
        (
            "/notes.md",
            ("/notes (pseudonymized).txt", "/notes (pseudonymized).txt.mapping.json"),
            ("/notes (pseudonymized).md", "/notes (pseudonymized).md.mapping.json"),
        ),
    ],
)
def test_pseudonymized_copy_paths(user_path, existing, expected):
    assert batch.pseudonymized_copy_paths(make_nc(existing), user_path) == expected


def make_pseudonymize_nc(monkeypatch, content=b"Hi John", mapping=None):
    """Return a mocked ``NextcloudApp`` whose file ``/dir/notes.txt`` holds ``content`` and a pseudonymizer."""
    if mapping is None:
        mapping = {"<PERSON_1>": "John"}
    monkeypatch.setattr(
        batch, "pseudonymize_text", lambda text, **kwargs: (text.replace("John", "<PERSON_1>"), mapping)
    )
    nc = make_nc()
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "notes.txt"
    node.user_path = "/dir/notes.txt"
    node.info.size = len(content)
    nc.files.download.return_value = content
    return nc


def test_pseudonymize_file_uploads_copy_and_mapping(monkeypatch):
    nc = make_pseudonymize_nc(monkeypatch)

    main.pseudonymize_file(nc, make_file_info())

    nc.files.by_id.assert_called_once_with(42)
    assert [call.args for call in nc.files.upload.call_args_list] == [
        ("/dir/notes (pseudonymized).txt", "Hi <PERSON_1>"),
        (
            "/dir/notes (pseudonymized).txt.mapping.json",
            json.dumps({"<PERSON_1>": "John"}, ensure_ascii=False, indent=2),
        ),
    ]
    nc.files.delete.assert_not_called()
    nc.notifications.create.assert_called_once_with(
        "Pseudonymized copy of notes.txt saved as notes (pseudonymized).txt",
        "The original values are in notes (pseudonymized).txt.mapping.json. Do not share it with the copy.",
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
    nc.notifications.create.assert_called_once_with(
        "Could not pseudonymize notes.txt", "Nextcloud could not be reached or is busy. Try again later."
    )


def test_pseudonymize_file_when_the_copy_cannot_be_removed(monkeypatch, caplog):
    nc = make_pseudonymize_nc(monkeypatch)
    nc.files.upload.side_effect = [None, NextcloudException(500, "Server Error")]
    nc.files.delete.side_effect = NextcloudException(403, "Forbidden")

    with caplog.at_level(logging.WARNING):
        main.pseudonymize_file(nc, make_file_info())

    nc.files.delete.assert_called_once_with("/dir/notes (pseudonymized).txt")
    assert "Could not remove" in caplog.text and "Server Error" in caplog.text and "Forbidden" in caplog.text
    nc.log.assert_called_once()
    assert "Server Error" in nc.log.call_args.args[1] and "could not be removed" in nc.log.call_args.args[1]
    nc.notifications.create.assert_called_once_with(
        "Could not pseudonymize notes.txt",
        "The mapping could not be written and the copy notes (pseudonymized).txt could not be removed. "
        "Delete it, as it is of no use without the mapping.",
    )


def test_pseudonymize_file_writes_no_mapping_when_the_copy_fails(monkeypatch):
    nc = make_pseudonymize_nc(monkeypatch)
    nc.files.upload.side_effect = NextcloudException(403, "Forbidden")

    main.pseudonymize_file(nc, make_file_info())

    assert nc.files.upload.call_count == 1
    nc.files.delete.assert_not_called()
    nc.notifications.create.assert_called_once_with(
        "Could not pseudonymize notes.txt", "You do not have permission for this in this folder."
    )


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
    nc.log.assert_not_called()
    nc.notifications.create.assert_called_once_with(
        "Could not pseudonymize notes.txt", "The file is not a UTF-8 encoded text file."
    )


def test_redact_file_uploads_redacted_copy(monkeypatch):
    redactions = []

    def redact_text(text, language, foreign_identifiers, settings):
        redactions.append((language, foreign_identifiers))
        return text.replace("John", "<PERSON>")

    monkeypatch.setattr(main, "redact_text", redact_text)
    nc = make_nc()
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "notes.txt"
    node.user_path = "/dir/notes.txt"
    node.info.size = 10
    nc.files.download.return_value = b"Hi John"
    node.etag_unquoted = "etag-of-the-original"  # the record keeps the etag the copy was made from
    nc.files.upload.return_value.file_id = "00000099ocinstance"  # the upload answers with the full file id of the copy

    main.redact_file(nc, make_file_info())

    nc.files.by_id.assert_called_once_with(42)
    nc.files.upload.assert_called_once_with("/dir/notes (redacted).txt", "Hi <PERSON>")
    nc.notifications.create.assert_called_once_with("Redacted copy of notes.txt saved as notes (redacted).txt", "")
    # The Files action has no language input: the text decides its language, and the identifiers of every
    # supported language are redacted.
    assert redactions == [(None, True)]


def test_redact_file_hands_the_settings_over_when_nothing_is_set(monkeypatch):
    """With nothing set anywhere the action makes the same call as with settings: what the built-in defaults
    mean is decided in the pipeline, not once more in the action."""
    for key in ADMIN_CONFIG_KEYS:
        monkeypatch.delenv(key, raising=False)
    redact_text = MagicMock(return_value="Hi")
    monkeypatch.setattr(main, "redact_text", redact_text)
    nc = make_nc()
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "notes.txt"
    node.user_path = "/notes.txt"
    node.info.size = 2
    nc.files.download.return_value = b"Hi"

    main.redact_file(nc, make_file_info())

    redact_text.assert_called_once_with("Hi", language=None, foreign_identifiers=True, settings=Settings())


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
    node.info.size = 10
    nc.files.download.return_value = b"\xff\xfe\x00"

    main.redact_file(nc, make_file_info(name="image.txt"))

    nc.files.upload.assert_not_called()
    nc.log.assert_not_called()
    nc.notifications.create.assert_called_once_with(
        "Could not redact image.txt", "The file is not a UTF-8 encoded text file."
    )


def test_redact_file_unexpected_error():
    nc = make_nc()
    nc.files.by_id.side_effect = RuntimeError("boom")

    main.redact_file(nc, make_file_info())

    nc.log.assert_called_once()
    nc.notifications.create.assert_called_once_with(
        "Could not redact notes.txt",
        "An unexpected error occurred. The administrator can find the details in the Nextcloud log.",
    )


def in_both_together(step):
    """Wrap the analysis ``step`` so that two runs are inside it together: each waits for the other, for up to 5 s."""
    barrier = threading.Barrier(2, timeout=5)
    return lambda *args, **kwargs: (barrier.wait(), step(*args, **kwargs))[1]


def hold_first_upload(nc: FolderNc) -> tuple[threading.Event, threading.Event]:
    """Make the first upload of ``nc`` wait until the second event is set; the first is set once it is waiting."""
    writing, release = threading.Event(), threading.Event()

    def before_upload(_path):
        if not writing.is_set():
            writing.set()
            assert release.wait(5)

    nc.before_upload = before_upload
    return writing, release


def run_while_one_writes(handler, nc: FolderNc, *file_infos: ActionFileInfo) -> list[str]:
    """Run ``handler`` on each of ``file_infos`` in a thread of its own, as requests that arrive together.

    The first upload waits half a second; the paths uploaded by then are returned.
    """
    writing, release = hold_first_upload(nc)
    threads = [threading.Thread(target=handler, args=(nc, file_info)) for file_info in file_infos]
    for thread in threads:
        thread.start()
    assert writing.wait(5)
    # Half a second for the other run to write in, were it not held back.
    time.sleep(0.5)
    uploaded_by_then = list(nc.uploads)
    release.set()
    for thread in threads:
        thread.join(10)
        assert not thread.is_alive()
    return uploaded_by_then


def test_pseudonymize_file_runs_on_one_stem_write_a_mapping_each(monkeypatch):
    def pseudonymize(text, **kwargs):
        original = "John" if "John" in text else "Jane"
        return text.replace(original, "<PERSON_1>"), {"<PERSON_1>": original}

    monkeypatch.setattr(batch, "pseudonymize_text", in_both_together(pseudonymize))
    nc = FolderNc({"/notes.txt": b"Hi John", "/notes.md": b"Hi Jane"})

    uploaded_while_one_wrote = run_while_one_writes(
        main.pseudonymize_file, nc, make_file_info(1, "notes.txt"), make_file_info(2, "notes.md")
    )

    mappings = {path: json.loads(content) for path, content in nc.store.items() if path.endswith(".mapping.json")}
    assert sorted(mappings) == [
        "/notes (pseudonymized).md.mapping.json",
        "/notes (pseudonymized).txt.mapping.json",
    ]
    assert sorted(map(json.dumps, mappings.values())) == ['{"<PERSON_1>": "Jane"}', '{"<PERSON_1>": "John"}']
    for subject, message in nc.sent:
        source, copy_name = subject.removeprefix("Pseudonymized copy of ").split(" saved as ")
        mapping_name = message.removeprefix("The original values are in ")
        mapping_name = mapping_name.removesuffix(". Do not share it with the copy.")
        assert mapping_name == copy_name + ".mapping.json"
        assert mappings["/" + mapping_name] == {"<PERSON_1>": "John" if source.endswith(".txt") else "Jane"}
    assert len(uploaded_while_one_wrote) == 1


def test_pseudonymize_file_runs_twice_on_one_file_write_a_pair_each(monkeypatch):
    def pseudonymize(text, **kwargs):
        return text.replace("John", "<PERSON_1>"), {}

    monkeypatch.setattr(batch, "pseudonymize_text", in_both_together(pseudonymize))
    nc = FolderNc({"/notes.txt": b"Hi John"})

    uploaded_while_one_wrote = run_while_one_writes(
        main.pseudonymize_file, nc, make_file_info(1, "notes.txt"), make_file_info(1, "notes.txt")
    )

    assert sorted(nc.store) == [
        "/notes (pseudonymized 2).txt",
        "/notes (pseudonymized 2).txt.mapping.json",
        "/notes (pseudonymized).txt",
        "/notes (pseudonymized).txt.mapping.json",
        "/notes.txt",
    ]
    assert len(uploaded_while_one_wrote) == 1


@pytest.mark.parametrize("handler", [main.redact_file, main.pseudonymize_file])
@pytest.mark.parametrize("outcome", ["saved", "missing", "not utf-8", "unexpected error"])
def test_process_files_goes_on_when_a_notification_fails(monkeypatch, caplog, handler, outcome):
    nc = make_nc()
    nc.notifications.create.side_effect = NextcloudException(412, "Missing capability")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", lambda text, **kwargs: text)
    monkeypatch.setattr(batch, "pseudonymize_text", lambda text, **kwargs: (text, {}))
    node = nc.files.by_id.return_value
    node.is_dir = outcome == "missing"
    node.name = "notes.txt"
    node.user_path = "/notes.txt"
    node.info.size = 10
    nc.files.download.return_value = b"\xff\xfe\x00" if outcome == "not utf-8" else b"Hi John"
    if outcome == "unexpected error":
        nc.files.by_id.side_effect = RuntimeError("boom")

    with caplog.at_level(logging.WARNING):
        main.process_files("admin", [make_file_info(1), make_file_info(2)], handler, "processed")

    assert nc.files.by_id.call_count == 2
    assert nc.notifications.create.call_count == 2
    assert "Could not notify" in caplog.text


def make_readable_nc(monkeypatch, folder=None) -> MagicMock:
    """Return a mocked ``NextcloudApp`` for a readable ``/notes.txt``; ``folder`` is as in ``make_nc``."""
    nc = make_nc(folder=folder)
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "notes.txt"
    node.user_path = "/notes.txt"
    node.info.size = 10
    nc.files.download.return_value = b"Hi John"
    monkeypatch.setattr(main, "redact_text", lambda text, **kwargs: text)
    monkeypatch.setattr(batch, "pseudonymize_text", lambda text, **kwargs: (text, {"<PERSON_1>": "John"}))
    return nc


def make_action_nc(monkeypatch, raising_in: str) -> MagicMock:
    """Return a mocked ``NextcloudApp`` for a readable ``/notes.txt`` whose step ``raising_in`` raises a decode error.

    ``raising_in`` is ``"analysis"``, ``"upload of the copy"`` or ``"upload of the mapping"``.
    """
    nc = make_nc()
    node = nc.files.by_id.return_value
    node.is_dir = False
    node.name = "notes.txt"
    node.user_path = "/notes.txt"
    node.info.size = 10
    nc.files.download.return_value = b"Hi John"
    decode_error = UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    if raising_in == "analysis":
        monkeypatch.setattr(main, "redact_text", MagicMock(side_effect=decode_error))
        monkeypatch.setattr(batch, "pseudonymize_text", MagicMock(side_effect=decode_error))
    else:
        monkeypatch.setattr(main, "redact_text", lambda text, **kwargs: text)
        monkeypatch.setattr(batch, "pseudonymize_text", lambda text, **kwargs: (text, {"<PERSON_1>": "John"}))
        nc.files.upload.side_effect = decode_error if raising_in == "upload of the copy" else [None, decode_error]
    return nc


@pytest.mark.parametrize(
    ("handler", "raising_in", "subject"),
    [
        (main.redact_file, "analysis", "Could not redact notes.txt"),
        (main.redact_file, "upload of the copy", "Could not redact notes.txt"),
        (main.pseudonymize_file, "analysis", "Could not pseudonymize notes.txt"),
        (main.pseudonymize_file, "upload of the copy", "Could not pseudonymize notes.txt"),
        (main.pseudonymize_file, "upload of the mapping", "Could not pseudonymize notes.txt"),
    ],
)
def test_files_action_reports_a_decode_error_after_the_decoding_as_a_failure(monkeypatch, handler, raising_in, subject):
    nc = make_action_nc(monkeypatch, raising_in)

    handler(nc, make_file_info())

    nc.log.assert_called_once()
    nc.notifications.create.assert_called_once_with(
        subject, "An unexpected error occurred. The administrator can find the details in the Nextcloud log."
    )


@pytest.mark.parametrize(
    ("handler", "verb", "subject", "done"),
    [
        (main.redact_file, "redacting", "Could not redact notes.txt", "redacted"),
        (main.pseudonymize_file, "pseudonymizing", "Could not pseudonymize notes.txt", "pseudonymized"),
    ],
)
@pytest.mark.parametrize(
    ("folder", "logged_before_the_warning"),
    [
        pytest.param(SimpleNamespace(is_creatable=False), [], id="folder allows no copy"),
        pytest.param(
            NextcloudException(404, "Not Found"),
            [(logging.DEBUG, "The folder of /notes.txt cannot be read: [404] Not Found")],
            id="folder cannot be read",
        ),
    ],
)
def test_file_action_asks_the_folder_before_it_reads_the_file(
    monkeypatch, caplog, handler, verb, subject, done, folder, logged_before_the_warning
):
    """Where no copy can be written next to the file, nothing is read or written and the user learns why."""
    nc = make_readable_nc(monkeypatch, folder)
    sentence = f"No file can be created in this folder, so no {done} copy can be written."

    with caplog.at_level(logging.DEBUG, logger="main"):
        handler(nc, make_file_info())

    nc.files.download.assert_not_called()
    nc.files.upload.assert_not_called()
    nc.notifications.create.assert_called_once_with(subject, sentence)
    assert [(r.levelno, r.getMessage()) for r in caplog.records if r.name == "main"] == [
        *logged_before_the_warning,
        (logging.WARNING, f"Not {verb} /notes.txt: no file can be created in this folder"),
    ]


def test_file_action_does_not_blame_the_folder_for_a_lookup_that_fails(monkeypatch):
    """The lookup of the folder failing with another status than 404 is raised: the action ends as any failure does."""
    nc = make_readable_nc(monkeypatch, NextcloudException(503, "Server error"))

    main.pseudonymize_file(nc, make_file_info())

    nc.files.download.assert_not_called()
    nc.notifications.create.assert_called_once_with(
        "Could not pseudonymize notes.txt", "Nextcloud could not be reached or is busy. Try again later."
    )
    nc.log.assert_called_once_with(LogLvl.ERROR, "Failed to pseudonymize file 42: [503] Server error")


@pytest.mark.parametrize(
    ("handler", "written", "announced"),
    [
        (main.redact_file, ["/notes (redacted).txt"], "Redacted copy of notes.txt saved as notes (redacted).txt"),
        (
            main.pseudonymize_file,
            ["/notes (pseudonymized).txt", "/notes (pseudonymized).txt.mapping.json"],
            "Pseudonymized copy of notes.txt saved as notes (pseudonymized).txt",
        ),
    ],
)
def test_file_action_writes_the_copy_where_the_folder_allows_one(monkeypatch, handler, written, announced):
    nc = make_readable_nc(monkeypatch)

    handler(nc, make_file_info())

    assert [call.args[0] for call in nc.files.upload.call_args_list] == written
    assert [call.args[0] for call in nc.notifications.create.call_args_list] == [announced]


def make_node_info(path: str) -> ActionFileInfo:
    """An ``ActionFileInfo`` for the node at ``path``; ``path`` ends in a slash for a folder."""
    directory, _, name = path.rstrip("/").rpartition("/")
    return make_file_info(name=name, directory=directory or "/", file_type="dir" if path.endswith("/") else "file")


def make_selection_nc(folders: dict[str, bool | Exception]) -> MagicMock:
    """A mocked ``NextcloudApp`` whose ``by_path`` answers each folder of ``folders``: its value, or 404."""
    nc = MagicMock()

    def by_path(path):
        if path not in folders:
            raise NextcloudException(404, "Not Found")
        if isinstance(folders[path], Exception):
            raise folders[path]
        return SimpleNamespace(is_creatable=folders[path])

    nc.files.by_path.side_effect = by_path
    return nc


@pytest.mark.parametrize(
    ("selection", "folders", "no_copy", "asked"),
    [
        (["/ro/a.txt", "/ro/b.txt", "/share/"], {"/ro": False, "/share": False}, True, ["/ro", "/share"]),
        (["/notes.txt"], {"/": False}, True, ["/"]),  # the root is asked as "/", where a handler asks for ""
        (["/ro/a.txt", "/own/b.txt"], {"/ro": False, "/own": True}, False, ["/ro", "/own"]),
        (["/ro/a.txt"], {"/ro": NextcloudException(503, "Server error")}, False, ["/ro"]),
        (["/ro/a.txt"], {"/ro": RuntimeError("boom")}, False, ["/ro"]),  # so is a failure of the check itself
        ([], {}, False, []),
    ],
)
def test_no_copy_is_possible_asks_each_folder_once_as_the_user(monkeypatch, selection, folders, no_copy, asked):
    """A file needs its folder and a folder is asked itself, each once; a lookup that fails is no refusal."""
    nc = make_selection_nc(folders)
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)

    assert main.no_copy_is_possible("alice", [make_node_info(path) for path in selection]) is no_copy

    assert [call.args[0] for call in nc.files.by_path.call_args_list] == asked
    if asked:
        nc.set_user.assert_called_once_with("alice")


def make_route_nc(user: str) -> SimpleNamespace:
    """A stand-in for the ``AsyncNextcloudApp`` of a route: its ``user`` is awaited and answers ``user``."""
    async def current_user():
        return user

    return SimpleNamespace(user=current_user())


@pytest.mark.parametrize(
    ("action", "queued"),
    [(main.redact_file_action, main.redact_files), (main.pseudonymize_file_action, main.pseudonymize_files)],
)
@pytest.mark.parametrize(("creatable", "status"), [(False, 403), (True, 200)])
def test_files_action_answers_403_when_no_copy_is_possible(monkeypatch, action, queued, creatable, status):
    """The work is queued whatever the check answers: the handlers tell the user what was refused."""
    monkeypatch.setattr(main, "NextcloudApp", lambda: make_selection_nc({"/ro": creatable}))
    background_tasks = BackgroundTasks()
    files = ActionFileInfoEx(files=[make_node_info("/ro/notes.txt")])

    response = asyncio.run(action(files, make_route_nc("alice"), background_tasks))

    assert response.status_code == status
    assert [(task.func, task.args) for task in background_tasks.tasks] == [(queued, ("alice", files.files))]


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
        ("redact_pii_folder", "Redact all text files", "/redact_file", "unix-directory", 31),
        ("pseudonymize_pii_file", "Pseudonymize text", "/pseudonymize_file", "text/", 32),
        ("pseudonymize_pii_folder", "Pseudonymize all text files", "/pseudonymize_file", "unix-directory", 32),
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
        "redact_pii_folder",
        "pseudonymize_pii_file",
        "pseudonymize_pii_folder",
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
    seen = []

    def handler(task_input, on_progress, settings):
        seen.append(settings)
        on_progress(50.0)
        on_progress(100.0)
        return {"output": task_input["input"].upper()}

    monkeypatch.setitem(main.TASK_HANDLERS, "text_anonymizer:redact_pii", handler)
    nc = make_async_nc()
    nc.appconfig_ex.get_values = AsyncMock(return_value=[SimpleNamespace(key=ENV_SCORE_THRESHOLD, value="0.7")])
    task = {"id": 7, "type": "text_anonymizer:redact_pii", "input": {"input": "hello"}}

    asyncio.run(main.process_task(nc, task))

    assert [call.args for call in nc.providers.task_processing.set_progress.await_args_list] == [(7, 50.0), (7, 100.0)]
    nc.providers.task_processing.report_result.assert_awaited_once_with(7, {"output": "HELLO"})
    # the handler runs with the settings resolved for the task: the admin values over the environment
    assert [resolved.score_threshold for resolved in seen] == [0.7]


def test_process_task_reports_error(monkeypatch):
    def handler(text, on_progress, settings):
        raise ValueError("bad input")

    monkeypatch.setitem(main.TASK_HANDLERS, "text_anonymizer:detect_pii", handler)
    nc = make_async_nc()
    task = {"id": 7, "type": "text_anonymizer:detect_pii", "input": {"input": "hello"}}

    asyncio.run(main.process_task(nc, task))

    nc.log.assert_awaited_once()
    nc.providers.task_processing.report_result.assert_awaited_once_with(
        7, error_message="bad input", user_facing_error_message="The text could not be processed."
    )


def test_process_tasks_fetches_nothing_while_the_model_downloads(monkeypatch, events):
    """A task scheduled during the download of the model waits for its end, not for the spaCy fallback."""
    nc = MagicMock()
    nc.providers.task_processing.next_task = AsyncMock(return_value=None)
    monkeypatch.setattr(main, "AsyncNextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "POLL_INTERVAL", 0.01)
    main.APP_ENABLED.set()
    main.MODEL_SETTLED.clear()

    async def run():
        worker = asyncio.create_task(main.process_tasks())
        await asyncio.sleep(0.1)
        assert nc.providers.task_processing.next_task.await_count == 0
        main.MODEL_SETTLED.set()
        await asyncio.sleep(0.1)
        main.SHUTDOWN.set()
        main.TRIGGER.set()
        await worker

    asyncio.run(asyncio.wait_for(run(), 5))
    assert nc.providers.task_processing.next_task.await_count >= 1


def test_files_actions_wait_while_the_model_downloads(monkeypatch):
    """A Files action asked during the download of the model runs once it is over."""
    monkeypatch.setattr(main, "NextcloudApp", MagicMock)
    handled = []
    main.MODEL_SETTLED.clear()
    action = threading.Thread(
        target=main.process_files,
        args=("admin", [make_file_info(1)], lambda nc, info: handled.append(info.fileId), "redacted"),
    )
    action.start()
    action.join(0.2)
    assert handled == []

    main.MODEL_SETTLED.set()
    action.join(5)

    assert handled == [1]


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
