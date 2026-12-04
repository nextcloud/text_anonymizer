# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for folder-level batch redaction and its guards."""

import dataclasses
import datetime
import json
import logging
import posixpath
import re
from pathlib import Path

import pytest
from nc_py_api import NextcloudException
from nc_py_api.files import ActionFileInfo, FsNode
import batch
import main
from batch import (
    DEFAULT_MAX_FILE_BYTES,
    MAX_FILE_BYTES_ENV,
    collect_text_files,
    is_text_mime,
    max_file_bytes,
    redact_folder,
)
NO_LIMIT = 10**9


def fake_redact(text: str) -> str:
    return f"<redacted {len(text)} chars>"


def _parent_path(user_path: str) -> str:
    parent = posixpath.dirname(user_path.rstrip("/"))
    return f"{parent}/" if parent else ""


class FakeFiles:
    """In-memory ``nc.files`` double keyed by user path."""

    #: Nodes default to ADDED_AT while uploads are stamped UPLOADED_AT, so a redacted copy is
    #: newer than its original like on a real storage.
    ADDED_AT = datetime.datetime(2026, 1, 1, 12, 0, 0)
    UPLOADED_AT = datetime.datetime(2026, 1, 1, 13, 0, 0)

    def __init__(self):
        self.nodes: dict[str, FsNode] = {}
        self.contents: dict[str, bytes] = {}
        self.uploads: dict[str, bytes] = {}
        self.downloads: list[str] = []
        self._next_id = 1000
        self._next_etag = 0

    def add_dir(self, user_path: str) -> FsNode:
        dir_path = user_path.rstrip("/") + "/"
        node = FsNode(
            f"files/admin/{dir_path}",
            fileid=self._next_id,
            file_id=self._full_id(self._next_id),
            mimetype="httpd/unix-directory",
        )
        self._next_id += 1
        self.nodes[dir_path] = node
        return node

    def _full_id(self, file_id: int) -> str:
        """The full file id (``oc:id``) of a file: its id and the id of the storage, as a server gives it."""
        return f"{file_id:08d}ocinstance"

    def add_file(self, user_path: str, content: bytes, mimetype: str, last_modified=None, etag=None) -> FsNode:
        """Add a file, or write into one that exists: a new etag either way; a file that exists keeps its file ids."""
        self._next_etag += 1
        existing = self.nodes.get(user_path)
        node = FsNode(
            f"files/admin/{user_path}",
            fileid=existing.info.fileid if existing else self._next_id,
            file_id=existing.file_id if existing else self._full_id(self._next_id),
            mimetype=mimetype,
            size=len(content),
            content_length=len(content),
            last_modified=last_modified or self.ADDED_AT,
            etag=etag or f'"e{self._next_etag}"',
        )
        if existing is None:
            self._next_id += 1
        self.nodes[user_path] = node
        self.contents[user_path] = content
        return node

    def listdir(self, path: FsNode | str) -> list[FsNode]:
        # As in nc_py_api, a folder is given as a node or as a user path; ``""`` is the root.
        parent = (path.user_path if isinstance(path, FsNode) else path).strip("/")
        folder = f"{parent}/" if parent else ""
        return [node for user_path, node in self.nodes.items() if _parent_path(user_path) == folder]

    def by_id(self, file_id) -> FsNode | None:
        for node in self.nodes.values():
            if str(node.info.fileid) == str(file_id):
                return node
        return None

    def by_path(self, user_path: str) -> FsNode:
        if user_path not in self.nodes:
            raise NextcloudException(404, "Not Found")
        return self.nodes[user_path]

    def download(self, node: FsNode) -> bytes:
        self.downloads.append(node.user_path)
        return self.contents[node.user_path]

    def upload(self, path: str, content) -> FsNode:
        data = content.encode() if isinstance(content, str) else content
        self.uploads[path] = data
        # Each upload is a minute later than the previous one, as on a real storage.
        uploaded_at = self.UPLOADED_AT + datetime.timedelta(minutes=len(self.uploads) - 1)
        return self.add_file(path, data, "text/plain", last_modified=uploaded_at)


@dataclasses.dataclass
class FakeRecord:
    """What ``get_values`` returns for a found key, with the two attributes the app reads."""
    key: str
    value: str


class FakeAppConfig:
    """In-memory ``nc.appconfig_ex`` double: the key/value store of the ExApp in Nextcloud's database."""

    def __init__(self):
        self.values: dict[str, str] = {}
        #: Every call, as ``(method, what)``; a test counts the requests with it.
        self.calls: list[tuple[str, object]] = []
        #: Keys whose reading fails, as it does when Nextcloud cannot be reached.
        self.unreadable: set[str] = set()

    def get_value(self, key: str, default=None):
        self.calls.append(("get_values", [key]))
        if key in self.unreadable:
            raise NextcloudException(503, "Server error")
        return self.values.get(key, default)

    def get_values(self, keys: list[str]):
        self.calls.append(("get_values", list(keys)))
        if any(key in self.unreadable for key in keys):
            raise NextcloudException(503, "Server error")
        return [FakeRecord(key, self.values[key]) for key in keys if key in self.values]

    def set_value(self, key: str, value: str, sensitive=None) -> None:
        self.calls.append(("set_value", key))
        self.values[key] = value


class FakeNotifications:
    def __init__(self):
        self.created: list[tuple[str, str]] = []

    def create(self, subject: str, message: str = "", **_kwargs) -> str:
        self.created.append((subject, message))
        return str(len(self.created))


class FakeDropdownMenu:
    def __init__(self):
        self.registered: dict[str, dict] = {}

    def register_ex(self, name: str, display_name: str, callback_url: str, **kwargs) -> None:
        self.registered[name] = {"display_name": display_name, "callback_url": callback_url, **kwargs}

    def unregister(self, name: str, not_fail: bool = True) -> None:
        self.registered.pop(name, None)


class FakeTaskProcessing:
    def register(self, provider, task_type) -> None:
        pass

    def unregister(self, provider_id: str) -> None:
        pass


class FakeSettingsUI:
    def __init__(self):
        self.forms: list[object] = []

    def register_form(self, form) -> None:
        self.forms.append(form)


class FakeUI:
    def __init__(self):
        self.files_dropdown_menu = FakeDropdownMenu()
        self.settings = FakeSettingsUI()


class FakeProviders:
    def __init__(self):
        self.task_processing = FakeTaskProcessing()


class FakeNc:
    """Minimal ``NextcloudApp`` double covering the APIs used by the Files actions."""

    def __init__(self):
        self.files = FakeFiles()
        self.notifications = FakeNotifications()
        self.ui = FakeUI()
        self.providers = FakeProviders()
        self.appconfig_ex = FakeAppConfig()
        self.logs: list[tuple[int, str]] = []
        self.user_id = ""
        #: The capabilities Nextcloud answers a logged-in user, as the app's session fetches them on ``set_user``.
        self.capabilities = {"app_api": {"loglevel": 2}}

    def set_user(self, user_id: str) -> None:
        self.user_id = user_id

    def log(self, level, message: str) -> None:
        self.logs.append((level, message))


def build_folder_tree(files: list[tuple]) -> tuple[FakeNc, FsNode]:
    """Nodes from ``(path, content, mimetype[, last_modified])`` under ``docs``, which has the subfolder ``sub``."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_dir("docs/sub")
    for user_path, content, mimetype, *last_modified in files:
        nc.files.add_file(user_path, content, mimetype, *last_modified)
    return nc, docs


def action_info(node: FsNode, file_type: str) -> ActionFileInfo:
    return ActionFileInfo(
        fileId=node.info.fileid,
        name=node.name,
        directory=posixpath.dirname(node.user_path.rstrip("/")),
        etag="etag",
        mime=node.info.mimetype,
        fileType=file_type,
        size=node.info.size,
        favorite="false",
        permissions=31,
        mtime=0,
        userId="admin",
    )


def test_folder_action_registered_for_directories_only():
    nc = FakeNc()
    assert main.enabled_handler(True, nc) == ""
    registered = nc.ui.files_dropdown_menu.registered
    assert main.REDACT_FOLDER_ACTION_NAME in registered
    folder_action = registered[main.REDACT_FOLDER_ACTION_NAME]
    assert folder_action["display_name"] == "Redact all text files"
    assert folder_action["mime"] == main.REDACT_FOLDER_ACTION_MIME
    # AppAPI enables an action when the node MIME contains the configured string.
    assert main.REDACT_FOLDER_ACTION_MIME in "httpd/unix-directory"
    assert main.REDACT_FOLDER_ACTION_MIME not in "text/plain"
    assert main.REDACT_FOLDER_ACTION_MIME not in "application/pdf"
    # The single-file action stays on text files only.
    assert main.TEXT_FILE_ACTION_MIME in "text/plain"
    assert main.TEXT_FILE_ACTION_MIME not in "httpd/unix-directory"
    main.enabled_handler(False, nc)
    assert main.REDACT_FOLDER_ACTION_NAME not in nc.ui.files_dropdown_menu.registered
    assert main.REDACT_FILE_ACTION_NAME not in nc.ui.files_dropdown_menu.registered


def test_folder_batch_redacts_each_text_file_with_copy_naming():
    nc, docs = build_folder_tree(
        [
            ("docs/alpha.txt", b"hello", "text/plain"),
            ("docs/notes.md", b"world", "text/markdown"),
            ("docs/sub/deep.txt", b"down", "text/plain"),
            ("docs/data.json", b"[]", "application/json"),
        ]
    )
    progress: list[tuple[int, int, str]] = []
    report = redact_folder(
        nc,
        docs,
        redact=fake_redact,
        on_progress=lambda i, total, name: progress.append((i, total, name)),
        max_bytes=NO_LIMIT,
    )
    assert [result.node.name for result in report.redacted] == [
        "alpha.txt",
        "data.json",
        "notes.md",
        "deep.txt",
    ]
    assert nc.files.uploads["docs/alpha (redacted).txt"] == fake_redact("hello").encode()
    assert "docs/notes (redacted).md" in nc.files.uploads
    assert "docs/data (redacted).json" in nc.files.uploads
    # Copies land next to their original, also inside subfolders.
    assert "docs/sub/deep (redacted).txt" in nc.files.uploads
    assert len(nc.files.uploads) == 4
    # Progress is reported per file as "N of M" with the filename.
    assert progress == [
        (1, 4, "alpha.txt"),
        (2, 4, "data.json"),
        (3, 4, "notes.md"),
        (4, 4, "deep.txt"),
    ]


def test_folder_batch_numbers_copies_when_one_exists():
    nc, docs = build_folder_tree(
        [
            ("docs/notes.txt", b"new", "text/plain"),
            ("docs/notes (redacted).txt", b"old copy", "text/plain"),
        ]
    )
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert "docs/notes (redacted 2).txt" in nc.files.uploads
    assert list(nc.files.uploads) == ["docs/notes (redacted 2).txt"]
    # The old copy is older than its original and is still left alone.
    assert [result.node.name for result in report.skipped] == ["notes (redacted).txt"]


def test_partial_failure_names_failed_file_and_keeps_other_copies():
    nc, docs = build_folder_tree(
        [
            ("docs/01-good.txt", b"one", "text/plain"),
            ("docs/02-bad.txt", b"\xff\xfe\x00 not utf-8", "text/plain"),
            ("docs/03-good.txt", b"three", "text/plain"),
        ]
    )
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.node.name for result in report.redacted] == ["01-good.txt", "03-good.txt"]
    assert [result.node.name for result in report.failed] == ["02-bad.txt"]
    assert "UTF-8" in report.failed[0].detail
    # Files before and after the failure still get their redacted copies.
    assert "docs/01-good (redacted).txt" in nc.files.uploads
    assert "docs/03-good (redacted).txt" in nc.files.uploads
    assert len(nc.files.uploads) == 2


def test_batch_summary_notification_counts_and_no_file_names():
    """The notification counts; it does not list files, as a long list would grow with every skipped file."""
    nc, docs = build_folder_tree(
        [
            ("docs/01-good.txt", b"one", "text/plain"),
            ("docs/02-bad.txt", b"\xff not utf-8", "text/plain"),
            ("docs/03-huge.txt", b"x" * 100, "text/plain"),
        ]
    )
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=50)
    main.notify_batch_summary(nc, report)
    assert len(nc.notifications.created) == 1
    subject, message = nc.notifications.created[0]
    assert subject == "Redacted text files in docs"
    assert message == "2 files processed, 1 redacted, 1 failed, 1 skipped."


def test_folder_batch_logs_each_oversize_file(caplog):
    """The notification no longer names the skipped files, so the log names each one with its reason."""
    nc, docs = build_folder_tree(
        [
            ("docs/small.txt", b"ok", "text/plain"),
            ("docs/huge.txt", b"x" * 100, "text/plain"),
        ]
    )
    with caplog.at_level(logging.WARNING, logger="batch"):
        redact_folder(nc, docs, redact=fake_redact, max_bytes=50)
    assert "Skipped docs/huge.txt: larger than 50 bytes" in caplog.text
    assert "docs/small.txt" not in caplog.text


def test_size_guard_skips_oversize_file_with_warning():
    nc, docs = build_folder_tree(
        [
            ("docs/small.txt", b"ok", "text/plain"),
            ("docs/huge.txt", b"x" * 100, "text/plain"),
        ]
    )
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=50)
    assert [result.node.name for result in report.skipped] == ["huge.txt"]
    assert "larger than" in report.skipped[0].detail
    assert [result.node.name for result in report.redacted] == ["small.txt"]
    # The oversize file is never downloaded.
    assert nc.files.downloads == ["docs/small.txt"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, DEFAULT_MAX_FILE_BYTES),
        ("", DEFAULT_MAX_FILE_BYTES),
        (" ", DEFAULT_MAX_FILE_BYTES),
        ("0", DEFAULT_MAX_FILE_BYTES),
        ("-5", DEFAULT_MAX_FILE_BYTES),
        ("not-a-number", DEFAULT_MAX_FILE_BYTES),
        (" 2048 ", 2048),
        ("+2048", 2048),
        ("2048.5", DEFAULT_MAX_FILE_BYTES),
        ("0x1000", DEFAULT_MAX_FILE_BYTES),
    ],
)
def test_max_file_bytes_reads_the_variable_as_an_integer(monkeypatch, raw, expected):
    """Surrounding spaces and a sign are read as int() reads them; a fraction or a hexadecimal value is not a size.

    An unset or invalid variable gives the default.
    """
    if raw is None:
        monkeypatch.delenv("TEXT_ANONYMIZER_MAX_FILE_BYTES", raising=False)
    else:
        monkeypatch.setenv("TEXT_ANONYMIZER_MAX_FILE_BYTES", raw)
    assert max_file_bytes() == expected


def test_an_invalid_size_limit_is_warned_about_once(monkeypatch, caplog):
    """The setting is read once per process: the warning comes with the first action that needs it, not with each."""
    monkeypatch.setenv(MAX_FILE_BYTES_ENV, "not-a-number")
    with caplog.at_level(logging.WARNING, logger="batch"):
        limits = [max_file_bytes() for _ in range(3)]
    assert limits == [DEFAULT_MAX_FILE_BYTES] * 3 == [10 * 1024 * 1024] * 3
    assert len(caplog.records) == 1


def test_setting_description_names_the_default_of_the_code():
    """The description the admin reads names the default the code falls back to, in bytes and in MiB."""
    info_xml = (Path(__file__).resolve().parents[1] / "appinfo" / "info.xml").read_text(encoding="utf-8")
    description = re.search(rf"<name>{MAX_FILE_BYTES_ENV}</name>.*?<description>(.*?)</description>", info_xml, re.DOTALL)
    assert description is not None, "the setting is not declared in appinfo/info.xml"
    assert f"Default: {DEFAULT_MAX_FILE_BYTES} ({DEFAULT_MAX_FILE_BYTES // (1024 * 1024)} MiB)" in description.group(1)


def test_folder_batch_ignores_binary_files():
    nc, docs = build_folder_tree(
        [
            ("docs/readme.txt", b"text", "text/plain"),
            ("docs/photo.png", b"\x89PNG", "image/png"),
            ("docs/report.pdf", b"%PDF", "application/pdf"),
            ("docs/backup.bin", b"\x00\x01", "application/octet-stream"),
            ("docs/sub/image.jpeg", b"\xff\xd8", "image/jpeg"),
        ]
    )
    files, oversize = collect_text_files(nc, docs, NO_LIMIT)
    assert [node.user_path for node in files] == ["docs/readme.txt"]
    assert oversize == []
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert report.processed_count == 1
    assert nc.files.downloads == ["docs/readme.txt"]
    assert list(nc.files.uploads) == ["docs/readme (redacted).txt"]


@pytest.mark.parametrize(
    ("user_path", "expected"),
    [
        ("docs/notes.txt", "docs/notes (redacted).txt"),
        ("docs/notes", "docs/notes (redacted)"),
        ("docs/archive.tar.gz", "docs/archive.tar (redacted).gz"),
        ("docs/notes (redacted).txt", "docs/notes (redacted).txt"),
        ("docs/notes (redacted 2).txt", "docs/notes (redacted).txt"),
    ],
)
def test_canonical_redacted_copy_path_names_the_first_candidate(user_path, expected):
    assert batch.canonical_redacted_copy_path(user_path) == expected


@pytest.mark.parametrize(
    ("existing", "expected"),
    [
        ([], "docs/notes (redacted).txt"),
        (["docs/notes (redacted).txt"], "docs/notes (redacted 2).txt"),
        (["docs/notes (redacted).txt", "docs/notes (redacted 2).txt"], "docs/notes (redacted 3).txt"),
        (["docs/notes (redacted 2).txt"], "docs/notes (redacted).txt"),
        (["docs/notes (redacted).txt", "docs/notes (redacted 3).txt"], "docs/notes (redacted 2).txt"),
    ],
)
def test_redacted_copy_path_takes_the_first_free_number(existing, expected):
    """The copies of an original that was redacted again are numbered from the first free candidate."""
    nc = FakeNc()
    for path in existing:
        nc.files.add_file(path, b"copy", "text/plain")
    assert batch.redacted_copy_path(nc, "docs/notes.txt") == expected


def test_path_exists():
    nc = FakeNc()
    nc.files.add_file("/a.txt", b"a", "text/plain")
    assert batch.path_exists(nc, "/a.txt")
    assert not batch.path_exists(nc, "/b.txt")


def test_path_exists_reraises_other_errors():
    nc = FakeNc()

    def failing_by_path(user_path):
        raise NextcloudException(500, "Server Error")

    nc.files.by_path = failing_by_path
    with pytest.raises(NextcloudException):
        batch.path_exists(nc, "/a.txt")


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
    nc = FakeNc()
    for path in existing:
        nc.files.add_file(path, b"copy", "text/plain")
    assert batch.redacted_copy_path(nc, user_path) == expected


@pytest.mark.parametrize(
    "mimetype",
    ["text/plain", "text/csv", "text/markdown", "TEXT/PLAIN", "application/json", "application/xml",
     "application/yaml", "application/toml", "application/rss+xml", "application/geo+json"],
)
def test_is_text_mime_accepts_text_like(mimetype):
    assert is_text_mime(mimetype)


@pytest.mark.parametrize(
    "mimetype",
    ["", "image/png", "image/jpeg", "application/pdf", "application/octet-stream",
     "application/vnd.oasis.opendocument.text", "httpd/unix-directory", "image/svg+xml"],
)
def test_is_text_mime_rejects_binary(mimetype):
    assert not is_text_mime(mimetype)


def test_folder_batch_leaves_svg_images_alone():
    nc, docs = build_folder_tree(
        [
            ("docs/readme.txt", b"text", "text/plain"),
            ("docs/logo.svg", b'<svg xmlns="http://www.w3.org/2000/svg"/>', "image/svg+xml"),
        ]
    )
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.node.name for result in report.redacted] == ["readme.txt"]
    assert report.skipped == [] and report.failed == []
    assert nc.files.downloads == ["docs/readme.txt"]
    assert list(nc.files.uploads) == ["docs/readme (redacted).txt"]


def test_folder_action_dispatches_directories_to_batch(monkeypatch):
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"hi", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(batch, "redact_text", fake_redact)
    main.process_files("admin", [action_info(docs, "dir")], main.redact_file_or_folder)
    assert "docs/a (redacted).txt" in nc.files.uploads
    # Only the single summary notification is sent for a folder.
    assert [subject for subject, _ in nc.notifications.created] == ["Redacted text files in docs"]


def test_folder_action_reports_folder_without_text_files(monkeypatch):
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/photo.png", b"\x89PNG", "image/png")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    main.process_files("admin", [action_info(docs, "dir")], main.redact_file_or_folder)
    assert nc.notifications.created == [("No text files in docs", "No redactable text files were found in docs.")]


def test_folder_action_missing_folder_notifies(monkeypatch):
    nc = FakeNc()
    ghost = FsNode("files/admin/ghost/", fileid=4242, mimetype="httpd/unix-directory")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    main.process_files("admin", [action_info(ghost, "dir")], main.redact_file_or_folder)
    assert nc.notifications.created == [
        ("Could not redact text files in ghost", "The folder could not be found.")
    ]

def test_single_file_action_still_notifies_per_file(monkeypatch):
    nc = FakeNc()
    node = nc.files.add_file("notes.txt", b"call John at 555-0100", "text/plain")
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_file(nc, action_info(node, "file"))
    assert nc.files.uploads["notes (redacted).txt"] == fake_redact("call John at 555-0100").encode()
    assert nc.notifications.created == [("Redacted copy of notes.txt saved as notes (redacted).txt", "")]


def test_single_file_action_skips_oversize_file(monkeypatch):
    nc = FakeNc()
    node = nc.files.add_file("big.txt", b"x" * 100, "text/plain")
    monkeypatch.setenv("TEXT_ANONYMIZER_MAX_FILE_BYTES", "50")
    main.redact_file(nc, action_info(node, "file"))
    assert nc.files.uploads == {}
    assert nc.files.downloads == []
    assert nc.notifications.created == [
        ("Could not redact big.txt", "The file is larger than 50 bytes and was skipped.")
    ]


def test_the_file_action_too_skips_a_file_that_grew_past_the_limit_since_it_was_found(monkeypatch):
    """The action found the file under the limit; the listing under the lock sees it over: nothing is read."""
    nc = FakeNc()
    node = nc.files.add_file("grows.txt", b"five!", "text/plain")
    monkeypatch.setenv(MAX_FILE_BYTES_ENV, "10")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    listing = nc.files.listdir

    def listdir_then_the_file_grows(path):
        nc.files.add_file("grows.txt", b"five!" + b"x" * 6, "text/plain")
        return listing(path)

    nc.files.listdir = listdir_then_the_file_grows
    main.redact_file(nc, action_info(node, "file"))
    assert nc.files.downloads == [] and nc.files.uploads == {}
    assert nc.notifications.created == [
        ("Could not redact grows.txt", "The file is larger than 10 bytes and was skipped.")
    ]


def test_redact_file_runs_twice_on_one_file_writes_one_copy_and_tells_the_second_action(monkeypatch):
    monkeypatch.setattr(main, "redact_text", fake_redact)
    nc = FakeNc()
    node = nc.files.add_file("notes.txt", b"Hi John", "text/plain")
    file_info = action_info(node, "file")

    main.redact_file(nc, file_info)
    main.redact_file(nc, file_info)

    assert sorted(nc.files.uploads) == ["notes (redacted).txt"]
    assert nc.notifications.created == [
        ("Redacted copy of notes.txt saved as notes (redacted).txt", ""),
        ("A redacted copy of notes.txt is already up to date", ""),
    ]


def test_files_action_accepts_the_folder_file_type(monkeypatch):
    """AppAPI's current files plugin reports directories as "folder"; it must reach the batch."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"hi", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(batch, "redact_text", fake_redact)
    main.process_files("admin", [action_info(docs, "folder")], main.redact_file_or_folder)
    assert "docs/a (redacted).txt" in nc.files.uploads


def test_edited_original_gets_a_new_copy_and_the_old_one_stays(monkeypatch):
    """A file edited after its first redaction gets a second copy; the first one is not touched."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"one", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(batch, "redact_text", fake_redact)
    main.process_files("admin", [action_info(docs, "dir")], main.redact_file_or_folder)
    edited_at = FakeFiles.UPLOADED_AT + datetime.timedelta(minutes=1)
    nc.files.add_file("docs/a.txt", b"one edited", "text/plain", last_modified=edited_at)
    main.process_files("admin", [action_info(docs, "dir")], main.redact_file_or_folder)
    assert sorted(nc.files.uploads) == ["docs/a (redacted 2).txt", "docs/a (redacted).txt"]


def remember(nc: FakeNc, original: FsNode, *copies: FsNode) -> None:
    """Remember ``copies`` as made from the content ``original`` has now, as the app does when it writes them."""
    record = None
    for copy in copies:
        batch.remember_copy(nc, original, copy, record)
        record = batch.copy_records(nc, [original])[original.info.fileid]


def _copies_tree():
    """A file with two redacted copies: the first of an older content, the second of the content it has now."""
    stale_at = FakeFiles.UPLOADED_AT
    edited_at = stale_at + datetime.timedelta(minutes=1)
    current_at = stale_at + datetime.timedelta(minutes=2)
    nc, docs = build_folder_tree(
        [
            ("docs/a.txt", b"edited", "text/plain", edited_at),
            ("docs/a (redacted).txt", b"stale copy", "text/plain", stale_at),
            ("docs/a (redacted 2).txt", b"current copy", "text/plain", current_at),
        ]
    )
    remember(nc, nc.files.nodes["docs/a.txt"], nc.files.nodes["docs/a (redacted 2).txt"])
    return nc, docs


def edit(nc: FakeNc, user_path: str, content: bytes, last_modified=None) -> FsNode:
    """The file at ``user_path`` is written: a new etag and the same file id, as every write does.

    See ``FakeFiles.add_file``: a double keeps the file ids of a file it is written into.
    """
    return nc.files.add_file(user_path, content, "text/plain", last_modified)


def _never_called(text: str) -> str:
    pytest.fail(f"redact was called with {len(text)} characters")


def test_redacted_copies_are_skipped_whatever_their_age():
    """A redacted copy is never redacted again; the stale one and the current one are told apart in the report."""
    nc, docs = _copies_tree()
    report = redact_folder(nc, docs, redact=_never_called, max_bytes=NO_LIMIT)
    skipped = {result.node.name: result.detail for result in report.skipped}
    assert skipped == {
        "a (redacted 2).txt": "a redacted copy is never redacted again",
        "a (redacted).txt": "a redacted copy is never redacted again",
        "a.txt": "a redacted copy is already up to date",
    }
    assert nc.files.downloads == []
    assert nc.files.uploads == {}


def test_a_file_named_like_a_copy_is_skipped_even_without_an_original():
    """A file called "report (redacted).txt" from the start is taken for what its name says."""
    nc, docs = build_folder_tree([("docs/report (redacted).txt", b"named like a copy", "text/plain")])
    for _run in (1, 2):
        report = redact_folder(nc, docs, redact=_never_called, max_bytes=NO_LIMIT)
        assert [(result.node.name, result.status) for result in report.results] == [("report (redacted).txt", "skipped")]
    assert nc.files.downloads == []
    assert nc.files.uploads == {}


def test_repeated_runs_after_an_edit_add_no_copy():
    """Edit, run, run again: the third and the fourth run add no copy and read no file."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"one", "text/plain")
    for run in (1, 2):
        if run == 2:
            edited_at = FakeFiles.UPLOADED_AT + datetime.timedelta(seconds=30)
            nc.files.add_file("docs/a.txt", b"one edited", "text/plain", last_modified=edited_at)
        redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    after_the_edit = sorted(nc.files.uploads)
    assert after_the_edit == ["docs/a (redacted 2).txt", "docs/a (redacted).txt"]
    for _run in (3, 4):
        nc.files.downloads.clear()
        report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
        assert nc.files.downloads == []
        assert sorted(nc.files.uploads) == after_the_edit
        assert [result.node.name for result in report.skipped] == ["a (redacted 2).txt", "a (redacted).txt", "a.txt"]


def test_single_file_action_on_a_copy_says_that_it_is_one_and_writes_nothing(monkeypatch):
    """A redacted copy is never redacted again, whatever its age; the user is told that the file is one."""
    nc, _docs = _copies_tree()
    monkeypatch.setattr(main, "redact_text", fake_redact)
    for name in ("docs/a (redacted).txt", "docs/a (redacted 2).txt"):
        main.redact_file(nc, action_info(nc.files.nodes[name], "file"))
    assert nc.files.uploads == {}
    assert nc.notifications.created == [
        ("a (redacted).txt is already a redacted copy", ""),
        ("a (redacted 2).txt is already a redacted copy", ""),
    ]


def test_single_file_action_is_a_no_op_while_a_copy_is_of_the_current_content(monkeypatch):
    nc, _docs = _copies_tree()
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_file(nc, action_info(nc.files.nodes["docs/a.txt"], "file"))
    assert nc.files.uploads == {}
    assert nc.notifications.created == [("A redacted copy of a.txt is already up to date", "")]


def _redacted_once() -> tuple[FakeNc, FsNode, FsNode]:
    """A folder with one file and the redacted copy a first run wrote for it."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    original = nc.files.add_file("docs/a.txt", b"call John at 555-0100", "text/plain")
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert list(nc.files.uploads) == ["docs/a (redacted).txt"]
    nc.files.downloads.clear()
    return nc, docs, original


def test_single_file_action_redacts_again_after_a_restored_version(monkeypatch):
    nc, _docs, _original = _redacted_once()
    nc.files.add_file("docs/a.txt", b"call Jane at 555-0200", "text/plain", last_modified=FakeFiles.ADDED_AT - datetime.timedelta(days=1))
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_file(nc, action_info(nc.files.nodes["docs/a.txt"], "file"))
    assert sorted(nc.files.uploads) == ["docs/a (redacted 2).txt", "docs/a (redacted).txt"]


def test_single_file_action_is_a_no_op_when_the_copy_is_fresh(monkeypatch):
    nc = FakeNc()
    node = nc.files.add_file("notes.txt", b"call John at 555-0100", "text/plain")
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_file(nc, action_info(node, "file"))
    assert nc.files.downloads == ["notes.txt"]
    main.redact_file(nc, action_info(node, "file"))
    # The repeat neither downloads nor re-uploads; it only reports the up-to-date copy.
    assert nc.files.downloads == ["notes.txt"]
    assert list(nc.files.uploads) == ["notes (redacted).txt"]
    assert nc.notifications.created[-1] == ("A redacted copy of notes.txt is already up to date", "")


def test_a_single_file_action_decides_on_the_file_as_it_is_in_the_listing(monkeypatch):
    """The node an action started with can be older than the listing made for the check.

    The file may have changed since, and its copy is not current then.
    """
    nc, _docs, original = _redacted_once()
    monkeypatch.setattr(main, "redact_text", fake_redact)
    edited = edit(nc, "docs/a.txt", b"one edited")
    copy_path = batch.redact_file_copy(nc, original, fake_redact)
    assert copy_path == "docs/a (redacted 2).txt"
    copy_id = nc.files.nodes["docs/a (redacted 2).txt"].file_id
    assert json.loads(nc.appconfig_ex.values[batch.RECORD_KEY_PREFIX + str(original.info.fileid)]) == {
        "etag": edited.etag_unquoted,
        "copies": [copy_id],
    }


class UnwritableRecords(FakeAppConfig):
    """``nc.appconfig_ex`` whose every write fails, as when Nextcloud cannot be reached for that one request."""

    def set_value(self, key, value, sensitive=None) -> None:
        self.calls.append(("set_value", key))
        raise NextcloudException(503, "Server error")
