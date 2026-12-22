# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for folder-level batch redaction and its guards."""

import dataclasses
import datetime
import functools
import json
import logging
import posixpath
import re
import socket
import threading
import time
import warnings
from pathlib import Path

import niquests
import pytest
from nc_py_api import NextcloudApp, NextcloudException
from nc_py_api.ex_app import LogLvl
from nc_py_api.files import ActionFileInfo, FsNode
from niquests.exceptions import ChunkedEncodingError

import batch
import main
from config import ADMIN_CONFIG_KEYS, Settings
from test_logging import logging_to
from batch import (
    DEFAULT_MAX_FILE_BYTES,
    MAX_FILE_BYTES_ENV,
    collect_text_files,
    is_text_mime,
    max_file_bytes,
    pseudonymize_folder,
    redact_folder,
)

NO_LIMIT = 10**9


def fake_redact(text: str, **kwargs) -> str:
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
        #: Every upload in order, also the second one to the same path, which ``uploads`` would hide.
        self.upload_log: list[str] = []
        #: The folders listed so far, in order: a listing is a request, and a folder run should make one per folder.
        self.listdir_log: list[str] = []
        self.downloads: list[str] = []
        #: Folders whose listing fails, as it does for an external storage that is unavailable.
        self.unlistable: set[str] = set()
        #: Every path asked for by ``by_path``, in order: a lookup is a request too.
        self.by_path_log: list[str] = []
        self._next_id = 1000
        self._next_etag = 0
        #: The root folder, which ``nodes`` does not key, so that a listing of the root does not list it. It allows a
        #: copy, as the root of a user does.
        self.root = FsNode(
            "files/admin/", fileid=1, file_id=self._full_id(1), mimetype="httpd/unix-directory", permissions="RGDNVCK"
        )

    def add_dir(self, user_path: str, permissions: str = "RGDNVCK") -> FsNode:
        dir_path = user_path.rstrip("/") + "/"
        if dir_path in self.nodes:  # a folder keeps its file id, as a server keeps it whatever asks again
            return self.nodes[dir_path]
        node = FsNode(
            f"files/admin/{dir_path}",
            fileid=self._next_id,
            file_id=self._full_id(self._next_id),
            mimetype="httpd/unix-directory",
            permissions=permissions,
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
        if parent in self.unlistable:
            raise NextcloudException(503, "Storage is temporarily unavailable")
        self.listdir_log.append(parent)
        folder = f"{parent}/" if parent else ""
        return [node for user_path, node in self.nodes.items() if _parent_path(user_path) == folder]

    def by_id(self, file_id) -> FsNode | None:
        for node in self.nodes.values():
            if str(node.info.fileid) == str(file_id):
                return node
        return None

    def by_path(self, user_path: str) -> FsNode:
        self.by_path_log.append(user_path)
        # A folder is keyed with its trailing slash, as a user path gives it; the root has no key.
        for key in (user_path, user_path.strip("/") + "/"):
            if key in self.nodes:
                return self.nodes[key]
        if not user_path.strip("/"):
            return self.root
        raise NextcloudException(404, "Not Found")

    def download(self, node: FsNode) -> bytes:
        self.downloads.append(node.user_path)
        return self.contents[node.user_path]

    def upload(self, path: str, content) -> FsNode:
        data = content.encode() if isinstance(content, str) else content
        self.uploads[path] = data
        self.upload_log.append(path)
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
        #: What the reading of an unreadable key raises: a 503, as Nextcloud answers, or an error of the HTTP client.
        self.read_error: Exception = NextcloudException(503, "Server error")

    def get_value(self, key: str, default=None):
        self.calls.append(("get_values", [key]))
        if key in self.unreadable:
            raise self.read_error
        return self.values.get(key, default)

    def get_values(self, keys: list[str]):
        self.calls.append(("get_values", list(keys)))
        if any(key in self.unreadable for key in keys):
            raise self.read_error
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


def app_api_offers_action(node_mime: str, configured_mime: str) -> bool:
    """The rule of AppAPI's ``mimeMatches`` (src/filesplugin.js): the node MIME contains one configured value."""
    return any(part and part in node_mime for part in (value.strip() for value in configured_mime.split(",")))


def test_folder_action_registered_for_directories_only():
    nc = FakeNc()
    assert main.enabled_handler(True, nc) == ""
    registered = nc.ui.files_dropdown_menu.registered
    assert main.REDACT_FOLDER_ACTION_NAME in registered
    folder_action = registered[main.REDACT_FOLDER_ACTION_NAME]
    assert folder_action["display_name"] == "Redact all text files"
    assert folder_action["mime"] == main.REDACT_FOLDER_ACTION_MIME
    # The Files app gives every folder the MIME type "httpd/unix-directory".
    assert app_api_offers_action("httpd/unix-directory", main.REDACT_FOLDER_ACTION_MIME)
    # A file type that merely contains "dir" must not get the folder action.
    for file_mime in ("application/x-director", "inode/directory", "text/directory", "text/plain", "application/pdf"):
        assert not app_api_offers_action(file_mime, main.REDACT_FOLDER_ACTION_MIME), file_mime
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
    # Nothing is remembered about the old copy, and it is still left alone.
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


def test_files_whose_records_cannot_be_read_are_reported_and_the_run_goes_on():
    """The records are read where the freshness of each file is decided; their failure must not end the run."""
    nc, docs = build_folder_tree(
        [
            ("docs/01-good.txt", b"one", "text/plain"),
            ("docs/02-copy.txt", b"two", "text/plain"),
            ("docs/02-copy (redacted).txt", b"copy", "text/plain"),
        ]
    )
    with_copy = nc.files.nodes["docs/02-copy.txt"]
    remember(nc, with_copy)
    nc.appconfig_ex.unreadable.add(batch.RECORD_KEY_PREFIX + str(with_copy.info.fileid))
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.node.name for result in report.redacted] == ["01-good.txt"]
    # The file with a copy cannot be judged; it is neither redacted again nor taken for done.
    assert [(result.node.name, result.detail) for result in report.failed] == [("02-copy.txt", "[503] Server error")]
    assert list(nc.files.uploads) == ["docs/01-good (redacted).txt"]


# What the HTTP client of nc_py_api raises when Nextcloud does not answer; nc_py_api converts a read timeout of
# an OCS request and an error status into a NextcloudException itself.
THE_ERRORS_OF_THE_CLIENT = [
    pytest.param(niquests.ConnectionError("connection refused"), id="connection-refused"),
    pytest.param(niquests.ConnectionError("Remote end closed connection without response"), id="connection-dropped"),
    pytest.param(ChunkedEncodingError("IncompleteRead(59 bytes read, 500 more expected)"), id="answer-truncated"),
    pytest.param(niquests.ConnectTimeout("connect timed out"), id="connect-timeout"),
    pytest.param(niquests.ReadTimeout("read timed out"), id="read-timeout"),
]


def a_folder_with_a_copy() -> tuple[FakeNc, FsNode]:
    """``docs`` with a file without a copy and one with a copy the app made, as a run finds them."""
    nc, docs = build_folder_tree(
        [
            ("docs/01-good.txt", b"one", "text/plain"),
            ("docs/02-copy.txt", b"two", "text/plain"),
            ("docs/02-copy (redacted).txt", b"copy", "text/plain"),
        ]
    )
    remember(nc, nc.files.nodes["docs/02-copy.txt"], nc.files.nodes["docs/02-copy (redacted).txt"])
    return nc, docs


@pytest.mark.parametrize("error", THE_ERRORS_OF_THE_CLIENT)
def test_a_folder_run_goes_on_when_the_connection_fails_while_the_records_are_read(error, monkeypatch, caplog):
    """An error of the HTTP client at the records read ends the run no more than an error status does.

    The user gets the summary, and the server log names the read that failed and the files it cost.
    """
    nc, docs = a_folder_with_a_copy()
    nc.appconfig_ex.unreadable.add(batch.RECORD_KEY_PREFIX + str(nc.files.nodes["docs/02-copy.txt"].info.fileid))
    nc.appconfig_ex.read_error = error
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    with caplog.at_level(logging.WARNING, logger="batch"):
        main.redact_folder_action(nc, action_info(docs, "dir"))
    assert nc.notifications.created == [
        ("Redacted text files in docs", "2 files processed, 1 redacted, 1 failed, 1 skipped.")
    ]
    assert list(nc.files.uploads) == ["docs/01-good (redacted).txt"]
    lines = [record for record in caplog.records if record.name == "batch"]
    assert [record.getMessage() for record in lines] == [
        f"Could not read what is remembered about the files of docs/ ({error})",
        f"Failed to redact docs/02-copy.txt: {error}",
    ]
    # An error of the client is not an answer of Nextcloud: the traceback of the read tells a failure of the
    # environment from a bug in the client or in nc_py_api.
    assert lines[0].exc_info and not lines[1].exc_info


def test_the_fallback_counts_the_redacted_copies_as_skipped(monkeypatch):
    """Without the records a redacted copy is skipped and counted, also one that is the original of a copy."""
    nc, docs = build_folder_tree(
        [
            ("docs/01-good.txt", b"one", "text/plain"),
            ("docs/02-copy.txt", b"two", "text/plain"),
            ("docs/02-copy (redacted).txt", b"copy", "text/plain"),
            ("docs/02-copy (redacted) (redacted).txt", b"copy of a copy", "text/plain"),
        ]
    )
    nc.appconfig_ex.unreadable.add(batch.RECORD_KEY_PREFIX + str(nc.files.nodes["docs/02-copy.txt"].info.fileid))
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_folder_action(nc, action_info(docs, "dir"))
    assert nc.notifications.created == [
        ("Redacted text files in docs", "2 files processed, 1 redacted, 1 failed, 2 skipped.")
    ]
    assert list(nc.files.uploads) == ["docs/01-good (redacted).txt"]


def test_a_bug_in_the_reading_of_the_records_still_ends_the_run(monkeypatch, caplog):
    """Only what a request raises is taken for a failed read; anything else is a bug and keeps its traceback."""
    nc, docs = a_folder_with_a_copy()
    nc.appconfig_ex.unreadable.add(batch.RECORD_KEY_PREFIX + str(nc.files.nodes["docs/02-copy.txt"].info.fileid))
    nc.appconfig_ex.read_error = AttributeError("bug")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    with pytest.raises(AttributeError), caplog.at_level(logging.WARNING, logger="batch"):
        redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert nc.files.uploads == {} and caplog.records == []
    main.redact_folder_action(nc, action_info(docs, "dir"))
    assert nc.notifications.created == [
        (
            "Could not redact text files in docs",
            "An unexpected error occurred. The administrator can find the details in the Nextcloud log.",
        )
    ]
    assert nc.logs == [(LogLvl.ERROR, "Failed to redact text files in 1000: bug")]


def test_the_errors_of_the_http_client_are_what_a_failing_request_raises(monkeypatch):
    """The errors the run catches are those of the client nc_py_api sends its requests with.

    That client is niquests; a connection that is refused is the cheapest failure to provoke through the real
    session.
    """
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    for name, value in {
        "APP_ID": "text_anonymizer",
        "APP_VERSION": "0.1.0",
        "APP_SECRET": "test-secret",
        "NEXTCLOUD_URL": f"http://127.0.0.1:{port}",
    }.items():
        monkeypatch.setenv(name, value)
    node = FsNode("files/admin/docs/a.txt", fileid=7, file_id="00000007ocinstance", mimetype="text/plain")
    with pytest.raises(batch.REQUEST_ERRORS) as raised, warnings.catch_warnings():
        # nc_py_api deprecates its synchronous classes, which the Files actions are written against.
        warnings.simplefilter("ignore", DeprecationWarning)
        batch.copy_records(NextcloudApp(), [node])
    assert isinstance(raised.value, niquests.ConnectionError)


# What a notification says about a failed request to Nextcloud, by what went wrong.
NO_PERMISSION = "You do not have permission for this in this folder."
LOCKED = "The file is locked. Try again later."
NO_SPACE = "There is not enough free space for the copy."
GONE = "The file or its folder no longer exists."
UNREACHABLE = "Nextcloud could not be reached or is busy. Try again later."
UNEXPECTED = "An unexpected error occurred. The administrator can find the details in the Nextcloud log."

WHAT_WENT_WRONG = [
    pytest.param(NextcloudException(403, "Forbidden"), NO_PERMISSION, id="403"),
    pytest.param(NextcloudException(423, "Locked"), LOCKED, id="423"),
    pytest.param(NextcloudException(507, "Insufficient Storage"), NO_SPACE, id="507"),
    pytest.param(NextcloudException(404, "Not Found"), GONE, id="404"),
    pytest.param(NextcloudException(409, "Conflict"), GONE, id="409"),
    pytest.param(NextcloudException(408, "Request Timeout"), UNREACHABLE, id="408"),
    pytest.param(NextcloudException(429, "Too Many Requests"), UNREACHABLE, id="429"),
    pytest.param(niquests.ReadTimeout("read timed out"), UNREACHABLE, id="read-timeout"),
    pytest.param(NextcloudException(503, "Service Unavailable"), UNREACHABLE, id="503"),
    pytest.param(RuntimeError("bug"), UNEXPECTED, id="bug"),
]


@pytest.mark.parametrize(("error", "sentence"), WHAT_WENT_WRONG)
def test_failure_message_names_what_went_wrong(error, sentence):
    assert batch.failure_message(error) == sentence


def test_no_failure_message_names_the_user_or_the_path():
    """No sentence names the user or the path, which the text of the exception carries to every client of the user."""
    detail = "upload: user=alice, path=/dir/notes (redacted).txt, size=12"
    errors = [
        NextcloudException(status, "reason", info=detail) for status in (401, 403, 404, 409, 412, 423, 500, 503, 507)
    ]
    errors += [niquests.ReadTimeout(detail), RuntimeError(detail)]

    sentences = {batch.failure_message(error) for error in errors}

    assert sentences == {NO_PERMISSION, LOCKED, NO_SPACE, GONE, UNREACHABLE, UNEXPECTED}


@pytest.mark.parametrize(
    ("handler", "failing", "subject", "logged"),
    [
        (main.redact_file, "upload", "Could not redact notes.txt", "Failed to redact file {id}: {error}"),
        (
            main.pseudonymize_file,
            "upload",
            "Could not pseudonymize notes.txt",
            "Failed to pseudonymize file {id}: {error}",
        ),
        (
            main.redact_folder_action,
            "listdir",
            "Could not redact text files in docs",
            "Failed to redact text files in {id}: {error}",
        ),
        (
            main.pseudonymize_folder_action,
            "listdir",
            "Could not pseudonymize text files in docs",
            "Failed to pseudonymize text files in {id}: {error}",
        ),
    ],
)
@pytest.mark.parametrize(("error", "sentence"), WHAT_WENT_WRONG)
def test_a_files_action_tells_the_user_what_went_wrong(monkeypatch, handler, failing, subject, logged, error, sentence):
    """The notification says what went wrong and nothing about the user or the path; the log keeps the detail."""
    nc = FakeNc()
    monkeypatch.setattr(main, "redact_text", fake_redact)
    monkeypatch.setattr(batch, "pseudonymize_text", fake_pseudonymize)
    note = nc.files.add_file("notes.txt", b"Hi John", "text/plain")
    docs = nc.files.add_dir("docs")
    target = docs if failing == "listdir" else note

    def fail(*_args):
        raise error

    setattr(nc.files, failing, fail)
    handler(nc, action_info(target, "dir" if target is docs else "file"))

    assert nc.notifications.created == [(subject, sentence)]
    assert nc.logs == [(LogLvl.ERROR, logged.format(id=target.info.fileid, error=error))]


def test_redact_file_tells_the_user_to_try_again_later_when_the_read_of_the_records_times_out():
    """A read of the records over OCS that times out is a NextcloudException of 408: a failed request, not a bug."""
    nc = FakeNc()
    note = nc.files.add_file("notes.txt", b"Hi John", "text/plain")
    timeout = NextcloudException(408, info="request: POST /ocs/v1.php/apps/app_api/api/v2/ex-app/config/get-values")
    nc.appconfig_ex.unreadable.add(batch.record_key(note))
    nc.appconfig_ex.read_error = timeout

    main.redact_file(nc, action_info(note, "file"))

    assert nc.notifications.created == [("Could not redact notes.txt", UNREACHABLE)]
    assert nc.logs == [(LogLvl.ERROR, f"Failed to redact file {note.info.fileid}: {timeout}")]
    assert nc.files.downloads == [] and nc.files.uploads == {}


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


def test_a_file_that_grew_past_the_limit_since_the_listing_is_skipped_when_it_is_read(monkeypatch, caplog):
    """The listing saw the file under the limit; under the lock it is over: nothing is read or written."""
    nc, docs = build_folder_tree([("docs/grows.txt", b"five!", "text/plain")])
    monkeypatch.setenv(MAX_FILE_BYTES_ENV, "10")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    listing = nc.files.listdir

    def listdir_then_the_file_grows(path):
        nodes = listing(path)
        nc.files.add_file("docs/grows.txt", b"five!" + b"x" * 6, "text/plain")  # 11 bytes, right after the listing
        return nodes

    nc.files.listdir = listdir_then_the_file_grows
    with caplog.at_level(logging.WARNING, logger="batch"):
        main.redact_folder_action(nc, action_info(docs, "dir"))
    assert nc.notifications.created == [
        ("Redacted text files in docs", "0 files processed, 0 redacted, 0 failed, 1 skipped.")
    ]
    assert nc.files.downloads == [] and nc.files.uploads == {}
    assert [record.getMessage() for record in caplog.records if record.name == "batch"] == [
        "Skipped docs/grows.txt: larger than 10 bytes"
    ]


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
    files, oversize, _copies, _unreadable = collect_text_files(nc, docs, NO_LIMIT)
    assert [node.user_path for node in files] == ["docs/readme.txt"]
    assert oversize == []
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert report.processed_count == 1
    assert nc.files.downloads == ["docs/readme.txt"]
    assert list(nc.files.uploads) == ["docs/readme (redacted).txt"]


def unreadable_tree(nc: FakeNc) -> tuple[FsNode, FsNode, FsNode]:
    """``docs`` with a readable file, the subfolder ``docs/broken`` that cannot be listed, and ``docs/fine``."""
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"one", "text/plain")
    broken = nc.files.add_dir("docs/broken")
    nc.files.add_file("docs/broken/c.txt", b"three", "text/plain")
    nc.files.unlistable.add("docs/broken")
    fine = nc.files.add_dir("docs/fine")
    nc.files.add_file("docs/fine/b.txt", b"two", "text/plain")
    return docs, broken, fine


def test_folder_batch_goes_on_past_a_subfolder_that_cannot_be_listed(caplog):
    """An unavailable external storage or share in the tree must not cost the user the files around it."""
    nc = FakeNc()
    docs, broken, _fine = unreadable_tree(nc)
    with caplog.at_level(logging.WARNING, logger="batch"):
        report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.node.user_path for result in report.redacted] == ["docs/a.txt", "docs/fine/b.txt"]
    assert nc.files.downloads == ["docs/a.txt", "docs/fine/b.txt"]
    assert report.failed == [] and report.skipped == []
    assert report.unreadable_folders == [broken]
    # The notification counts the folder; the server log names it with the reason.
    assert "Skipped docs/broken/: the folder could not be listed ([503] Storage is temporarily unavailable)" in caplog.text


@pytest.mark.parametrize("status_code", [403, 404, 503])
def test_folder_batch_leaves_out_a_subfolder_whatever_the_error(status_code):
    nc = FakeNc()
    docs, _broken, _fine = unreadable_tree(nc)
    listdir = nc.files.listdir

    def failing_listdir(path):
        if (path.user_path if isinstance(path, FsNode) else path).strip("/") == "docs/broken":
            raise NextcloudException(status_code, "Server error")
        return listdir(path)

    nc.files.listdir = failing_listdir
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.node.user_path for result in report.redacted] == ["docs/a.txt", "docs/fine/b.txt"]
    assert len(report.unreadable_folders) == 1


@pytest.mark.parametrize("error", THE_ERRORS_OF_THE_CLIENT)
def test_folder_batch_leaves_out_a_subfolder_whatever_the_client_raises(error, caplog):
    """A subfolder whose listing fails in the HTTP client is left out, as one that answers an error is.

    A subfolder is listed over WebDAV, where nc_py_api converts no timeout: an error of the client must end the
    run no more than an error status does.
    """
    nc = FakeNc()
    docs, broken, _fine = unreadable_tree(nc)
    listdir = nc.files.listdir

    def failing_listdir(path):
        if (path.user_path if isinstance(path, FsNode) else path).strip("/") == "docs/broken":
            raise error
        return listdir(path)

    nc.files.listdir = failing_listdir
    with caplog.at_level(logging.WARNING, logger="batch"):
        report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.node.user_path for result in report.redacted] == ["docs/a.txt", "docs/fine/b.txt"]
    assert report.unreadable_folders == [broken]
    assert f"Skipped docs/broken/: the folder could not be listed ({error})" in caplog.text


@pytest.mark.parametrize(
    "error", [NextcloudException(503, "Server error"), niquests.ConnectionError("connection refused")]
)
def test_folder_batch_still_fails_when_the_folder_itself_cannot_be_listed(error):
    """The folder the action was started on is not a subfolder to skip: nothing can be said about it."""

    def failing_listdir(_path):
        raise error

    nc = FakeNc()
    docs, _broken, _fine = unreadable_tree(nc)
    nc.files.listdir = failing_listdir
    with pytest.raises(type(error)):
        redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert nc.files.uploads == {}


@pytest.mark.parametrize(
    ("unreadable", "sentence"),
    [(1, "1 folder could not be read."), (2, "2 folders could not be read.")],
)
def test_batch_summary_counts_the_folders_that_could_not_be_read(unreadable, sentence):
    """The user must learn that part of the tree was left out, or they take the folder for done."""
    nc, docs = build_folder_tree([("docs/a.txt", b"one", "text/plain")])
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    for number in range(unreadable):
        report.unreadable_folders.append(nc.files.add_dir(f"docs/gone{number}"))
    main.notify_batch_summary(nc, report)
    assert nc.notifications.created == [("Redacted text files in docs", f"1 files processed, 1 redacted, 0 failed, 0 skipped. {sentence}")]


def test_folder_action_reports_a_folder_that_left_out_a_subfolder(monkeypatch):
    nc = FakeNc()
    docs, _broken, _fine = unreadable_tree(nc)
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_files("admin", [action_info(docs, "dir")])
    assert sorted(nc.files.uploads) == ["docs/a (redacted).txt", "docs/fine/b (redacted).txt"]
    assert nc.notifications.created == [
        ("Redacted text files in docs", "2 files processed, 2 redacted, 0 failed, 0 skipped. 1 folder could not be read.")
    ]


def test_folder_action_with_only_an_unreadable_subfolder_does_not_say_no_text_files(monkeypatch):
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_dir("docs/broken")
    nc.files.unlistable.add("docs/broken")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_files("admin", [action_info(docs, "dir")])
    assert nc.notifications.created == [
        ("Redacted text files in docs", "0 files processed, 0 redacted, 0 failed, 0 skipped. 1 folder could not be read.")
    ]


def test_collect_text_files_indexes_the_redacted_copies_by_original():
    nc, docs = build_folder_tree(
        [
            ("docs/a.txt", b"one", "text/plain"),
            ("docs/a (redacted).txt", b"copy", "text/plain"),
            ("docs/a (redacted 2).txt", b"copy", "text/plain"),
            ("docs/b (redacted).md", b"copy of another file", "text/markdown"),
            ("docs/sub/a (redacted).txt", b"copy in another folder", "text/plain"),
            ("docs/report (redacted final).txt", b"not a redacted copy", "text/plain"),
        ]
    )
    _files, _oversize, copies, _unreadable = collect_text_files(nc, docs, NO_LIMIT)
    assert {original: [copy.user_path for copy in found] for original, found in sorted(copies.items())} == {
        "docs/a.txt": ["docs/a (redacted).txt", "docs/a (redacted 2).txt"],
        "docs/b.md": ["docs/b (redacted).md"],
        "docs/sub/a.txt": ["docs/sub/a (redacted).txt"],
    }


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
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_files("admin", [action_info(docs, "dir")])
    assert "docs/a (redacted).txt" in nc.files.uploads
    # Only the single summary notification is sent for a folder.
    assert [subject for subject, _ in nc.notifications.created] == ["Redacted text files in docs"]


def test_folder_action_redacts_each_file_in_its_language(monkeypatch):
    """The folder action analyzes a file as the file action does: no language is given, so the text decides."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"one", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    analyses = []
    monkeypatch.setattr(main, "redact_text", lambda text, **kwargs: analyses.append(kwargs) or fake_redact(text))

    main.redact_files("admin", [action_info(docs, "dir")])

    assert analyses == [{"language": None, "foreign_identifiers": True, "settings": Settings()}]
    assert "docs/a (redacted).txt" in nc.files.uploads


def test_folder_action_reports_folder_without_text_files(monkeypatch):
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/photo.png", b"\x89PNG", "image/png")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    main.redact_files("admin", [action_info(docs, "dir")])
    assert nc.notifications.created == [("No text files in docs", "No redactable text files were found in docs.")]


def test_folder_action_missing_folder_notifies(monkeypatch):
    nc = FakeNc()
    ghost = FsNode("files/admin/ghost/", fileid=4242, mimetype="httpd/unix-directory")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    main.redact_files("admin", [action_info(ghost, "dir")])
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


def test_pseudonymize_file_skips_oversize_file(monkeypatch):
    nc = FakeNc()
    node = nc.files.add_file("big.txt", b"x" * 100, "text/plain")
    monkeypatch.setenv(MAX_FILE_BYTES_ENV, "50")
    main.pseudonymize_file(nc, action_info(node, "file"))
    assert nc.files.uploads == {}
    assert nc.files.downloads == []
    assert nc.notifications.created == [
        ("Could not pseudonymize big.txt", "The file is larger than 50 bytes and was skipped.")
    ]


def test_pseudonymize_file_takes_a_file_at_the_limit(monkeypatch):
    nc = FakeNc()
    node = nc.files.add_file("notes.txt", b"x" * 50, "text/plain")
    monkeypatch.setenv(MAX_FILE_BYTES_ENV, "50")
    monkeypatch.setattr(batch, "pseudonymize_text", lambda text, **kwargs: (text, {}))
    main.pseudonymize_file(nc, action_info(node, "file"))
    assert sorted(nc.files.uploads) == ["notes (pseudonymized).txt", "notes (pseudonymized).txt.mapping.json"]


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


def test_folder_action_does_not_start_where_no_copy_can_be_written(monkeypatch, caplog):
    """A folder in which no file can be created is refused before the first download: one notification, one log line."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs", permissions="SGDN")
    nc.files.add_file("docs/a.txt", b"one", "text/plain")
    nc.files.add_file("docs/b.txt", b"two", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    with caplog.at_level(logging.WARNING, logger="main"):
        main.redact_files("admin", [action_info(docs, "folder")])
    assert nc.files.downloads == []
    assert nc.files.uploads == {}
    assert nc.notifications.created == [
        ("Could not redact text files in docs", "No file can be created in this folder, so no redacted copy can be written.")
    ]
    assert "Not redacting docs/: no file can be created in this folder" in caplog.text


def test_folder_action_runs_where_a_copy_can_be_written(monkeypatch):
    nc = FakeNc()
    docs = nc.files.add_dir("docs", permissions="RGDNVCK")
    nc.files.add_file("docs/a.txt", b"one", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_files("admin", [action_info(docs, "folder")])
    assert list(nc.files.uploads) == ["docs/a (redacted).txt"]
    assert [subject for subject, _message in nc.notifications.created] == ["Redacted text files in docs"]


def test_files_action_accepts_the_folder_file_type(monkeypatch):
    """AppAPI's current files plugin reports directories as "folder"; it must reach the batch."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"hi", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_files("admin", [action_info(docs, "folder")])
    assert "docs/a (redacted).txt" in nc.files.uploads


def fake_pseudonymize(text: str, **kwargs) -> tuple[str, dict[str, str]]:
    return text.replace("John", "<PERSON_1>"), {"<PERSON_1>": "John"} if "John" in text else {}


@pytest.mark.parametrize("action", [main.redact_file, main.pseudonymize_file])
def test_file_action_refuses_a_file_where_no_copy_can_be_written(monkeypatch, action):
    """With the shape of a real node, whose user path has no leading slash: its folder is asked for as ``dir``."""
    nc = FakeNc()
    nc.files.add_dir("dir", permissions="RGDNV")  # no CK: a file is read there, and none created
    node = nc.files.add_file("dir/notes.txt", b"Hi John", "text/plain")
    monkeypatch.setattr(main, "redact_text", fake_redact)
    monkeypatch.setattr(batch, "pseudonymize_text", fake_pseudonymize)

    action(nc, action_info(node, "file"))

    assert nc.files.by_path_log == ["dir"]
    assert nc.files.downloads == [] and nc.files.uploads == {}
    assert len(nc.notifications.created) == 1
    assert "No file can be created in this folder" in nc.notifications.created[0][1]


@pytest.mark.parametrize("action", [main.redact_file, main.pseudonymize_file])
def test_file_action_at_the_root_asks_for_the_root_as_the_empty_path_and_writes_the_copy(monkeypatch, action):
    """A node at the root has the user path ``notes.txt``: its folder is asked for as ``""``, before the copy's name."""
    nc = FakeNc()
    node = nc.files.add_file("notes.txt", b"Hi John", "text/plain")
    monkeypatch.setattr(main, "redact_text", fake_redact)
    monkeypatch.setattr(batch, "pseudonymize_text", fake_pseudonymize)

    action(nc, action_info(node, "file"))

    assert nc.files.by_path_log[0] == ""
    assert nc.files.downloads == ["notes.txt"] and nc.files.uploads
    assert len(nc.notifications.created) == 1 and "copy of notes.txt saved as" in nc.notifications.created[0][0]


def test_pseudonymize_folder_writes_a_copy_and_a_mapping_next_to_each_text_file(monkeypatch):
    monkeypatch.setattr(batch, "pseudonymize_text", fake_pseudonymize)
    nc, docs = build_folder_tree(
        [
            ("docs/a.txt", b"Hi John", "text/plain"),
            ("docs/sub/b.json", b'{"name": "John"}', "application/json"),
            ("docs/photo.png", b"\x89PNG", "image/png"),
        ]
    )
    report = pseudonymize_folder(nc, docs, Settings())
    assert sorted(nc.files.uploads) == [
        "docs/a (pseudonymized).txt",
        "docs/a (pseudonymized).txt.mapping.json",
        "docs/sub/b (pseudonymized).json",
        "docs/sub/b (pseudonymized).json.mapping.json",
    ]
    assert nc.files.uploads["docs/a (pseudonymized).txt"] == b"Hi <PERSON_1>"
    assert json.loads(nc.files.uploads["docs/a (pseudonymized).txt.mapping.json"]) == {"<PERSON_1>": "John"}
    assert [result.detail for result in report.pseudonymized] == [
        "docs/a (pseudonymized).txt",
        "docs/sub/b (pseudonymized).json",
    ]


def test_pseudonymize_folder_never_pseudonymizes_its_own_copies_and_mappings(monkeypatch):
    monkeypatch.setattr(batch, "pseudonymize_text", fake_pseudonymize)
    nc, docs = build_folder_tree(
        [
            ("docs/a.txt", b"Hi John", "text/plain"),
            ("docs/a (pseudonymized).txt", b"Hi <PERSON_1>", "text/plain"),
            ("docs/a (pseudonymized).txt.mapping.json", b'{"<PERSON_1>": "John"}', "application/json"),
            ("docs/README (pseudonymized 2)", b"Hi", "text/plain"),
            ("docs/README (pseudonymized 2).mapping.json", b"{}", "application/json"),
        ]
    )
    report = pseudonymize_folder(nc, docs, Settings())
    assert nc.files.downloads == ["docs/a.txt"]
    assert sorted(nc.files.uploads) == ["docs/a (pseudonymized 2).txt", "docs/a (pseudonymized 2).txt.mapping.json"]
    assert len(report.skipped) == 4


@pytest.mark.parametrize(
    ("user_path", "expected"),
    [
        ("docs/notes (pseudonymized).txt", True),
        ("docs/notes (pseudonymized 3).txt.mapping.json", True),
        ("README (pseudonymized).mapping.json", True),
        ("docs/notes.txt", False),
        ("docs/notes (redacted).txt", False),
        ("docs/config.mapping.json", False),
    ],
)
def test_is_pseudonymized_output(user_path, expected):
    assert batch.is_pseudonymized_output(user_path) is expected


def test_pseudonymize_folder_skips_oversize_and_reports_a_file_that_is_not_utf8(monkeypatch):
    monkeypatch.setattr(batch, "pseudonymize_text", fake_pseudonymize)
    nc, docs = build_folder_tree(
        [
            ("docs/good.txt", b"Hi John", "text/plain"),
            ("docs/bad.txt", b"\xff not utf-8", "text/plain"),
            ("docs/huge.txt", b"x" * 100, "text/plain"),
        ]
    )
    report = pseudonymize_folder(nc, docs, Settings(), max_bytes=50)
    assert [result.node.name for result in report.pseudonymized] == ["good.txt"]
    assert [(result.node.name, result.detail) for result in report.failed] == [
        ("bad.txt", "not a UTF-8 encoded text file")
    ]
    assert [result.node.name for result in report.skipped] == ["huge.txt"]
    assert "docs/huge.txt" not in nc.files.downloads
    main.notify_batch_summary(nc, report, done="pseudonymized", wanted="text files to pseudonymize")
    assert nc.notifications.created == [
        ("Pseudonymized text files in docs", "2 files processed, 1 pseudonymized, 1 failed, 1 skipped.")
    ]


def test_pseudonymize_folder_goes_on_past_a_file_that_fails(monkeypatch, caplog):
    def pseudonymize(text, **kwargs):
        if "boom" in text:
            raise RuntimeError("analysis failed")
        return fake_pseudonymize(text)

    monkeypatch.setattr(batch, "pseudonymize_text", pseudonymize)
    nc, docs = build_folder_tree([("docs/a.txt", b"boom", "text/plain"), ("docs/b.txt", b"Hi John", "text/plain")])
    with caplog.at_level(logging.ERROR, logger="batch"):
        report = pseudonymize_folder(nc, docs, Settings())
    assert [(result.node.name, result.detail) for result in report.failed] == [("a.txt", "analysis failed")]
    assert [result.node.name for result in report.pseudonymized] == ["b.txt"]
    assert "Failed to pseudonymize docs/a.txt" in caplog.text


def test_pseudonymize_folder_action_registered_for_directories_only():
    nc = FakeNc()
    main.enabled_handler(True, nc)
    folder_action = nc.ui.files_dropdown_menu.registered[main.PSEUDONYMIZE_FOLDER_ACTION_NAME]
    assert folder_action["display_name"] == "Pseudonymize all text files"
    assert folder_action["callback_url"] == main.PSEUDONYMIZE_FILE_ACTION_HANDLER
    assert app_api_offers_action("httpd/unix-directory", folder_action["mime"])
    assert not app_api_offers_action("text/plain", folder_action["mime"])


@pytest.mark.parametrize("file_type", ["dir", "folder"])
def test_pseudonymize_action_dispatches_folders_to_the_folder_run(monkeypatch, file_type):
    monkeypatch.setattr(batch, "pseudonymize_text", fake_pseudonymize)
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"Hi John", "text/plain")
    notes = nc.files.add_file("notes.txt", b"Hi John", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    main.process_files(
        "admin",
        [action_info(docs, file_type), action_info(notes, "file")],
        main.pseudonymize_file_or_folder,
        "pseudonymized",
    )
    assert sorted(nc.files.uploads) == [
        "docs/a (pseudonymized).txt",
        "docs/a (pseudonymized).txt.mapping.json",
        "notes (pseudonymized).txt",
        "notes (pseudonymized).txt.mapping.json",
    ]
    assert [subject for subject, _ in nc.notifications.created] == [
        "Pseudonymized text files in docs",
        "Pseudonymized copy of notes.txt saved as notes (pseudonymized).txt",
    ]


def test_pseudonymize_folder_action_pseudonymizes_each_file_in_its_language(monkeypatch):
    analyses = []
    monkeypatch.setattr(batch, "pseudonymize_text", lambda text, **kwargs: analyses.append(kwargs) or (text, {}))
    nc, docs = build_folder_tree([("docs/a.txt", b"one", "text/plain"), ("docs/sub/b.txt", b"zwei", "text/plain")])

    main.pseudonymize_folder_action(nc, action_info(docs, "dir"))

    assert analyses == [{"language": None, "foreign_identifiers": True, "settings": Settings()}] * 2


def test_pseudonymize_folder_action_reports_folder_without_text_files(monkeypatch):
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/photo.png", b"\x89PNG", "image/png")
    main.pseudonymize_folder_action(nc, action_info(docs, "dir"))
    assert nc.notifications.created == [("No text files in docs", "No text files to pseudonymize were found in docs.")]


def test_pseudonymize_folder_action_missing_folder_notifies():
    nc = FakeNc()
    ghost = FsNode("files/admin/ghost/", fileid=4242, mimetype="httpd/unix-directory")
    main.pseudonymize_folder_action(nc, action_info(ghost, "dir"))
    assert nc.notifications.created == [
        ("Could not pseudonymize text files in ghost", "The folder could not be found.")
    ]


def test_pseudonymize_folder_action_does_not_start_where_no_copy_can_be_written(monkeypatch):
    monkeypatch.setattr(batch, "pseudonymize_text", fake_pseudonymize)
    nc = FakeNc()
    docs = nc.files.add_dir("docs", permissions="SGDN")
    nc.files.add_file("docs/a.txt", b"Hi John", "text/plain")
    main.pseudonymize_folder_action(nc, action_info(docs, "folder"))
    assert nc.files.downloads == []
    assert nc.files.uploads == {}
    assert nc.notifications.created == [
        (
            "Could not pseudonymize text files in docs",
            "No file can be created in this folder, so no pseudonymized copy can be written.",
        )
    ]


def test_pseudonymize_folder_action_logs_its_progress_at_debug(monkeypatch, caplog):
    monkeypatch.setattr(batch, "pseudonymize_text", fake_pseudonymize)
    nc, docs = build_folder_tree([("docs/a.txt", b"Hi John", "text/plain")])
    with caplog.at_level(logging.DEBUG, logger="main"):
        main.pseudonymize_folder_action(nc, action_info(docs, "dir"))
    assert [(record.levelno, record.getMessage()) for record in caplog.records if record.name == "main"] == [
        (logging.DEBUG, "Pseudonymizing a.txt (1 of 1)")
    ]


def run_in_threads(*targets) -> None:
    """Run each target in a thread of its own and wait for all of them; a failure inside a thread fails here."""
    failures: list[BaseException] = []

    def guarded(target):
        try:
            target()
        except BaseException as failure:  # noqa  pylint: disable=broad-exception-caught
            failures.append(failure)

    threads = [threading.Thread(target=guarded, args=(target,), name=f"thread {number}") for number, target in enumerate(targets)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive(), "a thread did not end: the actions wait for each other"
    assert not failures, failures


DROPPED_REQUEST = "This request was ignored. The result of the one started first comes as a separate notification."


def slow_until(started: threading.Event, release: threading.Event):
    """A redaction that blocks the first call until ``release`` is set, after ``started`` was set."""
    calls = []

    def redact(text, **kwargs):
        if not calls:
            calls.append(text)
            started.set()
            assert release.wait(timeout=10)
        return fake_redact(text)

    return redact


def test_double_dispatch_redacts_each_file_once_and_tells_about_the_dropped_click(monkeypatch):
    """A double click dispatches the same folder action twice: one run redacts, the other is dropped and said."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"one", "text/plain")
    nc.files.add_file("docs/b.txt", b"two", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(main, "redact_text", slow_until(started, release))
    first = threading.Thread(target=main.redact_files, args=("admin", [action_info(docs, "dir")]), name="first")
    first.start()
    assert started.wait(timeout=10)
    # The second dispatch returns at once, while the first run still works on its first file.
    main.redact_files("admin", [action_info(docs, "dir")])
    release.set()
    first.join(timeout=10)
    assert not first.is_alive()
    assert sorted(nc.files.uploads) == ["docs/a (redacted).txt", "docs/b (redacted).txt"]
    assert nc.notifications.created == [
        ("docs is already being redacted", DROPPED_REQUEST),
        ("Redacted text files in docs", "2 files processed, 2 redacted, 0 failed, 0 skipped."),
    ]
    assert not main._ACTIONS_RUNNING


def slow_pseudonymize(started: threading.Event, release: threading.Event):
    """A pseudonymization that blocks the first call until ``release`` is set, after ``started`` was set."""
    redact = slow_until(started, release)
    return lambda text, **kwargs: (redact(text), {})


@pytest.mark.parametrize("file_type", ["dir", "file"])
def test_double_dispatch_pseudonymizes_once_and_tells_about_the_dropped_click(monkeypatch, file_type):
    """A double click on a pseudonymize action: one run writes the pairs, the other is dropped and said."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    note = nc.files.add_file("docs/a.txt", b"one", "text/plain")
    node = docs if file_type == "dir" else note
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(batch, "pseudonymize_text", slow_pseudonymize(started, release))
    first = threading.Thread(target=main.pseudonymize_files, args=("admin", [action_info(node, file_type)]))
    first.start()
    assert started.wait(timeout=10)
    main.pseudonymize_files("admin", [action_info(node, file_type)])
    release.set()
    first.join(timeout=10)
    assert not first.is_alive()
    assert sorted(nc.files.uploads) == ["docs/a (pseudonymized).txt", "docs/a (pseudonymized).txt.mapping.json"]
    assert nc.notifications.created[0] == (f"{node.name} is already being pseudonymized", DROPPED_REQUEST)
    assert len(nc.notifications.created) == 2
    assert not main._ACTIONS_RUNNING


def test_a_redaction_running_on_a_file_does_not_hold_back_its_pseudonymization(monkeypatch):
    """The claims are per action: pseudonymizing a file that is being redacted runs and is not reported as dropped."""
    nc = FakeNc()
    node = nc.files.add_file("notes.txt", b"one", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(batch, "pseudonymize_text", lambda text, **kwargs: (text, {}))
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(main, "redact_text", slow_until(started, release))
    redaction = threading.Thread(target=main.redact_files, args=("admin", [action_info(node, "file")]))
    redaction.start()
    assert started.wait(timeout=10)
    main.pseudonymize_files("admin", [action_info(node, "file")])
    release.set()
    redaction.join(timeout=10)
    assert not redaction.is_alive()
    assert sorted(nc.files.uploads) == [
        "notes (pseudonymized).txt",
        "notes (pseudonymized).txt.mapping.json",
        "notes (redacted).txt",
    ]
    assert not any("already being" in subject for subject, _ in nc.notifications.created)
    assert not main._ACTIONS_RUNNING


def test_a_repeated_request_on_a_selection_is_left_out_as_a_whole(monkeypatch):
    """A second click on a selection of files redacts none of them a second time, and one notification says so."""
    nc = FakeNc()
    nodes = [nc.files.add_file(f"{name}.txt", b"one", "text/plain") for name in ("a", "b", "c")]
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(main, "redact_text", slow_until(started, release))
    selection = [action_info(node, "file") for node in nodes]
    first = threading.Thread(target=main.redact_files, args=("admin", selection), name="first")
    first.start()
    assert started.wait(timeout=10)
    main.redact_files("admin", selection)
    release.set()
    first.join(timeout=10)
    assert not first.is_alive()
    assert sorted(nc.files.uploads) == ["a (redacted).txt", "b (redacted).txt", "c (redacted).txt"]
    assert nc.notifications.created == [
        ("3 of the selected files are already being redacted", DROPPED_REQUEST),
        *[(f"Redacted copy of {name}.txt saved as {name} (redacted).txt", "") for name in ("a", "b", "c")],
    ]


def test_a_failed_notification_of_a_dropped_file_does_not_cost_the_other_files(monkeypatch):
    """The notification is one request like any other; its failure must not stop the files that are to be redacted."""
    nc = FakeNc()
    busy = nc.files.add_file("busy.txt", b"one", "text/plain")
    free = nc.files.add_file("free.txt", b"two", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    create = nc.notifications.create

    def failing_create(subject, message="", **kwargs):
        if subject.startswith("busy.txt is already being redacted"):
            raise NextcloudException(503, "Server error")
        return create(subject, message, **kwargs)

    nc.notifications.create = failing_create
    with main._ACTIONS_RUNNING_GUARD:
        # An action of the same user runs on it already.
        main._ACTIONS_RUNNING.add(("redacted", "admin", busy.info.fileid))
    try:
        main.redact_files("admin", [action_info(busy, "file"), action_info(free, "file")])
    finally:
        with main._ACTIONS_RUNNING_GUARD:
            main._ACTIONS_RUNNING.discard(("redacted", "admin", busy.info.fileid))
    assert list(nc.files.uploads) == ["free (redacted).txt"]
    assert nc.notifications.created == [("Redacted copy of free.txt saved as free (redacted).txt", "")]


def test_actions_running_are_released_when_an_action_raises(monkeypatch):
    """An action that raises must not leave its node claimed: later actions on it would be dropped for ever."""
    nc = FakeNc()
    nodes = [nc.files.add_file(f"{name}.txt", b"one", "text/plain") for name in ("a", "b")]
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)

    def failing(_nc, _file_info):
        raise RuntimeError("boom")

    monkeypatch.setattr(main, "redact_file", failing)
    with pytest.raises(RuntimeError, match="boom"):
        main.redact_files("admin", [action_info(node, "file") for node in nodes])
    assert not main._ACTIONS_RUNNING


def test_a_request_gives_back_only_the_claims_it_still_holds(monkeypatch):
    """A request that ended must not give back a file another request claimed since: a third click is told, not run."""
    nc = FakeNc()
    a = nc.files.add_file("a.txt", b"one", "text/plain")
    b = nc.files.add_file("b.txt", b"two", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    entered = {"first": threading.Event(), "second": threading.Event()}
    release = {"first": threading.Event(), "second": threading.Event()}

    def redact(text, **kwargs):
        thread = threading.current_thread().name
        if (thread, text) in (("first", "two"), ("second", "one changed")):
            entered[thread].set()
            assert release[thread].wait(timeout=10)
        return fake_redact(text)

    monkeypatch.setattr(main, "redact_text", redact)
    on_a = [action_info(a, "file")]
    first = threading.Thread(target=main.redact_files, args=("admin", [*on_a, action_info(b, "file")]), name="first")
    second = threading.Thread(target=main.redact_files, args=("admin", on_a), name="second")
    third = threading.Thread(target=main.redact_files, args=("admin", on_a), name="third")
    try:
        first.start()
        assert entered["first"].wait(timeout=10)  # a.txt is done and its claim given back; b.txt is being redacted
        nc.files.add_file("a.txt", b"one changed", "text/plain")  # changed since: a later request on a.txt has work
        second.start()
        assert entered["second"].wait(timeout=10)  # the second request claimed a.txt and is redacting it
        release["first"].set()
        first.join(timeout=10)
        assert not first.is_alive()
        # The first request ended while the second holds a.txt: the claim of the second survived its end.
        with main._ACTIONS_RUNNING_GUARD:
            assert ("redacted", "admin", a.info.fileid) in main._ACTIONS_RUNNING
        third.start()
        third.join(timeout=10)
        assert not third.is_alive()  # told at once: it does not wait for the file of the second request
    finally:
        for event in release.values():
            event.set()
        for thread in (first, second, third):
            if thread.ident is not None:
                thread.join(timeout=10)
    assert [subject for subject, _message in nc.notifications.created] == [
        "Redacted copy of a.txt saved as a (redacted).txt",
        "Redacted copy of b.txt saved as b (redacted).txt",
        "a.txt is already being redacted",
        "Redacted copy of a.txt saved as a (redacted 2).txt",
    ]
    assert nc.files.upload_log == ["a (redacted).txt", "b (redacted).txt", "a (redacted 2).txt"]
    assert not main._ACTIONS_RUNNING


def test_a_selection_that_names_a_file_twice_redacts_it_once_and_drops_it_once(monkeypatch):
    """One node, one claim: a file that a selection names twice is redacted once, and said once when it is busy."""
    nc = FakeNc()
    node = nc.files.add_file("a.txt", b"one", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    twice = [action_info(node, "file"), action_info(node, "file")]
    main.redact_files("admin", twice)
    assert nc.files.upload_log == ["a (redacted).txt"]
    assert nc.notifications.created == [("Redacted copy of a.txt saved as a (redacted).txt", "")]

    nc.files.add_file("a.txt", b"one changed", "text/plain")
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(main, "redact_text", slow_until(started, release))
    first = threading.Thread(target=main.redact_files, args=("admin", twice), name="first")
    first.start()
    try:
        assert started.wait(timeout=10)
        # The file is busy: the request is dropped as a whole and says so for the one file.
        main.redact_files("admin", twice)
    finally:
        release.set()
        first.join(timeout=10)
    assert not first.is_alive()
    assert nc.notifications.created[1:] == [
        ("a.txt is already being redacted", DROPPED_REQUEST),
        ("Redacted copy of a.txt saved as a (redacted 2).txt", ""),
    ]
    assert nc.files.upload_log == ["a (redacted).txt", "a (redacted 2).txt"]
    assert not main._ACTIONS_RUNNING


def test_an_action_of_another_user_on_the_same_node_is_not_dropped(monkeypatch):
    """The claim is per user: two users may act on one file; the lock of the file keeps their copies unique."""
    nc = FakeNc()
    node = nc.files.add_file("notes.txt", b"one", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    started = threading.Event()
    release = threading.Event()
    monkeypatch.setattr(main, "redact_text", slow_until(started, release))
    first = threading.Thread(target=main.redact_files, args=("alice", [action_info(node, "file")]), name="first")
    first.start()
    assert started.wait(timeout=10)
    second = threading.Thread(target=main.redact_files, args=("bob", [action_info(node, "file")]), name="second")
    second.start()
    time.sleep(0.3)
    release.set()
    for thread in (first, second):
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert nc.files.upload_log == ["notes (redacted).txt"]
    assert [subject for subject, _message in nc.notifications.created] == [
        "Redacted copy of notes.txt saved as notes (redacted).txt",
        "A redacted copy of notes.txt is already up to date",
    ]


def test_folder_run_and_file_action_on_one_file_write_one_copy(monkeypatch):
    """Both reach a file before either has uploaded: one writes the copy, the other finds it."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    node = nc.files.add_file("docs/a.txt", b"one", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)

    def slow_redact(text, **kwargs):
        time.sleep(0.3)
        return fake_redact(text)

    monkeypatch.setattr(main, "redact_text", slow_redact)
    run_in_threads(
        lambda: main.redact_files("admin", [action_info(docs, "dir")]),
        lambda: main.redact_files("admin", [action_info(node, "file")]),
    )
    assert nc.files.upload_log == ["docs/a (redacted).txt"]
    subjects = [subject for subject, _message in nc.notifications.created]
    assert sum(subject.startswith("Redacted text files in docs") for subject in subjects) == 1
    # Whoever wrote the copy, the other action found it.
    assert "A redacted copy of a.txt is already up to date" in subjects or "Redacted copy of a.txt saved as a (redacted).txt" in subjects
    assert batch._FILE_LOCKS == {} and main._ACTIONS_RUNNING == set()


def test_a_folder_run_lists_each_folder_once():
    """The listing of a folder is one request whatever its size; it must not be repeated for every file."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_dir("docs/sub")
    for name in ("docs/a.txt", "docs/b.md", "docs/sub/c.txt", "docs/sub/d.json"):
        nc.files.add_file(name, b"one", "text/plain")
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert len(nc.files.uploads) == 4
    assert nc.files.listdir_log == ["docs", "docs/sub"]


def test_folder_run_sees_the_copy_a_file_action_wrote_meanwhile(monkeypatch):
    """The folder run listed its folder before the file action wrote a copy of one of its files."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/01-blocking.txt", b"one", "text/plain")
    later = nc.files.add_file("docs/02-later.txt", b"two", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    blocked = threading.Event()
    release = threading.Event()

    def redact(text, **kwargs):
        if text == "one":
            blocked.set()
            assert release.wait(timeout=10)
        return fake_redact(text)

    monkeypatch.setattr(main, "redact_text", redact)
    folder_run = threading.Thread(target=main.redact_files, args=("admin", [action_info(docs, "dir")]))
    folder_run.start()
    assert blocked.wait(timeout=10)
    main.redact_files("admin", [action_info(later, "file")])
    release.set()
    folder_run.join(timeout=10)
    assert not folder_run.is_alive()
    assert sorted(nc.files.upload_log) == ["docs/01-blocking (redacted).txt", "docs/02-later (redacted).txt"]
    assert [subject for subject, _message in nc.notifications.created] == [
        "Redacted copy of 02-later.txt saved as 02-later (redacted).txt",
        "Redacted text files in docs",
    ]
    assert batch._FILE_LOCKS == {} and main._ACTIONS_RUNNING == set()


def test_file_lock_holds_one_lock_per_file_and_drops_it_afterwards():
    """Waiting threads share the lock of the holder; nothing is kept once the last one has left."""
    entered = []
    inside = 0

    def use(number):
        nonlocal inside
        with batch._file_lock(42):
            assert inside == 0
            inside = 1
            entered.append(number)
            time.sleep(0.005)
            inside = 0

    run_in_threads(*[functools.partial(use, number) for number in range(8)])
    with batch._file_lock(42):
        assert list(batch._FILE_LOCKS) == [42]
    assert sorted(entered) == list(range(8))
    assert batch._FILE_LOCKS == {}


def test_file_lock_keeps_its_entry_while_a_thread_waits_for_it():
    """A thread that waits for the lock counts as a user of it: no second lock can be made for the file meanwhile."""
    holding = threading.Event()
    release = threading.Event()
    passed = []

    def holder():
        with batch._file_lock(7):
            holding.set()
            release.wait(timeout=10)

    def waiter():
        with batch._file_lock(7):
            passed.append("waiter")

    holder_thread = threading.Thread(target=holder)
    holder_thread.start()
    assert holding.wait(timeout=10)
    waiter_thread = threading.Thread(target=waiter)
    waiter_thread.start()
    deadline = time.monotonic() + 10
    while batch._FILE_LOCKS.get(7, (None, 0))[1] < 2 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert batch._FILE_LOCKS[7][1] == 2  # the holder and the one who waits
    release.set()
    for thread in (holder_thread, waiter_thread):
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert passed == ["waiter"]
    assert batch._FILE_LOCKS == {}


def test_edited_original_gets_a_new_copy_and_the_old_one_stays(monkeypatch):
    """A file edited after its first redaction gets a second copy; the first one is not touched."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    nc.files.add_file("docs/a.txt", b"one", "text/plain")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_files("admin", [action_info(docs, "dir")])
    edited_at = FakeFiles.UPLOADED_AT + datetime.timedelta(minutes=1)
    nc.files.add_file("docs/a.txt", b"one edited", "text/plain", last_modified=edited_at)
    main.redact_files("admin", [action_info(docs, "dir")])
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


def shared_file(owner: FakeNc, original: FsNode, sharee: FakeNc, path: str) -> FsNode:
    """``original`` as ``sharee`` sees it through a single-file share, at ``path`` in his root.

    The same file ids and etag. The records are those of the file, whoever redacts it: both doubles share the store.
    """
    sharee.appconfig_ex = owner.appconfig_ex
    sharee.files.add_dir(posixpath.dirname(path))
    node = FsNode(
        f"files/bob/{path}",
        fileid=original.info.fileid,
        file_id=original.file_id,
        mimetype="text/plain",
        size=original.info.size,
        content_length=original.info.size,
        last_modified=original.info.last_modified,
        etag=original.etag,
    )
    sharee.files.nodes[path] = node
    sharee.files.contents[path] = owner.files.contents[original.user_path]
    return node


def _never_called(text: str) -> str:
    pytest.fail(f"redact was called with {len(text)} characters")


def test_original_is_fresh_while_one_of_its_copies_is_of_its_current_content():
    """What counts is the remembered etag, not the times: the copies may be older than the original."""
    nc, docs = _copies_tree()
    report = redact_folder(nc, docs, redact=_never_called, max_bytes=NO_LIMIT)
    assert [result.node.name for result in report.skipped] == ["a (redacted 2).txt", "a (redacted).txt", "a.txt"]
    assert nc.files.downloads == []
    assert nc.files.uploads == {}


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


@pytest.mark.parametrize(
    ("change", "time_of_the_change"),
    [
        ("a restored older version", datetime.timedelta(days=-30)),
        ("a synced file that kept an old local timestamp", datetime.timedelta(days=-300)),
    ],
)
def test_a_content_change_that_makes_the_file_no_newer_gets_a_new_copy(change, time_of_the_change):
    """The copy is newer than the original both times, so the modification time alone would say "up to date"."""
    nc, docs, original = _redacted_once()
    old_time = FakeFiles.ADDED_AT + time_of_the_change
    nc.files.add_file("docs/a.txt", b"call Jane at 555-0200", "text/plain", last_modified=old_time)
    assert nc.files.nodes["docs/a (redacted).txt"].info.last_modified > old_time
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert change and [result.node.name for result in report.redacted] == ["a.txt"]
    assert sorted(nc.files.uploads) == ["docs/a (redacted 2).txt", "docs/a (redacted).txt"]


def test_a_deleted_copy_leaves_the_original_not_fresh():
    """The remembered etag alone does not make a file up to date: a copy has to exist."""
    nc, docs, _original = _redacted_once()
    del nc.files.nodes["docs/a (redacted).txt"]
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.detail for result in report.redacted] == ["docs/a (redacted).txt"]


def test_the_copy_remembers_the_etag_its_original_had_in_the_listing():
    """The record is the etag the decision was based on, so a change after the listing shows up in the next run."""
    nc, docs, original = _redacted_once()
    [recorded] = nc.appconfig_ex.values.values()
    assert list(nc.appconfig_ex.values) == [batch.RECORD_KEY_PREFIX + str(original.info.fileid)]
    copy_id = nc.files.nodes["docs/a (redacted).txt"].file_id
    assert json.loads(recorded) == {"etag": original.etag_unquoted, "copies": [copy_id]}


def test_a_run_reads_the_records_of_its_folder_in_one_request_and_a_repeat_downloads_nothing(monkeypatch):
    """One request carries the records of a folder, whatever its size.

    200 keys per request, none per file; each copy is added to the record of its file as it is under the lock,
    read in a request of its own.
    """
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    originals = [nc.files.add_file(f"docs/{number}.txt", b"one", "text/plain") for number in range(5)]
    keys = [batch.RECORD_KEY_PREFIX + str(node.info.fileid) for node in originals]
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    # The first run reads the records too: also where it sees no copy, another user may hold a current one.
    assert nc.appconfig_ex.calls == [
        ("get_values", keys),
        *[call for key in keys for call in (("get_values", [key]), ("set_value", key))],
    ]
    nc.appconfig_ex.calls.clear()
    nc.files.downloads.clear()
    report = redact_folder(nc, docs, redact=_never_called, max_bytes=NO_LIMIT)
    assert nc.files.downloads == []
    assert nc.appconfig_ex.calls == [("get_values", keys)]
    details = [result.detail for result in report.skipped]
    assert details.count("a redacted copy is already up to date") == 5
    assert details.count("a redacted copy is never redacted again") == 5
    # A single-file action reads the admin settings once, then the one record it needs once, under the lock.
    monkeypatch.setattr(main, "redact_text", fake_redact)
    nc.appconfig_ex.calls.clear()
    node = nc.files.add_file("notes.txt", b"one", "text/plain")
    main.redact_file(nc, action_info(node, "file"))
    key = batch.RECORD_KEY_PREFIX + str(node.info.fileid)
    assert nc.appconfig_ex.calls == [
        ("get_values", list(ADMIN_CONFIG_KEYS)),
        ("get_values", [key]),
        ("set_value", key),
    ]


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


def test_a_copy_of_another_user_does_not_pass_the_owners_stale_copy(monkeypatch):
    """A single-file share: the sharee's copy lands in his root; it must not make the owner's old copy current."""
    owner = FakeNc()
    docs = owner.files.add_dir("docs")
    owner.files.add_file("docs/notes.txt", b"one", "text/plain")
    redact_folder(owner, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    edited = edit(owner, "docs/notes.txt", b"one edited", FakeFiles.UPLOADED_AT + datetime.timedelta(hours=1))
    sharee = FakeNc()
    shared = shared_file(owner, edited, sharee, "inbox/notes.txt")
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_file(sharee, action_info(shared, "file"))
    assert list(sharee.files.uploads) == ["inbox/notes (redacted).txt"]

    owner.files.downloads.clear()
    report = redact_folder(owner, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    # The owner's copy is of the content before the edit: she gets a new one, and the sharee's copy stays current.
    assert [result.detail for result in report.redacted] == ["docs/notes (redacted 2).txt"]
    assert owner.files.uploads["docs/notes (redacted 2).txt"] == fake_redact("one edited").encode()
    main.redact_file(sharee, action_info(shared, "file"))
    assert list(sharee.files.uploads) == ["inbox/notes (redacted).txt"]
    assert sharee.notifications.created[-1] == ("A redacted copy of notes.txt is already up to date", "")


def test_the_copies_of_two_users_of_one_shared_file_are_both_up_to_date(monkeypatch):
    """Each user's action after the other's must not write a copy of a file that did not change."""
    owner = FakeNc()
    docs = owner.files.add_dir("docs")
    original = owner.files.add_file("docs/notes.txt", b"one", "text/plain")
    sharee = FakeNc()
    shared = shared_file(owner, original, sharee, "notes.txt")
    monkeypatch.setattr(main, "redact_text", fake_redact)
    for _round in (1, 2):
        redact_folder(owner, docs, redact=fake_redact, max_bytes=NO_LIMIT)
        main.redact_file(sharee, action_info(shared, "file"))
    assert list(owner.files.uploads) == ["docs/notes (redacted).txt"]
    assert list(sharee.files.uploads) == ["notes (redacted).txt"]
    assert sharee.notifications.created[-1] == ("A redacted copy of notes.txt is already up to date", "")
    # After an edit both need a new copy, and both get one.
    edit(owner, "docs/notes.txt", b"one edited")
    shared = shared_file(owner, owner.files.nodes["docs/notes.txt"], sharee, "notes.txt")
    redact_folder(owner, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    main.redact_file(sharee, action_info(shared, "file"))
    assert sorted(owner.files.uploads) == ["docs/notes (redacted 2).txt", "docs/notes (redacted).txt"]
    assert sorted(sharee.files.uploads) == ["notes (redacted 2).txt", "notes (redacted).txt"]


def shared_notes() -> tuple[FakeNc, FsNode, FsNode, FakeNc, FsNode]:
    """The owner's ``docs/notes.txt``, shared as a single file with the sharee, who sees it as ``inbox/notes.txt``."""
    owner = FakeNc()
    docs = owner.files.add_dir("docs")
    original = owner.files.add_file("docs/notes.txt", b"one", "text/plain")
    sharee = FakeNc()
    return owner, docs, original, sharee, shared_file(owner, original, sharee, "inbox/notes.txt")


def test_a_folder_run_keeps_the_copy_another_user_recorded_since_it_read_the_records(monkeypatch):
    """The sharee's copy lands in his root, where the owner's run cannot see it; its record must survive the run."""
    owner, docs, original, sharee, shared = shared_notes()
    monkeypatch.setattr(main, "redact_text", fake_redact)
    acted = []

    def sharee_acts_meanwhile(index, total, name):
        # The run has read its records and does not hold the lock of the file yet.
        if not acted:
            acted.append(name)
            main.redact_file(sharee, action_info(shared, "file"))

    report = redact_folder(owner, docs, redact=fake_redact, on_progress=sharee_acts_meanwhile, max_bytes=NO_LIMIT)
    assert acted == ["notes.txt"] and [result.detail for result in report.redacted] == ["docs/notes (redacted).txt"]
    assert list(sharee.files.uploads) == ["inbox/notes (redacted).txt"]
    sharee_copy_id = sharee.files.nodes["inbox/notes (redacted).txt"].file_id
    owner_copy_id = owner.files.nodes["docs/notes (redacted).txt"].file_id
    [value] = owner.appconfig_ex.values.values()
    assert json.loads(value) == {"etag": original.etag_unquoted, "copies": [sharee_copy_id, owner_copy_id]}

    # The sharee's next action finds his copy up to date instead of writing a second one.
    main.redact_file(sharee, action_info(shared, "file"))
    assert list(sharee.files.uploads) == ["inbox/notes (redacted).txt"]
    assert sharee.notifications.created[-1] == ("A redacted copy of notes.txt is already up to date", "")


def test_a_folder_run_records_its_copy_at_the_etag_the_file_has_when_it_is_copied(monkeypatch):
    """A file edited during the run, whose new content the sharee redacts first, gets both copies remembered.

    The record names both copies at the etag of the content they were made from.
    """
    owner, docs, _original, sharee, _shared = shared_notes()
    monkeypatch.setattr(main, "redact_text", fake_redact)
    acted = []

    def edit_and_let_the_sharee_act_meanwhile(index, total, name):
        if not acted:
            acted.append(name)
            edited = edit(owner, "docs/notes.txt", b"one edited")
            main.redact_file(sharee, action_info(shared_file(owner, edited, sharee, "inbox/notes.txt"), "file"))

    redact_folder(
        owner, docs, redact=fake_redact, on_progress=edit_and_let_the_sharee_act_meanwhile, max_bytes=NO_LIMIT
    )
    edited = owner.files.nodes["docs/notes.txt"]
    assert owner.files.uploads["docs/notes (redacted).txt"] == fake_redact("one edited").encode()
    sharee_copy_id = sharee.files.nodes["inbox/notes (redacted).txt"].file_id
    owner_copy_id = owner.files.nodes["docs/notes (redacted).txt"].file_id
    [value] = owner.appconfig_ex.values.values()
    assert json.loads(value) == {"etag": edited.etag_unquoted, "copies": [sharee_copy_id, owner_copy_id]}
    # Neither user's next action writes anything.
    main.redact_file(sharee, action_info(sharee.files.nodes["inbox/notes.txt"], "file"))
    assert list(sharee.files.uploads) == ["inbox/notes (redacted).txt"]
    owner.files.downloads.clear()
    report = redact_folder(owner, docs, redact=_never_called, max_bytes=NO_LIMIT)
    assert owner.files.downloads == []
    assert [result.detail for result in report.skipped].count("a redacted copy is already up to date") == 1


def test_a_copy_is_recorded_with_the_etag_the_file_had_before_its_content_was_read():
    """The file is looked up under the lock before its content is read.

    An edit in between leaves the record older than the file, so the next run writes a copy; looked up after, a
    copy of the older content would pass for current.
    """
    nc, docs = build_folder_tree([("docs/a.txt", b"one", "text/plain")])
    download = nc.files.download

    def read_then_edit(node):
        content = download(node)
        edit(nc, node.user_path, b"one edited as it was read")
        return content

    nc.files.download = read_then_edit
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    [value] = nc.appconfig_ex.values.values()
    assert json.loads(value)["etag"] != nc.files.nodes["docs/a.txt"].etag_unquoted
    nc.files.download = download
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.detail for result in report.redacted] == ["docs/a (redacted 2).txt"]


def test_a_single_file_action_decides_on_the_file_as_it_is_under_the_lock(monkeypatch):
    """The node an action started with can be older than its wait for the lock of the file.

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


class RecordsFailingFromTheSecondRead(FakeAppConfig):
    """``nc.appconfig_ex`` whose second ``get_values`` fails, as when Nextcloud stops answering after the run began."""

    def __init__(self):
        super().__init__()
        self.reads = 0

    def get_values(self, keys):
        self.reads += 1
        if self.reads == 2:
            self.calls.append(("get_values", list(keys)))
            raise NextcloudException(503, "Server error")
        return super().get_values(keys)


def test_a_file_whose_record_cannot_be_read_under_the_lock_is_left_to_the_next_run(caplog):
    """Nothing is written for it, so the next run redacts it once; the other files are not affected."""
    nc, docs = build_folder_tree([("docs/01.txt", b"one", "text/plain"), ("docs/02.txt", b"two", "text/plain")])
    nc.appconfig_ex = RecordsFailingFromTheSecondRead()
    with caplog.at_level(logging.ERROR, logger="batch"):
        report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [(result.node.name, result.detail) for result in report.failed] == [("01.txt", "[503] Server error")]
    assert [result.detail for result in report.redacted] == ["docs/02 (redacted).txt"]
    assert nc.files.downloads == ["docs/02.txt"]
    assert "Failed to redact docs/01.txt" in caplog.text
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert sorted(nc.files.uploads) == ["docs/01 (redacted).txt", "docs/02 (redacted).txt"] and report.failed == []


def test_an_original_moved_next_to_an_older_copy_is_redacted_again():
    """A move keeps the file id and the etag; the record names a copy that is not in the new folder."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    other = nc.files.add_dir("other")
    original = nc.files.add_file("docs/notes.txt", b"new", "text/plain")
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    nc.files.add_file("other/notes (redacted).txt", b"the copy of an older notes.txt", "text/plain", FakeFiles.ADDED_AT)
    moved = FsNode(
        "files/admin/other/notes.txt",
        fileid=original.info.fileid,
        file_id=original.file_id,
        mimetype="text/plain",
        size=3,
        content_length=3,
        last_modified=original.info.last_modified,
        etag=original.etag,
    )
    del nc.files.nodes["docs/notes.txt"]
    nc.files.nodes["other/notes.txt"] = moved
    nc.files.contents["other/notes.txt"] = b"new"
    nc.files.downloads.clear()

    report = redact_folder(nc, other, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.detail for result in report.redacted] == ["other/notes (redacted 2).txt"]
    assert nc.files.downloads == ["other/notes.txt"]
    assert nc.files.contents["other/notes (redacted).txt"] == b"the copy of an older notes.txt"


def test_an_original_moved_with_its_copy_stays_up_to_date():
    """The record names the copy by its file id, which a move keeps: a moved folder is not redacted twice."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    original = nc.files.add_file("docs/notes.txt", b"one", "text/plain")
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    copy = nc.files.nodes["docs/notes (redacted).txt"]
    moved = nc.files.add_dir("archive")
    for node, path in ((original, "archive/notes.txt"), (copy, "archive/notes (redacted).txt")):
        nc.files.nodes[path] = FsNode(
            f"files/admin/{path}",
            fileid=node.info.fileid,
            file_id=node.file_id,
            mimetype=node.info.mimetype,
            size=node.info.size,
            content_length=node.info.size,
            last_modified=node.info.last_modified,
            etag=node.etag,
        )
        nc.files.contents[path] = nc.files.contents[node.user_path]
        del nc.files.nodes[node.user_path]
    assert moved is not None and copy.file_id
    nc.files.downloads.clear()
    for _run in (1, 2):
        report = redact_folder(nc, moved, redact=_never_called, max_bytes=NO_LIMIT)
        assert [result.detail for result in report.skipped] == [
            "a redacted copy is never redacted again",
            "a redacted copy is already up to date",
        ]
    assert nc.files.downloads == [] and list(nc.files.uploads) == ["docs/notes (redacted).txt"]  # the first run's only


def test_a_hand_made_copy_in_the_place_of_the_copy_is_redacted_again():
    """A file that merely carries the name of the copy is not the copy: it has no record."""
    nc = FakeNc()
    docs = nc.files.add_dir("docs")
    original = nc.files.add_file("docs/notes.txt", b"one", "text/plain")
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    del nc.files.nodes["docs/notes (redacted).txt"]
    hand_made = nc.files.add_file("docs/notes (redacted).txt", b"written by hand", "text/plain", FakeFiles.UPLOADED_AT)
    assert original.etag_unquoted == nc.files.nodes["docs/notes.txt"].etag_unquoted  # the original did not change
    nc.files.downloads.clear()

    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.detail for result in report.redacted] == ["docs/notes (redacted 2).txt"]
    assert nc.files.contents["docs/notes (redacted).txt"] == b"written by hand" and hand_made.file_id


def test_the_record_names_the_copies_made_at_the_etag():
    """A copy that is made joins the record when its etag is the one remembered; another etag starts a new record."""
    nc, docs, original = _redacted_once()
    first = nc.files.nodes["docs/a (redacted).txt"]
    assert json.loads(nc.appconfig_ex.values[batch.RECORD_KEY_PREFIX + str(original.info.fileid)]) == {
        "etag": original.etag_unquoted,
        "copies": [first.file_id],
    }
    del nc.files.nodes["docs/a (redacted).txt"]
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    second = nc.files.nodes["docs/a (redacted).txt"]
    assert second.file_id != first.file_id
    assert json.loads(nc.appconfig_ex.values[batch.RECORD_KEY_PREFIX + str(original.info.fileid)]) == {
        "etag": original.etag_unquoted,
        "copies": [first.file_id, second.file_id],
    }
    edit(nc, "docs/a.txt", b"one edited")
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    [value] = nc.appconfig_ex.values.values()
    assert json.loads(value) == {
        "etag": nc.files.nodes["docs/a.txt"].etag_unquoted,
        "copies": [nc.files.nodes["docs/a (redacted 2).txt"].file_id],
    }


def test_a_record_that_cannot_be_read_does_not_count():
    """A record of another shape, as one of an older version of the app, makes the file neither fresh nor fail."""
    nc, docs, original = _redacted_once()
    nc.appconfig_ex.values[batch.RECORD_KEY_PREFIX + str(original.info.fileid)] = original.etag_unquoted
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.detail for result in report.redacted] == ["docs/a (redacted 2).txt"] and report.failed == []
    assert json.loads(nc.appconfig_ex.values[batch.RECORD_KEY_PREFIX + str(original.info.fileid)])["etag"] == (
        original.etag_unquoted
    )


class UnwritableRecords(FakeAppConfig):
    """``nc.appconfig_ex`` whose every write fails, as when Nextcloud cannot be reached for that one request."""

    def set_value(self, key, value, sensitive=None) -> None:
        self.calls.append(("set_value", key))
        raise NextcloudException(503, "Server error")


def test_a_failed_record_does_not_make_a_saved_copy_a_failure(caplog):
    """The copy is saved and right; only the next action cannot tell that it is current. The log says so."""
    nc, docs = build_folder_tree([("docs/a.txt", b"one", "text/plain")])
    store = nc.appconfig_ex
    nc.appconfig_ex = UnwritableRecords()
    with caplog.at_level(logging.WARNING, logger="batch"):
        report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.detail for result in report.redacted] == ["docs/a (redacted).txt"] and report.failed == []
    assert list(nc.files.uploads) == ["docs/a (redacted).txt"]
    assert caplog.record_tuples == [
        (
            "batch",
            logging.WARNING,
            "Saved the redacted copy docs/a (redacted).txt of docs/a.txt, but could not record "
            "the content it was made from ([503] Server error): the next action on the file writes another copy",
        ),
    ]
    # The copy has no record, so the next run writes one numbered copy; from then on the file is up to date.
    nc.appconfig_ex = store
    redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert sorted(nc.files.uploads) == ["docs/a (redacted 2).txt", "docs/a (redacted).txt"]
    nc.files.downloads.clear()
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert nc.files.downloads == []
    assert [result.detail for result in report.skipped].count("a redacted copy is already up to date") == 1


def test_an_upload_that_fails_writes_no_record():
    """A record without its copy would make a file up to date that has no current copy."""
    nc, docs = build_folder_tree([("docs/a.txt", b"one", "text/plain")])

    def failing_upload(path, content):
        raise NextcloudException(507, "Insufficient Storage")

    nc.files.upload = failing_upload
    report = redact_folder(nc, docs, redact=fake_redact, max_bytes=NO_LIMIT)
    assert [result.detail for result in report.failed] == ["[507] Insufficient Storage"]
    assert not any(method == "set_value" for method, _what in nc.appconfig_ex.calls)


def test_the_single_file_action_says_saved_when_only_the_record_failed(monkeypatch):
    nc = FakeNc()
    node = nc.files.add_file("notes.txt", b"one", "text/plain")
    nc.appconfig_ex = UnwritableRecords()
    monkeypatch.setattr(main, "redact_text", fake_redact)
    main.redact_file(nc, action_info(node, "file"))
    assert list(nc.files.uploads) == ["notes (redacted).txt"]
    assert nc.notifications.created == [("Redacted copy of notes.txt saved as notes (redacted).txt", "")]
    assert nc.logs == []


def test_the_progress_of_a_folder_run_is_debug_and_reaches_nextcloud_while_nextcloud_logs_debug():
    """The progress stays available to an administrator who turns Nextcloud's loglevel to debug."""
    posted = []
    with logging_to(posted, loglevel=0):
        main._log_batch_progress(3, 300, "c.txt")
    assert [(level, message) for _thread, level, message in posted] == [(LogLvl.DEBUG, "Redacting c.txt (3 of 300)")]


def test_a_folder_run_sends_its_warnings_and_nothing_per_file():
    """Each line sent is one request, so a run sends its warnings and errors only: nothing for a file that goes well."""
    nc, docs = build_folder_tree([(f"docs/{number:03d}.txt", b"one", "text/plain") for number in range(300)])
    nc.files.add_file("docs/huge.txt", b"x" * 100, "text/plain")
    nc.files.add_dir("docs/broken")
    nc.files.unlistable.add("docs/broken")
    posted = []
    with logging_to(posted):
        report = redact_folder(nc, docs, redact=fake_redact, on_progress=main._log_batch_progress, max_bytes=50)
    assert len(report.redacted) == 300 and len(report.skipped) == 1 and len(report.unreadable_folders) == 1
    not_listed = "Skipped docs/broken/: the folder could not be listed ([503] Storage is temporarily unavailable)"
    assert [(level, message) for _thread, level, message in posted] == [
        (LogLvl.WARNING, "Skipped docs/huge.txt: larger than 50 bytes"),
        (LogLvl.WARNING, not_listed),
    ]
