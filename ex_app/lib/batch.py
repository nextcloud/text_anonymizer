# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The copies of the Files actions: batch redaction with its guards and results, and pseudonymized copies."""

import functools
import json
import logging
import os
import posixpath
import re
import threading
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field

from anonymizer import pseudonymize_text, redact_text
from config import Settings
from nc_py_api import NextcloudApp, NextcloudException
from nc_py_api.files import FsNode
from niquests import RequestException

LOGGER = logging.getLogger(__name__)

# What a request to Nextcloud raises when it fails. nc_py_api raises a NextcloudException for an error status and
# for the read timeout of an OCS request; every other failure comes from its HTTP client as it is, such as a
# refused or broken connection, a protocol error or the timeout of a WebDAV request.
REQUEST_ERRORS = (NextcloudException, RequestException)

# The sentence of a notification for a request that failed, by what went wrong. A notification is fetched by every
# client of the user, so it never carries the text of the exception: that names the user and the path of the request
# and goes to the log of Nextcloud.
FAILURE_SENTENCES = {
    403: "You do not have permission for this in this folder.",
    423: "The file is locked. Try again later.",
    507: "There is not enough free space for the copy.",
    404: "The file or its folder no longer exists.",
    409: "The file or its folder no longer exists.",
}
UNREACHABLE = "Nextcloud could not be reached or is busy. Try again later."
UNEXPECTED = "An unexpected error occurred. The administrator can find the details in the Nextcloud log."


def failure_message(error: Exception) -> str:
    """The sentence a Files action notifies the user with when a request fails with ``error``."""
    if isinstance(error, NextcloudException):
        if error.status_code in FAILURE_SENTENCES:
            return FAILURE_SENTENCES[error.status_code]
        # 408 is the read timeout of an OCS request, raised as a NextcloudException; 429 is too many requests.
        if error.status_code >= 500 or error.status_code in (408, 429):
            return UNREACHABLE
        return UNEXPECTED
    if isinstance(error, RequestException):
        return UNREACHABLE
    return UNEXPECTED


# Redacting a file of this size takes minutes and would monopolize the worker, so larger files are skipped.
DEFAULT_MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_FILE_BYTES_ENV = "TEXT_ANONYMIZER_MAX_FILE_BYTES"

REDACTED_SUFFIX_RE = re.compile(r" \(redacted(?: \d+)?\)$")
PSEUDONYMIZED_SUFFIX_RE = re.compile(r" \(pseudonymized(?: \d+)?\)$")
MAPPING_SUFFIX = ".mapping.json"

# Every original remembers the etag it had when its redacted copies were made and which files those copies are, in the
# key/value store of the ExApp in Nextcloud (``nc.appconfig_ex``): one record per original, under
# ``RECORD_KEY_PREFIX`` and its file id.
RECORD_KEY_PREFIX = "redacted_copy_etag/"
RECORDS_PER_REQUEST = 200

# Structured-text types are accepted beyond text/* so exports such as JSON and YAML are covered too.
TEXT_MIMES = frozenset(
    {
        "application/ecmascript",
        "application/javascript",
        "application/json",
        "application/toml",
        "application/x-sh",
        "application/x-shellscript",
        "application/x-yaml",
        "application/xml",
        "application/yaml",
    }
)
TEXT_MIME_SUFFIXES = ("+json", "+xml", "+yaml", "+yml")
# An SVG ends in "+xml" but is a drawing: redaction would rewrite its namespace URL and path data.
NON_TEXT_MIMES = frozenset({"image/svg+xml"})

RedactFn = Callable[[str], str]
ProgressCallback = Callable[[int, int, str], None]

STATUS_REDACTED = "redacted"
STATUS_PSEUDONYMIZED = "pseudonymized"
STATUS_FAILED = "failed"
STATUS_SKIPPED = "skipped"


@functools.cache
def max_file_bytes() -> int:
    raw = os.environ.get(MAX_FILE_BYTES_ENV, "")
    if not raw:
        return DEFAULT_MAX_FILE_BYTES
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        LOGGER.warning("Invalid %s=%r, using the default of %d bytes", MAX_FILE_BYTES_ENV, raw, DEFAULT_MAX_FILE_BYTES)
        return DEFAULT_MAX_FILE_BYTES
    return value


def format_bytes(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MiB"
    if size >= 1024:
        return f"{size / 1024:.1f} KiB"
    return f"{size} bytes"


def _limit(max_bytes: int | None) -> int:
    """``max_bytes``, or the configured limit when it is ``None``."""
    return max_file_bytes() if max_bytes is None else max_bytes


def oversize_detail(size: int, max_bytes: int | None = None) -> str | None:
    """Return the reason ``size`` exceeds the limit, or ``None`` when the file may be redacted."""
    limit = _limit(max_bytes)
    if size > limit:
        return f"larger than {format_bytes(limit)}"
    return None


class OversizeFileError(Exception):
    """A file over the size limit when its content would be read; ``reason`` names the limit."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class NotUtf8Error(Exception):
    """The file is not UTF-8 encoded text."""


def _check_size(node: FsNode, max_bytes: int | None = None) -> None:
    """Raise ``OversizeFileError`` when ``node`` is over ``max_bytes`` (the configured limit by default)."""
    reason = oversize_detail(node.info.size, max_bytes)
    if reason is not None:
        raise OversizeFileError(reason)


def _error_detail(error: Exception) -> str:
    """The message of ``error``, or its class name when it has none."""
    return str(error) or error.__class__.__name__


def download_text(nc: NextcloudApp, node: FsNode) -> str:
    """Return the content of the text file ``node``.

    Raises ``NotUtf8Error`` when ``node`` is not UTF-8 encoded text.
    """
    content = nc.files.download(node)
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError as e:
        raise NotUtf8Error(f"{node.user_path}: {e}") from e


def is_text_mime(mimetype: str) -> bool:
    """Whether a DAV-reported MIME type holds redactable text (text/* plus structured-text types)."""
    mime = (mimetype or "").lower()
    if mime in NON_TEXT_MIMES:
        return False
    return mime.startswith("text/") or mime in TEXT_MIMES or mime.endswith(TEXT_MIME_SUFFIXES)


def path_exists(nc: NextcloudApp, user_path: str) -> bool:
    try:
        nc.files.by_path(user_path)
    except NextcloudException as e:
        # WebDAV lookups raise a plain NextcloudException for a missing path, not NextcloudExceptionNotFound.
        if e.status_code == 404:
            return False
        raise
    return True


def _redacted_copy_path(user_path: str, suffix: str) -> str:
    """The path of a redacted copy of ``user_path`` whose name carries ``suffix``, e.g. `` (redacted 2)``."""
    directory, name = posixpath.split(user_path)
    stem, ext = posixpath.splitext(name)
    stem = REDACTED_SUFFIX_RE.sub("", stem)
    return posixpath.join(directory, f"{stem}{suffix}{ext}")


def canonical_redacted_copy_path(user_path: str) -> str:
    """The first candidate path for the redacted copy of ``user_path``, e.g. ``notes (redacted).txt``."""
    return _redacted_copy_path(user_path, " (redacted)")


def _free_copy_path(user_path: str, taken: Callable[[str], bool]) -> str:
    """The first candidate path for the redacted copy of ``user_path`` that ``taken`` does not report as taken."""
    candidate = canonical_redacted_copy_path(user_path)
    counter = 2
    while taken(candidate):
        candidate = _redacted_copy_path(user_path, f" (redacted {counter})")
        counter += 1
    return candidate


def redacted_copy_path(nc: NextcloudApp, user_path: str) -> str:
    """Return a free path next to ``user_path`` for the redacted copy, e.g. ``notes (redacted).txt``.

    A taken candidate is numbered: an original that is redacted again while ``notes (redacted).txt``
    exists gets ``notes (redacted 2).txt``.
    """
    return _free_copy_path(user_path, lambda candidate: path_exists(nc, candidate))


def _original_path(user_path: str) -> str:
    """The path of the file a redacted copy was made from, e.g. ``notes.txt`` for ``notes (redacted).txt``."""
    return _redacted_copy_path(user_path, "")


def is_redacted_copy(user_path: str) -> bool:
    """Whether the file at ``user_path`` is named like a redacted copy, e.g. ``notes (redacted 2).txt``."""
    return REDACTED_SUFFIX_RE.search(posixpath.splitext(posixpath.basename(user_path))[0]) is not None


def redacted_copies_by_original(nodes: Iterable[FsNode]) -> dict[str, list[FsNode]]:
    """The redacted copies among ``nodes``, keyed by the path of the original each was made from."""
    copies: dict[str, list[FsNode]] = {}
    for node in nodes:
        if not node.is_dir and is_redacted_copy(node.user_path):
            copies.setdefault(_original_path(node.user_path), []).append(node)
    return copies


@dataclass(frozen=True)
class CopyRecord:
    """What is remembered about the redacted copies of one original."""

    etag: str
    """The etag the original had when its copies were made."""
    copy_ids: tuple[str, ...]
    """The full file ids (``FsNode.file_id``) of the copies made at that etag, wherever they are."""


def record_key(node: FsNode) -> str:
    return RECORD_KEY_PREFIX + str(node.info.fileid)


def copy_records(nc: NextcloudApp, nodes: Iterable[FsNode]) -> dict[int, CopyRecord]:
    """The records of ``nodes``, by file id; a file without a record, or with one that cannot be read, is left out."""
    keys = [record_key(node) for node in nodes]
    records: dict[int, CopyRecord] = {}
    for start in range(0, len(keys), RECORDS_PER_REQUEST):
        for record in nc.appconfig_ex.get_values(keys[start : start + RECORDS_PER_REQUEST]):
            with suppress(ValueError, KeyError, TypeError):
                data = json.loads(record.value)
                records[int(record.key[len(RECORD_KEY_PREFIX) :])] = CopyRecord(
                    data["etag"], tuple(str(copy_id) for copy_id in data["copies"])
                )
    return records


def remember_copy(nc: NextcloudApp, node: FsNode, copy: FsNode, record: CopyRecord | None) -> None:
    """Remember ``copy`` as made from the content ``node`` has now, next to the copies made at that etag already."""
    made = record.copy_ids if record is not None and record.etag == node.etag_unquoted else ()
    value = json.dumps({"etag": node.etag_unquoted, "copies": [*made, copy.file_id]})
    nc.appconfig_ex.set_value(record_key(node), value)


def redacted_copy_is_fresh(node: FsNode, copies: dict[str, list[FsNode]], record: CopyRecord | None) -> bool:
    """Whether ``node`` is already redacted and up to date, so an action on it is a no-op.

    A redacted copy is never redacted again, whatever its age. A regular file is fresh when one of the redacted copies
    of it in ``copies`` (the index of the listing of its folder, see ``redacted_copies_by_original``) is among those
    that ``record`` names, i.e. a copy the app made, and ``record`` carries the etag the file has now, i.e. a copy
    was made from the content the file still has. The modification time cannot tell that: a restored version or a
    file that a sync client uploaded with its old local timestamp changes the content and leaves the file no newer
    than its copy. ``record`` is what ``copy_records`` returned for the file; ``None`` when nothing is remembered.
    """
    if is_redacted_copy(node.user_path):
        return True
    if record is None or not node.etag_unquoted or record.etag != node.etag_unquoted:
        return False
    return any(copy.file_id in record.copy_ids for copy in copies.get(node.user_path, []))


@dataclass
class FileResult:
    node: FsNode
    status: str
    detail: str = ""
    """Copy path for redacted files, skip reason or error message otherwise."""


@dataclass
class BatchReport:
    folder_name: str
    results: list[FileResult] = field(default_factory=list)
    unreadable_folders: list[FsNode] = field(default_factory=list)
    """Subfolders that could not be listed; their files are not part of the results."""

    def _with_status(self, status: str) -> list[FileResult]:
        return [result for result in self.results if result.status == status]

    @property
    def redacted(self) -> list[FileResult]:
        return self._with_status(STATUS_REDACTED)

    @property
    def pseudonymized(self) -> list[FileResult]:
        return self._with_status(STATUS_PSEUDONYMIZED)

    @property
    def written(self) -> list[FileResult]:
        """The files a copy was written for, redacted or pseudonymized."""
        return self.redacted + self.pseudonymized

    @property
    def failed(self) -> list[FileResult]:
        return self._with_status(STATUS_FAILED)

    @property
    def skipped(self) -> list[FileResult]:
        return self._with_status(STATUS_SKIPPED)

    @property
    def processed_count(self) -> int:
        return len(self.written) + len(self.failed)

    @property
    def found_any(self) -> bool:
        return bool(self.results or self.unreadable_folders)


def oversize_result(node: FsNode, reason: str) -> FileResult:
    """The result for a file over the limit, and the warning in the log that names it."""
    LOGGER.warning("Skipped %s: %s", node.user_path, reason)
    return FileResult(node, STATUS_SKIPPED, reason)


def collect_text_files(
    nc: NextcloudApp, folder: FsNode, max_bytes: int
) -> tuple[list[FsNode], list[FileResult], dict[str, list[FsNode]], list[FsNode]]:
    """Recursively collect text files under ``folder`` as ``(processable, oversize-skipped, redacted-copies, unreadable)``.

    Non-text files are ignored outright; text files over ``max_bytes`` are reported so each can be warned about.
    ``redacted-copies`` holds every redacted copy found, keyed by the path of its original. ``unreadable`` holds the
    subfolders that could not be listed; their files are left out. An error on ``folder`` itself propagates.
    """
    files: list[FsNode] = []
    oversize: list[FileResult] = []
    copies: dict[str, list[FsNode]] = {}
    unreadable: list[FsNode] = []
    folders = [folder]
    while folders:
        current = folders.pop()
        try:
            nodes = nc.files.listdir(current)
        except REQUEST_ERRORS as e:
            if current is folder:
                raise
            LOGGER.warning("Skipped %s: the folder could not be listed (%s)", current.user_path, e)
            unreadable.append(current)
            continue
        for original, found in redacted_copies_by_original(nodes).items():
            copies.setdefault(original, []).extend(found)
        for node in nodes:
            if node.is_dir:
                folders.append(node)
            elif is_text_mime(node.info.mimetype):
                reason = oversize_detail(node.info.size, max_bytes)
                if reason is None:
                    files.append(node)
                else:
                    oversize.append(oversize_result(node, reason))
    files.sort(key=lambda node: node.user_path)
    oversize.sort(key=lambda result: result.node.user_path)
    return files, oversize, copies, unreadable


# An original is redacted while the lock of its file id is held, so that two actions on the same file, such as
# a folder run and a file action on a file of that folder, never write the same copy. The locks live in this
# process only: they cover the actions that run in the threads of one ExApp process.
_FILE_LOCKS: dict[int, tuple[threading.Lock, int]] = {}
_FILE_LOCKS_GUARD = threading.Lock()


@contextmanager
def _file_lock(file_id: int) -> Iterator[None]:
    """Hold the lock of the file while the block runs; the lock goes once its last holder and waiter are gone."""
    with _FILE_LOCKS_GUARD:
        lock, users = _FILE_LOCKS.get(file_id, (threading.Lock(), 0))
        _FILE_LOCKS[file_id] = (lock, users + 1)
    try:
        with lock:
            yield
    finally:
        with _FILE_LOCKS_GUARD:
            lock, users = _FILE_LOCKS[file_id]
            if users == 1:
                del _FILE_LOCKS[file_id]
            else:
                _FILE_LOCKS[file_id] = (lock, users - 1)


def redact_file_copy(
    nc: NextcloudApp,
    node: FsNode,
    redact: RedactFn,
    copies: dict[str, list[FsNode]] | None = None,
    max_bytes: int | None = None,
) -> str | None:
    """Write a redacted copy of ``node`` next to the original and return the copy's path.

    Returns ``None`` when a copy is up to date by then. Everything that decides is read under the lock of the
    original, as another action on the file may have happened since ``node`` was found and while the lock was
    waited for: the record as it is now, which the new copy is added to, and the file itself, so that the record
    carries the etag of the content that is copied. Without ``copies`` the folder is listed to find the copies of
    the file, and the file is taken from that listing. With ``copies``, the index of the listing that found
    ``node`` (a folder run), the file is looked up again, and the folder is listed again only if a copy appeared
    since, i.e. if the first free path is no longer the one that index announces.

    Raises ``OversizeFileError`` when the file is over ``max_bytes`` (the configured limit by default), as it was
    given or as it is found under the lock: nothing is read then.
    """
    _check_size(node, max_bytes)
    with _file_lock(node.info.fileid):
        record = copy_records(nc, [node]).get(node.info.fileid)
        if copies is None:
            nodes = nc.files.listdir(posixpath.dirname(node.user_path))
            copies = redacted_copies_by_original(nodes)
            node = next((found for found in nodes if found.info.fileid == node.info.fileid), node)
            if redacted_copy_is_fresh(node, copies, record):
                return None
            copy_path = redacted_copy_path(nc, node.user_path)
        else:
            # The listing of a folder run can be a while ago: the file as it is now decides whether a copy is up
            # to date and which etag the new copy is recorded with.
            node = nc.files.by_path(node.user_path)
            copy_path = redacted_copy_path(nc, node.user_path)
            taken = {copy.user_path for copy in copies.get(node.user_path, [])}
            if copy_path != _free_copy_path(node.user_path, taken.__contains__):
                # A copy appeared since the listing: decide again, on the folder as it is now.
                copies = redacted_copies_by_original(nc.files.listdir(posixpath.dirname(node.user_path)))
                if redacted_copy_is_fresh(node, copies, record):
                    return None
        # The file is looked up before its content is read: a change in between leaves the record older than the
        # file, so the next action writes one more copy; looked up after, a copy of the older content would be
        # taken for current.
        _check_size(node, max_bytes)
        text = download_text(nc, node)
        copy = nc.files.upload(copy_path, redact(text))
        try:
            remember_copy(nc, node, copy, record)
        except Exception as e:
            # The copy is saved and right; without its record the next action writes one more, as for any file
            # without a record.
            LOGGER.warning(
                "Saved the redacted copy %s of %s, but could not record the content it was made from (%s): "
                "the next action on the file writes another copy",
                copy_path,
                node.user_path,
                e,
            )
        return copy_path


def redact_folder(
    nc: NextcloudApp,
    folder: FsNode,
    redact: RedactFn | None = None,
    on_progress: ProgressCallback | None = None,
    max_bytes: int | None = None,
) -> BatchReport:
    """Redact every text file under ``folder`` recursively, writing each copy next to its original.

    Files are processed one at a time; a failing file is recorded and the run continues, so files redacted
    before the failure keep their copies. A subfolder that cannot be listed is recorded too and its files are
    left out. A redacted copy is skipped whatever its age, and a file is skipped too when a redacted copy of it was
    made from the content it still has, i.e. while the etag remembered for the file is the one it has now, so a
    repeated action on an unchanged folder is a no-op. A file over ``max_bytes`` is skipped and reported, at the
    listing or, in case it grew since, when it is read. ``on_progress`` is called with ``(index, total, filename)``
    before each file is processed.
    """
    if redact is None:
        redact = redact_text
    limit = _limit(max_bytes)
    files, oversize, copies, unreadable = collect_text_files(nc, folder, limit)
    report = BatchReport(folder_name=folder.name, results=oversize, unreadable_folders=unreadable)
    # Every original needs its record, also one with no copy in this folder: another user may hold a current copy.
    try:
        records = copy_records(nc, [node for node in files if not is_redacted_copy(node.user_path)])
    except REQUEST_ERRORS as e:
        # Without the records a file with a copy can be neither redacted again nor taken for done.
        LOGGER.warning(
            "Could not read what is remembered about the files of %s (%s)",
            folder.user_path,
            e,
            exc_info=not isinstance(e, NextcloudException),
        )
        records = {}
        for node in files:
            if node.user_path in copies and not is_redacted_copy(node.user_path):
                LOGGER.warning("Failed to redact %s: %s", node.user_path, e)
                report.results.append(FileResult(node, STATUS_FAILED, _error_detail(e)))
        files = [node for node in files if node.user_path not in copies or is_redacted_copy(node.user_path)]
    for index, node in enumerate(files, 1):
        if on_progress is not None:
            on_progress(index, len(files), node.name)
        try:
            if is_redacted_copy(node.user_path):
                report.results.append(FileResult(node, STATUS_SKIPPED, "a redacted copy is never redacted again"))
                continue
            if redacted_copy_is_fresh(node, copies, records.get(node.info.fileid)):
                report.results.append(FileResult(node, STATUS_SKIPPED, "a redacted copy is already up to date"))
                continue
            detail = redact_file_copy(nc, node, redact, copies, limit)
        except OversizeFileError as e:
            report.results.append(oversize_result(node, e.reason))
        except NotUtf8Error:
            report.results.append(FileResult(node, STATUS_FAILED, "not a UTF-8 encoded text file"))
        except Exception as e:
            LOGGER.exception("Failed to redact %s", node.user_path)
            report.results.append(FileResult(node, STATUS_FAILED, _error_detail(e)))
        else:
            if detail is None:
                report.results.append(FileResult(node, STATUS_SKIPPED, "a redacted copy is already up to date"))
            else:
                report.results.append(FileResult(node, STATUS_REDACTED, detail))
    return report


def copy_paths(nc: NextcloudApp, user_path: str, kind: str, companions: tuple[str, ...] = ()) -> tuple[str, ...]:
    """Return free paths next to ``user_path`` for its ``kind`` copy and for the ``companions`` written beside it.

    The copy is e.g. ``notes (redacted).txt`` or ``notes (pseudonymized).txt``; copying an existing copy such as
    ``notes (redacted).txt`` yields ``notes (redacted 2).txt``. Each companion extends the copy's name, e.g.
    ``.mapping.json`` names ``notes (pseudonymized).txt.mapping.json``, so a companion is recognized by its copy's
    name. The number is the first that leaves the copy and every companion free.
    """
    directory, name = posixpath.split(user_path)
    stem, ext = posixpath.splitext(name)
    stem = re.sub(rf" \({re.escape(kind)}(?: \d+)?\)$", "", stem)
    number = 1
    while True:
        copy_stem = f"{stem} ({kind})" if number == 1 else f"{stem} ({kind} {number})"
        paths = tuple(posixpath.join(directory, copy_stem + ext + suffix) for suffix in ("", *companions))
        if not any(path_exists(nc, path) for path in paths):
            return paths
        number += 1


def pseudonymized_copy_paths(nc: NextcloudApp, user_path: str) -> tuple[str, str]:
    """Return free paths for the pseudonymized copy, e.g. ``notes (pseudonymized).txt``, and for its mapping."""
    return copy_paths(nc, user_path, "pseudonymized", (MAPPING_SUFFIX,))


def is_pseudonymized_output(user_path: str) -> bool:
    """Whether the file at ``user_path`` is named like a pseudonymized copy or its mapping."""
    name = posixpath.basename(user_path).removesuffix(MAPPING_SUFFIX)
    return PSEUDONYMIZED_SUFFIX_RE.search(posixpath.splitext(name)[0]) is not None


# Held from choosing the name of a copy until the copy, and with a pseudonymized copy its mapping, is written: two
# actions running at the same time in this process thus never write the same file. The analysis runs outside of it.
COPY_WRITE_LOCK = threading.Lock()


class OrphanedCopyError(Exception):
    """A pseudonymized copy stays without its mapping: the mapping could not be written and the copy not removed."""

    def __init__(self, copy_path: str, mapping_error: Exception):
        super().__init__(f"its mapping failed with {mapping_error}, and the copy could not be removed")
        self.copy_path = copy_path


def pseudonymize_node(nc: NextcloudApp, node: FsNode, settings: Settings) -> tuple[str, str]:
    """Write a pseudonymized copy of the text file ``node`` and the mapping beside it; return both paths.

    The entities are detected with ``settings``. Raises ``OversizeFileError`` when ``node`` is over the size limit,
    before anything is read, and ``NotUtf8Error`` when it is not UTF-8 encoded text.
    The names of the pair are chosen after the analysis and while ``COPY_WRITE_LOCK`` is held, until both files are
    written: two actions of this process never share a mapping file, and a mapping belongs to the copy written with
    it. When the mapping cannot be written, the copy is removed again, as it is of no use without its mapping; when
    that fails too, ``OrphanedCopyError`` names the copy that stayed, and a later attempt writes the pair under the
    next free names.
    """
    _check_size(node)
    text = download_text(nc, node)
    # The Files actions have no language input, so the text decides its language, as for a redacted copy.
    pseudonymized, mapping = pseudonymize_text(text, language=None, foreign_identifiers=True, settings=settings)
    with COPY_WRITE_LOCK:
        copy_path, mapping_path = pseudonymized_copy_paths(nc, node.user_path)
        nc.files.upload(copy_path, pseudonymized)
        try:
            nc.files.upload(mapping_path, json.dumps(mapping, ensure_ascii=False, indent=2))
        except Exception as mapping_error:
            try:
                nc.files.delete(copy_path)
            except Exception as delete_error:
                LOGGER.warning(
                    "Could not remove the pseudonymized copy %s after its mapping failed with %s: %s",
                    copy_path,
                    mapping_error,
                    delete_error,
                )
                raise OrphanedCopyError(copy_path, mapping_error) from mapping_error
            raise
    return copy_path, mapping_path


def pseudonymize_folder(
    nc: NextcloudApp,
    folder: FsNode,
    settings: Settings,
    on_progress: ProgressCallback | None = None,
    max_bytes: int | None = None,
) -> BatchReport:
    """Write a pseudonymized copy and its mapping next to every text file under ``folder`` recursively.

    Files are processed one at a time with ``pseudonymize_node``; a failing file is recorded and the run continues. A
    subfolder that cannot be listed is recorded too and its files are left out. The pseudonymized copies and their
    mappings are skipped, and so is a file over ``max_bytes``. ``on_progress`` is called with
    ``(index, total, filename)`` before each file is processed.
    """
    limit = _limit(max_bytes)
    files, oversize, _copies, unreadable = collect_text_files(nc, folder, limit)
    report = BatchReport(folder_name=folder.name, results=oversize, unreadable_folders=unreadable)
    for index, node in enumerate(files, 1):
        if on_progress is not None:
            on_progress(index, len(files), node.name)
        if is_pseudonymized_output(node.user_path):
            report.results.append(FileResult(node, STATUS_SKIPPED, "a pseudonymized copy is never pseudonymized again"))
            continue
        try:
            copy_path, _mapping_path = pseudonymize_node(nc, node, settings)
        except OversizeFileError as e:
            report.results.append(oversize_result(node, e.reason))
        except NotUtf8Error:
            report.results.append(FileResult(node, STATUS_FAILED, "not a UTF-8 encoded text file"))
        except Exception as e:
            LOGGER.exception("Failed to pseudonymize %s", node.user_path)
            report.results.append(FileResult(node, STATUS_FAILED, _error_detail(e)))
        else:
            report.results.append(FileResult(node, STATUS_PSEUDONYMIZED, copy_path))
    return report
