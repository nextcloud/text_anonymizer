# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Redacted copies of text files: the size limit, the name of the copy and what is remembered about a copy."""

import logging
import os
import posixpath
import re
import threading
from collections.abc import Callable, Iterable

from nc_py_api import NextcloudApp, NextcloudException
from nc_py_api.files import FsNode

LOGGER = logging.getLogger(__name__)

# Redacting a file of this size takes minutes and would monopolize the worker, so larger files are skipped.
DEFAULT_MAX_FILE_BYTES = 10 * 1024 * 1024  # 10 MiB
MAX_FILE_BYTES_ENV = "TEXT_ANONYMIZER_MAX_FILE_BYTES"

REDACTED_SUFFIX_RE = re.compile(r" \(redacted(?: \d+)?\)$")

# Every redacted copy remembers the etag its original had when the copy was made, in the key/value store of the
# ExApp in Nextcloud (``nc.appconfig_ex``): one record per original, under ``RECORD_KEY_PREFIX`` and its file id.
RECORD_KEY_PREFIX = "redacted_copy_etag/"
RECORDS_PER_REQUEST = 200

RedactFn = Callable[[str], str]


# Held from choosing the name of a copy until it is written: two file actions running at the same time in this
# process thus never write the same copy. The analysis runs outside of it.
COPY_LOCK = threading.Lock()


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
        return f"{size / (1024 * 1024):.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size} bytes"


def oversize_detail(size: int, max_bytes: int | None = None) -> str | None:
    """Return the reason ``size`` exceeds the limit, or ``None`` when the file may be redacted."""
    limit = max_file_bytes() if max_bytes is None else max_bytes
    if size > limit:
        return f"larger than {format_bytes(limit)}"
    return None


class NotUtf8Error(Exception):
    """The file is not UTF-8 encoded text."""


def download_text(nc: NextcloudApp, node: FsNode) -> str:
    """Return the content of the text file ``node``.

    Raises ``NotUtf8Error`` when ``node`` is not UTF-8 encoded text.
    """
    content = nc.files.download(node)
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError as e:
        raise NotUtf8Error(f"{node.user_path}: {e}") from e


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


def redacted_copy_path(nc: NextcloudApp, user_path: str) -> str:
    """Return a free path next to ``user_path`` for the redacted copy, e.g. ``notes (redacted).txt``.

    A taken candidate is numbered: an original that is redacted again while ``notes (redacted).txt``
    exists gets ``notes (redacted 2).txt``.
    """
    candidate = canonical_redacted_copy_path(user_path)
    counter = 2
    while path_exists(nc, candidate):
        candidate = _redacted_copy_path(user_path, f" (redacted {counter})")
        counter += 1
    return candidate


def _original_path(user_path: str) -> str:
    """The path of the file a redacted copy was made from, e.g. ``notes.txt`` for ``notes (redacted).txt``."""
    directory, name = posixpath.split(user_path)
    stem, ext = posixpath.splitext(name)
    return posixpath.join(directory, f"{REDACTED_SUFFIX_RE.sub('', stem)}{ext}")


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


def recorded_etags(nc: NextcloudApp, file_ids: Iterable[int]) -> dict[int, str]:
    """The etags remembered for the originals ``file_ids``, by file id; an original without a record is left out."""
    keys = [RECORD_KEY_PREFIX + str(file_id) for file_id in file_ids]
    recorded: dict[int, str] = {}
    for start in range(0, len(keys), RECORDS_PER_REQUEST):
        for record in nc.appconfig_ex.get_values(keys[start : start + RECORDS_PER_REQUEST]):
            recorded[int(record.key[len(RECORD_KEY_PREFIX) :])] = record.value
    return recorded


def redacted_copy_is_fresh(nc: NextcloudApp, node: FsNode) -> bool:
    """Whether ``node`` is already redacted and up to date, so an action on it is a no-op.

    A redacted copy is never redacted again, whatever its age. A regular file is fresh when a redacted copy of
    it exists and the etag remembered for it is the etag it has now, i.e. when a copy was made from the content
    the file still has. The modification time cannot tell that: a restored version or a file that a sync client
    uploaded with its old local timestamp changes the content and leaves the file no newer than its copy.
    """
    if is_redacted_copy(node.user_path):
        return True
    copies = redacted_copies_by_original(nc.files.listdir(posixpath.dirname(node.user_path)))
    if not copies.get(node.user_path):
        return False
    recorded = recorded_etags(nc, [node.info.fileid])
    return bool(node.etag_unquoted) and recorded.get(node.info.fileid) == node.etag_unquoted


def redact_file_copy(nc: NextcloudApp, node: FsNode, redact: RedactFn) -> str | None:
    """Write a redacted copy of ``node`` next to the original and return the copy's path.

    Returns ``None`` when a copy is up to date by then. The name of the copy is chosen after the analysis and while
    ``COPY_LOCK`` is held, until the copy is written.
    """
    if redacted_copy_is_fresh(nc, node):
        return None
    text = download_text(nc, node)
    redacted = redact(text)
    with COPY_LOCK:
        copy_path = redacted_copy_path(nc, node.user_path)
        nc.files.upload(copy_path, redacted)
    nc.appconfig_ex.set_value(RECORD_KEY_PREFIX + str(node.info.fileid), node.etag_unquoted)
    return copy_path
