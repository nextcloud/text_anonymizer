# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests of the logging setup: what the app logs reaches nextcloud.log, from a thread of its own."""

import asyncio
import contextlib
import logging
import logging.handlers
import threading
import time
from types import SimpleNamespace

import pytest
from nc_py_api.ex_app import LogLvl

import batch
import main


@contextlib.contextmanager
def logging_to(posted: list, stall: float = 0.0, gate: threading.Event | None = None, loglevel: int = 2):
    """Run ``configure_logging`` with what it would post to Nextcloud collected in ``posted`` instead.

    Each post is ``(thread id, level, message)`` and takes ``stall`` seconds. With a ``gate`` that is not set,
    every post waits for it, as it does for a Nextcloud that hangs. ``loglevel`` is the loglevel AppAPI publishes
    for Nextcloud (2 is its default). The loggers are restored and the sender stopped at the end.
    """

    class Nextcloud:
        def __init__(self):
            self.capabilities = {"app_api": {"loglevel": loglevel}}

        def log(self, level, message, fast_send=False):
            posted.append((threading.get_ident(), level, message))
            time.sleep(stall)
            if gate is not None:
                gate.wait(timeout=30)

    loggers = (main.LOGGER, batch.LOGGER)
    saved = [(logger, logger.handlers[:], logger.level) for logger in loggers]
    root = logging.getLogger()
    root_handlers, root_level = root.handlers[:], root.level
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("nc_py_api.ex_app.logger.NextcloudApp", lambda: Nextcloud())
        listener = main.configure_logging()
        main.log_at_nextcloud_level(SimpleNamespace(capabilities=Nextcloud().capabilities))
        try:
            yield
        finally:
            main.flush_logs(listener)
            for logger, handlers, level in saved:
                logger.handlers[:] = handlers
                logger.setLevel(level)
            root.handlers[:] = root_handlers
            root.setLevel(root_level)


def test_only_the_app_loggers_reach_nextcloud():
    """A library logs one line per request or per redaction; each line sent would be one more request."""
    posted = []
    with logging_to(posted):
        logging.getLogger("httpx").info(
            'HTTP Request: GET https://nextcloud/ocs/v2.php/tasks_provider/next "HTTP/1.1 204"'
        )
        logging.getLogger("presidio_analyzer.analyzer_engine").warning("Recognizer not added to registry")
        logging.getLogger("niquests").error("Connection failed")
        main.LOGGER.warning("Not redacting docs/: no file can be created in this folder")
    assert [(level, message) for _thread, level, message in posted] == [
        (LogLvl.WARNING, "Not redacting docs/: no file can be created in this folder"),
    ]
    # The root logger is left alone: it neither carries a handler to Nextcloud nor passes INFO.
    root = logging.getLogger()
    assert not any(isinstance(handler, logging.handlers.QueueHandler) for handler in root.handlers)
    assert root.level == logging.WARNING


def test_nothing_below_the_level_nextcloud_logs_at_is_sent(caplog):
    """Every line sent is one request, whatever its level, and Nextcloud drops a line below its loglevel after it."""
    posted = []
    with logging_to(posted, loglevel=2):
        main._log_batch_progress(3, 300, "c.txt")
        main.LOGGER.info("Skipped docs/a.txt: a line at INFO")
        main.LOGGER.warning("Skipped docs/huge.txt: larger than 10.0 MB")
    assert [(level, message) for _thread, level, message in posted] == [
        (LogLvl.WARNING, "Skipped docs/huge.txt: larger than 10.0 MB"),
    ]
    # The lower lines are not produced at all at this level, so no handler could send or show one.
    assert "Redacting c.txt (3 of 300)" not in caplog.text
    assert "a line at INFO" not in caplog.text
    assert "Skipped docs/huge.txt: larger than 10.0 MB" in caplog.text


def test_the_app_logs_at_each_level_nextcloud_logs_at():
    posted = []
    with logging_to(posted, loglevel=3):
        main.LOGGER.warning("Skipped docs/huge.txt: larger than 10.0 MB")
        main.LOGGER.error("Failed to redact docs/a.txt")
    assert [level for _thread, level, _message in posted] == [LogLvl.ERROR]


def test_at_the_fatal_loglevel_only_fatal_lines_are_sent():
    """AppAPI publishes the loglevel of Nextcloud, 0 to 4; at 4 Nextcloud keeps fatal lines only."""
    posted = []
    with logging_to(posted, loglevel=4):
        main.LOGGER.warning("Skipped docs/huge.txt: larger than 10.0 MB")
        main.LOGGER.error("Failed to redact docs/a.txt")
        main.LOGGER.critical("The app cannot go on")
    assert [(level, message) for _thread, level, message in posted] == [(LogLvl.FATAL, "The app cannot go on")]


def test_an_action_logs_at_the_level_nextcloud_publishes_to_its_user(monkeypatch):
    """AppAPI publishes the loglevel in the capabilities it answers a logged-in user, not to a session without one."""
    nc = SimpleNamespace(capabilities={"app_api": {"version": "35.0.0"}}, set_user=lambda _user_id: None)
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)
    with logging_to([]):
        nc.capabilities = {"app_api": {"version": "35.0.0"}}  # as answered while no user is set, at the startup
        main.process_files("admin", [], lambda _nc, _file_info: None, "redacted")
        assert (main.LOGGER.level, batch.LOGGER.level) == (logging.WARNING, logging.WARNING)
        nc.capabilities = {"app_api": {"loglevel": 0}}
        main.process_files("admin", [], lambda _nc, _file_info: None, "redacted")
        assert (main.LOGGER.level, batch.LOGGER.level) == (logging.DEBUG, logging.DEBUG)


def test_no_line_is_posted_from_the_event_loops_thread():
    """The poller logs its errors on the event loop; the loop must not wait for the request that follows."""
    posted = []
    loop_thread = []

    async def scenario():
        loop_thread.append(threading.get_ident())
        loop = asyncio.get_running_loop()
        gaps = []

        async def ticker():
            last = loop.time()
            for _ in range(30):
                await asyncio.sleep(0.01)
                now = loop.time()
                gaps.append(now - last)
                last = now

        ticks = asyncio.create_task(ticker())
        await asyncio.sleep(0.05)
        main.LOGGER.error("Failed to fetch or process the next task")
        await ticks
        return max(gaps)

    # Each post takes 0.3 seconds, as it does for a Nextcloud that is slow to answer.
    with logging_to(posted, stall=0.3):
        worst_gap = asyncio.run(scenario())
    assert posted and posted[0][0] != loop_thread[0]
    assert worst_gap < 0.25


def test_the_traceback_of_a_failure_reaches_nextcloud():
    """The lines sent while the app runs name the file that failed and carry the traceback of the failure."""
    posted = []
    with logging_to(posted):
        try:
            raise ValueError("boom")
        except ValueError:
            main.LOGGER.exception("Failed to redact docs/a.txt")
    [(level, message)] = [(level, message) for _thread, level, message in posted]
    assert level == LogLvl.ERROR
    assert message.startswith("Failed to redact docs/a.txt\nTraceback (most recent call last):")
    assert message.rstrip().endswith("ValueError: boom")


def test_a_full_queue_drops_new_lines_without_an_error(capsys):
    """The queue fills while Nextcloud does not answer or when lines come in a burst; a line more must not block."""
    posted = []
    gate = threading.Event()
    with logging_to(posted, gate=gate):
        for number in range(main.LOG_QUEUE_SIZE + 10):
            main.LOGGER.warning("Skipped f%d.txt: too large", number)
        gate.set()
    assert main.LOG_QUEUE_SIZE <= len(posted) <= main.LOG_QUEUE_SIZE + 1
    assert "Logging error" not in capsys.readouterr().err


def test_the_shutdown_does_not_wait_for_a_hanging_request():
    """A post that never gets an answer must not hold up the shutdown of the app."""
    posted = []
    gate = threading.Event()
    clock = time.monotonic()
    with logging_to(posted, gate=gate):
        main.LOGGER.warning("Skipped a.txt: too large")
        # The sending thread has taken the line and now waits for its answer.
        deadline = time.monotonic() + 5
        while not posted and time.monotonic() < deadline:
            time.sleep(0.01)
        assert posted
    elapsed = time.monotonic() - clock
    gate.set()
    assert main.LOG_FLUSH_SECONDS <= elapsed < main.LOG_FLUSH_SECONDS + 2


def test_lifespan_flushes_the_logs_after_the_worker_ended(monkeypatch):
    """Lines of the worker's last moments are sent too: the sender stops only after the worker."""
    events = []
    listener = object()
    monkeypatch.setattr(main, "configure_logging", lambda: events.append("configured") or listener)
    monkeypatch.setattr(main, "flush_logs", lambda sender: events.append("flushed" if sender is listener else "other"))
    monkeypatch.setattr(main, "set_handlers", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(main, "NextcloudApp", lambda: SimpleNamespace(enabled_state=True))
    # The thread of the init is not under test here: unpatched, it outlives the test and dies in the stub.
    monkeypatch.setattr(main, "resume_init", lambda nc: None)
    monkeypatch.setattr(main, "SHUTDOWN", threading.Event())

    async def worker():
        events.append("worker started")
        while not main.SHUTDOWN.is_set():
            await asyncio.sleep(0.01)
        events.append("worker ended")

    monkeypatch.setattr(main, "process_tasks", worker)

    async def run():
        async with main.lifespan(main.APP):
            events.append("app up")

    asyncio.run(run())
    # The worker task starts when the event loop next runs, i.e. after the app is up.
    assert events == ["configured", "app up", "worker started", "worker ended", "flushed"]


def test_lifespan_flushes_the_logs_also_when_the_worker_raises(monkeypatch):
    """The lines the worker queued before it died are sent too: the flush does not depend on how the worker ended."""
    events = []
    listener = object()
    monkeypatch.setattr(main, "configure_logging", lambda: events.append("configured") or listener)
    monkeypatch.setattr(main, "flush_logs", lambda sender: events.append("flushed" if sender is listener else "other"))
    monkeypatch.setattr(main, "set_handlers", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(main, "NextcloudApp", lambda: SimpleNamespace(enabled_state=True))
    # The thread of the init is not under test here: unpatched, it outlives the test and dies in the stub.
    monkeypatch.setattr(main, "resume_init", lambda nc: None)
    monkeypatch.setattr(main, "SHUTDOWN", threading.Event())

    async def worker():
        events.append("worker started")
        await asyncio.sleep(0.01)
        raise RuntimeError("the worker died")

    monkeypatch.setattr(main, "process_tasks", worker)

    async def run():
        async with main.lifespan(main.APP):
            events.append("app up")

    with pytest.raises(RuntimeError, match="the worker died"):
        asyncio.run(run())
    assert events == ["configured", "app up", "worker started", "flushed"]
