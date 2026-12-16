# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests for the download of the GLiNER model while AppAPI initialises the app."""

import asyncio
import json
import logging
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import anonymizer
import main
import pytest
from fastapi import BackgroundTasks
from nc_py_api import NextcloudException, NextcloudExceptionNotFound

TOKENIZER = "microsoft/mdeberta-v3-base"
# What a dry run of the download reports: one big file and three small ones.
MODEL_FILES = [SimpleNamespace(file_size=size) for size in (1_500_000, 2_000, 700, 300)]


class FakeNC:
    """NextcloudApp stand-in: records the init status AppAPI is given and answers the enabled state.

    ``failures`` are raised instead of an answer, one per request; then ``state`` is returned.
    """

    def __init__(self, state=1, failures=None):
        self.status = []
        self.asks = 0
        self.state = state
        self.failures = list(failures or [])

    def set_init_status(self, progress, error=""):
        self.status.append((progress, error))

    def ocs(self, method, path):
        assert (method, path) == ("GET", "/ocs/v1.php/apps/app_api/ex-app/state")
        self.asks += 1
        if self.failures:
            raise self.failures.pop(0)
        return self.state


@pytest.fixture
def fresh_start(monkeypatch):
    """A process that has just started: no init received yet, and the app not marked ready."""
    monkeypatch.setattr(main, "APP_ENABLED", threading.Event())
    monkeypatch.setattr(main, "INIT_RECEIVED", threading.Event())


@pytest.fixture
def downloads(monkeypatch, tmp_path):
    """Record what download_model fetches, and where, instead of the network.

    The storage starts empty. With ``storage_model_complete`` the model and its tokenizer are complete there,
    so a fetch that may read the storage only (``local_files_only``) succeeds without one.
    """
    calls = SimpleNamespace(
        snapshot=[], dry_runs=[], tokenizer=[], storage=str(tmp_path / "nc_app"), storage_model_complete=False
    )
    monkeypatch.setattr(anonymizer, "model_cache_dir", lambda: calls.storage, raising=False)

    def missing_from_storage(kwargs):
        return kwargs.get("local_files_only") and not calls.storage_model_complete

    def snapshot_download(model, **kwargs):
        if kwargs.get("dry_run"):
            calls.dry_runs.append(model)
            return MODEL_FILES
        calls.snapshot.append((model, kwargs))
        if missing_from_storage(kwargs):
            raise FileNotFoundError("LocalEntryNotFoundError: the model is not in the storage")
        model_dir = tmp_path / "model"
        model_dir.mkdir(exist_ok=True)
        (model_dir / "gliner_config.json").write_text(json.dumps({"model_name": TOKENIZER}), encoding="utf-8")
        return model_dir

    def from_pretrained(cls, model, **kwargs):
        calls.tokenizer.append((model, kwargs))
        if missing_from_storage(kwargs):
            raise OSError("the tokenizer is not in the storage")
        return None

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot_download)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", classmethod(from_pretrained))
    return calls


def test_model_and_tokenizer_are_downloaded_into_the_persistent_storage(monkeypatch, downloads):
    """Both repositories of the model go to the app's persistent storage, which survives updates."""
    assert anonymizer.download_model(lambda percent: None) is True
    (download,) = [options for _, options in downloads.snapshot if not options.get("local_files_only")]
    assert download["cache_dir"] == downloads.storage
    assert downloads.tokenizer[-1] == (TOKENIZER, {"cache_dir": downloads.storage})


def test_progress_is_monotonic_and_never_early(monkeypatch, downloads):
    """The percentage handed on is that of the bytes on disk over the size of all the files.

    huggingface_hub creates three bars for one download, and the totals of its two byte bars grow as each file
    starts, so the ratio of a single bar jumps and drops. The bars are driven the way huggingface_hub drives them.
    """
    progress = []
    anonymizer.download_model(progress.append)
    (bar_class,) = [options["tqdm_class"] for _, options in downloads.snapshot if "tqdm_class" in options]

    with open(os.devnull, "w") as sink:
        # Two of the bars huggingface_hub creates are counted in bytes; the third counts files.
        transfer = bar_class(total=0, unit="B", unit_scale=True, file=sink)
        reconstruct = bar_class(total=0, unit="B", unit_scale=True, file=sink)
        file_count = bar_class(total=4, file=sink)
        # The three small files are done at once: each bar is at 100 % of what has started.
        for done, started in ((2_000, 2_000), (700, 2_700), (300, 3_000)):
            transfer.n = reconstruct.n = done
            transfer.total = reconstruct.total = started
            transfer.display()
            reconstruct.display()
        file_count.n = 3
        file_count.display()
        # Then the big file starts, its size joins the totals, and it arrives.
        transfer.total = reconstruct.total = 1_503_000
        for done in (1_000_000, 1_502_999, 1_503_000):
            transfer.n = reconstruct.n = done
            transfer.display()
            reconstruct.display()

    assert progress == [0, 66, 99, 100]


def test_nothing_is_downloaded_for_the_spacy_engine(monkeypatch, downloads):
    monkeypatch.setenv(anonymizer.ENGINE_ENV_VAR, anonymizer.ENGINE_SPACY)

    assert anonymizer.download_model(lambda percent: None) is False
    assert downloads.snapshot == []
    assert downloads.tokenizer == []


def test_model_and_tokenizer_in_the_storage_are_not_downloaded_again(monkeypatch, downloads):
    """A start or an update with the model in place costs no download: the storage is checked without the Hub.

    Only a model or a tokenizer that cannot be loaded from the storage alone is fetched.
    """
    checked = (TOKENIZER, {"cache_dir": downloads.storage, "local_files_only": True})
    downloads.storage_model_complete = True

    assert anonymizer.download_model(lambda percent: None) is True
    assert [options.get("local_files_only") for _, options in downloads.snapshot] == [True]
    assert downloads.tokenizer == [checked]

    downloads.storage_model_complete = False
    assert anonymizer.download_model(lambda percent: None) is True
    assert [options.get("local_files_only") for _, options in downloads.snapshot] == [True, True, None]
    assert downloads.tokenizer == [checked, (TOKENIZER, {"cache_dir": downloads.storage})]


def test_init_downloads_the_model_and_then_completes(monkeypatch):
    """AppAPI sees the progress of the download and enables the app when it is done."""
    nc = FakeNC()

    def download_model(on_progress):
        on_progress(50)
        on_progress(100)

    monkeypatch.setattr(main, "download_model", download_model)
    main.download_model_task(nc)

    assert nc.status == [(50, ""), (99, ""), (100, "")]


def test_init_completes_even_when_the_download_fails(monkeypatch, caplog):
    """A Hub that cannot be reached must not make the installation fail."""
    nc = FakeNC()

    def download_model(on_progress):
        raise OSError("the hub is unreachable")

    monkeypatch.setattr(main, "download_model", download_model)
    with caplog.at_level(logging.WARNING, logger="main"):
        main.download_model_task(nc)

    assert nc.status == [(100, "")]
    assert "could not be downloaded" in caplog.text


def test_init_endpoint_answers_at_once_and_downloads_in_the_background(monkeypatch):
    """The download is a background task, as in the default init handler of nc_py_api."""
    monkeypatch.setattr(main, "INIT_RECEIVED", threading.Event())
    background_tasks = BackgroundTasks()
    nc = FakeNC()

    response = asyncio.run(main.init(background_tasks, nc))

    assert response.body == b"{}"
    assert main.INIT_RECEIVED.is_set()
    assert len(background_tasks.tasks) == 1


def test_the_init_registers_the_features_before_it_downloads(fresh_start, monkeypatch):
    """Nextcloud accepts tasks and shows the Files actions while the model downloads; they wait for its end.

    AppAPI counts the app as enabled from the init on but calls the enabled handler only at 100 %, after the
    download: tasks answered 412 and the Files menus had no entry of the app until then.
    """
    steps = []

    def enabled_handler(enabled, nc):
        steps.append(("registered", enabled, main.MODEL_SETTLED.is_set()))
        return ""

    def download_model(on_progress):
        steps.append(("downloading", main.MODEL_SETTLED.is_set()))

    monkeypatch.setattr(main, "enabled_handler", enabled_handler)
    monkeypatch.setattr(main, "download_model", download_model)
    background_tasks = BackgroundTasks()
    nc = FakeNC()

    asyncio.run(main.init(background_tasks, nc))
    assert not main.MODEL_SETTLED.is_set()
    asyncio.run(background_tasks())

    assert steps == [("registered", True, False), ("downloading", False)]
    assert nc.status == [(100, "")]
    assert main.MODEL_SETTLED.is_set()


def test_the_model_is_settled_after_a_failed_download(monkeypatch):
    """A download that fails releases the tasks and the Files actions too: they run on the spaCy fallback."""
    main.MODEL_SETTLED.clear()

    def download_model(on_progress):
        raise OSError("the hub is unreachable")

    monkeypatch.setattr(main, "download_model", download_model)
    main.download_model_task(FakeNC())

    assert main.MODEL_SETTLED.is_set()


def test_a_start_holds_the_tasks_back_while_it_downloads(fresh_start, monkeypatch):
    """The download of a resumed init holds the tasks back as the init's does."""
    during = []
    monkeypatch.setattr(main, "download_model", lambda on_progress: during.append(main.MODEL_SETTLED.is_set()))

    main.resume_init(FakeNC(state=1))

    assert during == [False]
    assert main.MODEL_SETTLED.is_set()


def test_the_start_of_the_app_hands_the_enabled_state_to_the_background(monkeypatch):
    """Whatever the state is, a start of the app hands it to a thread.

    A start while Nextcloud is down, as after a reboot of the host, must hold neither the startup nor the
    heartbeat up; nc_py_api's ``enabled_state`` is False then, as for a disabled app.
    """
    started = threading.Event()
    monkeypatch.setattr(main, "set_handlers", lambda *args, **kwargs: None)
    monkeypatch.setattr(main, "resume_init", lambda nc: started.set())
    monkeypatch.setattr(main, "SHUTDOWN", asyncio.Event())
    monkeypatch.setattr(main, "APP_ENABLED", threading.Event())

    async def idle_worker():
        await main.SHUTDOWN.wait()

    monkeypatch.setattr(main, "process_tasks", idle_worker)
    nc = MagicMock()
    nc.enabled_state = False
    nc.ocs.side_effect = ConnectionError("Nextcloud is not running")
    monkeypatch.setattr(main, "NextcloudApp", lambda: nc)

    async def start():
        async with main.lifespan(main.APP):
            pass

    asyncio.run(start())
    assert started.wait(5)


def test_an_enabled_app_is_ready_for_its_tasks_and_finishes_the_download_at_its_start(fresh_start, monkeypatch):
    """A start without an init serves its tasks and its model is made ready: AppAPI sends its init once."""
    downloads = []

    def download_model(on_progress):
        downloads.append(1)
        on_progress(50)

    monkeypatch.setattr(main, "download_model", download_model)
    nc = FakeNC(state=1)

    main.resume_init(nc)

    assert main.APP_ENABLED.is_set()
    assert downloads == [1]
    assert nc.status == [(50, ""), (100, "")]


def test_a_start_does_nothing_while_this_process_installs_the_app(monkeypatch):
    """The init's own task and the enabled handler own an installation of this process.

    AppAPI enables the app before it posts the init, so the enabled state is set while the init's task still
    downloads. A start that acted then marked the app ready before its task types were registered, and its
    download task reported a second 100 % behind their registration.
    """
    monkeypatch.setattr(main, "APP_ENABLED", threading.Event())
    downloads = []
    monkeypatch.setattr(main, "download_model", lambda on_progress: downloads.append(1))
    # AppAPI dispatched the init to this process; its task is downloading.
    asyncio.run(main.init(BackgroundTasks(), FakeNC()))
    nc = FakeNC(state=1)

    main.resume_init(nc)

    assert downloads == []
    assert nc.status == []
    assert not main.APP_ENABLED.is_set()


def test_a_task_that_finds_a_download_running_waits_for_it_and_reports_nothing(monkeypatch):
    """The init AppAPI sends and the start of an enabled app may ask together; AppAPI hears of one download.

    AppAPI enables the app right before it posts the init, so a start that reads the state in between downloads
    first; the init's task then waits for that download and does not report a second time.
    """
    entered, release = threading.Event(), threading.Event()

    def download_model(on_progress):
        entered.set()
        assert release.wait(10)
        on_progress(50)

    monkeypatch.setattr(main, "download_model", download_model)
    starter, joiner = FakeNC(), FakeNC()
    first = threading.Thread(target=main.download_model_task, args=(starter,))
    first.start()
    assert entered.wait(10)
    second = threading.Thread(target=main.download_model_task, args=(joiner,))
    second.start()
    time.sleep(0.3)
    release.set()
    first.join(10)
    second.join(10)

    assert starter.status == [(50, ""), (100, "")]
    assert joiner.status == []


@pytest.mark.parametrize(
    "nc",
    [FakeNC(state=0), FakeNC(failures=[NextcloudExceptionNotFound("ExApp not found")])],
    ids=["disabled", "not registered"],
)
def test_a_disabled_or_unregistered_app_does_nothing(monkeypatch, nc):
    """Only an enabled app downloads and reports.

    A disabled app must not get itself re-enabled by a progress report, and an unregistered one is left to
    the init AppAPI is about to send.
    """
    monkeypatch.setattr(main, "APP_ENABLED", threading.Event())
    downloads = []
    monkeypatch.setattr(main, "download_model", lambda on_progress: downloads.append(1))

    main.resume_init(nc)

    assert downloads == []
    assert nc.status == []
    assert not main.APP_ENABLED.is_set()


def test_the_enabled_state_is_asked_again_while_nextcloud_does_not_answer(fresh_start, monkeypatch, caplog):
    """A start while Nextcloud is down asks again until it answers: a failed request is not a disabled app."""
    monkeypatch.setattr(main, "ENABLED_STATE_RETRY_DELAYS", (0, 0))
    downloads = []
    monkeypatch.setattr(main, "download_model", lambda on_progress: downloads.append(1))
    nc = FakeNC(state=1, failures=[ConnectionError("Nextcloud is not running"), NextcloudException(503, "down")])

    with caplog.at_level(logging.WARNING, logger="main"):
        main.resume_init(nc)

    assert nc.asks == 3
    assert downloads == [1]
    assert main.APP_ENABLED.is_set()
    assert len(caplog.records) == 2


def test_an_installed_app_with_a_complete_model_downloads_nothing(fresh_start, downloads):
    """A start with the model in place costs no download: 100 % is reported once, which AppAPI ignores."""
    downloads.storage_model_complete = True
    nc = FakeNC(state=1)

    main.resume_init(nc)

    assert nc.status == [(100, "")]
    assert all(options.get("local_files_only") for _, options in downloads.snapshot)


def test_resume_init_reports_the_progress_and_never_raises(fresh_start, monkeypatch, caplog):
    """The download of a resumed init reports to AppAPI as the init does, and a start survives its failure."""
    def download_model(on_progress):
        on_progress(40)
        raise OSError("the hub is unreachable")

    monkeypatch.setattr(main, "download_model", download_model)
    nc = FakeNC()
    main.resume_init(nc)
    # The download failed after one report of progress: the initialization is completed all the same.
    assert nc.status == [(40, ""), (100, "")]

    nc = FakeNC()
    nc.set_init_status = MagicMock(side_effect=RuntimeError("Nextcloud is not reachable"))
    monkeypatch.setattr(main, "download_model", lambda on_progress: on_progress(10))
    with caplog.at_level(logging.WARNING, logger="main"):
        main.resume_init(nc)

    assert "after the restart" in caplog.text


def test_module_needs_the_packages_of_the_download_only_for_the_download():
    """Without transformers and huggingface_hub the app still imports and the spaCy engine is selected.

    The two are needed to fetch the model only. gliner imports them as well, which Presidio catches: the
    fallback to spaCy works without them.
    """
    code = "\n".join(
        [
            "import os, sys",
            "sys.modules['transformers'] = None",
            "sys.modules['huggingface_hub'] = None",
            "import anonymizer",
            "os.environ[anonymizer.ENGINE_ENV_VAR] = anonymizer.ENGINE_SPACY",
            "assert anonymizer.download_model(lambda percent: None) is False",
        ]
    )
    env = {**os.environ, "PYTHONPATH": str(Path(anonymizer.__file__).parent)}

    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)

    assert result.returncode == 0, result.stderr[-1500:]
