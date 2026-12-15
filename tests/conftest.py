# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Test configuration: nothing the app remembers of the settings survives from one test to the next.

A failed load of the GLiNER model starts its background retry only in the tests that ask for it.
The modules under test are on the import path through ``pythonpath`` in ``pyproject.toml``.
"""

import pytest

import anonymizer
import batch
import config
import main


@pytest.fixture
def background_retry():
    """Let the test start the background retry of a failed GLiNER load, as the app does.

    For the tests that are about the retry itself: its download is theirs to fake.
    """


@pytest.fixture(autouse=True)
def no_background_retry(monkeypatch, request):
    """Keep a failed load of the GLiNER model from starting its background retry.

    The retry is a thread that downloads the model with progress bars on stderr and lives longer than the test
    whose load failed. On a machine without the model, the bars land in what the tests after it capture, and the
    download holds the download lock of the app as long as it runs. A test that is about the retry asks for
    ``background_retry``.
    """
    if "background_retry" in request.fixturenames:
        return
    monkeypatch.setattr(anonymizer, "_start_gliner_retry", lambda: None)


@pytest.fixture(autouse=True)
def model_settled(monkeypatch):
    """Give each test a model that no download holds back; an init or a start a test runs clears its own event."""
    settled = main.threading.Event()
    settled.set()
    monkeypatch.setattr(main, "MODEL_SETTLED", settled)


@pytest.fixture(autouse=True)
def nothing_remembered():
    """Forget the environment settings, the compiled patterns and the parsed admin values before each test.

    A test that sets an environment variable or saves an admin value leaves nothing for the next one, whatever the
    order of the run; ``_env_settings`` and the caches of ``config`` are kept for the life of the process otherwise.
    """
    main._env_settings.cache_clear()
    config.forget_cached()


@pytest.fixture(autouse=True)
def read_the_size_limit_anew():
    """The app reads ``TEXT_ANONYMIZER_MAX_FILE_BYTES`` once per process; each test reads it as the test set it."""
    batch.max_file_bytes.cache_clear()
    yield
