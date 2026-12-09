# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Test configuration: nothing the app remembers of the settings survives from one test to the next.

The modules under test are on the import path through ``pythonpath`` in ``pyproject.toml``.
"""

import pytest

import batch
import config
import main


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
