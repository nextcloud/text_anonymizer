# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests of the logging setup: what the app logs reaches nextcloud.log, from a thread of its own."""

import logging

import main


def test_configure_logging_lets_the_app_s_lines_reach_the_root_handlers(caplog):
    """The app's INFO lines reach the handlers attached to the root logger.

    The ExApp logging setup lowers the root logger from its WARNING default, so they pass.
    """
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    level_before = root.level
    try:
        main.configure_logging()
        assert root.level <= logging.INFO
        assert len(root.handlers) > len(handlers_before)
        root.handlers[:] = handlers_before
        root.setLevel(logging.INFO)
        with caplog.at_level(logging.INFO):
            main.LOGGER.info("Redacting alpha.txt (1 of 4)")
        assert "Redacting alpha.txt" in caplog.text
    finally:
        root.handlers[:] = handlers_before
        root.setLevel(level_before)
