# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Detection settings: built-in defaults, environment overrides and admin appconfig overrides.

Values are resolved lowest to highest: built-in default, ``TEXT_ANONYMIZER_*`` environment
variable, admin value saved through the declarative settings form (``oc_appconfig_ex``). The
declarative form stores by field id, so the form field ids and the appconfig keys are the
environment variable names (see :data:`ADMIN_CONFIG_KEYS`).

:func:`filter_results` applies a resolved :class:`Settings` to analyzer results, so the
detection pipeline (anonymizer module) and any task wiring share one predicate for the
settings.
"""

from __future__ import annotations

import functools
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from presidio_analyzer import RecognizerResult


LOGGER = logging.getLogger("text_anonymizer.config")


#: The confidence threshold suggested in the settings form. No threshold is in force until
#: the administrator saves one or the environment sets ``TEXT_ANONYMIZER_SCORE_THRESHOLD``;
#: this value is what the form shows as a placeholder, not an implicit filter.
DEFAULT_SCORE_THRESHOLD = 0.5

ENV_SCORE_THRESHOLD = "TEXT_ANONYMIZER_SCORE_THRESHOLD"

#: The oc_appconfig_ex keys the declarative settings form writes (one per knob).
ADMIN_CONFIG_KEYS = (ENV_SCORE_THRESHOLD,)


def _parse_score_threshold(raw: str) -> float | None:
    """Parse a threshold string, returning None for anything outside ``[0.0, 1.0]`` or unparseable."""
    try:
        value = float(raw)
    except ValueError:
        return None
    if not 0.0 <= value <= 1.0:
        return None
    return value


def _parse_layered_threshold(raw: str, owner: str) -> float | None:
    """The threshold in ``raw``, or None after a warning that names ``owner`` (the environment or
    the admin form) when it is invalid: the lower level then stays in force."""
    threshold = _parse_score_threshold(raw)
    if threshold is None:
        LOGGER.warning("Ignoring invalid %s value for %s: %r (expected 0.0 to 1.0)", owner, ENV_SCORE_THRESHOLD, raw)
    return threshold


@dataclass(frozen=True)
class Settings:
    """Resolved detection knobs; see the module docstring for the precedence order.

    ``score_threshold`` is ``None`` until the threshold itself is set through the
    environment or by the administrator: other knobs being active must not silently
    start dropping low-score detections.
    """

    score_threshold: float | None = None

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from ``env`` (defaults to the process environment).

        Each setting is read on its own and an invalid one falls back to its default with a
        warning naming the variable, like the admin layering: a bad value in the environment
        never hides the other settings. An invalid threshold leaves the threshold unset, so
        it filters nothing instead of silently dropping detections.
        """
        env = os.environ if env is None else env
        raw = env.get(ENV_SCORE_THRESHOLD)
        return cls(
            score_threshold=_parse_layered_threshold(raw, "environment") if raw else None,
        )


def _admin_value(values: Mapping[str, str], key: str) -> str:
    """The value the administrator saved for ``key``, without the whitespace around it.

    An absent or blank value is the empty string, which keeps the lower level.
    """
    return (values.get(key) or "").strip()


@functools.lru_cache(maxsize=256)
def _admin_threshold(raw: str) -> float | None:
    """The threshold in the admin value ``raw``, parsed once per value and process."""
    return _parse_layered_threshold(raw, "admin")


def forget_cached() -> None:
    """Forget the admin values parsed so far: the next use parses them anew."""
    for cached in (_admin_threshold,):
        cached.cache_clear()


def apply_admin_config(base: Settings, values: Mapping[str, str]) -> Settings:
    """Layer admin-saved appconfig values over ``base``.

    A value set on the server wins; an unset or empty key keeps the lower level. Invalid values fail soft to
    the lower level with a warning naming the key, logged once per value, so an admin typo can never break task
    processing. Each value is parsed once per value and process, so that no task repeats the work or the warnings
    of the one before.
    """
    overrides: dict[str, object] = {}
    raw = _admin_value(values, ENV_SCORE_THRESHOLD)
    if raw and (threshold := _admin_threshold(raw)) is not None:
        overrides["score_threshold"] = threshold
    return replace(base, **overrides) if overrides else base


# pylint: disable=unused-argument
def filter_results(results: list[RecognizerResult], text: str, settings: Settings) -> list[RecognizerResult]:
    """Drop results the settings suppress, keeping order.

    A score threshold drops low-scoring results only when the threshold itself is set (see
    :class:`Settings`).
    """
    kept = []
    for result in results:
        if settings.score_threshold is not None and result.score < settings.score_threshold:
            continue
        kept.append(result)
    return kept
    # pylint: enable=unused-argument
