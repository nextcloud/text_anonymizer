# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Detection settings: built-in defaults, environment overrides and admin appconfig overrides.

Values are resolved lowest to highest: built-in default, ``TEXT_ANONYMIZER_*`` environment
variable, admin value saved through the declarative settings form (``oc_appconfig_ex``). An admin
value that is empty or holds nothing valid keeps the level below. The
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
ENV_IGNORED_ENTITY_TYPES = "TEXT_ANONYMIZER_IGNORED_ENTITY_TYPES"

#: The oc_appconfig_ex keys the declarative settings form writes (one per knob).
ADMIN_CONFIG_KEYS = (ENV_SCORE_THRESHOLD, ENV_IGNORED_ENTITY_TYPES)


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


def parse_ignored_entity_types(raw: str) -> frozenset[str]:
    """Split a comma-separated entity-type list, dropping empty items.

    Presidio entity types are uppercase by convention (``PERSON``, ``URL``, ...), so items
    are normalized; whitespace around separators is ignored.
    """
    return frozenset(item.strip().upper() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Resolved detection knobs; see the module docstring for the precedence order.

    ``score_threshold`` is ``None`` until the threshold itself is set through the
    environment or by the administrator: other knobs being active must not silently
    start dropping low-score detections.
    """

    score_threshold: float | None = None
    ignored_entity_types: frozenset[str] = frozenset()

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
            ignored_entity_types=parse_ignored_entity_types(env.get(ENV_IGNORED_ENTITY_TYPES, "")),
        )


def _admin_value(values: Mapping[str, str], key: str) -> str:
    """The value the administrator saved for ``key``, without the whitespace around it.

    An absent or blank value is the empty string, which keeps the lower level.
    """
    return (values.get(key) or "").strip()


def _warn_yields_nothing(key: str, raw: str) -> None:
    """Log that the admin value ``raw`` of ``key`` holds nothing valid, so the lower level stays."""
    LOGGER.warning("Ignoring admin value for %s: %r holds nothing valid, the lower level stays in force", key, raw)


@functools.lru_cache(maxsize=256)
def _admin_threshold(raw: str) -> float | None:
    """The threshold in the admin value ``raw``, parsed once per value and process."""
    return _parse_layered_threshold(raw, "admin")


@functools.lru_cache(maxsize=256)
def _admin_ignored_types(raw: str) -> frozenset[str]:
    """The entity types in the admin value ``raw``, parsed once per value and process.

    An empty set when the value holds none: the warning is logged once per value then.
    """
    types = parse_ignored_entity_types(raw)
    if not types and raw:
        _warn_yields_nothing(ENV_IGNORED_ENTITY_TYPES, raw)
    return types


def forget_cached() -> None:
    """Forget the admin values parsed so far: the next use parses them anew."""
    for cached in (_admin_threshold, _admin_ignored_types):
        cached.cache_clear()


def apply_admin_config(base: Settings, values: Mapping[str, str]) -> Settings:
    """Layer admin-saved appconfig values over ``base``.

    A value set on the server replaces the lower level as a whole: a list with some valid entries
    replaces the lower list with those entries alone. An unset, empty or blank key keeps the lower
    level, and so does a value that holds nothing valid, such as only commas: a warning names the
    key then, once per value, so an admin typo can never break task processing or drop the settings
    of the environment. Each value is parsed once per value and process, so that no task repeats the
    work or the warnings of the one before.
    """
    overrides: dict[str, object] = {}
    raw = _admin_value(values, ENV_SCORE_THRESHOLD)
    if raw and (threshold := _admin_threshold(raw)) is not None:
        overrides["score_threshold"] = threshold
    if types := _admin_ignored_types(_admin_value(values, ENV_IGNORED_ENTITY_TYPES)):
        overrides["ignored_entity_types"] = types
    return replace(base, **overrides) if overrides else base


# pylint: disable=unused-argument
def filter_results(results: list[RecognizerResult], text: str, settings: Settings) -> list[RecognizerResult]:
    """Drop results the settings suppress, keeping order.

    A result is dropped when its entity type is ignored; a score threshold drops low-scoring
    results only when the threshold itself is set (see :class:`Settings`).
    """
    kept = []
    for result in results:
        if settings.score_threshold is not None and result.score < settings.score_threshold:
            continue
        if result.entity_type in settings.ignored_entity_types:
            continue
        kept.append(result)
    return kept
    # pylint: enable=unused-argument
