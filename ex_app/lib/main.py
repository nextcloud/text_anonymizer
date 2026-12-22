# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""ExApp server providing TaskProcessing tasks and Files actions for detecting, redacting and pseudonymizing PII."""

# pylint: disable=too-many-lines

import asyncio
import functools
import json
import logging
import logging.handlers
import os
import posixpath
import queue
import threading
import time
from collections.abc import Callable, Iterable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Annotated, Any

import batch
from anonymizer import (
    contains_pii,
    detect_pii,
    download_model,
    engine_state,
    pseudonymize_text,
    redact_text,
)
from batch import LOGGER as BATCH_LOGGER
from batch import (
    BatchReport,
    NotUtf8Error,
    OrphanedCopyError,
    OversizeFileError,
    pseudonymize_folder,
    pseudonymize_node,
    redact_file_copy,
    redact_folder,
)
from config import (
    ADMIN_CONFIG_KEYS,
    DEFAULT_SCORE_THRESHOLD,
    ENV_ALLOW_PATTERNS,
    ENV_IGNORED_ENTITY_TYPES,
    ENV_SCORE_THRESHOLD,
    Settings,
    apply_admin_config,
)
from fastapi import BackgroundTasks, Depends, FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from nc_py_api import (
    AsyncNextcloudApp,
    NextcloudApp,
    NextcloudException,
    NextcloudExceptionNotFound,
)
from nc_py_api.ex_app import (
    AppAPIAuthMiddleware,
    LogLvl,
    anc_app,
    nc_app,
    run_app,
    set_handlers,
    setup_nextcloud_logging,
)
from nc_py_api.ex_app.providers.task_processing import (
    ShapeDescriptor,
    ShapeEnumValue,
    ShapeType,
    TaskProcessingProvider,
    TaskType,
)
from nc_py_api.ex_app.ui.settings import SettingsField, SettingsFieldType, SettingsForm
from nc_py_api.files import ActionFileInfo, ActionFileInfoEx

LOGGER = logging.getLogger(__name__)

# Optional language selector shared by all task types; English is the default.
LANGUAGE_INPUT = ShapeDescriptor(
    name="language",
    description="Language of the text",
    shape_type=ShapeType.ENUM,
)
LANGUAGE_ENUM_VALUES = {
    "language": [ShapeEnumValue(name="English", value="en"), ShapeEnumValue(name="Deutsch", value="de")],
}
LANGUAGE_DEFAULTS = {"language": "en"}


# The app's log lines are sent to Nextcloud from a thread of their own, so that no thread that logs waits
# for the request: neither the event loop, which must stay free for AppAPI's heartbeat, nor a folder run
# between two files.
LOG_QUEUE_SIZE = 200
# How long the shutdown waits for lines that are not sent yet.
LOG_FLUSH_SECONDS = 2.0
# The level Nextcloud logs at, indexed by the loglevel AppAPI publishes in its capabilities: 0 debug, 1 info,
# 2 warning, 3 error, 4 fatal.
LOG_LEVELS = (logging.DEBUG, logging.INFO, logging.WARNING, logging.ERROR, logging.CRITICAL)


class _LogQueueHandler(logging.handlers.QueueHandler):
    """Puts the lines of the app's loggers on the queue of the sending thread."""

    def enqueue(self, record: logging.LogRecord) -> None:
        # The queue fills when lines come faster than the sender sends them: while Nextcloud does not answer, or
        # when one folder listing names hundreds of files.
        with suppress(queue.Full):
            self.queue.put_nowait(record)


def log_at_nextcloud_level(nc: NextcloudApp) -> None:
    """Log at the level Nextcloud logs at, which AppAPI publishes in the capabilities of a logged-in user.

    The level stays where it is when the capabilities do not carry the loglevel.
    """
    with suppress(KeyError, IndexError, TypeError, ValueError):
        level = LOG_LEVELS[int(nc.capabilities["app_api"]["loglevel"])]
        for logger in (LOGGER, BATCH_LOGGER):
            logger.setLevel(level)


def configure_logging() -> logging.handlers.QueueListener:
    """Send what the app's own loggers log to nextcloud.log.

    Every line sent is one request to Nextcloud, whatever its level; Nextcloud drops a line below its loglevel
    after it was sent. So the app logs at that level, which each Files action reads (see
    ``log_at_nextcloud_level``): the progress of a folder run is DEBUG and reaches nextcloud.log only while
    Nextcloud logs debug. Libraries log one INFO line per request or per redaction and are not sent at all.
    """
    log_queue: queue.Queue[logging.LogRecord] = queue.Queue(LOG_QUEUE_SIZE)
    for logger in (LOGGER, BATCH_LOGGER):
        logger.setLevel(logging.INFO)
        logger.addHandler(_LogQueueHandler(log_queue))
    nextcloud_handler = setup_nextcloud_logging()
    logging.getLogger().removeHandler(nextcloud_handler)  # nc_py_api attaches it to the root logger
    sender = logging.handlers.QueueListener(log_queue, nextcloud_handler)
    sender.start()
    return sender


def _stop_sender(sender: logging.handlers.QueueListener) -> None:
    # A full queue refuses the stop sign of the listener until the listener has sent a line.
    while True:
        try:
            sender.stop()
        except queue.Full:
            time.sleep(0.05)
        else:
            return


def flush_logs(sender: logging.handlers.QueueListener) -> None:
    """Send what is queued before the app ends, but wait at most ``LOG_FLUSH_SECONDS``.

    A sender that waits for the answer of a request it has already made is left to end with the process.
    """
    stopper = threading.Thread(target=_stop_sender, args=(sender,), daemon=True)
    stopper.start()
    stopper.join(LOG_FLUSH_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    log_sender = configure_logging()
    set_handlers(app, enabled_handler, default_init=False, trigger_handler=trigger_handler)
    # The environment layer is read here, at startup, so a bad value is reported once and not on the first task.
    await asyncio.to_thread(_env_settings)
    threading.Thread(target=resume_init, args=(NextcloudApp(),), daemon=True).start()
    worker = asyncio.create_task(process_tasks())
    yield
    SHUTDOWN.set()
    TRIGGER.set()
    try:
        await worker
    finally:
        flush_logs(log_sender)


APP = FastAPI(lifespan=lifespan)
APP.add_middleware(AppAPIAuthMiddleware)  # set global AppAPI authentication middleware
APP.mount("/img", StaticFiles(directory=Path(__file__).parent.parent / "img"), name="img")

# Seconds to wait before the enabled state is asked for again while Nextcloud does not answer; the last value
# then repeats.
ENABLED_STATE_RETRY_DELAYS = (5, 30, 60)
# The endpoint behind nc_py_api's ``enabled_state``, which is False when the request fails.
EX_APP_STATE_PATH = "/ocs/v1.php/apps/app_api/ex-app/state"
# Set by ``init`` when AppAPI dispatches the init to this process.
INIT_RECEIVED = threading.Event()
# One download of the model at a time per process, with one report to AppAPI: the init AppAPI sends and the start
# of an enabled app may ask together, and the task that finds a download running waits for its end and reports
# nothing. ``_DOWNLOAD_RUNNING`` is read and written under the condition's lock only.
_MODEL_DOWNLOAD = threading.Condition()
_DOWNLOAD_RUNNING = False
# Clear while the init or the start downloads the model; tasks and Files actions wait for it, not for spaCy.
MODEL_SETTLED = threading.Event()
MODEL_SETTLED.set()


def download_model_task(nc: NextcloudApp) -> None:
    """Download the GLiNER model while AppAPI initialises the app; tasks and Files actions wait for its end.

    A failed download does not fail the installation: texts are analyzed with the spaCy detection engine until
    the model is loaded. A task that finds a download of this process running waits for it and reports nothing.
    """
    global _DOWNLOAD_RUNNING
    with _MODEL_DOWNLOAD:
        if _DOWNLOAD_RUNNING:
            _MODEL_DOWNLOAD.wait_for(lambda: not _DOWNLOAD_RUNNING)
            return
        _DOWNLOAD_RUNNING = True
    try:
        _download_and_report(nc)
    finally:
        with _MODEL_DOWNLOAD:
            _DOWNLOAD_RUNNING = False
            MODEL_SETTLED.set()
            _MODEL_DOWNLOAD.notify_all()


def _download_and_report(nc: NextcloudApp) -> None:
    """Download the model, report its progress to AppAPI and 100 % at the end, whether or not it succeeded."""
    try:
        download_model(lambda percent: nc.set_init_status(min(int(percent), 99)))
    except Exception as e:
        LOGGER.warning("The GLiNER model could not be downloaded: %s", e, exc_info=True)
    nc.set_init_status(100)


def enabled_state(nc: NextcloudApp) -> bool:
    """The enabled state of the app, asked for until Nextcloud answers; False for a disabled app.

    A container that starts while Nextcloud is down, as after a reboot of the host, would otherwise take the
    failed request for a disabled app and never serve a task, as nc_py_api's ``enabled_state`` is False in
    both cases. ``ocs`` raises instead: a connection that fails, a timeout, an HTTP error or a body that is no
    JSON is asked again after a pause. AppAPI answers 401 for an app that is not registered, so a container
    that starts before its registration keeps asking; a 404 would be final.
    """
    failures = 0
    while True:
        try:
            return bool(nc.ocs("GET", EX_APP_STATE_PATH))
        except NextcloudExceptionNotFound:
            return False
        except (NextcloudException, OSError, ValueError) as e:
            delay = ENABLED_STATE_RETRY_DELAYS[min(failures, len(ENABLED_STATE_RETRY_DELAYS) - 1)]
            failures += 1
            LOGGER.warning("The enabled state could not be read, asking again in %d s: %s", delay, e)
            time.sleep(delay)


def resume_init(nc: NextcloudApp) -> None:
    """Mark the app ready and finish the download of the model, unless this process is the one AppAPI initialises.

    AppAPI sends its init once, at the registration or the update, so a restart of the container during the
    download left the app at that progress for good. It marks an app enabled before it dispatches the init, so
    the state is also set while the init of this process runs: then its own task registers the task types, marks
    the app ready and reports the progress and the final 100 %, so the start stands back. A disabled or
    unregistered app does nothing. Otherwise the model is checked in the storage, which costs no network when it
    is complete, and downloaded again when it is not; the progress goes to AppAPI as during the init, and the final
    100 % is what finishes an init that was cut short after the download; AppAPI ignores it after a finished init.
    """
    if not enabled_state(nc) or INIT_RECEIVED.is_set():
        return
    MODEL_SETTLED.clear()
    APP_ENABLED.set()
    try:
        download_model_task(nc)
    except Exception as e:
        LOGGER.warning("The GLiNER model could not be made ready after the restart: %s", e, exc_info=True)


def init_task(nc: NextcloudApp) -> None:
    """Register the features, then download the model: AppAPI calls the enabled handler only at 100 %."""
    enabled_handler(True, nc)
    download_model_task(nc)


@APP.post("/init")
async def init(background_tasks: BackgroundTasks, nc: Annotated[NextcloudApp, Depends(nc_app)]):
    INIT_RECEIVED.set()
    MODEL_SETTLED.clear()
    background_tasks.add_task(init_task, nc)
    return JSONResponse(content={})


DETECT_PII_TASK_TYPE = TaskType(
    id="text_anonymizer:detect_pii",
    name="Detect sensitive text",
    description="List the personally identifiable information (PII) found in a text.",
    input_shape=[ShapeDescriptor(name="input", description="Text to check", shape_type=ShapeType.TEXT)],
    output_shape=[
        ShapeDescriptor(
            name="output",
            description="List of PII found in the text, or empty if none was found",
            shape_type=ShapeType.TEXT,
        )
    ],
)
DETECT_PII_PROVIDER = TaskProcessingProvider(
    id=DETECT_PII_TASK_TYPE.id,
    name="TextAnonymizer PII Detector",
    task_type=DETECT_PII_TASK_TYPE.id,
    optional_input_shape=[LANGUAGE_INPUT],
    optional_input_shape_enum_values=LANGUAGE_ENUM_VALUES,
    optional_input_shape_defaults=LANGUAGE_DEFAULTS,
)

REDACT_PII_TASK_TYPE = TaskType(
    id="text_anonymizer:redact_pii",
    name="Redact sensitive text",
    description="Replace all personally identifiable information (PII) in a text with placeholders.",
    input_shape=[ShapeDescriptor(name="input", description="Text to redact", shape_type=ShapeType.TEXT)],
    output_shape=[ShapeDescriptor(name="output", description="Redacted text", shape_type=ShapeType.TEXT)],
)
REDACT_PII_PROVIDER = TaskProcessingProvider(
    id=REDACT_PII_TASK_TYPE.id,
    name="TextAnonymizer PII Redactor",
    task_type=REDACT_PII_TASK_TYPE.id,
    optional_input_shape=[
        LANGUAGE_INPUT,
        ShapeDescriptor(name="mode", description="Redaction mode", shape_type=ShapeType.ENUM),
    ],
    optional_input_shape_enum_values={
        **LANGUAGE_ENUM_VALUES,
        "mode": [
            ShapeEnumValue(name="Simple", value="simple"),
            ShapeEnumValue(name="Reversible", value="reversible"),
        ],
    },
    optional_input_shape_defaults={**LANGUAGE_DEFAULTS, "mode": "simple"},
    optional_output_shape=[
        ShapeDescriptor(
            name="mapping",
            description="JSON object mapping",
            shape_type=ShapeType.TEXT,
        )
    ],
)

# TaskProcessing has no boolean shape type, so the result is carried as the text "true" or "false".
CONTAINS_PII_TASK_TYPE = TaskType(
    id="text_anonymizer:contains_pii",
    name="Contains sensitive text?",
    description=(
        "Check whether a text contains personally identifiable information (PII), returning only a true/false result. "
        "Dates and URLs do not count."
    ),
    input_shape=[ShapeDescriptor(name="input", description="Text to check", shape_type=ShapeType.TEXT)],
    output_shape=[
        ShapeDescriptor(
            name="contains_pii",
            description='PII detected ("true" or "false")',
            shape_type=ShapeType.TEXT,
        )
    ],
)
CONTAINS_PII_PROVIDER = TaskProcessingProvider(
    id=CONTAINS_PII_TASK_TYPE.id,
    name="TextAnonymizer PII Classifier",
    task_type=CONTAINS_PII_TASK_TYPE.id,
    optional_input_shape=[LANGUAGE_INPUT],
    optional_input_shape_enum_values=LANGUAGE_ENUM_VALUES,
    optional_input_shape_defaults=LANGUAGE_DEFAULTS,
)


def _run_on_input(analysis: Callable[..., Any], task_input: dict[str, Any], on_progress, settings) -> Any:
    """Run ``analysis`` on the task's text in its language, which defaults to English (the declared shape default)."""
    return analysis(
        task_input["input"], language=task_input.get("language") or "en", on_progress=on_progress, settings=settings
    )


def handle_detect_pii(task_input: dict[str, Any], on_progress=None, settings=None) -> dict[str, str]:
    return {"output": _run_on_input(detect_pii, task_input, on_progress, settings)}


def handle_contains_pii(task_input: dict[str, Any], on_progress=None, settings=None) -> dict[str, str]:
    found = _run_on_input(contains_pii, task_input, on_progress, settings)
    return {"contains_pii": "true" if found else "false"}


def handle_redact_pii(task_input: dict[str, Any], on_progress=None, settings=None) -> dict[str, str]:
    if task_input.get("mode", "simple") == "reversible":
        output, mapping = _run_on_input(pseudonymize_text, task_input, on_progress, settings)
        return {"output": output, "mapping": json.dumps(mapping, ensure_ascii=False)}
    return {"output": _run_on_input(redact_text, task_input, on_progress, settings)}


TASK_PROCESSING_PROVIDERS = [
    (DETECT_PII_PROVIDER, DETECT_PII_TASK_TYPE),
    (REDACT_PII_PROVIDER, REDACT_PII_TASK_TYPE),
    (CONTAINS_PII_PROVIDER, CONTAINS_PII_TASK_TYPE),
]
TASK_HANDLERS = {
    DETECT_PII_TASK_TYPE.id: handle_detect_pii,
    REDACT_PII_TASK_TYPE.id: handle_redact_pii,
    CONTAINS_PII_TASK_TYPE.id: handle_contains_pii,
}

# The core admin section the Assistant settings live in ("Assistant"; "Artificial Intelligence" before Nextcloud 32).
ADMIN_SETTINGS_SECTION_ID = "ai"
# The Nextcloud settings UI submits the form id with the app id prefix stripped, so an id
# containing the prefix would make every real-UI save address an unregistered form and the
# saved value would be silently dropped.
ADMIN_SETTINGS_FORM_ID = "detection_settings"


def admin_settings_form() -> SettingsForm:
    """The admin-editable detection settings form (AppAPI declarative settings).

    Field ids are the ``oc_appconfig_ex`` keys the pipeline resolves per task and file
    action, so a value saved here overrides the environment variable of the same name (see
    the config module). No field is pre-filled: a value in force that was not saved here comes
    from the environment or is a built-in default, and the form cannot see the environment.
    """
    return SettingsForm(
        id=ADMIN_SETTINGS_FORM_ID,
        section_type="admin",
        section_id=ADMIN_SETTINGS_SECTION_ID,
        title="Text Anonymizer",
        description=(
            "Detection settings for every task and file action. A value saved here overrides"
            " the environment variable of the same name and applies to work started after the"
            " save; an empty field, or a value that holds nothing valid, keeps the environment"
            " value, so a list the environment sets is removed by removing that variable. The"
            " fields are empty until a value is saved: the built-in default or the environment"
            " value is in force then, and greyed text in a field is a placeholder, not a value."
        ),
        fields=[
            SettingsField(
                id=ENV_SCORE_THRESHOLD,
                title="Detection confidence threshold",
                type=SettingsFieldType.NUMBER,
                default="",
                description=(
                    "Minimum confidence score, from 0.0 to 1.0, for an entity to be reported"
                    " or redacted. No threshold is in force until a value is saved here or set"
                    " in the environment: entities are reported regardless of confidence then."
                    " The placeholder 0.5 is a suggestion to start from, not an active filter."
                    " Recognizer scores cluster in coarse bands (checksum-backed"
                    " recognizers such as IBANs and credit cards near 1.0, NER models near"
                    " 0.85, URLs and phone numbers around 0.4 to 0.6), so raising the threshold"
                    " drops whole entity types at a step instead of weakening detections one by"
                    " one."
                ),
                placeholder=str(DEFAULT_SCORE_THRESHOLD),
            ),
            SettingsField(
                id=ENV_IGNORED_ENTITY_TYPES,
                title="Ignored entity types",
                type=SettingsFieldType.TEXT,
                default="",
                description=(
                    "Comma-separated entity types that are never reported or redacted, for"
                    " example URL,DATE_TIME. Default: none."
                ),
                placeholder="URL,DATE_TIME",
            ),
            SettingsField(
                id=ENV_ALLOW_PATTERNS,
                title="Allow-list patterns",
                type=SettingsFieldType.TEXT,
                default="",
                description=(
                    "Regular expressions; a detected entity is kept as-is when one matches its"
                    " whole text, or when the entity sits inside a match of one, for example public"
                    " company names. A pattern that is only part of a longer name keeps nothing:"
                    " Paris keeps Paris, not Paris Hilton. The field takes one line, so join several"
                    " patterns with | and put the longest first: Nextcloud GmbH|Nextcloud|Acme"
                    " Corp (not with commas: a comma is part of the expression). A pattern that is"
                    " invalid, that stands for any text (it can match nothing, such as (Inc\\.)? or"
                    " .*, or it matches .+ or \\w+, which match a short string of ordinary letters"
                    " and digits the app tries it on), that would keep one of the made-up names, card"
                    " numbers, IBANs, phone numbers, IP addresses or digit runs of six or more digits"
                    " planted in the app's sample text (as [^\\n]{8,}, \\w{4,} or \\d{6,} do), or that"
                    " takes too long on a text is ignored; the ExApp log says which. A pattern names"
                    " what is to be kept, not a whole kind of personal data. Default: none."
                ),
                placeholder="Nextcloud GmbH|Acme Corp",
            ),
        ],
    )


@functools.cache
def _env_settings() -> Settings:
    """The environment layer of the detection settings, read once per process: the environment of
    the container does not change while the app runs. An invalid value falls back to the
    default of its setting with a warning, instead of failing every task."""
    return Settings.from_env()


def _resolve_settings(records: Iterable[Any]) -> Settings:
    """Detection settings in force: the environment values with the admin-saved appconfig ``records``
    (what ``appconfig_ex.get_values`` returns) layered on top; the built-in defaults when nothing
    is set, which the pipeline leaves the detections alone for."""
    return apply_admin_config(_env_settings(), {record.key: record.value for record in records})


def _environment_settings(error: Exception) -> Settings:
    """The environment values alone, for when the admin-saved appconfig could not be read."""
    LOGGER.warning("Admin detection settings could not be read, environment values stay in force: %s", error)
    return _env_settings()


async def _resolve_task_settings(nc: AsyncNextcloudApp) -> Settings:
    """Detection settings for one task; a failed server read keeps the environment values.

    The layering runs in a worker thread: a new admin pattern is compiled and tried there, and the
    engine holds the GIL while it matches.
    """
    try:
        records = await nc.appconfig_ex.get_values(list(ADMIN_CONFIG_KEYS))
    except Exception as e:
        return _environment_settings(e)
    return await asyncio.to_thread(_resolve_settings, records)


def _resolve_action_settings(nc: NextcloudApp) -> Settings:
    """Detection settings for a Files action, through the synchronous client; a failed server read keeps the
    environment values."""
    try:
        records = nc.appconfig_ex.get_values(list(ADMIN_CONFIG_KEYS))
    except Exception as e:
        return _environment_settings(e)
    return _resolve_settings(records)


# Set by `enabled_handler`, which runs in a worker thread.
APP_ENABLED = threading.Event()
# Set when Nextcloud announces a new task (Nextcloud 33+) and on shutdown.
TRIGGER = asyncio.Event()
SHUTDOWN = asyncio.Event()
POLL_INTERVAL = 5
# Once Nextcloud has sent a trigger, polling is only a fallback for missed triggers.
POLL_INTERVAL_WITH_TRIGGER = 5 * 60
POLL_INTERVAL_ON_ERROR = 10


async def trigger_handler(_provider_id: str) -> None:
    TRIGGER.set()


async def wait_for_trigger(timeout: float) -> bool:
    """Wait until a trigger arrives or ``timeout`` seconds pass, and return whether a trigger arrived."""
    try:
        await asyncio.wait_for(TRIGGER.wait(), timeout)
    except TimeoutError:
        return False
    return True


# The engine state that was last reported to the Nextcloud log.
_LAST_ENGINE_STATE: tuple[str, str | None] | None = None
_ENGINE_STATE_LOCK = threading.Lock()


def engine_notice() -> str | None:
    """The message for the Nextcloud log if the engine fell back to spaCy or loaded GLiNER again."""
    global _LAST_ENGINE_STATE
    with _ENGINE_STATE_LOCK:
        previous, state = _LAST_ENGINE_STATE, engine_state()
        _LAST_ENGINE_STATE = state
    if state[1] is not None and state != previous:
        return f"The GLiNER model could not be loaded ({state[1]}). Texts are analyzed with the spaCy detection engine until loading it succeeds."
    if state[1] is None and previous is not None and previous[1] is not None:
        return "The GLiNER model is loaded. Texts are analyzed with the GLiNER detection engine again."
    return None


async def process_task(nc: AsyncNextcloudApp, task: dict[str, Any]) -> None:
    loop = asyncio.get_running_loop()

    def on_progress(percent: float) -> None:
        # Wait for each update, as Nextcloud marks a task as running again if its progress arrives after its result.
        asyncio.run_coroutine_threadsafe(nc.providers.task_processing.set_progress(task["id"], percent), loop).result()

    try:
        handler = TASK_HANDLERS[task["type"]]
        settings = await _resolve_task_settings(nc)
        # Presidio is CPU-bound, so it runs in a worker thread to keep the event loop responsive.
        output = await asyncio.to_thread(handler, task["input"], on_progress=on_progress, settings=settings)
    except Exception as e:
        await nc.log(LogLvl.ERROR, f"Failed to process task {task['id']}: {e}")
        await nc.providers.task_processing.report_result(
            task["id"], error_message=str(e), user_facing_error_message="The text could not be processed."
        )
        return
    await nc.providers.task_processing.report_result(task["id"], output)


async def process_tasks() -> None:
    """Fetch and process tasks for all providers one at a time until shutdown."""
    nc = AsyncNextcloudApp()
    provider_ids = [provider.id for provider, _ in TASK_PROCESSING_PROVIDERS]
    task_types = list(TASK_HANDLERS)
    poll_interval = POLL_INTERVAL
    while not SHUTDOWN.is_set():
        TRIGGER.clear()
        if not (APP_ENABLED.is_set() and MODEL_SETTLED.is_set()):
            await wait_for_trigger(POLL_INTERVAL)
            continue
        try:
            response = await nc.providers.task_processing.next_task(provider_ids, task_types)
            if response:
                await process_task(nc, response["task"])
                notice = engine_notice()
                if notice:
                    await nc.log(LogLvl.WARNING, notice)
            elif await wait_for_trigger(poll_interval):
                poll_interval = POLL_INTERVAL_WITH_TRIGGER
        except Exception:
            LOGGER.exception("Failed to fetch or process the next task")
            await wait_for_trigger(POLL_INTERVAL_ON_ERROR)


REDACT_FILE_ACTION_NAME = "redact_pii_file"
REDACT_FOLDER_ACTION_NAME = "redact_pii_folder"
PSEUDONYMIZE_FILE_ACTION_NAME = "pseudonymize_pii_file"
PSEUDONYMIZE_FOLDER_ACTION_NAME = "pseudonymize_pii_folder"
REDACT_FILE_ACTION_HANDLER = "/redact_file"
PSEUDONYMIZE_FILE_ACTION_HANDLER = "/pseudonymize_file"
# AppAPI matches by substring, so "text/" matches all text/* types but not e.g. ODT documents or JSON files.
TEXT_FILE_ACTION_MIME = "text/"
# The Files app gives every folder the MIME type "httpd/unix-directory"; "dir" alone would also match file
# types such as "application/x-director".
REDACT_FOLDER_ACTION_MIME = "unix-directory"
# AppAPI passes an unset default action to the Files app as `null`, which the Files app treats as a default action.
# Ordering after the built-in "Download" action (30) keeps any real default action, e.g. "View", ahead of this one.
REDACT_FILE_ACTION_ORDER = 31
# The actions of the Files menus: ``(name, label, route, mime, order)``.
FILES_ACTIONS = [
    (
        REDACT_FILE_ACTION_NAME,
        "Redact text",
        REDACT_FILE_ACTION_HANDLER,
        TEXT_FILE_ACTION_MIME,
        REDACT_FILE_ACTION_ORDER,
    ),
    (
        REDACT_FOLDER_ACTION_NAME,
        "Redact all text files",
        REDACT_FILE_ACTION_HANDLER,
        REDACT_FOLDER_ACTION_MIME,
        REDACT_FILE_ACTION_ORDER,
    ),
    (
        PSEUDONYMIZE_FILE_ACTION_NAME,
        "Pseudonymize text",
        PSEUDONYMIZE_FILE_ACTION_HANDLER,
        TEXT_FILE_ACTION_MIME,
        REDACT_FILE_ACTION_ORDER + 1,
    ),
    (
        PSEUDONYMIZE_FOLDER_ACTION_NAME,
        "Pseudonymize all text files",
        PSEUDONYMIZE_FILE_ACTION_HANDLER,
        REDACT_FOLDER_ACTION_MIME,
        REDACT_FILE_ACTION_ORDER + 1,
    ),
]


def notify(nc: NextcloudApp, subject: str, message: str = "") -> None:
    """Notify the user; a notification that fails is logged, as it must not stop the files still to be processed."""
    try:
        nc.notifications.create(subject, message)
    except Exception as e:
        LOGGER.warning("Could not notify the user, %s: %s", subject, e)


def redact_in_its_language(text: str, settings: Settings | None = None) -> str:
    """Redact the text of a file: the Files actions have no language input, so the text decides its language.

    The identifiers of every supported language are redacted wherever the language of the text found nothing.
    """
    return redact_text(text, language=None, foreign_identifiers=True, settings=settings)


def folder_allows_a_copy(nc: NextcloudApp, path: str, *, node_path: str | None = None) -> bool:
    """Whether a copy can be written in the folder ``path``: it exists and a file can be created in it.

    A folder that is not found allows nothing; any other failure of the lookup is raised. The log line of a
    folder that is not found names ``node_path``, the node whose folder is asked, or else the folder.
    """
    try:
        folder = nc.files.by_path(path)
    except NextcloudException as e:
        if e.status_code != 404:  # WebDAV answers 404 for a missing path with a plain NextcloudException
            raise
        LOGGER.debug("The folder of %s cannot be read: %s", node_path or path, e)
        return False
    return folder is not None and folder.is_creatable


def parent_allows_a_copy(nc: NextcloudApp, node) -> bool:
    """Whether a copy of ``node`` can be written next to it: its folder exists and a file can be created in it.

    ``is_creatable`` is false for every file, so the folder is asked.
    """
    return folder_allows_a_copy(nc, posixpath.dirname(node.user_path), node_path=node.user_path)


def redact_file(nc: NextcloudApp, file_info: ActionFileInfo) -> None:
    """Write a redacted copy of the file next to the original and notify the user of the outcome."""
    failure = f"Could not redact {file_info.name}"
    try:
        node = nc.files.by_id(file_info.fileId)
        if node is None or node.is_dir:
            notify(nc, failure, "The file could not be found.")
            return
        if batch.is_redacted_copy(node.user_path):
            nc.notifications.create(f"{node.name} is already a redacted copy")
            return
        if not parent_allows_a_copy(nc, node):
            LOGGER.warning("Not redacting %s: no file can be created in this folder", node.user_path)
            notify(nc, failure, "No file can be created in this folder, so no redacted copy can be written.")
            return
        try:
            copy_path = redact_file_copy(
                nc, node, functools.partial(redact_in_its_language, settings=_resolve_action_settings(nc))
            )
        except OversizeFileError as e:
            notify(nc, f"Could not redact {node.name}", f"The file is {e.reason} and was skipped.")
            return
        except NotUtf8Error:
            notify(nc, failure, "The file is not a UTF-8 encoded text file.")
            return
        if copy_path is None:
            notify(nc, f"A redacted copy of {node.name} is already up to date")
            return
        notify(nc, f"Redacted copy of {node.name} saved as {posixpath.basename(copy_path)}")
    except Exception as e:
        nc.log(LogLvl.ERROR, f"Failed to redact file {file_info.fileId}: {e}")
        notify(nc, failure, batch.failure_message(e))


def pseudonymize_file(nc: NextcloudApp, file_info: ActionFileInfo) -> None:
    """Write a pseudonymized copy of the file and the mapping next to the original and notify the user."""
    failure = f"Could not pseudonymize {file_info.name}"
    try:
        node = nc.files.by_id(file_info.fileId)
        if node is None or node.is_dir:
            notify(nc, failure, "The file could not be found.")
            return
        if not parent_allows_a_copy(nc, node):
            LOGGER.warning("Not pseudonymizing %s: no file can be created in this folder", node.user_path)
            notify(nc, failure, "No file can be created in this folder, so no pseudonymized copy can be written.")
            return
        copy_path, mapping_path = pseudonymize_node(nc, node, _resolve_action_settings(nc))
    except OversizeFileError as e:
        notify(nc, failure, f"The file is {e.reason} and was skipped.")
        return
    except NotUtf8Error:
        notify(nc, failure, "The file is not a UTF-8 encoded text file.")
        return
    except OrphanedCopyError as e:
        nc.log(LogLvl.ERROR, f"Failed to pseudonymize file {file_info.fileId}: {e}")
        notify(
            nc,
            failure,
            f"The mapping could not be written and the copy {posixpath.basename(e.copy_path)} could not be removed. "
            "Delete it, as it is of no use without the mapping.",
        )
        return
    except Exception as e:
        nc.log(LogLvl.ERROR, f"Failed to pseudonymize file {file_info.fileId}: {e}")
        notify(nc, failure, batch.failure_message(e))
        return
    notify(
        nc,
        f"Pseudonymized copy of {node.name} saved as {posixpath.basename(copy_path)}",
        f"The original values are in {posixpath.basename(mapping_path)}. Do not share it with the copy.",
    )


def _log_batch_progress(index: int, total: int, name: str, verb: str = "Redacting") -> None:
    # One line per file would be one request per file: DEBUG, so that it is sent only while Nextcloud logs debug.
    LOGGER.debug("%s %s (%d of %d)", verb, name, index, total)


def redact_folder_action(nc: NextcloudApp, dir_info: ActionFileInfo) -> None:
    """Redact every text file under the folder recursively and notify the user with one summary."""
    failure = f"Could not redact text files in {dir_info.name}"
    try:
        node = nc.files.by_id(dir_info.fileId)
        if node is None or not node.is_dir:
            notify(nc, failure, "The folder could not be found.")
            return
        # The permissions of this folder are known here; a subfolder in which nothing can be created fails file by file.
        if not node.is_creatable:
            LOGGER.warning("Not redacting %s: no file can be created in this folder", node.user_path)
            nc.notifications.create(
                failure, "No file can be created in this folder, so no redacted copy can be written."
            )
            return
        # A Files action has no task ID, so task progress cannot be reported through TaskProcessing;
        # each file is reported through the progress callback instead.
        report = redact_folder(
            nc,
            node,
            redact=functools.partial(redact_in_its_language, settings=_resolve_action_settings(nc)),
            on_progress=_log_batch_progress,
        )
        notify_batch_summary(nc, report)
    except Exception as e:
        nc.log(LogLvl.ERROR, f"Failed to redact text files in {dir_info.fileId}: {e}")
        notify(nc, failure, batch.failure_message(e))


def pseudonymize_folder_action(nc: NextcloudApp, dir_info: ActionFileInfo) -> None:
    """Pseudonymize every text file under the folder recursively and notify the user with one summary."""
    failure = f"Could not pseudonymize text files in {dir_info.name}"
    try:
        node = nc.files.by_id(dir_info.fileId)
        if node is None or not node.is_dir:
            notify(nc, failure, "The folder could not be found.")
            return
        if not node.is_creatable:
            LOGGER.warning("Not pseudonymizing %s: no file can be created in this folder", node.user_path)
            notify(nc, failure, "No file can be created in this folder, so no pseudonymized copy can be written.")
            return
        report = pseudonymize_folder(
            nc,
            node,
            _resolve_action_settings(nc),
            on_progress=functools.partial(_log_batch_progress, verb="Pseudonymizing"),
        )
        notify_batch_summary(nc, report, done="pseudonymized", wanted="text files to pseudonymize")
    except Exception as e:
        nc.log(LogLvl.ERROR, f"Failed to pseudonymize text files in {dir_info.fileId}: {e}")
        notify(nc, failure, batch.failure_message(e))


def is_folder(file_info: ActionFileInfo) -> bool:
    """Whether a Files action was started on a folder.

    AppAPI's Files payload reports directories as "folder" (current files plugin) or "dir" (older payloads).
    """
    return file_info.fileType.lower() in ("dir", "folder")


def pseudonymize_file_or_folder(nc: NextcloudApp, file_info: ActionFileInfo) -> None:
    (pseudonymize_folder_action if is_folder(file_info) else pseudonymize_file)(nc, file_info)


def notify_batch_summary(
    nc: NextcloudApp, report: BatchReport, done: str = "redacted", wanted: str = "redactable text files"
) -> None:
    """Send a single notification summarizing how many files were processed, ``done``, failed and skipped.

    ``wanted`` names the files the folder was searched for, for the notification of a folder without any.
    """
    if not report.found_any:
        notify(nc, f"No text files in {report.folder_name}", f"No {wanted} were found in {report.folder_name}.")
        return
    # Notification bodies are fetched by every client of the user, so they carry counts only;
    # the server log names the files that were skipped or failed and the folders that could not be read.
    message = (
        f"{report.processed_count} files processed, {len(report.written)} {done}, "
        f"{len(report.failed)} failed, {len(report.skipped)} skipped."
    )
    unreadable = len(report.unreadable_folders)
    if unreadable:
        message += f" {unreadable} folder{'s' if unreadable > 1 else ''} could not be read."
    notify(nc, f"{done.capitalize()} text files in {report.folder_name}", message)


# Files actions run as background tasks, and a double click can dispatch the same request twice within about a
# second. The nodes of a request are claimed when it starts, per action: one on which the same action of the same user
# runs already is left out, as it could only wait for the first one and then report its files as skipped or write a
# second set of copies, and the user is told so by a notification. Redacted copies are kept unique by the lock of each
# original file (see ``redact_file_copy``), which also covers a folder run and a file action on one file.
_ACTIONS_RUNNING: set[tuple[str, str, int]] = set()
_ACTIONS_RUNNING_GUARD = threading.Lock()


def _claim_nodes(doing: str, user_id: str, file_ids: Iterable[int]) -> set[int]:
    """Claim each node for the action ``doing`` of the user unless it runs already; return the file ids of those."""
    with _ACTIONS_RUNNING_GUARD:
        running = {file_id for file_id in file_ids if (doing, user_id, file_id) in _ACTIONS_RUNNING}
        _ACTIONS_RUNNING.update((doing, user_id, file_id) for file_id in file_ids if file_id not in running)
    return running


def _release_nodes(doing: str, user_id: str, file_ids: Iterable[int]) -> None:
    """Give nodes back, so that a later action ``doing`` of the user on them runs."""
    with _ACTIONS_RUNNING_GUARD:
        _ACTIONS_RUNNING.difference_update((doing, user_id, file_id) for file_id in file_ids)


def notify_actions_running(nc: NextcloudApp, files: list[ActionFileInfo], doing: str) -> None:
    """Tell the user that their request on ``files`` was left out because the action ``doing`` runs on them already."""
    if len(files) == 1:
        subject = f"{files[0].name} is already being {doing}"
    else:
        subject = f"{len(files)} of the selected files are already being {doing}"
    try:
        nc.notifications.create(
            subject, "This request was ignored. The result of the one started first comes as a separate notification."
        )
    except Exception as e:
        LOGGER.error("Failed to tell the user that an action on %s runs already: %s", files[0].name, e)


def process_files(
    user_id: str,
    files: list[ActionFileInfo],
    process_file: Callable[[NextcloudApp, ActionFileInfo], None],
    doing: str,
) -> None:
    """Run ``process_file`` on each file as the user who triggered the action, so Nextcloud checks their permissions.

    ``doing`` names the action, e.g. ``redacted``: a file or folder on which it runs for the user already is left out
    and the user told so. A failed load of the GLiNER model, or its recovery, is reported to the Nextcloud log once
    the files are done.
    """
    MODEL_SETTLED.wait()
    nc = NextcloudApp()
    nc.set_user(user_id)
    log_at_nextcloud_level(nc)  # the capabilities of the user are fetched by set_user; this costs no request
    running = _claim_nodes(doing, user_id, {file_info.fileId for file_info in files})
    # A selection that names a node twice counts it once, dropped or processed.
    dropped = {file_info.fileId: file_info for file_info in files if file_info.fileId in running}
    todo = {file_info.fileId: file_info for file_info in files if file_info.fileId not in running}
    if dropped:
        notify_actions_running(nc, list(dropped.values()), doing)
    # Each claim is given back once, by the request that made it: once a file's action released its claim it is not
    # released again at the end, as another request may hold the claim since.
    held = set(todo)
    try:
        for file_id, file_info in todo.items():
            process_file(nc, file_info)
            _release_nodes(doing, user_id, [file_id])
            held.remove(file_id)
    finally:
        _release_nodes(doing, user_id, held)
    # Every action runs on the engine, so any may be the first to see a failed load or a recovery.
    notice = engine_notice()
    if notice:
        nc.log(LogLvl.WARNING, notice)


def redact_file_or_folder(nc: NextcloudApp, file_info: ActionFileInfo) -> None:
    (redact_folder_action if is_folder(file_info) else redact_file)(nc, file_info)


def redact_files(user_id: str, files: list[ActionFileInfo]) -> None:
    process_files(user_id, files, redact_file_or_folder, "redacted")


def pseudonymize_files(user_id: str, files: list[ActionFileInfo]) -> None:
    process_files(user_id, files, pseudonymize_file_or_folder, "pseudonymized")


def _folder_to_ask(file_info: ActionFileInfo) -> str:
    """The folder that must allow a copy for ``file_info``: a folder itself, as its action asks; else the file's."""
    path = posixpath.join(file_info.directory, file_info.name)
    return path if is_folder(file_info) else posixpath.dirname(path)


def no_copy_is_possible(user_id: str, files: list[ActionFileInfo]) -> bool:
    """Whether no copy can be written for or in any node of ``files``, asked as the user who chose the action.

    Each folder is asked once. A lookup that fails in any other way than by a 404 is no refusal: the answer is
    False and the action decides, as it does without this check.
    """
    if not files:
        return False
    folders = dict.fromkeys(_folder_to_ask(file_info) for file_info in files)
    try:
        nc = NextcloudApp()
        nc.set_user(user_id)
        return all(not folder_allows_a_copy(nc, folder) for folder in folders)
    except Exception as e:
        LOGGER.debug("The folders %s cannot be asked, the action decides: %s", list(folders), e)
        return False


async def answer_files_action(
    nc: AsyncNextcloudApp,
    files: list[ActionFileInfo],
    process: Callable[[str, list[ActionFileInfo]], None],
    background_tasks: BackgroundTasks,
) -> JSONResponse:
    """Queue ``process`` on ``files`` for the user who asked; answer 403 when no copy can be written at all.

    An answer that is not an error stands for an accepted action. The task is queued first, whatever the check finds:
    its handlers tell the user what was refused. The check asks Nextcloud, so it runs in a worker thread.
    """
    user_id = await nc.user
    background_tasks.add_task(process, user_id, files)
    if await asyncio.to_thread(no_copy_is_possible, user_id, files):
        return JSONResponse(content={}, status_code=403)
    return JSONResponse(content={})


@APP.post(REDACT_FILE_ACTION_HANDLER)
async def redact_file_action(
    files: ActionFileInfoEx,
    nc: Annotated[AsyncNextcloudApp, Depends(anc_app)],
    background_tasks: BackgroundTasks,
):
    return await answer_files_action(nc, files.files, redact_files, background_tasks)


@APP.post(PSEUDONYMIZE_FILE_ACTION_HANDLER)
async def pseudonymize_file_action(
    files: ActionFileInfoEx,
    nc: Annotated[AsyncNextcloudApp, Depends(anc_app)],
    background_tasks: BackgroundTasks,
):
    return await answer_files_action(nc, files.files, pseudonymize_files, background_tasks)


def enabled_handler(enabled: bool, nc: NextcloudApp) -> str:
    # This will be called each time application is `enabled` or `disabled`
    # NOTE: `user` is unavailable on this step, so all NC API calls that require it will fail as unauthorized.
    try:
        if enabled:
            for provider, task_type in TASK_PROCESSING_PROVIDERS:
                nc.providers.task_processing.register(provider, task_type)
            APP_ENABLED.set()
            for name, label, route, mime, order in FILES_ACTIONS:
                nc.ui.files_dropdown_menu.register_ex(name, label, route, mime=mime, icon="img/icon.svg", order=order)
            # Registering the form on every enable also refreshes its schema after upgrades
            # (a re-registration edits the existing form in place). Its failure costs the form and not the
            # tasks: an error returned from here makes Nextcloud disable the ExApp again.
            try:
                nc.ui.settings.register_form(admin_settings_form())
            except Exception as e:
                nc.log(LogLvl.ERROR, f"Failed to register the settings form: {e}")
        else:
            APP_ENABLED.clear()
            for provider, _ in TASK_PROCESSING_PROVIDERS:
                nc.providers.task_processing.unregister(provider.id)
            for name, *_ in FILES_ACTIONS:
                nc.ui.files_dropdown_menu.unregister(name)
            nc.ui.settings.unregister_form(ADMIN_SETTINGS_FORM_ID)
    except Exception as e:
        nc.log(LogLvl.ERROR, f"Failed to {'register' if enabled else 'unregister'} app features: {e}")
        # A non-empty string is shown to the Nextcloud administrator as an error.
        return str(e)
    return ""


if __name__ == "__main__":
    # Wrapper around `uvicorn.run`.
    # You are free to call it directly, with just using the `APP_HOST` and `APP_PORT` variables from the environment.
    os.chdir(Path(__file__).parent)
    run_app("main:APP", log_level="trace")
