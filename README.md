<!--
SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Nextcloud Text Anonymizer

A Nextcloud ExApp that detects and redacts personal and sensitive information (PII) in text and text files.
It is useful when the text is going to be used somewhere it might leak, for example in an AI prompt.

It uses [Presidio](https://presidio.dataprivacystack.org/) under the hood, with the
[GLiNER PII model](https://huggingface.co/urchade/gliner_multi_pii-v1) for named entity recognition by default. The
[`en_core_web_lg`](https://spacy.io/models/en#en_core_web_lg) and
[`de_core_news_lg`](https://spacy.io/models/de#de_core_news_lg) spaCy models serve as the fallback engine, set with
`TEXT_ANONYMIZER_ENGINE=spacy`, or used while the GLiNER model cannot be loaded.

## Features

- **Three TaskProcessing task types**, each with an optional language: detected from the text by default, or English or
  German. Other apps and users can call these through the Nextcloud TaskProcessing API, for example from the Assistant
  or an automated workflow that does not know the language of the text:
  - **Detect sensitive text** (`text_anonymizer:detect_pii`) lists each distinct PII entity found in the input as a
    `TYPE: value` line, in order of first appearance. The output is empty if nothing was found.
  - **Redact sensitive text** (`text_anonymizer:redact_pii`) replaces each PII entity with a placeholder naming its
    type, e.g. `Call John at 555-123-4567` becomes `Call <PERSON> at <PHONE_NUMBER>`. Its `reversible` mode numbers
    the placeholders per type instead, e.g. `Call <PERSON_1> at <PHONE_NUMBER_1>`, and returns the mapping from each
    placeholder to its original value as a second output.
  - **Contains sensitive text?** (`text_anonymizer:contains_pii`) answers only `true` or `false`, for flows that
    need to know whether a text is safe to pass on. Dates and URLs do not count for it, as they turn up in ordinary
    sentences; the other two tasks still list and replace them. A match inside a URL counts when Presidio scores it
    above the URL, so an e-mail address, an IBAN or a card number inside a link is found, while a phone number
    inside a link (0.40 against the link's 0.60) is not.
- **"Redact text" action in Files.** Text files have a "Redact text" entry in their action menu. It saves a redacted
  copy next to the original, e.g. `notes (redacted).txt` (then `notes (redacted 2).txt`, and so on), and leaves the
  original file unchanged. A notification tells the user when the copy is ready or why it failed. Files are read and
  written as the user who started the action, so Nextcloud's usual file permissions apply. A redacted copy is never
  redacted again. A file whose redacted copy was made from its current content is skipped; when the original has
  changed since, a new copy is written next to the older one, which stays until it is deleted. The language of the
  text decides which recognizers run; identifiers that only the other supported language's recognizers know, such
  as a German passport number in an English letter, are redacted as well.
- **"Pseudonymize text" action in Files.** It does the same as the `reversible` mode of the redact task, for a file: it
  saves a pseudonymized copy next to the original, e.g. `notes (pseudonymized).txt`, together with the mapping from its
  placeholders to the original values in a JSON file beside it, `notes (pseudonymized).txt.mapping.json`. The mapping
  holds the original values, so keep it as private as the original and do not share it with the copy. Like "Redact
  text", it analyzes a file in the language of its text and replaces the identifiers of the other supported language
  as well.
- **"Redact all text files" action for folders.** Folders have an entry that redacts every text file in them, in
  their subfolders too, one file at a time. Each copy is saved next to its original, as the "Redact text" action
  saves it, and a file that already has a copy of its current content is skipped. Every file is analyzed in the
  language of its text, as the "Redact text" action does. One notification sums up how many files were redacted,
  failed and skipped; the server log names the failed and oversized files and the folders that could not be read.
  Besides `text/*` files, the folder action takes structured text such as JSON, YAML, XML and shell scripts. SVG
  images are left alone.
- **"Pseudonymize all text files" action for folders.** It does for every text file in the folder and its subfolders
  what the "Pseudonymize text" action does for one: each pseudonymized copy and its mapping are saved next to the
  original. The pseudonymized copies and mappings already in the folder are skipped; every other file gets a new pair
  on each run. One notification sums up how many files were pseudonymized, failed and skipped.
- **Files larger than 10 MiB are skipped**, by every Files action, as analyzing a file of that size takes minutes. The
  "Redact text" and "Pseudonymize text" actions say so in their notification. The limit is the environment variable
  `TEXT_ANONYMIZER_MAX_FILE_BYTES` of the app, in bytes; its default is `10485760`.
- **Detects Presidio's built-in entity types**, such as names, email addresses, phone numbers, locations, dates,
  credit card numbers, IBANs, IP addresses, URLs and several country-specific ID numbers. See Presidio's
  [list of supported entities](https://presidio.dataprivacystack.org/supported_entities/).
- **Handles long texts.** Text is analyzed in chunks of up to 10,000 characters, split at line breaks or spaces where
  possible, and the task progress is reported to Nextcloud after each chunk.
- **Picks up tasks quickly.** On Nextcloud 33 and later, Nextcloud notifies the app as soon as a new task is
  scheduled. On older versions, the app checks for new tasks every 5 seconds.
- **Configurable detection.** Administrators can set a confidence threshold, ignore entity types and allow-list
  patterns under Administration settings (Assistant), with environment-variable fallbacks. See
  [Configuration](#configuration).
- **Logs to Nextcloud.** The app's log lines, such as the failure of a task or a Files action, are sent to the
  Nextcloud log, at the log level Nextcloud is set to.

## Configuration

Detection is configured by administrators under Administration settings (Assistant; Artificial
Intelligence on Nextcloud 31). Each setting has an environment-variable fallback with the same name: a
value saved by an administrator overrides the environment variable, and the environment variable
overrides the built-in default. An
empty or invalid value saved by an administrator keeps the environment value, so a list that the
environment sets is removed by removing the variable.

- `TEXT_ANONYMIZER_SCORE_THRESHOLD` — minimum confidence score (0.0 to 1.0) for an entity to be reported or
  redacted. Until this or the admin setting is set, entities are reported regardless of confidence; the admin
  form shows 0.5 as a placeholder, a suggestion to start from. The threshold applies to every task and Files
  action. In the reversible mode an entity below it stays in the text and out of the mapping. **Contains sensitive
  text?** answers `true` only for an entity at or above it.
- `TEXT_ANONYMIZER_IGNORED_ENTITY_TYPES` — comma-separated entity types that are never reported or redacted,
  for example `URL,DATE_TIME`. Default: none. In the reversible mode and the "Pseudonymize text" action an ignored
  entity stays in the text and out of the mapping, and **Contains sensitive text?** does not count it. An ignored
  `URL` no longer hides the entities inside it, so a phone number in a link then counts. In a file, an ignored entity
  no longer hides an identifier of another language either.
- `TEXT_ANONYMIZER_ALLOW_PATTERNS` — regular expressions, one per line, or several joined with `|` on one line (the
  admin form takes a single line, so use `|` there and not commas, a comma being part of the expression). A detected
  entity is kept as-is when one of them matches its whole text, or when it sits inside a match of one, for example
  public company names. A pattern that matches only part of a longer name does not keep it: `Paris` keeps Paris, not
  Paris Hilton. Within one alternation put the longer alternative first, as in `Nextcloud GmbH|Nextcloud`. A pattern
  that is invalid, that stands for any text (it can match nothing, such as `(Inc\.)?` or `.*`, or it matches `.+` or
  `\w+`, which match a short string of ordinary letters and digits the app tries it on), that would keep one of the
  made-up names, card numbers, IBANs, phone numbers, IP addresses or digit runs of six or more digits planted in the
  app's sample text (as `[^\n]{8,}`, `\w{4,}` or `\d{6,}` do), or that takes too long on a text is ignored with a
  warning in the ExApp log. A pattern names what is to be kept, not a whole kind of personal data. Default: none.
  In the reversible mode an allow-listed entity stays in the text and out of the mapping, and **Contains sensitive
  text?** does not count it. That task matches the patterns in each chunk of 10,000 characters on its own, so a
  match across a chunk boundary keeps nothing there. In a file, an allow-listed entity does not hide an identifier
  of another language.

Entity types follow Presidio's names, e.g. `PERSON`, `URL` or `DATE_TIME` (see Presidio's
[list of supported entities](https://presidio.dataprivacystack.org/supported_entities/)).

## Screenshots

![Redact sensitive text task in reversible mode, with each PII entity replaced by a numbered placeholder](screenshots/screenshot_assistant_reversible.png)

![Mapping output of the reversible mode, from each numbered placeholder to its original value](screenshots/screenshot_assistant_reversible_mapping.png)

An example workflow: the pseudonymized text is summarized by another Assistant task, and the placeholders in the
summary are then replaced with the original values from the mapping. Text Anonymizer itself does not put the original
values back.

![Summarize task in the Nextcloud Assistant, run on the pseudonymized meeting note](screenshots/screenshot_workflow_summarize.png)

![Summary with its placeholders replaced by the original values from the mapping of the reversible mode](screenshots/screenshot_workflow_restored.png)

![Detect sensitive text task in the Nextcloud Assistant, with an English meeting note as input](screenshots/screenshot_assistant_detect_input.png)

![Detect sensitive text task listing the PII entities found in an English meeting note](screenshots/screenshot_assistant_detect.png)

![Detect sensitive text task with the language set to Deutsch, listing the PII entities found in a German meeting protocol](screenshots/screenshot_assistant_detect_german.png)

![Redact all text files and Pseudonymize all text files actions in the action menu of a folder](screenshots/screenshot_folder_action.png)

![Notifications summing up two runs of the Redact all text files action: one redacted 6 files, the next skipped the 12 files that were up to date or already redacted copies](screenshots/screenshot_folder_notification.png)

![Folder with a redacted copy next to each text file after the Redact all text files action](screenshots/screenshot_folder_redacted_copies.png)

![Redacted copy of a text file opened in Nextcloud, with placeholders in place of the names, date, IBAN, e-mail address and phone number](screenshots/screenshot_redacted_file.png)

![German meeting protocol opened in Nextcloud before redaction](screenshots/screenshot_german_file.png)

![Redacted copy of the German meeting protocol, with placeholders in place of the names, places, IBAN, phone number and IP address](screenshots/screenshot_german_file_redacted.png)

## Limitations

- **Currently supports English and German only.** Texts in other languages are analyzed with the English model and
  recognizers, so many entities will be missed.
- **The language is detected once per text.** A task without a language and the Files actions analyze the whole text
  in its main language. With the spaCy engine, a German text that quotes English can miss an English date, such as a
  written-out date of birth, as the German model has no date label; the GLiNER engine finds it. A very short text,
  e.g. a single identifier with its label, is often not recognized as German and is then analyzed as English. The
  other way round, a short English text with a German-looking name can be detected as German; with the spaCy engine an
  English date or nationality in it is then missed, e.g. the date of birth in `Name: Peter Wagner, DOB March 12, 1980`,
  while the GLiNER engine finds it. Set the language of the task when it is known.
- **The GLiNER engine downloads its model.** About 1.2 GB are fetched from the Hugging Face Hub while the app is
  initialized and kept in the app's persistent storage. If the Hub is unreachable, the spaCy engine is used instead
  and the download is tried again later, after a minute at first and at most once an hour;
  `TEXT_ANONYMIZER_ENGINE=spacy` skips the download.
- **Detection is not perfect.** Presidio combines pattern matching with a statistical model, so it can miss entities
  and flag text that is not sensitive. Check the output before relying on it, especially for sensitive data.
- **Detection output and the reversible mapping contain the sensitive values.** The "Detect sensitive text" task
  returns the values it found, and the reversible mode of the redact task returns the mapping from its placeholders to
  the original values, so both need the same care as the input.
- **Only plain text files.** The "Redact text" and "Pseudonymize text" actions are offered for `text/*` files only,
  "Redact all text files" and "Pseudonymize all text files" for folders, and the four actions work only with UTF-8
  encoded content. Documents such as
  ODT, DOCX or PDF are not supported.
- **One task at a time.** Tasks are processed one after another, on the CPU only. The first task after the app starts
  takes several seconds longer while the detection models load.
- **Entities split across chunks may be missed.** In texts longer than 10,000 characters, an entity that happens to
  span a chunk boundary may not be detected. Chunks are split at line breaks or spaces to make this rare.
- **Copies made by 0.1.0 are not recognised as up to date.** After an upgrade from 0.1.0, the first "Redact text" or
  "Redact all text files" action on a file that already has a redacted copy writes one more numbered copy next to it.
- **Uninstalling leaves records behind.** The app keeps one small record per redacted file in Nextcloud's app
  configuration, and uninstalling the app does not remove these records.

## Requirements

- Nextcloud server version 31 to 36 with [AppAPI](https://github.com/nextcloud/app_api) and a configured deploy daemon.
- The image is built for CPUs; GPUs are not supported at this time.

## Development

For building and running the ExApp for development:

```bash
# Activate the virtual environment
$(poetry env activate)

# Install dependencies
poetry install

# Start the app server
APP_HOST=0.0.0.0 APP_ID=text_anonymizer APP_PORT=9040 APP_SECRET=12345 APP_VERSION=<APP_VERSION> NEXTCLOUD_URL=http://nextcloud.local COMPUTE_DEVICE=CPU python3 ex_app/lib/main.py

# Register and enable the app in a local nextcloud-docker-dev environment
make register
```

Running `make` without a target lists the targets for other Nextcloud versions.

## License

[AGPL-3.0-or-later](./LICENSES/AGPL-3.0-or-later.txt)
