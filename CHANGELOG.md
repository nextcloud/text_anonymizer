<!--
SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The three task types take the language of their text by default, as the Files actions do: the language input has
  a new first option, "Detect automatically" (`auto`), which is its default, and a task without a language is
  analyzed the same way. As in the Files actions, a text whose language is detected is also checked for the
  identifiers only the other supported language knows, e.g. a US social security number in a German text. A text in
  a language other than English or German is analyzed as English, as before. Set `en` or `de` to keep the language
  fixed and run only its recognizers; a task without a language was analyzed as English before.

### Fixed

- A very short German text, such as an identifier with its label, is detected as German more often. The detector
  often ranks such a text as Luxembourgish, or as having no language when digits outweigh its words; German close
  behind and well ahead of English now counts. This affects the Files actions and tasks without a language.
- A short English text with a German name, such as "Jürgen Becker is an American", is no longer detected as German
  as often: German now has to clearly beat English. This affects the Files actions and tasks without a language.
- German licence plates (`DE_KFZ`) are matched with their case, so ordinary German phrases such as "ist um 10" no
  longer count as plates. Plates written in lowercase are no longer found.

## [0.2.0] - 2026-12-16

### Added

- "Contains sensitive text?" (`text_anonymizer:contains_pii`) TaskProcessing task type, which returns "true" or
  "false" depending on whether the input text contains PII. Dates and URLs do not count.
- `reversible` mode for the "Redact sensitive text" TaskProcessing task type, which replaces each PII entity with a
  numbered placeholder per type and returns the mapping from the placeholders to the original values as a second output.
- "Redact all text files" action for folders, which writes a redacted copy next to every text file in the folder and
  its subfolders, skips the files whose copy is up to date, and sums up the run in one notification.
- A file size limit for the "Redact text" action: a file larger than `TEXT_ANONYMIZER_MAX_FILE_BYTES` (10 MiB by
  default) is skipped, and the notification says so.
- "Pseudonymize text" file action for text files, which applies the `reversible` mode of the redact task to a file and
  saves a pseudonymized copy next to the original, together with the mapping from its placeholders to the original
  values in a JSON file beside it. Like "Redact text", it skips a file larger than `TEXT_ANONYMIZER_MAX_FILE_BYTES`
  (10 MiB by default).
- "Pseudonymize all text files" action for folders, which writes a pseudonymized copy and its mapping next to every
  text file in the folder and its subfolders, and sums up the run in one notification.
- The GLiNER model as the default detection engine, with the spaCy engine as a fallback. The model, about 1.2 GB, is
  downloaded while the app is initialized and kept in its persistent storage.
- German language support for the three TaskProcessing task types through an optional language input: "Detect sensitive
  text", "Redact sensitive text" and "Contains sensitive text?" analyze a German text with the German model and its
  recognizers.
- German language support for the "Redact text", "Redact all text files", "Pseudonymize text" and "Pseudonymize all
  text files" actions: the language of each file is detected, and the identifiers of every supported language are
  redacted or pseudonymized.
- A detection confidence threshold, set by administrators under Administration settings (Assistant) or through
  the `TEXT_ANONYMIZER_SCORE_THRESHOLD` environment variable. Every task and Files action leaves out the entities
  scored below it. No threshold is in force until one is set.
- Ignored entity types, set by administrators under Administration settings (Assistant) or through the
  `TEXT_ANONYMIZER_IGNORED_ENTITY_TYPES` environment variable, e.g. `URL,DATE_TIME`. Every task and Files action
  leaves out the entities of these types. None are ignored until a list is set.
- Allow-list patterns, set by administrators under Administration settings (Assistant) or through the
  `TEXT_ANONYMIZER_ALLOW_PATTERNS` environment variable: regular expressions for what must never be redacted, e.g.
  public company names. Every task and Files action keeps an entity that a pattern matches as a whole, or that sits
  inside a match. A pattern that is invalid, too broad or too slow is ignored with a warning.
- The app's log lines, such as the failure of a task or a Files action, are sent to the Nextcloud log.

### Changed

- "Redact text" and "Redact all text files" skip a file whose redacted copy is up to date, i.e. was made from the
  content the file still has. A copy made by 0.1.0 is not recognised as up to date: the first action on such a file
  writes one more numbered copy next to it, as 0.1.0 did on every action. The app keeps one small record per
  redacted file in Nextcloud's app configuration; uninstalling the app does not remove these records.

## [0.1.0] - 2026-11-10

### Added

- "Detect sensitive text" (`text_anonymizer:detect_pii`) TaskProcessing task type, which lists each distinct PII entity
  found in the input text.
- "Redact sensitive text" (`text_anonymizer:redact_pii`) TaskProcessing task type, which replaces each PII entity in
  the input text with a placeholder naming its type.
- "Redact text" file action for text files, which saves a redacted copy next to the original and notifies the user
  when it is ready.
- PII detection with [Presidio](https://presidio.dataprivacystack.org/) and the `en_core_web_lg` spaCy model.
- Chunked analysis of long texts, with task progress reported to Nextcloud after each chunk.
- Support for Nextcloud 31 to 36.

<!-- Links -->

[Unreleased]: https://github.com/nextcloud/text_anonymizer/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/nextcloud/text_anonymizer/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/nextcloud/text_anonymizer/releases/tag/v0.1.0
