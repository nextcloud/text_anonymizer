<!--
SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- "Contains sensitive text?" (`text_anonymizer:contains_pii`) TaskProcessing task type, which returns "true" or
  "false" depending on whether the input text contains PII. Dates and URLs do not count.
- `reversible` mode for the "Redact sensitive text" TaskProcessing task type, which replaces each PII entity with a
  numbered placeholder per type and returns the mapping from the placeholders to the original values as a second output.
- "Pseudonymize text" file action for text files, which applies the `reversible` mode of the redact task to a file and
  saves a pseudonymized copy next to the original, together with the mapping from its placeholders to the original
  values in a JSON file beside it.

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

[Unreleased]: https://github.com/nextcloud/text_anonymizer/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/nextcloud/text_anonymizer/releases/tag/v0.1.0
