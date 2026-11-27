# Security Policy

## Supported versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | yes       |

## Scope

`specground` is an offline, standard-library-only library. It makes **no network
calls**, uses **no API keys or credentials**, spawns **no subprocesses** at
runtime, and evaluates **no untrusted code**. Its only external interpreter is
SQLite (via `sqlite3`), and all queries use fixed SQL strings with bound
parameters.

## Threat model and mitigations

- **FTS5 / SQL injection.** User queries are reduced by `sanitize_query()` to
  double-quoted alphanumeric phrase tokens and passed as a bound `MATCH ?`
  parameter. Nothing user-controlled is ever interpolated into SQL.
  See `tests/test_index.py` for injection-safety coverage.
- **Path handling.** `Trace.from_jsonl` never calls `os.stat`/`is_file` on raw
  JSONL text (avoids `ENAMETOOLONG` on POSIX). CLI errors are caught and
  returned as clean messages with exit code 2, never a traceback that could
  leak internals.
- **Untrusted corpus JSON.** `load_corpus()` validates structure, unique ids, and
  types before any indexing; malformed input raises `SpecgroundError`.

## Reporting a vulnerability

Please **do not** open a public issue for security problems. Report privately to
the maintainer via the GitHub repository's security advisory / private contact,
with:

- a description of the issue and its impact,
- a minimal reproduction (corpus file, query, or trace),
- the affected version and platform.

You can expect an acknowledgement within a few business days. This is a
portfolio project maintained alongside full-time work, so triage is best-effort;
we will still credit reporters who prefer it.

## Out of scope

Any deployment that adds a network layer, a model, OCR/PDF ingestion, or
untrusted plugin code changes the threat model and is not covered here.
