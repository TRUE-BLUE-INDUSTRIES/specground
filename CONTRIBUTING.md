# Contributing to specground

Thanks for your interest. This is portfolio evidence for forward-deployed /
AI-integration engineering work, so the bar is: **small, honest, working,
offline, standard-library-only**.

## Ground rules

- Runtime code (`src/specground/`) uses **only the Python standard library**.
  SQLite FTS5 is part of CPython's `sqlite3`. `pytest` is allowed in `tests/`
  only. No model, no API keys, no network at runtime.
- Keep it cross-platform. CI runs on `ubuntu-latest` and `windows-latest`,
  Python 3.10–3.13.
- Do not add a dependency to solve a problem a few lines of stdlib can solve.
- Never `os.stat`/`Path.is_file` a raw JSONL string (POSIX raises
  `ENAMETOOLONG`). `Trace.from_jsonl` already guards this — keep it that way.
- Windows subprocess tests must inherit the **full** `os.environ` (copy it, then
  add to `PYTHONPATH`); a trimmed env breaks Windows subprocesses.
- User input into FTS5 is always sanitized and passed as a bound `MATCH ?`
  parameter — never interpolated into SQL.

## Setup

```bash
python -m venv .venv
./.venv/Scripts/python -m pip install -e ".[dev]"   # Windows
# ./.venv/bin/python -m pip install -e ".[dev]"      # macOS / Linux
./.venv/Scripts/python -m pytest tests -q
./.venv/Scripts/python -m specground demo
```

## Making a change

1. Add or update tests first; every behavior change needs a test.
2. Keep the extractive + enforced-citation invariant intact. If an answer can
   contain a sentence without a resolvable citation, it is a bug.
3. Run the full suite and `demo`; both must pass offline.
4. Update `CHANGELOG.md` and, if behavior changed, `README.md` limitations.

## Commit / PR hygiene

- One logical change per commit/PR.
- Describe *what* changed and *why*, and paste the test output.
- Do not commit `.db` artifacts, `.venv/`, or `__pycache__/` (see `.gitignore`).

By contributing you agree your work is licensed under the MIT License.
