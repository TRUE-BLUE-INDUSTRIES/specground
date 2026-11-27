---
name: Bug report
about: Report a reproducible defect in specground
title: "[BUG] "
labels: bug
assignees: ""
---

## Summary

A clear, one-paragraph description of the defect.

## Environment

- specground version: (e.g. 0.1.0)
- Python version: (`python --version`)
- OS: (Windows 11 / Ubuntu 22.04 / macOS ...)
- Install method: (`pip install -e ".[dev]"` / wheel / source)

## Steps to reproduce

```bash
python -m specground index --corpus examples/specs/construction.json --db specs.db
python -m specground answer --db specs.db --text "..." --trace trace.jsonl
```

1. ...
2. ...
3. ...

## Expected behavior

What you expected to happen (e.g. "a grounded answer with citations resolving
to spec-01", or "a clean refusal with exit code 2").

## Actual behavior

What actually happened. Paste the **full stdout/stderr** and the **exit code**.
If a trace file was produced, attach it or paste the relevant steps.

## Minimal reproduction

- Corpus chunk(s) involved (id, section, text):
- The exact query string:
- Command line and flags:

## Checks

- [ ] Reproduced offline with no model/API keys.
- [ ] Confirmed on a clean index (`index` rebuilds the db).
- [ ] `python -m pytest tests -q` result before/after:
- [ ] `python -m specground demo` result:

## Additional context

Anything else — screenshots, related tracegate gate output, or a proposed fix.
