# Changelog

All notable changes to `specground` are documented here. This project follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/).

## [0.1.0] - 2026-11-27

### Added
- `corpus.py`: `Chunk` dataclass and `load_corpus()` with unique/non-empty id
  validation and `SpecgroundError`.
- `index.py`: `SpecIndex` — external-content SQLite FTS5 virtual table with
  provenance, insert/update/delete triggers, upsert via `add()`, persistence to
  a `.db` file, and ranked `search()` with normalized scores. `sanitize_query()`
  reduces user input to double-quoted alphanumeric phrase tokens (parameterized
  `MATCH`, never string-interpolated).
- `retrieve.py`: `Retriever` with `top_k`, `min_score`, and a token-coverage
  rerank; `RetrievalResult` exposes a `{id, source, text}` span.
- `ground.py`: `GroundedAnswer` — offline, extractive sentence selection with a
  citation per sentence and `UngroundedError` refusal when no span clears the
  overlap threshold; `verify()` checks citation resolution and token overlap.
- `traces.py`: `Step`/`Trace` dataclasses with `to_jsonl`/`from_jsonl`/`save`/`load`,
  grounded trace emission, refusal traces, and `verify_trace()` mirroring
  tracegate's grounding gate.
- `cli.py`: `index`, `query`, `answer`, `verify`, `demo`, `inspect` subcommands;
  clean stderr errors with exit code 2 and no traceback.
- Bundled 8-chunk commercial-construction corpus and an example grounded trace.
- 39 offline tests exercising real FTS5, persistence, ranking, SQL-injection
  safety, refusal, citation resolution, trace round-trip, and CLI exit codes.
- README, CI (Ubuntu + Windows, Python 3.10–3.13), and project policy files.
