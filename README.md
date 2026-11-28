# specground

> Offline, extractive grounded retrieval over commercial-construction specs where **every answer sentence carries a resolvable citation**.

[![CI](https://github.com/TRUE-BLUE-INDUSTRIES/specground/actions/workflows/ci.yml/badge.svg)](https://github.com/TRUE-BLUE-INDUSTRIES/specground/actions/workflows/ci.yml)
[![Python 3.10–3.13](https://img.shields.io/badge/python-3.10–3.13-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![stdlib only](https://img.shields.io/badge/dependencies-stdlib%20only-brightgreen.svg)]()
[![offline](https://img.shields.io/badge/runtime-offline%2C%20no%20model-blueviolet.svg)]()

`specground` indexes specification text in a SQLite **FTS5** index, retrieves
ranked chunks, and builds an answer *only* from verbatim sentences that overlap
the question. If nothing in the specs supports the question, it **refuses**
instead of guessing. Answers and a [tracegate](https://github.com/TRUE-BLUE-INDUSTRIES/tracegate)-format
JSONL trace are emitted so a grounding gate can independently verify every
citation.

## Why grounded retrieval matters for deployed agents

A forward-deployed agent answering questions from a project manual is one
confident wrong sentence away from a real cost. Tell a superintendent the wrong
submittal lead time, the wrong concrete strength, or that a change order is
valid on a phone call instead of written authorization, and the mistake becomes
a **change order**, a rework item, or a schedule hit. In commercial
construction, an ungrounded answer is not a UX problem — it is a contract
problem.

So `specground` makes two non-negotiable guarantees:

- **Extractive, not generative.** Every sentence in an answer is a verbatim
  sentence from a retrieved spec chunk. No paraphrase can quietly drift from the
  source.
- **Enforced citations.** Every sentence carries a citation that resolves to a
  retrieved span, and `verify()` checks both resolution and token overlap. No
  supporting span → `UngroundedError` → refusal.

It runs fully offline with no model and no API keys — appropriate for a job
trailer, an air-gapped laptop, or CI.

## How it works

```mermaid
flowchart TD
    Q[User question] --> S[sanitize_query: safe FTS5 tokens]
    S --> I[(SQLite FTS5 index<br/>external-content + provenance)]
    I --> R[Retriever: bm25 rank + token rerank]
    R --> G{GroundedAnswer builder}
    G -->|no sentence clears overlap| X[UngroundedError: REFUSE]
    G -->|verbatim sentences + citations| A[Answer: every sentence citable]
    A --> V[verify: citation resolves + overlap]
    A --> T[tracegate-format JSONL trace]
    T --> GT[tracegate grounding gate]
    V --> OK[pass]
    GT --> OK
```

## Quickstart

```bash
# Windows
python -m venv .venv
./.venv/Scripts/python -m pip install -e ".[dev]"

# macOS / Linux
python -m venv .venv
./.venv/bin/python -m pip install -e ".[dev]"
```

Build an index, then ask it questions:

```bash
python -m specground index --corpus examples/specs/construction.json --db specs.db
python -m specground inspect --db specs.db
python -m specground query --db specs.db --text "When are submittals due?" --json
python -m specground answer --db specs.db --text "When are submittals due?" --trace trace.jsonl
python -m specground verify --trace trace.jsonl
python -m specground demo
```

`demo` needs no arguments: it indexes the bundled corpus, answers a sample
question, writes `examples/traces/grounded.jsonl`, prints a verification report,
and exits 0.

## Example: an answer with citations

```
$ python -m specground answer --db specs.db --text "How many days before the work starts must submittals be submitted?"
Submittals shall be submitted to the Architect at least 14 days prior to the start of the work they describe. The Contractor shall allow a minimum of 14 days for Architect review of each submittal package.

Citations: spec-01
```

`--json` exposes each sentence's citation and overlap explicitly:

```json
{
  "query": "When are submittals due?",
  "answer": "Submittals shall be submitted ...",
  "sentences": [
    {"text": "Submittals shall be submitted ...", "citation": "spec-01", "overlap": 1.0}
  ],
  "citations": ["spec-01"],
  "verification": {"passed": true, "all_resolved": true, "all_overlap": true}
}
```

The emitted `retrieval` step carries spans `{"id", "source", "text"}`; the
`assistant` step cites those span ids. That is exactly the shape tracegate's
grounding gate consumes.

A nonsense query refuses instead of fabricating:

```
$ python -m specground answer --db specs.db --text "zzqx flibbertigibbet"
refused: no supporting spec sentence clears the minimum overlap threshold; refusing to answer rather than guess
# exit code 2
```

## Limitations (honest)

- **Lexical, not semantic.** Matching is token/FTS5-based with a crude singular
  stem. Synonyms ("shuttering" vs "formwork") and paraphrase will not match.
- **Extractive, not generative.** Answers are verbatim sentences, so they can be
  verbose and will never synthesize an inference across two sections.
- **No OCR / PDF ingestion.** The corpus is pre-extracted JSON text; scanning
  PDFs, drawings, or handwritten field notes is out of scope.
- **No model, no API keys, fully offline.** By design. There is no LLM to
  re-rank, summarize, or smooth prose — this is the point, but it is a limit.
- **Small-corpus tool.** External-content FTS5 + a Python reranker is aimed at a
  single project manual, not millions of documents.
- **`min_overlap` is a heuristic.** A vague query sharing one common word may
  still produce a loosely-relevant sentence; tune `--min-overlap` and `--top-k`.

## Roadmap

- Section-aware sentence grouping and table cells (currently prose only).
- Configurable stopword/stem profiles per trade (concrete vs. electrical).
- Optional semantic rerank as an *explicitly optional* extra (never required
  offline).
- PDF/OCR adapters that emit the same chunk JSON schema.
- A `specground eval` subcommand that runs tracegate gates over a trace suite.

## The stack

These repos are one body of work joined by a shared JSONL trace format. An agent runs against tools, retrieves from documents, gets evaluated and gated, has its commitments notarized, and produces a reviewable artifact.

- [tracegate](https://github.com/TRUE-BLUE-INDUSTRIES/tracegate) — eval + governance gates
- [traceviz](https://github.com/TRUE-BLUE-INDUSTRIES/traceviz) — self-contained HTML trace reports
- [mcp-rail](https://github.com/TRUE-BLUE-INDUSTRIES/mcp-rail) — MCP client + tool-calling agent loop
- [specground](https://github.com/TRUE-BLUE-INDUSTRIES/specground) — grounded retrieval with enforced citations
- [hungry-hippa](https://github.com/TRUE-BLUE-INDUSTRIES/hungry-hippa) — local-first MCP memory runtime
- [stableboy](https://github.com/TRUE-BLUE-INDUSTRIES/stableboy) — offline tamper-evident receipts for economic commitments
- [specclerk](https://github.com/TRUE-BLUE-INDUSTRIES/specclerk) — as-of-date authority resolution for versioned construction documents
- [changewake](https://github.com/TRUE-BLUE-INDUSTRIES/changewake) — deterministic revision-impact and decision-revalidation engine

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Dennis Rotherham / True Blue Industries.
