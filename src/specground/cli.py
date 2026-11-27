"""Command-line interface for specground.

Subcommands: ``index``, ``query``, ``answer``, ``verify``, ``demo``, ``inspect``.

Contract: on success a command prints to stdout and returns 0. On any failure it
prints a clean ``error: ...`` (or ``refused: ...``) line to stderr and returns 2,
and NEVER leaks a traceback.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus import DEMO_CHUNKS, SpecgroundError, load_corpus
from .ground import GroundedAnswer, UngroundedError, verify
from .index import SpecIndex
from .retrieve import Retriever
from .traces import Trace, emit_refusal_trace, emit_trace, verify_trace

SAMPLE_QUESTION = "How many days before the work starts must submittals be submitted?"
DEFAULT_TOP_K = 3
DEFAULT_MIN_OVERLAP = 0.3


def _open_index(db: str, *, create: bool = False) -> SpecIndex:
    # Only `index` may create a fresh database. Read-only commands fail cleanly
    # (SpecgroundError -> exit 2) instead of silently creating an empty index.
    if db != ":memory:" and not create and not Path(db).is_file():
        raise SpecgroundError(f"index database does not exist: {db}")
    return SpecIndex(db)


def _result_dict(r) -> dict:
    return {
        "id": r.id,
        "source": r.source,
        "section": r.section,
        "page": r.page,
        "score": r.score,
        "fts_score": r.fts_score,
        "overlap": r.overlap,
        "text": r.text,
    }


def cmd_index(args) -> int:
    chunks = load_corpus(args.corpus)
    idx = _open_index(args.db, create=True)
    try:
        idx.clear()
        n = idx.add_many(chunks)
    finally:
        idx.close()
    print(f"Indexed {n} chunk(s) into {args.db}")
    return 0


def cmd_query(args) -> int:
    idx = _open_index(args.db)
    try:
        results = Retriever(idx, top_k=args.top_k).retrieve(args.text)
    finally:
        idx.close()
    if args.json:
        print(
            json.dumps(
                {"query": args.text, "results": [_result_dict(r) for r in results]},
                indent=2,
            )
        )
    else:
        if not results:
            print("No matching spec chunks.")
        for r in results:
            print(f"[{r.id}] score={r.score:.3f}  {r.section} (p.{r.page})")
            print(f"    {r.text}")
    return 0


def cmd_answer(args) -> int:
    idx = _open_index(args.db)
    try:
        results = Retriever(idx, top_k=args.top_k).retrieve(args.text)
    finally:
        idx.close()

    try:
        answer = GroundedAnswer.build(
            args.text, results, min_overlap=args.min_overlap
        )
    except UngroundedError as exc:
        if args.trace:
            emit_refusal_trace(args.text, results, str(exc)).save(args.trace)
        print(f"refused: {exc}", file=sys.stderr)
        return 2

    if args.trace:
        emit_trace(args.text, answer, results).save(args.trace)

    report = verify(answer)
    if args.json:
        print(
            json.dumps(
                {
                    "query": args.text,
                    "answer": answer.text,
                    "sentences": [
                        {"text": s.text, "citation": s.citation, "overlap": s.overlap}
                        for s in answer.sentences
                    ],
                    "citations": answer.citation_ids,
                    "verification": report,
                },
                indent=2,
            )
        )
    else:
        print(answer.text)
        print()
        print("Citations: " + ", ".join(answer.citation_ids))
    return 0


def cmd_verify(args) -> int:
    trace = Trace.load(args.trace)
    report = verify_trace(trace, min_overlap=args.min_overlap)
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 2


def cmd_inspect(args) -> int:
    idx = _open_index(args.db)
    try:
        info = {"db": args.db, "chunks": idx.count(), "sources": idx.sources()}
    finally:
        idx.close()
    print(json.dumps(info, indent=2))
    return 0


def _find_root() -> Path:
    """Locate the repository root that owns ``examples/``.

    Walks up from this file and from the current working directory looking for
    ``examples/specs/construction.json`` (or a ``pyproject.toml`` + examples
    dir). Falls back to cwd so an installed-wheel demo still has somewhere to
    write its trace. We never probe raw JSONL text as a path.
    """
    candidates: list[Path] = []
    for base in (Path(__file__).resolve(), Path.cwd().resolve()):
        candidates.append(base)
        candidates.extend(base.parents)
    seen: set[Path] = set()
    for c in candidates:
        if c in seen:
            continue
        seen.add(c)
        if (c / "examples" / "specs" / "construction.json").is_file():
            return c
    for c in candidates:
        if (c / "pyproject.toml").is_file() and (c / "examples").is_dir():
            return c
    return Path.cwd().resolve()


def cmd_demo(args) -> int:
    root = _find_root()
    examples = root / "examples"
    corpus_path = examples / "specs" / "construction.json"
    if corpus_path.is_file():
        chunks = load_corpus(corpus_path)
    else:
        # Wheel install: examples/ is absent, use the embedded corpus.
        chunks = load_corpus(DEMO_CHUNKS)

    idx = SpecIndex(":memory:")
    try:
        idx.add_many(chunks)
        results = Retriever(idx, top_k=DEFAULT_TOP_K).retrieve(SAMPLE_QUESTION)
        answer = GroundedAnswer.build(SAMPLE_QUESTION, results)
    finally:
        idx.close()

    trace = emit_trace(SAMPLE_QUESTION, answer, results)
    out_path = examples / "traces" / "grounded.jsonl"
    trace.save(out_path)

    report = verify(answer)
    trace_report = verify_trace(Trace.load(out_path))

    print("specground demo")
    print("===============")
    print(f"Corpus chunks indexed : {len(chunks)}")
    print(f"Sample question       : {SAMPLE_QUESTION}")
    print(f"Retrieved chunks      : {len(results)}")
    print()
    print("Grounded answer (every sentence carries a resolvable citation):")
    for s in answer.sentences:
        print(f"  - {s.text}  [{s.citation}]")
    print()
    print(f"Citations             : {', '.join(answer.citation_ids)}")
    print(
        f"verify(answer)        : passed={report['passed']} "
        f"(all_resolved={report['all_resolved']}, all_overlap={report['all_overlap']})"
    )
    print(
        f"verify_trace(trace)   : passed={trace_report['passed']} "
        f"(assistant_steps={trace_report['assistant_steps']}, "
        f"cited_ratio={trace_report['cited_ratio']})"
    )
    print(f"Trace written to      : {out_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="specground",
        description="Offline grounded retrieval over commercial-construction specs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Build/refresh an FTS5 index from a corpus JSON file")
    p_index.add_argument("--corpus", required=True)
    p_index.add_argument("--db", required=True)
    p_index.set_defaults(func=cmd_index)

    p_query = sub.add_parser("query", help="Retrieve ranked spec chunks for a text query")
    p_query.add_argument("--db", required=True)
    p_query.add_argument("--text", required=True)
    p_query.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_query.add_argument("--json", action="store_true")
    p_query.set_defaults(func=cmd_query)

    p_answer = sub.add_parser("answer", help="Build a grounded, extractive answer")
    p_answer.add_argument("--db", required=True)
    p_answer.add_argument("--text", required=True)
    p_answer.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    p_answer.add_argument("--trace", default=None)
    p_answer.add_argument("--min-overlap", type=float, default=DEFAULT_MIN_OVERLAP)
    p_answer.add_argument("--json", action="store_true")
    p_answer.set_defaults(func=cmd_answer)

    p_verify = sub.add_parser("verify", help="Verify a tracegate-format JSONL trace")
    p_verify.add_argument("--trace", required=True)
    p_verify.add_argument("--min-overlap", type=float, default=0.0)
    p_verify.set_defaults(func=cmd_verify)

    p_demo = sub.add_parser("demo", help="Index bundled corpus, answer a sample, write a trace")
    p_demo.set_defaults(func=cmd_demo)

    p_inspect = sub.add_parser("inspect", help="Inspect an index's chunk inventory")
    p_inspect.add_argument("--db", required=True)
    p_inspect.set_defaults(func=cmd_inspect)

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except SpecgroundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - the CLI must never leak a traceback
        print(f"error: {exc}", file=sys.stderr)
        return 2
