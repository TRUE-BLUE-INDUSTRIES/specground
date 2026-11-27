"""specground: offline, extractive grounded retrieval over construction specs.

Every answer sentence carries a resolvable citation; there is no model, no API
key, and no network. Standard library only (SQLite FTS5 included).
"""

from __future__ import annotations

from .corpus import (
    DEMO_CHUNKS,
    Chunk,
    SpecgroundError,
    load_corpus,
    query_coverage,
    raw_tokens,
    stemmed_tokens,
    tokenize,
)
from .index import IndexHit, SpecIndex, sanitize_query
from .retrieve import Retriever, RetrievalResult
from .ground import (
    AnswerSentence,
    GroundedAnswer,
    UngroundedError,
    ground,
    split_sentences,
    verify,
)
from .traces import (
    STEP_TYPES,
    Step,
    Trace,
    TraceError,
    emit_refusal_trace,
    emit_trace,
    verify_trace,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "Chunk",
    "SpecgroundError",
    "load_corpus",
    "DEMO_CHUNKS",
    "tokenize",
    "raw_tokens",
    "stemmed_tokens",
    "query_coverage",
    "IndexHit",
    "SpecIndex",
    "sanitize_query",
    "Retriever",
    "RetrievalResult",
    "AnswerSentence",
    "GroundedAnswer",
    "UngroundedError",
    "ground",
    "split_sentences",
    "verify",
    "STEP_TYPES",
    "Step",
    "Trace",
    "TraceError",
    "emit_trace",
    "emit_refusal_trace",
    "verify_trace",
]
