"""Retrieval with a token-based rerank.

:class:`Retriever` wraps a :class:`~specground.index.SpecIndex`. It pulls a
candidate pool from FTS5, scores each candidate by lexical query-token coverage,
blends that with the normalized FTS5 score, and returns the top ``top_k``
:class:`RetrievalResult` objects.

Each result exposes a ``span`` dict ``{id, source, text}`` — exactly the shape a
``retrieval`` trace step carries — whose ``id`` is the chunk id that grounding
citations resolve to.
"""

from __future__ import annotations

from dataclasses import dataclass

from .corpus import SpecgroundError, query_coverage
from .index import SpecIndex


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved chunk plus the scores that produced its rank."""

    id: str
    source: str
    section: str
    page: int
    text: str
    score: float       # final blended score after rerank
    fts_score: float   # normalized FTS5 score (0..1)
    overlap: float     # query-token coverage used by the reranker

    @property
    def span(self) -> dict:
        """A tracegate ``spans`` entry: {id, source, text}."""
        return {"id": self.id, "source": self.section or self.source, "text": self.text}


class Retriever:
    """Retrieve and rerank spec chunks for a query."""

    def __init__(
        self,
        index: SpecIndex,
        top_k: int = 3,
        min_score: float = 0.0,
        rerank: bool = True,
    ):
        if top_k < 1:
            raise SpecgroundError("top_k must be >= 1")
        self.index = index
        self.top_k = int(top_k)
        self.min_score = float(min_score)
        self.rerank = bool(rerank)

    def retrieve(self, query: str) -> list[RetrievalResult]:
        # Pull a wider pool than top_k so the rerank has room to reorder.
        pool = self.index.search(query, limit=max(self.top_k * 4, 10))

        candidates: list[tuple[float, object, float]] = []
        for hit in pool:
            overlap = query_coverage(query, hit.text)
            if self.rerank:
                final = 0.5 * hit.score + 0.5 * overlap
            else:
                final = hit.score
            candidates.append((final, hit, overlap))

        # Best blended score first; break ties with the FTS score, then id.
        candidates.sort(key=lambda t: (-t[0], -t[1].score, t[1].id))  # type: ignore[attr-defined]

        results: list[RetrievalResult] = []
        for final, hit, overlap in candidates:
            if final < self.min_score:
                continue
            results.append(
                RetrievalResult(
                    id=hit.id,  # type: ignore[attr-defined]
                    source=hit.source,  # type: ignore[attr-defined]
                    section=hit.section,  # type: ignore[attr-defined]
                    page=hit.page,  # type: ignore[attr-defined]
                    text=hit.text,  # type: ignore[attr-defined]
                    score=round(final, 6),
                    fts_score=hit.score,  # type: ignore[attr-defined]
                    overlap=round(overlap, 6),
                )
            )
            if len(results) >= self.top_k:
                break
        return results
