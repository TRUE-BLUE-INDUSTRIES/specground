"""Grounded, EXTRACTIVE answer builder — fully offline, no model.

The builder selects *sentences* from retrieved chunks that lexically overlap the
query, attaches a citation (the chunk id) to every sentence, and REFUSES (raises
:class:`UngroundedError`) when no supporting sentence clears a minimum overlap
threshold. Because the answer is a verbatim selection of source sentences, every
sentence carries a resolvable citation and every citation demonstrably overlaps
its source span.

:func:`verify` re-checks those two properties on a built answer. The token set
it uses for overlap (:func:`~specground.corpus.raw_tokens`) mirrors tracegate's
grounding gate, so a verified answer is also gate-clean.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .corpus import (
    SpecgroundError,
    query_coverage,
    raw_tokens,
    stemmed_tokens,
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class UngroundedError(SpecgroundError):
    """Raised when the specs do not support an answer to the query."""


def split_sentences(text: str) -> list[str]:
    """Split spec text into reasonably-sized sentences."""
    text = text.strip()
    if not text:
        return []
    parts = [p.strip() for p in _SENTENCE_RE.split(text)]
    sentences = [p for p in parts if len(p) >= 15]
    return sentences or [text]


def _span_of(result) -> dict:
    """Extract a ``{id, source, text}`` dict from a retrieval-like object."""
    span = getattr(result, "span", None)
    if isinstance(span, dict) and "id" in span and "text" in span:
        return {
            "id": str(span["id"]),
            "source": str(span.get("source", "")),
            "text": str(span["text"]),
        }
    return {
        "id": str(getattr(result, "id", "")),
        "source": str(getattr(result, "section", "") or getattr(result, "source", "")),
        "text": str(getattr(result, "text", "")),
    }


@dataclass(frozen=True)
class AnswerSentence:
    """One verbatim source sentence with its resolvable citation."""

    text: str
    citation: str
    overlap: float


@dataclass
class GroundedAnswer:
    """An extractive answer whose every sentence is citable."""

    query: str
    sentences: list[AnswerSentence] = field(default_factory=list)
    spans: dict[str, dict] = field(default_factory=dict)  # id -> {id, source, text}
    min_overlap: float = 0.3
    refused: bool = False
    refusal_reason: str = ""

    @property
    def text(self) -> str:
        return " ".join(s.text for s in self.sentences)

    @property
    def citation_ids(self) -> list[str]:
        """Unique chunk ids cited, in order of first appearance."""
        out: list[str] = []
        for s in self.sentences:
            if s.citation not in out:
                out.append(s.citation)
        return out

    @classmethod
    def build(
        cls,
        query: str,
        results,
        *,
        max_sentences: int = 3,
        min_overlap: float = 0.3,
    ) -> "GroundedAnswer":
        """Build a grounded answer or raise :class:`UngroundedError`."""
        results = list(results)
        if not results:
            raise UngroundedError("no spec chunks were retrieved for the query")

        spans = {str(r.id): _span_of(r) for r in results}  # type: ignore[attr-defined]
        q_tokens = stemmed_tokens(query)

        scored: list[tuple[float, float, str, str]] = []
        seen: set[str] = set()
        for r in results:
            cid = str(r.id)  # type: ignore[attr-defined]
            fts_score = float(getattr(r, "score", 0.0))
            for sentence in split_sentences(r.text):  # type: ignore[attr-defined]
                coverage = query_coverage(query, sentence)
                shared = len(q_tokens & stemmed_tokens(sentence))
                if coverage < min_overlap or shared < 1:
                    continue
                key = sentence.strip().lower()
                if key in seen:
                    continue
                seen.add(key)
                scored.append((coverage, fts_score, sentence, cid))

        if not scored:
            raise UngroundedError(
                "no supporting spec sentence clears the minimum overlap threshold; "
                "refusing to answer rather than guess"
            )

        # Best coverage first, then the retrieval score, then a stable id.
        scored.sort(key=lambda t: (-t[0], -t[1], t[3]))
        chosen = scored[:max_sentences]
        sentences = [
            AnswerSentence(text=s, citation=cid, overlap=round(cov, 6))
            for cov, _, s, cid in chosen
        ]
        return cls(
            query=query,
            sentences=sentences,
            spans=spans,
            min_overlap=min_overlap,
        )


def ground(query: str, results, *, max_sentences: int = 3, min_overlap: float = 0.3) -> GroundedAnswer:
    """Module-level convenience wrapper around :meth:`GroundedAnswer.build`."""
    return GroundedAnswer.build(
        query, results, max_sentences=max_sentences, min_overlap=min_overlap
    )


def verify(answer: GroundedAnswer) -> dict:
    """Check every sentence's citation resolves AND overlaps its source span.

    Returns a report dict with ``passed`` plus per-sentence checks. The overlap
    is the fraction of answer tokens found in the cited span's text — 1.0 for an
    honest extractive answer.
    """
    checks: list[dict] = []
    all_resolved = True
    all_overlap = True
    min_ov = 1.0
    for s in answer.sentences:
        span = answer.spans.get(s.citation)
        resolved = span is not None
        sent_tok = raw_tokens(s.text)
        span_tok = raw_tokens(span["text"]) if span else set()
        overlap = (len(sent_tok & span_tok) / len(sent_tok)) if sent_tok else (1.0 if resolved else 0.0)
        has_overlap = overlap > 0.0
        ok = resolved and has_overlap
        all_resolved = all_resolved and resolved
        all_overlap = all_overlap and has_overlap
        min_ov = min(min_ov, overlap)
        checks.append(
            {
                "text": s.text,
                "citation": s.citation,
                "resolved": resolved,
                "overlap": round(overlap, 6),
                "has_overlap": has_overlap,
                "ok": ok,
            }
        )
    return {
        "passed": all_resolved and all_overlap and bool(answer.sentences),
        "sentence_count": len(answer.sentences),
        "citations": answer.citation_ids,
        "all_resolved": all_resolved,
        "all_overlap": all_overlap,
        "min_overlap": round(min_ov, 6) if checks else 0.0,
        "checks": checks,
    }
