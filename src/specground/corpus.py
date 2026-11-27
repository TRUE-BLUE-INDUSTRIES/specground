"""Corpus loading, validation, and shared lexical helpers for specground.

A corpus is a JSON document describing a list of spec ``chunks``. Each chunk
carries provenance (``source``, ``section``, ``page``) plus the ``text`` that
is indexed and later quoted. Chunk ``id`` values must be unique and non-empty:
they are the citation keys used everywhere else in the package.

The lexical helpers at the bottom of this module live here (the lowest-level
module) so that both :mod:`retrieve` and :mod:`ground` can share them without
creating an import cycle.

Only the Python standard library is used.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union


class SpecgroundError(Exception):
    """Base class for all specground errors.

    The CLI turns this (and its subclasses) into a clean stderr message and an
    exit code of 2, never a traceback.
    """


@dataclass(frozen=True)
class Chunk:
    """A single, citable piece of a specification document."""

    id: str
    source: str
    section: str
    page: int
    text: str


# ---------------------------------------------------------------------------
# Bundled demo corpus.
#
# Kept here so ``specground demo`` works even when the package is installed from
# a wheel (where the repository ``examples/`` directory is absent).
# ``examples/specs/construction.json`` is generated to match this constant
# exactly and a test asserts the two never drift.
# ---------------------------------------------------------------------------
DEMO_CHUNKS: list[dict[str, Any]] = [
    {
        "id": "spec-01",
        "source": "Project Manual, Volume 1 - Division 01",
        "section": "01 33 00 - Submittal Procedures",
        "page": 12,
        "text": (
            "Submittals shall be submitted to the Architect at least 14 days prior "
            "to the start of the work they describe. The Contractor shall allow a "
            "minimum of 14 days for Architect review of each submittal package. No "
            "work covered by a submittal shall proceed until that submittal has been "
            "returned with an action of Approved or Approved as Noted."
        ),
    },
    {
        "id": "spec-02",
        "source": "Project Manual, Volume 2 - Division 03",
        "section": "03 30 00 - Cast-in-Place Concrete",
        "page": 47,
        "text": (
            "Concrete shall attain a minimum compressive strength of 4000 psi at 28 "
            "days as determined by ASTM C39 test cylinders. All structural concrete "
            "shall be placed within the approved placement sequence and cured for a "
            "minimum of 7 continuous days."
        ),
    },
    {
        "id": "spec-03",
        "source": "Project Manual, Volume 1 - Division 01",
        "section": "01 26 00 - Contract Modification Procedures",
        "page": 8,
        "text": (
            "The Architect shall respond to each Request for Information (RFI) within "
            "5 business days of receipt. RFIs received after 2:00 PM local time shall "
            "be deemed received on the following business day."
        ),
    },
    {
        "id": "spec-04",
        "source": "Project Manual, Volume 3 - Division 07",
        "section": "07 84 00 - Firestopping",
        "page": 33,
        "text": (
            "All penetrations through fire-rated assemblies shall be protected with "
            "an approved firestop system maintaining a 2-hour fire-resistance rating. "
            "Fire-rated assemblies shall not be penetrated without a listed system "
            "and a submitted detail."
        ),
    },
    {
        "id": "spec-05",
        "source": "Project Manual, Volume 1 - Division 01",
        "section": "01 26 13 - Change Order Procedures",
        "page": 10,
        "text": (
            "No change order shall be valid unless it is in writing and bears the "
            "written authorization of the Owner and the Architect. The Contractor "
            "shall not proceed with changed work prior to receipt of a fully executed "
            "written change order."
        ),
    },
    {
        "id": "spec-06",
        "source": "Project Manual, Volume 1 - Division 01",
        "section": "01 78 36 - Warranties",
        "page": 21,
        "text": (
            "The Contractor shall provide a written warranty covering all work and "
            "materials for a period of 1 year from the date of Substantial Completion. "
            "Warranty coverage shall include correction of all defective work at no "
            "additional cost to the Owner."
        ),
    },
    {
        "id": "spec-07",
        "source": "Project Manual, Volume 1 - Division 01",
        "section": "01 35 23 - Owner Safety Requirements",
        "page": 5,
        "text": (
            "Fall protection shall be provided for all employees exposed to a fall of "
            "6 feet or more above a lower level. Guardrails, safety nets, or personal "
            "fall arrest systems shall be installed before any work at height commences."
        ),
    },
    {
        "id": "spec-08",
        "source": "Project Manual, Volume 1 - Division 01",
        "section": "01 32 16 - Construction Progress Schedule",
        "page": 15,
        "text": (
            "The Contract Time is of the essence. Liquidated damages shall be assessed "
            "at a rate of 2500 dollars per calendar day for each day the Work remains "
            "incomplete beyond the agreed Substantial Completion date, not as a penalty "
            "but as a reasonable estimate of delay costs."
        ),
    },
]


def load_corpus(path: Union[str, os.PathLike, list]) -> list[Chunk]:
    """Load and validate a corpus.

    ``path`` may be:

    * a path to a JSON file (a list of chunk dicts, or ``{"chunks": [...]}``),
    * a list of chunk dicts already in memory.

    Validation rules (all violations raise :class:`SpecgroundError`):

    * every ``id`` is a non-empty string and is unique across the corpus,
    * every ``text`` is a non-empty string,
    * ``page`` is coercible to ``int``,
    * the corpus contains at least one chunk.

    A raw JSONL *string* is never probed with ``os.stat``/``is_file`` here (that
    raises ``ENAMETOOLONG`` on POSIX); read failures are caught as ``OSError``.
    """
    if isinstance(path, (list, tuple)):
        raw: Any = list(path)
    else:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except (OSError, ValueError) as exc:
            raise SpecgroundError(f"cannot read corpus file {path}: {exc}") from exc
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SpecgroundError(f"invalid JSON in corpus {path}: {exc}") from exc

    if isinstance(raw, dict):
        raw = raw.get("chunks")
        if raw is None:
            raise SpecgroundError("corpus object is missing a 'chunks' list")
    if not isinstance(raw, list):
        raise SpecgroundError("corpus must be a list of chunk objects")

    chunks: list[Chunk] = []
    seen: set[str] = set()
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise SpecgroundError(f"chunk at index {i} is not an object")
        cid = item.get("id")
        if not isinstance(cid, str) or not cid.strip():
            raise SpecgroundError(f"chunk at index {i} has an empty or non-string 'id'")
        if cid in seen:
            raise SpecgroundError(f"duplicate chunk id: {cid!r}")
        seen.add(cid)

        body = item.get("text")
        if not isinstance(body, str) or not body.strip():
            raise SpecgroundError(f"chunk {cid!r} has empty or non-string 'text'")

        source = item.get("source", "")
        section = item.get("section", "")
        source = source if isinstance(source, str) else str(source)
        section = section if isinstance(section, str) else str(section)

        page = item.get("page", 0)
        if isinstance(page, bool) or not isinstance(page, (int, float, str)):
            raise SpecgroundError(f"chunk {cid!r} has invalid 'page': {page!r}")
        try:
            page_int = int(page)
        except (ValueError, TypeError) as exc:
            raise SpecgroundError(f"chunk {cid!r} has invalid 'page': {page!r}") from exc

        chunks.append(
            Chunk(id=cid, source=source, section=section, page=page_int, text=body)
        )

    if not chunks:
        raise SpecgroundError("corpus contains no chunks")
    return chunks


# ---------------------------------------------------------------------------
# Shared lexical helpers (stdlib only, fully offline, no model).
# ---------------------------------------------------------------------------
_WORD_RE = re.compile(r"[a-z0-9]+")

# Function words and question words that carry no spec meaning. Intentionally
# does NOT include domain terms such as "work", "days", or "concrete".
STOPWORDS = frozenset(
    """a an and are as at be been being but by can did do does for from had has
    have how if in is it its many may much must not no nor of on or per shall
    should so than that the their then there these this those to was were what
    when where which who will with would before after prior within into each all
    any about""".split()
)


def tokenize(text: str) -> set[str]:
    """Lowercase alphanumeric tokens (length > 1), stopwords removed."""
    if not isinstance(text, str):
        text = str(text)
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 1 and w not in STOPWORDS}


def raw_tokens(text: str) -> set[str]:
    """Lowercase alphanumeric tokens (length > 1), NO stopword removal.

    Mirrors tracegate's ``_tokens`` helper exactly so that :func:`verify` and
    :func:`verify_trace` agree with tracegate's grounding gate.
    """
    if not isinstance(text, str):
        text = str(text)
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 1}


def stem(token: str) -> str:
    """Crude singular normalisation (``submittals`` -> ``submittal``)."""
    if len(token) > 5 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def stemmed_tokens(text: str) -> set[str]:
    """Stopword-free, stemmed token set used for lexical overlap."""
    return {stem(w) for w in tokenize(text)}


def query_coverage(query: str, text: str) -> float:
    """Fraction of the query's content tokens that appear in ``text``.

    Returns 0.0 for an empty (all-stopword) query, which drives refusal.
    """
    q = stemmed_tokens(query)
    if not q:
        return 0.0
    t = stemmed_tokens(text)
    return len(q & t) / len(q)
