"""SQLite FTS5 index for specground.

Design
------
Provenance and text live once in a normal ``chunks`` table. An *external-content*
FTS5 virtual table (``chunks_fts``) indexes ``chunks.text`` and is kept in sync
by three triggers. This avoids duplicating the (often long) spec text inside the
FTS index and makes provenance available for every ranked hit.

Everything is standard library only; SQLite's FTS5 extension ships with CPython.

Safety
------
The SQL statements are fixed strings. User input is never interpolated into SQL.
:func:`sanitize_query` reduces arbitrary text to double-quoted alphanumeric
phrase tokens joined with ``OR``; those tokens cannot contain FTS5 grammar
characters, and the resulting MATCH expression is always passed as a bound
parameter.
"""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Union

from .corpus import Chunk, SpecgroundError

_TOKEN_RE = re.compile(r"[a-z0-9]+", flags=re.ASCII)


def sanitize_query(text: str) -> str:
    """Turn arbitrary user input into a SAFE FTS5 MATCH expression.

    FTS5 has a rich query grammar (``"``, ``*``, ``OR``, ``NEAR``, ``:`` ...).
    Passing raw user input as the MATCH operand would let a query raise a syntax
    error or be reinterpreted as FTS5 operators. We keep only bare alphanumeric
    tokens, lower-case them, de-duplicate, and wrap each in double quotes so it
    is a literal phrase token. The result is passed to SQLite as a *bound
    parameter*, never interpolated into the SQL string.

    Returns an empty string when there are no usable tokens (the caller then
    short-circuits to "no matches").
    """
    if not isinstance(text, str):
        text = str(text)
    tokens: list[str] = []
    seen: set[str] = set()
    # Lowercase BEFORE tokenizing: the regex is [a-z0-9]+, so uppercasing the
    # input first would silently drop capitalized spec terms such as "RFI",
    # "ASTM", or "Concrete".
    for low in _TOKEN_RE.findall(text.lower()):
        if low not in seen:
            seen.add(low)
            tokens.append('"' + low + '"')
    if not tokens:
        return ""
    return " OR ".join(tokens)


@dataclass(frozen=True)
class IndexHit:
    """One ranked row returned by :meth:`SpecIndex.search`."""

    id: str
    source: str
    section: str
    page: int
    text: str
    score: float   # normalized 0..1, higher = better (best hit = 1.0)
    rank: float    # raw bm25 value (negative; more negative = better)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS chunks (
    id      TEXT PRIMARY KEY,
    source  TEXT NOT NULL,
    section TEXT NOT NULL,
    page    INTEGER NOT NULL,
    text    TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text,
    content='chunks',
    content_rowid='rowid',
    tokenize='unicode61'
);
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', old.rowid, old.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES('delete', old.rowid, old.text);
    INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
"""


def _as_chunk(value: Union[Chunk, dict]) -> Chunk:
    if isinstance(value, Chunk):
        return value
    if isinstance(value, dict):
        return Chunk(
            id=str(value.get("id", "")),
            source=str(value.get("source", "")),
            section=str(value.get("section", "")),
            page=int(value.get("page", 0) or 0),
            text=str(value.get("text", "")),
        )
    raise SpecgroundError(f"cannot index object of type {type(value).__name__}")


class SpecIndex:
    """A persistent, external-content FTS5 index over spec chunks."""

    def __init__(self, db_path: Union[str, os.PathLike] = ":memory:"):
        self.db_path = str(db_path)
        try:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            self.conn = sqlite3.connect(self.db_path)
            self.conn.row_factory = sqlite3.Row
            self.conn.executescript(_SCHEMA)
            self.conn.commit()
        except (sqlite3.Error, OSError) as exc:
            raise SpecgroundError(
                f"cannot open FTS5 index {db_path}: {exc}"
            ) from exc

    def close(self) -> None:
        try:
            self.conn.close()
        except sqlite3.Error:
            pass

    def __enter__(self) -> "SpecIndex":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def add(self, chunk: Union[Chunk, dict]) -> None:
        """Insert or update (upsert) a single chunk; triggers sync the index."""
        c = _as_chunk(chunk)
        if not c.id or not c.text:
            raise SpecgroundError("cannot index a chunk with an empty id or text")
        try:
            self.conn.execute(
                """INSERT INTO chunks(id, source, section, page, text)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(id) DO UPDATE SET
                       source=excluded.source,
                       section=excluded.section,
                       page=excluded.page,
                       text=excluded.text""",
                (c.id, c.source, c.section, c.page, c.text),
            )
            self.conn.commit()
        except sqlite3.Error as exc:
            raise SpecgroundError(f"cannot index chunk {c.id!r}: {exc}") from exc

    # ``upsert`` is a public alias documenting the add() semantics.
    upsert = add

    def add_many(self, chunks) -> int:
        """Add an iterable of chunks; returns the number processed."""
        n = 0
        for ch in chunks:
            self.add(ch)
            n += 1
        return n

    def clear(self) -> None:
        """Remove every chunk (and, via triggers, every FTS entry)."""
        try:
            self.conn.execute("DELETE FROM chunks")
            self.conn.commit()
        except sqlite3.Error as exc:
            raise SpecgroundError(f"cannot clear index: {exc}") from exc

    def count(self) -> int:
        return int(self.conn.execute("SELECT count(*) FROM chunks").fetchone()[0])

    def get(self, cid: str):
        """Return a stored chunk as a dict, or None."""
        row = self.conn.execute(
            "SELECT id, source, section, page, text FROM chunks WHERE id = ?", (cid,)
        ).fetchone()
        return dict(row) if row is not None else None

    def sources(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, source, section, page FROM chunks ORDER BY id"
        ).fetchall()
        return [dict(r) for r in rows]

    def search(self, query: str, limit: int = 10) -> list[IndexHit]:
        """Return ranked hits with scores for ``query``.

        Uses FTS5 ``MATCH`` with a sanitized, parameterized expression. ``bm25``
        is negative (more negative = better); we convert it to a positive
        relevance and normalize so the best hit scores 1.0.
        """
        match = sanitize_query(query)
        if not match or limit <= 0:
            return []
        sql = """SELECT c.id, c.source, c.section, c.page, c.text,
                        bm25(chunks_fts) AS rank
                 FROM chunks_fts f
                 JOIN chunks c ON c.rowid = f.rowid
                 WHERE chunks_fts MATCH ?
                 ORDER BY rank
                 LIMIT ?"""
        try:
            rows = self.conn.execute(sql, (match, limit)).fetchall()
        except sqlite3.Error as exc:
            raise SpecgroundError(f"FTS5 search failed: {exc}") from exc

        rels = [max(0.0, -float(r["rank"])) for r in rows]
        mx = max(rels) if rels else 0.0
        hits: list[IndexHit] = []
        for i, r in enumerate(rows):
            if mx > 0:
                score = rels[i] / mx
            else:
                # Degenerate case: all hits have zero bm25 relevance. Keep the
                # FTS order but assign a decreasing score so the top stays top.
                score = 1.0 - i / max(1, len(rows))
            hits.append(
                IndexHit(
                    id=r["id"],
                    source=r["source"],
                    section=r["section"],
                    page=int(r["page"]),
                    text=r["text"],
                    score=round(score, 6),
                    rank=float(r["rank"]),
                )
            )
        return hits
