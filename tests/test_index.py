"""Tests for the SQLite FTS5 index, query sanitization, and persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from specground.index import IndexHit, SpecIndex, sanitize_query


def test_sanitize_query_basic():
    expr = sanitize_query("How many days before work?")
    assert expr == '"how" OR "many" OR "days" OR "before" OR "work"'
    assert expr.startswith('"')


def test_sanitize_query_preserves_capitalized_spec_terms():
    # Regression: a lowercase-only regex run on raw text used to drop RFI/ASTM.
    expr = sanitize_query("RFI ASTM Concrete review")
    assert '"rfi"' in expr and '"astm"' in expr and '"concrete"' in expr


def test_sanitize_query_strips_fts_metacharacters():
    expr = sanitize_query("'; DROP TABLE chunks; --")
    assert '"drop"' in expr and '"table"' in expr and '"chunks"' in expr
    for forbidden in ["'", ";", "--", "(", ")", "*", ":"]:
        assert forbidden not in expr
    # Every token is a double-quoted literal; only the OR operator separates.
    assert " OR " in expr


def test_sanitize_query_quotes_reserved_words():
    expr = sanitize_query("OR AND NOT NEAR")
    # Reserved words become quoted literals, not bare operators.
    assert expr == '"or" OR "and" OR "not" OR "near"'


def test_sanitize_query_empty_when_no_alnum():
    assert sanitize_query("!!! ??? --- ") == ""


def test_index_add_and_count(index):
    assert index.count() == 4


def test_index_get_returns_provenance(index):
    row = index.get("c2")
    assert row["id"] == "c2"
    assert row["section"] == "03 30 00 - Cast-in-Place Concrete"
    assert row["page"] == 47
    assert index.get("missing") is None


def test_index_upsert_updates_without_duplicating(index):
    index.add(
        {
            "id": "c1",
            "source": "Div 01",
            "section": "01 33 00 - Submittal Procedures",
            "page": 12,
            "text": "Submittals REVISED 21 days before work begins.",
        }
    )
    assert index.count() == 4  # no duplicate row
    assert "REVISED" in index.get("c1")["text"]
    assert [h.id for h in index.search("REVISED", limit=3)] == ["c1"]


def test_upsert_alias_is_callable(index):
    assert callable(index.upsert)
    index.upsert({"id": "c9", "source": "s", "section": "sec", "page": 1, "text": "Brand new text"})
    assert index.count() == 5
    assert index.get("c9")["text"] == "Brand new text"


def test_index_clear(index):
    index.clear()
    assert index.count() == 0
    assert index.search("submittals", limit=5) == []


def test_index_persists_to_db_file(tmp_path, sample_chunks):
    db = str(tmp_path / "specs.db")
    idx = SpecIndex(db)
    idx.add_many(sample_chunks)
    idx.close()
    assert Path(db).is_file()
    idx2 = SpecIndex(db)
    assert idx2.count() == 4
    assert idx2.search("submittals", limit=1)[0].id == "c1"
    idx2.close()


def test_search_ranking_puts_best_match_first(index):
    hits = index.search("4000 psi concrete", limit=10)
    assert isinstance(hits[0], IndexHit)
    assert hits[0].id == "c2"


def test_search_scores_normalized_and_descending(index):
    hits = index.search("submittals concrete fire-rated business 14 4000 days", limit=10)
    assert len(hits) > 1
    scores = [h.score for h in hits]
    assert scores[0] == 1.0
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert scores == sorted(scores, reverse=True)


def test_search_limit_is_respected(index):
    hits = index.search("submittals concrete fire-rated business", limit=2)
    assert len(hits) <= 2


def test_search_no_match_returns_empty(index):
    assert index.search("zzqx flibbertigibbet", limit=10) == []
    assert index.search("!!!", limit=10) == []


def test_search_is_sql_injection_safe(index):
    baseline = index.count()
    payloads = [
        "'; DROP TABLE chunks; --",
        '" OR "1"="1',
        "submittals) OR NEAR(x y",
        "submittals OR 1=1; DELETE FROM chunks",
        "*",
        "submittals) UNION SELECT",
    ]
    for payload in payloads:
        hits = index.search(payload, limit=10)  # must not raise
        assert isinstance(hits, list)
    # The table survived, and a normal query still works.
    assert index.count() == baseline
    assert index.search("submittals", limit=1)[0].id == "c1"
    assert index.get("c2") is not None
