"""Tests for the Retriever and its token-based rerank."""

from __future__ import annotations

import pytest

from specground.corpus import SpecgroundError
from specground.retrieve import RetrievalResult, Retriever


def test_retriever_returns_retrieval_results(index):
    results = Retriever(index, top_k=3).retrieve("submittals 14 days")
    assert results
    assert all(isinstance(r, RetrievalResult) for r in results)


def test_retriever_respects_top_k(index):
    results = Retriever(index, top_k=2).retrieve(
        "submittals concrete fire-rated business 14 4000 days"
    )
    assert len(results) == 2


def test_retriever_min_score_filters_everything_at_high_value(index):
    # Max blended score is 1.0, so a min_score of 2.0 removes all candidates.
    assert Retriever(index, top_k=5, min_score=2.0).retrieve("concrete") == []
    assert Retriever(index, top_k=5, min_score=0.0).retrieve("concrete")


def test_retrieval_result_span_shape(index):
    result = Retriever(index, top_k=1).retrieve("concrete")[0]
    span = result.span
    assert set(span.keys()) == {"id", "source", "text"}
    assert span["id"] == result.id
    assert span["text"] == result.text
    assert isinstance(span["source"], str)


def test_rerank_flag_toggles_without_error(index):
    plain = Retriever(index, top_k=2, rerank=False).retrieve("concrete strength")
    ranked = Retriever(index, top_k=2, rerank=True).retrieve("concrete strength")
    assert [r.id for r in plain] and [r.id for r in ranked]
    assert plain[0].id == ranked[0].id == "c2"


def test_scores_expose_fts_and_overlap(index):
    results = Retriever(index, top_k=3).retrieve("concrete strength 4000 psi")
    top = results[0]
    assert top.fts_score == 1.0
    assert 0.0 <= top.overlap <= 1.0
    assert 0.0 <= top.score <= 1.0


def test_retriever_invalid_top_k_raises(index):
    with pytest.raises(SpecgroundError):
        Retriever(index, top_k=0)
