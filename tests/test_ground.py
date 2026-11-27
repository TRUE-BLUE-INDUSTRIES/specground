"""Tests for the offline extractive GroundedAnswer builder and verify()."""

from __future__ import annotations

import pytest

from specground.corpus import SpecgroundError
from specground.ground import (
    AnswerSentence,
    GroundedAnswer,
    UngroundedError,
    ground,
    split_sentences,
    verify,
)
from specground.retrieve import Retriever


def _retrieve(index, query):
    return Retriever(index, top_k=3).retrieve(query)


def test_grounded_answer_builds(grounded):
    query, results, answer = grounded
    assert isinstance(answer, GroundedAnswer)
    assert answer.query == query
    assert len(answer.sentences) >= 1
    assert answer.text.strip()


def test_every_sentence_carries_resolvable_citation(grounded):
    _, _, answer = grounded
    for sentence in answer.sentences:
        assert isinstance(sentence, AnswerSentence)
        assert sentence.citation in answer.spans


def test_verify_passes_on_extractive_answer(grounded):
    _, _, answer = grounded
    report = verify(answer)
    assert report["passed"] is True
    assert report["all_resolved"] is True
    assert report["all_overlap"] is True
    assert report["min_overlap"] == 1.0
    assert report["sentence_count"] == len(answer.sentences)
    assert all(c["ok"] for c in report["checks"])


def test_answer_sentences_are_verbatim_source_text(grounded):
    _, _, answer = grounded
    for sentence in answer.sentences:
        assert sentence.text in answer.spans[sentence.citation]["text"]


def test_citation_ids_are_unique_and_ordered(grounded):
    _, _, answer = grounded
    ids = answer.citation_ids
    assert ids == list(dict.fromkeys(ids))
    assert set(ids) == {s.citation for s in answer.sentences}


def test_refusal_on_no_results(full_index):
    with pytest.raises(UngroundedError):
        GroundedAnswer.build("anything", [])


def test_refusal_on_nonsense_query(full_index):
    results = _retrieve(full_index, "zzqx flibbertigibbet")
    assert results == []
    with pytest.raises(UngroundedError):
        GroundedAnswer.build("zzqx flibbertigibbet", results)


def test_refusal_when_query_has_no_content_tokens(full_index):
    # All-stopword query: FTS returns chunks but no sentence clears overlap.
    query = "the and of"
    results = _retrieve(full_index, query)
    with pytest.raises(UngroundedError):
        GroundedAnswer.build(query, results)


def test_refusal_when_threshold_unreachable(grounded):
    query, results, _ = grounded
    with pytest.raises(UngroundedError):
        GroundedAnswer.build(query, results, min_overlap=1.01)


def test_ungrounded_error_is_specground_error():
    assert issubclass(UngroundedError, SpecgroundError)


def test_verify_detects_unresolved_citation():
    bad = GroundedAnswer(
        query="x",
        sentences=[AnswerSentence("Some text about work and days here", "bogus-id", 1.0)],
        spans={"real": {"id": "real", "source": "s", "text": "Some text about work and days here"}},
    )
    report = verify(bad)
    assert report["passed"] is False
    assert report["all_resolved"] is False
    assert report["checks"][0]["resolved"] is False


def test_verify_detects_no_token_overlap():
    bad = GroundedAnswer(
        query="x",
        sentences=[AnswerSentence("completely unrelated words appear here", "c1", 1.0)],
        spans={"c1": {"id": "c1", "source": "s", "text": "Submittals due 14 days before work."}},
    )
    report = verify(bad)
    assert report["passed"] is False
    assert report["checks"][0]["has_overlap"] is False


def test_split_sentences():
    parts = split_sentences(
        "The first sentence is long enough to keep. The second sentence is also long enough."
    )
    assert len(parts) == 2
    assert split_sentences("") == []


def test_ground_module_function_matches_build(full_index):
    query = "When are submittals due?"
    results = _retrieve(full_index, query)
    via_func = ground(query, results)
    via_build = GroundedAnswer.build(query, results)
    assert via_func.text == via_build.text
    assert via_func.citation_ids == via_build.citation_ids
