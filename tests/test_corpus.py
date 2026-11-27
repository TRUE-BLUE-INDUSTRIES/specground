"""Tests for corpus loading, validation, and lexical helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specground.corpus import (
    DEMO_CHUNKS,
    Chunk,
    SpecgroundError,
    load_corpus,
    query_coverage,
    raw_tokens,
    tokenize,
)
from conftest import ROOT, SAMPLE


def test_chunk_dataclass_fields():
    c = Chunk(id="x", source="src", section="sec", page=3, text="body")
    assert (c.id, c.source, c.section, c.page, c.text) == ("x", "src", "sec", 3, "body")
    with pytest.raises(Exception):  # frozen dataclass
        c.id = "y"


def test_load_corpus_from_list(sample_chunks):
    chunks = load_corpus(sample_chunks)
    assert len(chunks) == 4
    assert all(isinstance(c, Chunk) for c in chunks)
    assert chunks[0].id == "c1" and chunks[0].page == 12


def test_load_corpus_from_json_file(corpus_path):
    chunks = load_corpus(corpus_path)
    assert [c.id for c in chunks] == ["c1", "c2", "c3", "c4"]


def test_load_corpus_dict_with_chunks_key(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"chunks": SAMPLE}), encoding="utf-8")
    assert len(load_corpus(str(p))) == 4


def test_duplicate_ids_raise(tmp_path):
    data = [dict(SAMPLE[0]), dict(SAMPLE[0])]
    p = tmp_path / "c.json"
    p.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SpecgroundError) as ei:
        load_corpus(str(p))
    assert "duplicate" in str(ei.value).lower()


@pytest.mark.parametrize("bad_id", ["", "   ", None, 123])
def test_empty_or_nonstr_id_raises(bad_id, sample_chunks):
    data = [dict(x) for x in sample_chunks]
    data[1]["id"] = bad_id
    with pytest.raises(SpecgroundError):
        load_corpus(data)


def test_empty_text_raises(sample_chunks):
    data = [dict(x) for x in sample_chunks]
    data[0]["text"] = "  "
    with pytest.raises(SpecgroundError) as ei:
        load_corpus(data)
    assert "text" in str(ei.value).lower()


def test_empty_corpus_raises():
    with pytest.raises(SpecgroundError):
        load_corpus([])


def test_invalid_json_raises(tmp_path):
    p = tmp_path / "bad.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(SpecgroundError):
        load_corpus(str(p))


def test_missing_file_raises(tmp_path):
    with pytest.raises(SpecgroundError):
        load_corpus(str(tmp_path / "nope.json"))


def test_page_is_coerced_to_int(sample_chunks):
    data = [dict(x) for x in sample_chunks]
    data[0]["page"] = "77"
    assert load_corpus(data)[0].page == 77
    assert isinstance(load_corpus(data)[0].page, int)


def test_bundled_corpus_matches_examples_file():
    bundled = load_corpus(DEMO_CHUNKS)
    on_disk = load_corpus(str(ROOT / "examples" / "specs" / "construction.json"))
    assert bundled == on_disk
    assert len(on_disk) == 8


def test_bundled_corpus_domain_realism():
    chunks = load_corpus(DEMO_CHUNKS)
    ids = {c.id for c in chunks}
    assert len(ids) == 8
    blob = " ".join(c.text.lower() for c in chunks)
    # The eight required commercial-construction facts.
    for phrase in [
        "14 days",
        "4000 psi",
        "5 business days",
        "2-hour",
        "written authorization",
        "1 year",
        "6 feet",
        "liquidated damages",
    ]:
        assert phrase in blob, phrase
    assert all(c.section[:2].isdigit() for c in chunks)  # CSI section numbers


def test_tokenize_removes_stopwords_but_keeps_domain_terms():
    toks = tokenize("The work and days 14")
    assert "the" not in toks and "and" not in toks
    assert {"work", "days", "14"} <= toks


def test_raw_tokens_keeps_stopwords():
    assert "the" in raw_tokens("The work and days")


def test_query_coverage_and_empty_query():
    assert query_coverage("concrete strength", "Concrete has high strength.") == 1.0
    assert query_coverage("the and of", "Concrete has high strength.") == 0.0
    assert query_coverage("zzqx", "Concrete has high strength.") == 0.0
