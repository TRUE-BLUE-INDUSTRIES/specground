"""Tests for tracegate-format trace emission, round-trips, and verification."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from specground.traces import (
    Step,
    Trace,
    TraceError,
    emit_refusal_trace,
    emit_trace,
    verify_trace,
)


def test_emit_trace_has_required_step_sequence(grounded):
    query, results, answer = grounded
    trace = emit_trace(query, answer, results)
    types = [s.type for s in trace.steps]
    assert "user" in types
    assert "retrieval" in types
    assert "tool_call" in types
    assert "assistant" in types
    assert types.index("retrieval") < types.index("assistant")


def test_emit_trace_citations_resolve_to_retrieval_spans(grounded):
    query, results, answer = grounded
    trace = emit_trace(query, answer, results)
    span_ids = {s["id"] for s in trace.retrieval_spans}
    assert span_ids
    for step in trace.assistant_steps:
        assert step.content == answer.text
        assert step.citations
        for citation in step.citations:
            assert citation in span_ids


def test_emit_trace_spans_have_required_keys(grounded):
    query, results, answer = grounded
    for span in emit_trace(query, answer, results).retrieval_spans:
        assert {"id", "source", "text"} <= set(span.keys())


def test_verify_trace_passes_on_grounded_trace(grounded):
    query, results, answer = grounded
    report = verify_trace(emit_trace(query, answer, results))
    assert report["passed"] is True
    assert report["assistant_steps"] == 1
    assert report["cited_ratio"] == 1.0
    assert report["failures"] == []
    assert report["checks"][0]["overlap"] == 1.0


def test_verify_trace_fails_on_ungrounded_assistant():
    trace = Trace(
        steps=[
            Step("user", content="a question"),
            Step("retrieval", spans=[{"id": "c1", "source": "s", "text": "Some spec text here"}]),
            Step("assistant", content="An answer with no citation"),
        ]
    )
    report = verify_trace(trace)
    assert report["passed"] is False
    assert report["checks"][0]["invalid"] == []
    assert any("no citations" in f for f in report["failures"])


def test_verify_trace_fails_on_unresolved_citation():
    trace = Trace(
        steps=[
            Step("retrieval", spans=[{"id": "c1", "source": "s", "text": "Some spec text"}]),
            Step("assistant", content="Some spec text", citations=["does-not-exist"]),
        ]
    )
    report = verify_trace(trace)
    assert report["passed"] is False
    assert report["checks"][0]["invalid"] == ["does-not-exist"]


def test_trace_jsonl_round_trip(grounded):
    query, results, answer = grounded
    trace = emit_trace(query, answer, results)
    text = trace.to_jsonl()
    assert text.endswith("\n")
    restored = Trace.from_jsonl(text)
    assert [s.type for s in restored.steps] == [s.type for s in trace.steps]
    assert restored.to_jsonl() == text


def test_trace_save_and_load(tmp_path, grounded):
    query, results, answer = grounded
    trace = emit_trace(query, answer, results)
    path = tmp_path / "nested" / "trace.jsonl"
    trace.save(path)
    assert path.is_file()
    restored = Trace.load(path)
    assert restored.step_count == trace.step_count
    assert restored.to_jsonl() == trace.to_jsonl()


def test_from_jsonl_accepts_raw_multiline_string(grounded):
    # The ENAMETOOLONG guard: raw JSONL text with newlines must be parsed as
    # text, never probed with is_file/os.stat.
    query, results, answer = grounded
    raw = emit_trace(query, answer, results).to_jsonl()
    assert "\n" in raw
    parsed = Trace.from_jsonl(raw)
    assert parsed.step_count == 6


def test_from_jsonl_accepts_path_string(tmp_path, grounded):
    query, results, answer = grounded
    path = tmp_path / "trace.jsonl"
    emit_trace(query, answer, results).save(path)
    parsed = Trace.from_jsonl(str(path))
    assert parsed.step_count == 6


def test_from_jsonl_rejects_invalid_json_line():
    with pytest.raises(TraceError):
        Trace.from_jsonl('{"type": "user", "content": "hi"}\nnot-json\n')


def test_step_invalid_type_raises():
    with pytest.raises(TraceError):
        Step("bogus_type")


def test_trace_load_missing_file_raises(tmp_path):
    with pytest.raises(TraceError):
        Trace.load(tmp_path / "nope.jsonl")


def test_refusal_trace_has_no_assistant_claim(grounded):
    query, results, _ = grounded
    trace = emit_refusal_trace(query, results, "no supporting span")
    assert trace.assistant_steps == []
    assert any(s.type == "error" for s in trace.steps)
    # No ungrounded claim means the grounding check is vacuously clean.
    assert verify_trace(trace)["passed"] is True


def test_emitted_jsonl_is_valid_tracegate_format(grounded):
    query, results, answer = grounded
    lines = emit_trace(query, answer, results).to_jsonl().splitlines()
    objects = [json.loads(line) for line in lines]
    assert all(isinstance(o, dict) and "type" in o for o in objects)
    types = [o["type"] for o in objects]
    assert "retrieval" in types and "assistant" in types
