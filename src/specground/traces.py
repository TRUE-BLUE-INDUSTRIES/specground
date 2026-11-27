"""tracegate-format JSONL traces for grounded query/answer pairs.

A trace is an ordered list of :class:`Step` objects serialized one-per-line as
JSON. The emitted grounded trace contains, in order:

1. a ``user`` step (the question),
2. a ``retrieval`` step carrying ``spans`` (each ``{id, source, text}``),
3. a ``tool_call`` / ``tool_result`` pair documenting the retrieval,
4. an ``assistant`` step with ``content`` and ``citations`` (span ids),
5. a ``usage`` step.

Because the ``retrieval`` spans precede the ``assistant`` step and every
citation resolves to one of those span ids, tracegate's grounding gate can
evaluate the file directly. The assistant content is verbatim source sentences,
so token overlap with its cited spans is 1.0.

Only the Python standard library is used.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Union

from .corpus import SpecgroundError, raw_tokens

STEP_TYPES = frozenset(
    {"user", "retrieval", "tool_call", "tool_result", "assistant", "usage", "meta", "error"}
)


class TraceError(SpecgroundError):
    """Raised when a trace or step is malformed."""


@dataclass
class Step:
    type: str
    content: str = ""
    name: str = ""
    arguments: dict = field(default_factory=dict)
    spans: list = field(default_factory=list)
    citations: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        if self.type not in STEP_TYPES:
            raise TraceError(f"invalid step type: {self.type!r}")

    def to_dict(self) -> dict:
        """Compact dict, omitting empty/default fields."""
        out: dict = {"type": self.type}
        if self.content:
            out["content"] = self.content
        if self.name:
            out["name"] = self.name
        if self.arguments:
            out["arguments"] = self.arguments
        if self.spans:
            out["spans"] = self.spans
        if self.citations:
            out["citations"] = self.citations
        if self.prompt_tokens:
            out["prompt_tokens"] = self.prompt_tokens
        if self.completion_tokens:
            out["completion_tokens"] = self.completion_tokens
        if self.latency_ms:
            out["latency_ms"] = self.latency_ms
        if self.cost_usd:
            out["cost_usd"] = self.cost_usd
        return out

    @classmethod
    def from_dict(cls, data: dict) -> "Step":
        if not isinstance(data, dict):
            raise TraceError("step must be a JSON object")
        step_type = data.get("type")
        if step_type not in STEP_TYPES:
            raise TraceError(f"invalid step type: {step_type!r}")

        def _int(key: str) -> int:
            value = data.get(key, 0)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TraceError(f"step field {key!r} must be a number")
            return int(value)

        def _float(key: str) -> float:
            value = data.get(key, 0.0)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TraceError(f"step field {key!r} must be a number")
            return float(value)

        arguments = data.get("arguments", {})
        if not isinstance(arguments, dict):
            raise TraceError("step 'arguments' must be a dict")
        spans = data.get("spans", [])
        if not isinstance(spans, list):
            raise TraceError("step 'spans' must be a list")
        citations = data.get("citations", [])
        if not isinstance(citations, list):
            raise TraceError("step 'citations' must be a list")
        return cls(
            type=step_type,
            content=str(data.get("content", "") or ""),
            name=str(data.get("name", "") or ""),
            arguments=dict(arguments),
            spans=list(spans),
            citations=list(citations),
            prompt_tokens=_int("prompt_tokens"),
            completion_tokens=_int("completion_tokens"),
            latency_ms=_int("latency_ms"),
            cost_usd=_float("cost_usd"),
        )


@dataclass
class Trace:
    steps: list = field(default_factory=list)
    run_id: str = ""
    agent: str = "specground"
    model: str = "none (offline, extractive)"

    def __post_init__(self) -> None:
        for step in self.steps:
            if not isinstance(step, Step):
                raise TraceError("trace steps must be Step instances")

    def to_jsonl(self) -> str:
        lines = [json.dumps(s.to_dict(), ensure_ascii=False) for s in self.steps]
        return "\n".join(lines) + ("\n" if lines else "")

    @classmethod
    def from_jsonl(cls, source: Union[str, os.PathLike]) -> "Trace":
        """Parse JSONL text, or a path to a JSONL file.

        A ``pathlib.Path`` is always read as a file. A string is probed as a
        path ONLY when it is short, contains no newline, and does not look like
        JSON. On POSIX, calling ``os.stat``/``is_file`` on a multi-line JSONL
        string raises ``ENAMETOOLONG`` rather than returning False, so we must
        never probe raw JSONL text as a path.
        """
        if isinstance(source, os.PathLike):
            text = Path(source).read_text(encoding="utf-8")
        elif isinstance(source, str):
            looks_like_path = (
                "\n" not in source
                and len(source) <= 4096
                and not source.lstrip().startswith(("{", "["))
            )
            if looks_like_path:
                candidate = Path(source)
                try:
                    text = candidate.read_text(encoding="utf-8") if candidate.is_file() else source
                except (OSError, ValueError):
                    text = source
            else:
                text = source
        else:
            raise TraceError(
                f"from_jsonl expects str or path, got {type(source).__name__}"
            )

        steps: list[Step] = []
        for lineno, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise TraceError(f"line {lineno}: invalid JSON: {exc}") from exc
            try:
                steps.append(Step.from_dict(data))
            except TraceError as exc:
                raise TraceError(f"line {lineno}: {exc}") from exc
        return cls(steps=steps)

    def save(self, path: Union[str, os.PathLike]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.to_jsonl(), encoding="utf-8")

    @classmethod
    def load(cls, path: Union[str, os.PathLike]) -> "Trace":
        try:
            text = Path(path).read_text(encoding="utf-8")
        except (OSError, ValueError) as exc:
            raise TraceError(f"cannot read trace file {path}: {exc}") from exc
        return cls.from_jsonl(text)

    @property
    def retrieval_spans(self) -> list:
        out: list = []
        for step in self.steps:
            if step.type == "retrieval":
                out.extend(step.spans)
        return out

    @property
    def assistant_steps(self) -> list:
        return [s for s in self.steps if s.type == "assistant"]

    @property
    def step_count(self) -> int:
        return len(self.steps)


def _span_text(span: dict) -> str:
    if not isinstance(span, dict):
        return str(span)
    for key in ("text", "content", "snippet"):
        value = span.get(key)
        if isinstance(value, str):
            return value
    return ""


def _results_to_spans(results) -> list[dict]:
    spans: list[dict] = []
    for r in results:
        span = getattr(r, "span", None)
        if isinstance(span, dict):
            spans.append(
                {
                    "id": str(span.get("id", "")),
                    "source": str(span.get("source", "")),
                    "text": str(span.get("text", "")),
                }
            )
        else:
            spans.append(
                {
                    "id": str(getattr(r, "id", "")),
                    "source": str(getattr(r, "section", "") or getattr(r, "source", "")),
                    "text": str(getattr(r, "text", "")),
                }
            )
    return spans


def emit_trace(query: str, answer, results=None) -> Trace:
    """Build a grounded, tracegate-format trace for a query/answer pair.

    ``results`` supplies the retrieval spans. If omitted, the spans already
    stored on the :class:`~specground.ground.GroundedAnswer` are used.
    """
    if results is None:
        spans = [
            {"id": str(k), "source": str(v.get("source", "")), "text": str(v.get("text", ""))}
            for k, v in answer.spans.items()
        ]
    else:
        spans = _results_to_spans(results)
    citations = [str(c) for c in answer.citation_ids]
    steps = [
        Step(type="user", content=str(query)),
        Step(
            type="retrieval",
            content=f"Retrieved {len(spans)} spec chunk(s) for: {query}",
            spans=spans,
        ),
        Step(
            type="tool_call",
            name="search_specs",
            arguments={"query": str(query), "top_k": len(spans)},
        ),
        Step(
            type="tool_result",
            name="search_specs",
            content=f"Found {len(spans)} candidate spec chunk(s).",
        ),
        Step(type="assistant", content=answer.text, citations=citations),
        Step(
            type="usage",
            prompt_tokens=len(raw_tokens(query)),
            completion_tokens=len(raw_tokens(answer.text)),
        ),
    ]
    return Trace(steps=steps)


def emit_refusal_trace(query: str, results=None, reason: str = "") -> Trace:
    """Build a trace documenting a refusal (no ungrounded assistant claim)."""
    spans = _results_to_spans(results) if results else []
    steps = [
        Step(type="user", content=str(query)),
        Step(
            type="retrieval",
            content=f"Retrieved {len(spans)} spec chunk(s) for: {query}",
            spans=spans,
        ),
        Step(type="tool_call", name="search_specs", arguments={"query": str(query)}),
        Step(
            type="tool_result",
            name="search_specs",
            content=f"Found {len(spans)} candidate spec chunk(s).",
        ),
        Step(type="error", content=f"Refused: {reason}"),
    ]
    return Trace(steps=steps)


def verify_trace(trace: Trace, min_overlap: float = 0.0) -> dict:
    """Verify a trace the way tracegate's grounding gate does.

    Collect span ids from ``retrieval`` steps; for each ``assistant`` step check
    that its citations resolve and (optionally) that content/span token overlap
    clears ``min_overlap``. Returns a structured report dict.
    """
    seen: dict[str, dict] = {}
    failures: list[str] = []
    checks: list[dict] = []
    total = 0
    cited = 0

    for index, step in enumerate(trace.steps):
        if step.type == "retrieval":
            for span in step.spans:
                if isinstance(span, dict) and isinstance(span.get("id"), str):
                    seen[span["id"]] = span
            continue
        if step.type != "assistant" or not step.content:
            continue
        total += 1
        citations = list(step.citations)
        valid = [c for c in citations if c in seen]
        invalid = [c for c in citations if c not in seen]
        has_valid = bool(valid)
        if has_valid:
            cited += 1
        cited_text = " ".join(_span_text(seen[c]) for c in valid)
        content_tokens = raw_tokens(step.content)
        span_tokens = raw_tokens(cited_text)
        overlap = (
            len(content_tokens & span_tokens) / len(content_tokens)
            if content_tokens
            else 0.0
        )
        checks.append(
            {
                "step_index": index,
                "citations": citations,
                "valid": valid,
                "invalid": invalid,
                "has_valid": has_valid,
                "overlap": round(overlap, 6),
            }
        )
        if not citations:
            failures.append(f"step {index}: assistant step has no citations")
        if invalid:
            failures.append(
                f"step {index}: citations do not match any retrieval span: {', '.join(invalid)}"
            )
        if min_overlap > 0:
            if not valid:
                failures.append(f"step {index}: no valid cited spans to check overlap")
            elif overlap < min_overlap:
                failures.append(
                    f"step {index}: token overlap {overlap:.3f} is below min_overlap {min_overlap}"
                )

    ratio = (cited / total) if total else 1.0
    return {
        "passed": not failures,
        "assistant_steps": total,
        "cited_steps": cited,
        "cited_ratio": round(ratio, 6),
        "span_count": len(seen),
        "checks": checks,
        "failures": failures,
    }
