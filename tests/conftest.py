"""Shared pytest fixtures and helpers for specground tests.

All tests are fully offline, use real SQLite FTS5, and require nothing beyond
the standard library (plus pytest). Windows subprocess tests inherit the FULL
``os.environ`` — a trimmed env breaks Windows subprocesses.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
CORPUS = str(ROOT / "examples" / "specs" / "construction.json")
SAMPLE_QUESTION = "How many days before the work starts must submittals be submitted?"

# Make the package importable even without an editable install.
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from specground.corpus import DEMO_CHUNKS  # noqa: E402
from specground.ground import GroundedAnswer  # noqa: E402
from specground.index import SpecIndex  # noqa: E402
from specground.retrieve import Retriever  # noqa: E402

# A small, deterministic corpus for unit tests.
SAMPLE = [
    {
        "id": "c1",
        "source": "Div 01",
        "section": "01 33 00 - Submittal Procedures",
        "page": 12,
        "text": (
            "Submittals shall be submitted at least 14 days prior to the start of "
            "the work. The Contractor shall allow 14 days for Architect review of "
            "each submittal package."
        ),
    },
    {
        "id": "c2",
        "source": "Div 03",
        "section": "03 30 00 - Cast-in-Place Concrete",
        "page": 47,
        "text": (
            "Concrete shall attain a minimum compressive strength of 4000 psi at "
            "28 days. All structural concrete shall be cured for a minimum of 7 "
            "continuous days."
        ),
    },
    {
        "id": "c3",
        "source": "Div 01",
        "section": "01 26 00 - RFI Procedures",
        "page": 8,
        "text": (
            "The Architect shall respond to each Request for Information within 5 "
            "business days of receipt. RFIs received after 2:00 PM are deemed "
            "received the following business day."
        ),
    },
    {
        "id": "c4",
        "source": "Div 07",
        "section": "07 84 00 - Firestopping",
        "page": 33,
        "text": (
            "Penetrations through fire-rated assemblies shall maintain a 2-hour "
            "fire-resistance rating. Firestop systems shall be listed and submitted "
            "for review."
        ),
    },
]


def run_cli(args, cwd=None):
    """Run ``python -m specground ...`` with the FULL inherited environment."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    return subprocess.run(
        [sys.executable, "-m", "specground", *args],
        env=env,
        capture_output=True,
        text=True,
        cwd=str(cwd or ROOT),
        timeout=180,
    )


@pytest.fixture
def cli():
    return run_cli


@pytest.fixture
def sample_chunks():
    return [dict(c) for c in SAMPLE]


@pytest.fixture
def index(sample_chunks):
    idx = SpecIndex(":memory:")
    idx.add_many(sample_chunks)
    yield idx
    idx.close()


@pytest.fixture
def full_index():
    idx = SpecIndex(":memory:")
    idx.add_many(DEMO_CHUNKS)
    yield idx
    idx.close()


@pytest.fixture
def corpus_path(tmp_path, sample_chunks):
    import json

    p = tmp_path / "corpus.json"
    p.write_text(json.dumps(sample_chunks, indent=2), encoding="utf-8")
    return str(p)


@pytest.fixture
def grounded(full_index):
    query = SAMPLE_QUESTION
    results = Retriever(full_index, top_k=3).retrieve(query)
    answer = GroundedAnswer.build(query, results)
    return query, results, answer


@pytest.fixture
def built_db(tmp_path, cli):
    db = str(tmp_path / "specs.db")
    result = cli(["index", "--corpus", CORPUS, "--db", db])
    assert result.returncode == 0, result.stderr
    return db
