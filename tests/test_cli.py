"""End-to-end CLI tests: exit codes for every subcommand, offline, no traceback."""

from __future__ import annotations

import json
from pathlib import Path

from conftest import CORPUS, ROOT, SAMPLE_QUESTION


GOOD_QUERY = "How many days before work must submittals be submitted?"
NONSENSE = "zzqx flibbertigibbet"


def test_cli_index_exits_0_and_creates_db(cli, tmp_path):
    db = str(tmp_path / "specs.db")
    result = cli(["index", "--corpus", CORPUS, "--db", db])
    assert result.returncode == 0, result.stderr
    assert Path(db).is_file()


def test_cli_inspect_exits_0(cli, built_db):
    result = cli(["inspect", "--db", built_db])
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["chunks"] == 8
    assert len(data["sources"]) == 8


def test_cli_query_text_exits_0(cli, built_db):
    result = cli(["query", "--db", built_db, "--text", "4000 psi concrete"])
    assert result.returncode == 0, result.stderr
    assert "4000 psi" in result.stdout


def test_cli_query_json_exits_0(cli, built_db):
    result = cli(["query", "--db", built_db, "--text", "submittals", "--json"])
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["query"] == "submittals"
    assert isinstance(data["results"], list) and data["results"]
    assert data["results"][0]["id"] == "spec-01"


def test_cli_answer_exits_0_and_writes_trace(cli, built_db, tmp_path):
    trace = str(tmp_path / "trace.jsonl")
    result = cli(["answer", "--db", built_db, "--text", GOOD_QUERY, "--trace", trace])
    assert result.returncode == 0, result.stderr
    assert "Citations:" in result.stdout
    assert Path(trace).is_file()


def test_cli_answer_json_exits_0(cli, built_db):
    result = cli(["answer", "--db", built_db, "--text", GOOD_QUERY, "--json"])
    assert result.returncode == 0, result.stderr
    data = json.loads(result.stdout)
    assert data["verification"]["passed"] is True
    assert data["citations"]
    assert all("citation" in s for s in data["sentences"])


def test_cli_verify_exits_0_on_grounded_trace(cli, built_db, tmp_path):
    trace = str(tmp_path / "trace.jsonl")
    assert cli(["answer", "--db", built_db, "--text", GOOD_QUERY, "--trace", trace]).returncode == 0
    result = cli(["verify", "--trace", trace])
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["passed"] is True


def test_cli_verify_exits_0_on_bundled_grounded_trace(cli):
    trace = str(ROOT / "examples" / "traces" / "grounded.jsonl")
    result = cli(["verify", "--trace", trace])
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["passed"] is True


def test_cli_verify_exits_2_on_ungrounded_trace(cli, tmp_path):
    path = tmp_path / "ungrounded.jsonl"
    lines = [
        {"type": "user", "content": "a question"},
        {"type": "retrieval", "spans": [{"id": "c1", "source": "s", "text": "Some spec text"}]},
        {"type": "assistant", "content": "An answer with no citation"},
    ]
    path.write_text("\n".join(json.dumps(l) for l in lines) + "\n", encoding="utf-8")
    result = cli(["verify", "--trace", str(path)])
    assert result.returncode == 2
    assert json.loads(result.stdout)["passed"] is False


def test_cli_demo_exits_0_and_writes_trace(cli):
    result = cli(["demo"])
    assert result.returncode == 0, result.stderr
    assert "specground demo" in result.stdout
    assert "passed=True" in result.stdout
    assert (ROOT / "examples" / "traces" / "grounded.jsonl").is_file()


def test_cli_answer_refuses_nonsense_exit_2(cli, built_db):
    result = cli(["answer", "--db", built_db, "--text", NONSENSE])
    assert result.returncode == 2
    assert "refused" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_answer_refusal_still_writes_trace(cli, built_db, tmp_path):
    trace = str(tmp_path / "refusal.jsonl")
    result = cli(["answer", "--db", built_db, "--text", NONSENSE, "--trace", trace])
    assert result.returncode == 2
    assert Path(trace).is_file()
    data = [json.loads(line) for line in Path(trace).read_text(encoding="utf-8").splitlines()]
    assert not any(step["type"] == "assistant" for step in data)
    assert any(step["type"] == "error" for step in data)


def test_cli_missing_db_exits_2_without_traceback(cli, tmp_path):
    result = cli(["query", "--db", str(tmp_path / "nope.db"), "--text", "x"])
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_verify_missing_trace_exits_2(cli, tmp_path):
    result = cli(["verify", "--trace", str(tmp_path / "nope.jsonl")])
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_index_invalid_corpus_exits_2(cli, tmp_path):
    result = cli(["index", "--corpus", str(tmp_path / "nope.json"), "--db", str(tmp_path / "x.db")])
    assert result.returncode == 2
    assert "error:" in result.stderr
    assert "Traceback" not in result.stderr


def test_cli_no_command_exits_2(cli):
    result = cli([])
    assert result.returncode == 2
    assert "Traceback" not in result.stderr


def test_cli_query_top_k_flag(cli, built_db):
    result = cli(["query", "--db", built_db, "--text", "the", "--top-k", "1", "--json"])
    assert result.returncode == 0, result.stderr
    assert len(json.loads(result.stdout)["results"]) <= 1
