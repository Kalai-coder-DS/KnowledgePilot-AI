"""The one-command quality script: .env editing must be exact, and it must run offline."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "quality_check", ROOT / "scripts" / "quality_check.py"
)
qc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(qc)


def test_apply_threshold_replaces_only_that_line(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=AQ.keep-me\nKP_SIMILARITY_THRESHOLD=0.45\n# note\n")
    qc.apply_threshold(env, 0.35)
    assert env.read_text() == "GEMINI_API_KEY=AQ.keep-me\nKP_SIMILARITY_THRESHOLD=0.35\n# note\n"


def test_apply_threshold_adds_line_when_missing(tmp_path):
    env = tmp_path / ".env"
    env.write_text("GEMINI_API_KEY=AQ.keep-me")
    qc.apply_threshold(env, 0.4)
    assert env.read_text() == "GEMINI_API_KEY=AQ.keep-me\nKP_SIMILARITY_THRESHOLD=0.40\n"


def test_quality_check_runs_offline_and_never_prints_the_key(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "AQ.secret-value")
    env = tmp_path / ".env"
    env.write_text("KP_SIMILARITY_THRESHOLD=0.45\n")
    code = qc.main(["--answers", "3", "--apply", "--env", str(env), "--docs", str(tmp_path)])
    out = capsys.readouterr().out
    assert code == 0
    assert "Hit@5" in out and "recommended" in out and "Questions: 3, errors: 0" in out
    assert (tmp_path / "evaluation.md").exists() and (tmp_path / "answer-evaluation.md").exists()
    assert "secret-value" not in out
    assert env.read_text().startswith("KP_SIMILARITY_THRESHOLD=")
