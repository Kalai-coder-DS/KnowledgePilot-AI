import logging
import subprocess
from pathlib import Path

from knowledgepilot.utils.logging import RedactContentFilter

ROOT = Path(__file__).resolve().parents[2]


def _ignored(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "-q", path], cwd=ROOT, check=False
    )
    return result.returncode == 0


def test_secrets_and_runtime_data_are_gitignored():
    for path in (
        ".env",
        ".env.local",
        "data/app.db",
        "data/uploads/x.pdf",
        ".venv/x",
        "knowledgepilot-phase2.zip",
    ):
        assert _ignored(path), f"{path} must be ignored by git"


def test_env_example_is_not_ignored_and_has_no_real_keys():
    assert not _ignored(".env.example")
    text = (ROOT / ".env.example").read_text()
    for line in text.splitlines():
        if line.startswith(("GEMINI_API_KEY=", "ANTHROPIC_API_KEY=", "OPENAI_API_KEY=")):
            value = line.split("=", 1)[1]
            assert value in ("", "your-gemini-api-key-here")


def test_log_filter_redacts_content():
    record = logging.LogRecord("knowledgepilot", logging.INFO, __file__, 1, "msg", None, None)
    record.content = "confidential paragraph"
    RedactContentFilter().filter(record)
    assert record.content == "[redacted]"


def test_components_escape_html():
    from knowledgepilot.ui import components

    captured = []
    components.st.markdown = lambda html, **_: captured.append(html)
    components.card("<script>alert(1)</script>", "a & b")
    assert "<script>" not in captured[0]
    assert "&lt;script&gt;" in captured[0]
