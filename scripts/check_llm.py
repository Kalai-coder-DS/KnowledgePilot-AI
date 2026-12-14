"""Check that the AI provider in .env works: key, model name and quota.

Run from the project folder:  python scripts/check_llm.py
Sends one short test prompt (no document content). The key is never printed.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from knowledgepilot.adapters.llm import LLMError, create_provider  # noqa: E402
from knowledgepilot.config import get_settings  # noqa: E402


def main() -> int:
    settings = get_settings()
    print(f"Provider: {settings.llm_provider}, model: {settings.llm_model}")
    try:
        provider = create_provider(settings)
        started = time.perf_counter()
        reply = provider.generate("Reply with one short sentence.", "Say hello to KnowledgePilot.")
    except LLMError as exc:
        print(f"FAILED ({exc.code}): {exc.message}")
        return 1
    print(f"OK in {time.perf_counter() - started:.1f}s: {' '.join(reply.split())[:120]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
