"""Logging setup that keeps document content out of log files.

Log calls must pass ids, counts, timings and error codes, never document text.
As a safety net, any record carrying a ``content`` attribute is redacted.
"""

from __future__ import annotations

import logging

_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


class RedactContentFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if hasattr(record, "content"):
            record.content = "[redacted]"
        return True


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger("knowledgepilot")
    if root.handlers:
        root.setLevel(level)
        return
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(_FORMAT))
    handler.addFilter(RedactContentFilter())
    root.addHandler(handler)
    root.setLevel(level)
    root.propagate = False
