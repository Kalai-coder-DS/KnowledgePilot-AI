"""Background processing so the UI stays responsive.

One daemon thread processes queued documents one at a time, using its own
SQLite connection. Progress is read by the UI from the database.
"""

from __future__ import annotations

import logging
import threading

from knowledgepilot.config import Settings
from knowledgepilot.db import connect
from knowledgepilot.services.ingestion import IngestionService

log = logging.getLogger("knowledgepilot.worker")


class ProcessingWorker:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._wake = threading.Event()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.busy = False

    def start(self) -> None:
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._thread = threading.Thread(target=self._run, name="kp-worker", daemon=True)
            self._thread.start()

    def notify(self) -> None:
        """Tell the worker there may be new documents to process."""
        self.start()
        self._wake.set()

    def _run(self) -> None:
        conn = connect(self.settings.db_path)
        service = IngestionService(conn, self.settings)
        while True:
            self._wake.wait(timeout=5)
            self._wake.clear()
            try:
                for doc_id in service.pending_ids():
                    self.busy = True
                    try:
                        service.process(doc_id)
                    except Exception:
                        log.exception("worker error id=%s", doc_id)
                        service._fail(
                            doc_id, "EXTRACTION_FAILED", "Processing failed unexpectedly.", 0.0
                        )
            finally:
                self.busy = False
