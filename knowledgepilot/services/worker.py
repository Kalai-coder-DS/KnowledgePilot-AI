"""Background processing so the UI stays responsive.

One daemon thread processes queued documents one at a time, using its own
SQLite connection. Progress is read by the UI from the database.
"""

from __future__ import annotations

import logging
import threading

from knowledgepilot.adapters.embedder import Embedder
from knowledgepilot.config import Settings
from knowledgepilot.db import connect
from knowledgepilot.services.indexing import IndexingService
from knowledgepilot.services.ingestion import IngestionService

log = logging.getLogger("knowledgepilot.worker")


class ProcessingWorker:
    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self.settings = settings
        self.embedder = embedder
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

    def _services(self, conn) -> tuple[IngestionService, IndexingService | None]:
        indexer = None
        if self.embedder is not None:
            from knowledgepilot.adapters.vector_store import ChromaVectorStore

            store = ChromaVectorStore(self.settings.chroma_dir, self.embedder.model_name)
            indexer = IndexingService(conn, self.embedder, store)
        service = IngestionService(
            conn,
            self.settings,
            vector_cleanup=indexer.remove_document if indexer else None,
            indexer=indexer,
        )
        return service, indexer

    def run_once(self, service: IngestionService, indexer: IndexingService | None) -> None:
        """Process queued uploads, then index anything whose text is ready."""
        for doc_id in service.pending_ids():
            self.busy = True
            try:
                service.process(doc_id)
            except Exception:
                log.exception("worker error id=%s", doc_id)
                service._fail(doc_id, "EXTRACTION_FAILED", "Processing failed unexpectedly.", 0.0)
        if indexer is not None:
            for doc_id in indexer.pending_ids():
                self.busy = True
                try:
                    indexer.index_document(doc_id)
                except Exception:
                    log.exception("indexing error id=%s", doc_id)
                    indexer._fail(doc_id, "INDEX_FAILED", "Indexing failed unexpectedly.", 0.0)

    def _run(self) -> None:
        conn = connect(self.settings.db_path)
        service, indexer = self._services(conn)
        while True:
            self._wake.wait(timeout=5)
            self._wake.clear()
            try:
                self.run_once(service, indexer)
            finally:
                self.busy = False
