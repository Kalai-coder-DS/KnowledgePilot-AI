"""Failure cases: every one must end in a clear message or a recorded failure, never a crash."""

import io
import zipfile

import pytest

from knowledgepilot.adapters.llm.base import LLMError
from knowledgepilot.adapters.llm.gemini import GeminiProvider, _translate
from knowledgepilot.utils.validation import decode_text, validate_upload

MB = 1024 * 1024


# ---------- Gemini ----------


class ConnectError(Exception):
    """Named like httpx's error so the translator recognises a network failure."""


def test_network_and_unexpected_errors_get_plain_messages():
    assert _translate(ConnectError("boom"), "m").code == "NETWORK"
    err = _translate(RuntimeError("internal detail"), "m")
    assert err.code == "UNKNOWN" and "internal detail" not in err.message


def test_unexpected_api_code_is_reported_without_details():
    from google.genai import errors

    err = _translate(errors.ClientError(418, {"error": {"code": 418, "message": "x"}}), "m")
    assert err.code == "UNKNOWN" and "418" in err.message


class _Chunk:
    def __init__(self, text=None, blocked=False):
        self.text = text
        self.prompt_feedback = type("F", (), {"block_reason": "SAFETY" if blocked else None})()


class _Models:
    def __init__(self, stream_items):
        self.stream_items = stream_items

    def generate_content(self, model, contents, config):
        return _Chunk(blocked=True)

    def generate_content_stream(self, model, contents, config):
        def gen():
            for item in self.stream_items:
                if isinstance(item, Exception):
                    raise item
                yield item

        return gen()


def _provider(models):
    p = GeminiProvider("test-key", "main", attempts=1, backoff_s=0)
    p._client = type("C", (), {"models": models})()
    return p


def test_safety_block_is_explained():
    with pytest.raises(LLMError) as e:
        _provider(_Models([])).generate("s", "p")
    assert e.value.code == "BLOCKED"


def test_connection_lost_mid_stream_is_translated():
    stream = _provider(_Models([_Chunk("Answer: part"), ConnectError("reset")])).stream("s", "p")
    assert next(stream) == "Answer: part"
    with pytest.raises(LLMError) as e:
        next(stream)
    assert e.value.code == "NETWORK"


def test_empty_stream_is_an_error():
    with pytest.raises(LLMError) as e:
        list(_provider(_Models([_Chunk(""), _Chunk(None)])).stream("s", "p"))
    assert e.value.code == "EMPTY"


def test_missing_key_is_explained():
    with pytest.raises(LLMError) as e:
        GeminiProvider("  ", "m")
    assert e.value.code == "MISSING_KEY" and "GEMINI_API_KEY" in e.value.message


# ---------- uploads ----------


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_zip_that_is_not_a_word_document_is_rejected():
    r = validate_upload("report.docx", _zip({"hello.txt": b"hi"}), 50 * MB, 1000)
    assert not r.ok and r.error_code in ("TYPE_MISMATCH", "UNSUPPORTED_TYPE")


def test_damaged_word_document_is_rejected():
    data = _zip({"word/document.xml": b"<not really xml", "[Content_Types].xml": b"<bad"})
    r = validate_upload("report.docx", data, 50 * MB, 1000)
    assert not r.ok and r.error_code == "CORRUPTED"


def test_truncated_word_document_is_rejected():
    from tests.fixtures.factory import make_docx

    data = make_docx(["Hello"])
    r = validate_upload("report.docx", data[: len(data) // 2], 50 * MB, 1000)
    assert not r.ok


def test_binary_data_named_txt_is_rejected():
    assert decode_text(bytes(range(256)) * 20) is None
    r = validate_upload("notes.txt", bytes(range(1, 32)) * 200, 50 * MB, 1000)
    assert not r.ok


def test_broken_utf16_is_rejected():
    assert decode_text(b"\xff\xfe" + b"\x00\xd8") is None  # lone surrogate


# ---------- background worker ----------


class _ExplodingIngestion:
    def __init__(self):
        self.failed = []

    def pending_ids(self):
        return ["doc-1"]

    def process(self, doc_id):
        raise RuntimeError("disk on fire")

    def _fail(self, doc_id, code, message, started):
        self.failed.append((doc_id, code, message))


class _ExplodingIndexer(_ExplodingIngestion):
    def index_document(self, doc_id):
        raise RuntimeError("vector store gone")


def test_worker_records_failures_instead_of_crashing():
    from knowledgepilot.config import get_settings
    from knowledgepilot.services.worker import ProcessingWorker

    worker = ProcessingWorker(get_settings(), None)
    ingestion, indexer = _ExplodingIngestion(), _ExplodingIndexer()
    worker.run_once(ingestion, indexer)
    assert ingestion.failed == [("doc-1", "EXTRACTION_FAILED", "Processing failed unexpectedly.")]
    assert indexer.failed == [("doc-1", "INDEX_FAILED", "Indexing failed unexpectedly.")]
