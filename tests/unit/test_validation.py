import pytest

from knowledgepilot.utils.validation import sanitize_display_name, validate_upload
from tests.fixtures.factory import (
    make_docx,
    make_encrypted_pdf,
    make_fake_docx_zip,
    make_pdf,
)

MB = 1024 * 1024


def check(name, data, max_bytes=50 * MB, max_pages=1000):
    return validate_upload(name, data, max_bytes, max_pages)


def test_valid_pdf_reports_pages_and_title():
    r = check("paper.pdf", make_pdf(["one", "two", "three"], title="Deep Learning"))
    assert r.ok and r.file_type == "pdf" and r.page_count == 3 and r.title == "Deep Learning"


def test_valid_docx():
    r = check("policy.docx", make_docx(["Leave policy", "Employees get 20 days."], title="HR"))
    assert r.ok and r.file_type == "docx" and r.title == "HR"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_valid_txt_in_common_encodings(encoding):
    r = check("notes.txt", "Café résumé naïve — policy notes".encode(encoding))
    assert r.ok and r.file_type == "txt"


def test_extension_is_case_insensitive():
    assert check("REPORT.PDF", make_pdf(["x"])).ok


@pytest.mark.parametrize("name", ["virus.exe", "sheet.xlsx", "noext", "archive.pdf.zip"])
def test_unsupported_types_rejected(name):
    r = check(name, b"whatever")
    assert not r.ok and r.error_code == "UNSUPPORTED_TYPE"


def test_empty_file_rejected():
    assert check("a.pdf", b"").error_code == "EMPTY"


def test_whitespace_only_txt_rejected():
    assert check("a.txt", b"   \n\t  ").error_code == "EMPTY"


def test_oversized_file_rejected():
    r = check("big.txt", b"a" * (2 * MB), max_bytes=1 * MB)
    assert r.error_code == "TOO_LARGE" and "1 MB" in r.message


def test_text_renamed_to_pdf_is_caught():
    assert check("fake.pdf", b"Just some text").error_code == "TYPE_MISMATCH"


def test_executable_renamed_to_txt_is_caught():
    assert check("tool.txt", b"MZ\x90\x00\x03\x00\x00\x00" * 100).error_code == "TYPE_MISMATCH"


def test_pdf_renamed_to_docx_is_caught():
    assert check("x.docx", make_pdf(["x"])).error_code == "TYPE_MISMATCH"


def test_zip_without_word_content_is_caught():
    assert check("x.docx", make_fake_docx_zip()).error_code == "TYPE_MISMATCH"


def test_truncated_pdf_is_corrupted():
    data = make_pdf(["hello world"] * 3)
    assert check("broken.pdf", data[:60]).error_code == "CORRUPTED"


def test_encrypted_pdf_rejected():
    assert check("locked.pdf", make_encrypted_pdf()).error_code == "ENCRYPTED"


def test_page_limit_enforced():
    r = check("long.pdf", make_pdf(["p"] * 5), max_pages=3)
    assert r.error_code == "TOO_MANY_PAGES"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("../../etc/passwd.txt", "passwd.txt"),
        ("..\\..\\Windows\\system.ini.txt", "system.ini.txt"),
        ("report<script>.pdf", "report_script_.pdf"),
        ("   .pdf", "pdf"),
        ("", "untitled"),
        ("tab\tand\x00null.txt", "tabandnull.txt"),
    ],
)
def test_display_names_are_sanitized(raw, expected):
    assert sanitize_display_name(raw) == expected


def test_long_names_keep_extension():
    name = sanitize_display_name("a" * 300 + ".pdf")
    assert len(name) == 120 and name.endswith(".pdf")
