"""Builds test documents in memory so no real private files are needed."""

from __future__ import annotations

import io
import zipfile

import docx
import pymupdf


def make_pdf(pages: list[str], title: str | None = None) -> bytes:
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        page.insert_text((72, 72), text, fontsize=11)
    if title:
        doc.set_metadata({"title": title})
    data = doc.tobytes()
    doc.close()
    return data


def make_encrypted_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page().insert_text((72, 72), "secret")
    data = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="u", owner_pw="o")
    doc.close()
    return data


def make_docx(paragraphs: list[str], title: str | None = None) -> bytes:
    d = docx.Document()
    for p in paragraphs:
        d.add_paragraph(p)
    if title:
        d.core_properties.title = title
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def make_fake_docx_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "not a word document")
    return buf.getvalue()


def make_scanned_pdf(pages: int = 2) -> bytes:
    """Pages that contain only an image, like a scanned document."""
    doc = pymupdf.open()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 40), False)
    pix.clear_with(200)
    png = pix.tobytes("png")
    for _ in range(pages):
        page = doc.new_page()
        page.insert_image(pymupdf.Rect(72, 72, 300, 300), stream=png)
    data = doc.tobytes()
    doc.close()
    return data


def make_blank_pdf(pages: int = 2) -> bytes:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page()
    data = doc.tobytes()
    doc.close()
    return data


def make_long_pdf(pages: int, header: str = "ACME Corp Annual Report") -> bytes:
    """Multi-page PDF with a repeated header and a numbered footer on every page."""
    doc = pymupdf.open()
    for n in range(1, pages + 1):
        page = doc.new_page()
        page.insert_text((72, 40), header, fontsize=9)
        body = (
            f"Section {n}. Revenue grew in region {n} because of new partnerships. "
            "The team expanded its retrieval research and published results. " * 4
        )
        page.insert_textbox(pymupdf.Rect(72, 72, 520, 700), body, fontsize=10)
        page.insert_text((72, 800), f"Page {n} of {pages}", fontsize=9)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx_with_structure() -> bytes:
    d = docx.Document()
    d.add_heading("Leave Policy", level=1)
    d.add_paragraph("Employees receive 20 days of annual leave per year.")
    d.add_heading("Sick Leave", level=1)
    d.add_paragraph("Sick leave requires a medical certificate after 2 days.")
    table = d.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Years of service"
    table.cell(0, 1).text = "Extra days"
    table.cell(1, 0).text = "5+"
    table.cell(1, 1).text = "3"
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()
