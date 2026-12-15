"""Write a report (see services/reports.py) as Markdown, DOCX or PDF.

PDF uses a Unicode TrueType font found on the computer (Arial or Segoe UI on Windows,
DejaVu or Liberation on Linux). If none is found, the built-in Helvetica font is used and
characters it cannot show are replaced, which the report states on its first page.
"""

from __future__ import annotations

import io
from pathlib import Path

from knowledgepilot.services.reports import Bullets, Heading, Paragraph, Quote, Report, Table

ACCENT = (20, 128, 143)  # teal from the app theme
MUTED = (100, 116, 120)
TEXT = (30, 41, 46)

_FONT_CANDIDATES = [
    ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/ariali.ttf"),
    (
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "C:/Windows/Fonts/segoeuii.ttf",
    ),
    (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
    ),
    (
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
    ),
    (
        "/Library/Fonts/Arial.ttf",
        "/Library/Fonts/Arial Bold.ttf",
        "/Library/Fonts/Arial Italic.ttf",
    ),
]


def find_font() -> tuple[str, str, str] | None:
    for regular, bold, italic in _FONT_CANDIDATES:
        if Path(regular).exists():
            return (
                regular,
                bold if Path(bold).exists() else regular,
                italic if Path(italic).exists() else regular,
            )
    return None


# ---------- Markdown ----------


def to_markdown(report: Report) -> str:
    lines = [f"# {report.title}", ""]
    meta = f"Created {report.created}" + (f" by {report.author}" if report.author else "")
    lines += [f"_{meta} with KnowledgePilot AI._", ""]
    for b in report.blocks:
        if isinstance(b, Heading):
            lines += ["#" * (b.level + 1) + " " + b.text, ""]
        elif isinstance(b, Paragraph):
            text = (
                f"**{b.text}**"
                if b.style == "label"
                else (f"_{b.text}_" if b.style == "muted" else b.text)
            )
            lines += [text, ""]
        elif isinstance(b, Bullets):
            lines += [f"- {i}" for i in b.items] + [""]
        elif isinstance(b, Quote):
            lines += [f"**{b.source}**", "", f"> {b.text}", ""]
        elif isinstance(b, Table):
            esc = [[c.replace("|", "/").replace("\n", " ") for c in row] for row in b.rows]
            lines += [
                "| " + " | ".join(b.header) + " |",
                "|" + "---|" * len(b.header),
                *("| " + " | ".join(r) + " |" for r in esc),
                "",
            ]
    return "\n".join(lines)


# ---------- DOCX ----------


def to_docx(report: Report) -> bytes:
    import docx
    from docx.shared import Pt, RGBColor

    d = docx.Document()
    d.core_properties.title = report.title
    d.core_properties.author = report.author or "KnowledgePilot AI"
    style = d.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    d.add_heading(report.title, 0)
    meta = d.add_paragraph(
        f"Created {report.created}"
        + (f" by {report.author}" if report.author else "")
        + " with KnowledgePilot AI."
    )
    meta.runs[0].font.color.rgb = RGBColor(*MUTED)

    for b in report.blocks:
        if isinstance(b, Heading):
            d.add_heading(b.text, b.level)
        elif isinstance(b, Paragraph):
            p = d.add_paragraph()
            run = p.add_run(b.text)
            if b.style == "label":
                run.bold = True
            elif b.style == "muted":
                run.italic = True
                run.font.color.rgb = RGBColor(*MUTED)
        elif isinstance(b, Bullets):
            for item in b.items:
                d.add_paragraph(item, style="List Bullet")
        elif isinstance(b, Quote):
            src = d.add_paragraph()
            r = src.add_run(b.source)
            r.bold = True
            r.font.size = Pt(9.5)
            r.font.color.rgb = RGBColor(*ACCENT)
            d.add_paragraph(b.text, style="Quote")
        elif isinstance(b, Table):
            table = d.add_table(rows=1, cols=len(b.header))
            table.style = "Table Grid"
            for cell, text in zip(table.rows[0].cells, b.header, strict=True):
                cell.text = ""
                cell.paragraphs[0].add_run(text).bold = True
            for row in b.rows:
                cells = table.add_row().cells
                for cell, text in zip(cells, row, strict=True):
                    cell.text = text
            d.add_paragraph()
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


# ---------- PDF ----------


def _latin1(text: str) -> str:
    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
        "\u00b7": "-",
        "\u2022": "-",
    }
    for a, b in replacements.items():
        text = text.replace(a, b)
    return text.encode("latin-1", "replace").decode("latin-1")


def to_pdf(report: Report, font: tuple[str, str, str] | None = None) -> bytes:
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    font = font if font is not None else find_font()
    clean = (lambda t: t) if font else _latin1

    class PDF(FPDF):
        def footer(self) -> None:
            self.set_y(-14)
            self.set_font(family, "", 8)
            self.set_text_color(*MUTED)
            self.cell(0, 8, clean(f"{report.title} · page {self.page_no()}/{{nb}}"), align="C")

    pdf = PDF(format="A4")
    pdf.set_title(report.title)
    pdf.set_author(report.author or "KnowledgePilot AI")
    pdf.set_creator("KnowledgePilot AI")
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(True, margin=20)
    if font:
        family = "kp"
        pdf.add_font(family, "", font[0])
        pdf.add_font(family, "B", font[1])
        pdf.add_font(family, "I", font[2])
    else:
        family = "helvetica"
    pdf.add_page()
    width = pdf.epw

    pdf.set_font(family, "B", 20)
    pdf.set_text_color(*ACCENT)
    pdf.multi_cell(width, 9, clean(report.title), new_x="LMARGIN", new_y="NEXT", align="L")
    pdf.set_font(family, "", 9)
    pdf.set_text_color(*MUTED)
    meta = f"Created {report.created}" + (f" by {report.author}" if report.author else "")
    pdf.multi_cell(
        width, 5, clean(meta + " with KnowledgePilot AI."), new_x="LMARGIN", new_y="NEXT", align="L"
    )
    if not font:
        pdf.multi_cell(
            width,
            5,
            "Note: no Unicode font was found; some characters may show as '?'.",
            new_x="LMARGIN",
            new_y="NEXT",
            align="L",
        )
    pdf.ln(4)

    for b in report.blocks:
        if isinstance(b, Heading):
            pdf.ln(3 if b.level == 1 else 1)
            pdf.set_font(family, "B", 14 if b.level == 1 else 11.5)
            pdf.set_text_color(*(ACCENT if b.level == 1 else TEXT))
            pdf.multi_cell(
                width,
                7 if b.level == 1 else 6,
                clean(b.text),
                new_x="LMARGIN",
                new_y="NEXT",
                align="L",
            )
            if b.level == 1:
                pdf.set_draw_color(*ACCENT)
                pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + width, pdf.get_y())
            pdf.ln(2)
        elif isinstance(b, Paragraph):
            style = {"label": "B", "muted": "I"}.get(b.style, "")
            pdf.set_font(family, style, 10.5)
            pdf.set_text_color(*(MUTED if b.style == "muted" else TEXT))
            pdf.multi_cell(width, 5.5, clean(b.text), new_x="LMARGIN", new_y="NEXT", align="L")
            pdf.ln(2)
        elif isinstance(b, Bullets):
            pdf.set_font(family, "", 10.5)
            pdf.set_text_color(*TEXT)
            for item in b.items:
                pdf.set_x(pdf.l_margin + 3)
                pdf.multi_cell(
                    width - 3,
                    5.5,
                    clean(("\u2022 " if font else "- ") + item),
                    new_x="LMARGIN",
                    new_y="NEXT",
                    align="L",
                )
            pdf.ln(2)
        elif isinstance(b, Quote):
            pdf.set_font(family, "B", 9)
            pdf.set_text_color(*ACCENT)
            pdf.multi_cell(width, 5, clean(b.source), new_x="LMARGIN", new_y="NEXT", align="L")
            pdf.set_font(family, "I", 9.5)
            pdf.set_text_color(*MUTED)
            pdf.set_x(pdf.l_margin + 5)
            pdf.multi_cell(width - 5, 5, clean(b.text), new_x="LMARGIN", new_y="NEXT", align="L")
            pdf.ln(2)
        elif isinstance(b, Table):
            pdf.set_font(family, "", 9)
            pdf.set_text_color(*TEXT)
            heading = FontFace(emphasis="BOLD", color=(255, 255, 255), fill_color=ACCENT)
            with pdf.table(headings_style=heading, line_height=5, text_align="LEFT") as table:
                for row in (b.header, *b.rows):
                    cells = table.row()
                    for text in row:
                        cells.cell(clean(text))
            pdf.ln(3)
    return bytes(pdf.output())
