"""Shared IEEE-style (two-column, Times) page layout for the PDF generators in this folder.

Body text is buffered and set in two balanced columns; tables, wide figures and code
listings span both columns. Used by generate_project_guide_pdf.py and
generate_understanding_doc_pdf.py.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (BalancedColumns, CondPageBreak, Image, KeepTogether, Paragraph, Preformatted,
                                SimpleDocTemplate, Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
OUT = ROOT / "outputs"

# IEEE conference page geometry: US letter, 0.625 in side margins, two 3.5 in columns
MARGIN_X = 0.625 * inch
WIDTH = letter[0] - 2 * MARGIN_X
GUTTER = 0.25 * inch
BLACK = colors.black
GREY = colors.HexColor("#444444")
INK, BLUE, STEEL, AMBER, PALE = BLACK, colors.HexColor("#333333"), GREY, colors.HexColor("#777777"), colors.HexColor("#f2f2f2")

# --------------------------------------------------------------------------- #
# styles (Times throughout, as in the IEEE conference template)                #
# --------------------------------------------------------------------------- #
S = {
    "title": ParagraphStyle("title", fontName="Times-Roman", fontSize=22, leading=26, alignment=1),
    "author": ParagraphStyle("author", fontName="Times-Roman", fontSize=11, leading=14, alignment=1),
    "affil": ParagraphStyle("affil", fontName="Times-Italic", fontSize=10, leading=13, alignment=1),
    "abstract": ParagraphStyle("abstract", fontName="Times-Bold", fontSize=9, leading=10.6, alignment=4,
                               firstLineIndent=10, spaceAfter=5),
    "h1": ParagraphStyle("h1", fontName="Times-Roman", fontSize=10, leading=13, alignment=1,
                         spaceBefore=10, spaceAfter=5),
    "h2": ParagraphStyle("h2", fontName="Times-Italic", fontSize=10, leading=12.5, alignment=0,
                         spaceBefore=7, spaceAfter=3),
    "h3": ParagraphStyle("h3", fontName="Times-Italic", fontSize=10, leading=12.5, leftIndent=10,
                         spaceBefore=4, spaceAfter=2),
    "p": ParagraphStyle("p", fontName="Times-Roman", fontSize=10, leading=12, alignment=4,
                        firstLineIndent=10, spaceAfter=2.5),
    "b": ParagraphStyle("b", fontName="Times-Roman", fontSize=10, leading=12, alignment=4,
                        leftIndent=16, bulletIndent=4, spaceAfter=1.5, bulletFontName="Times-Roman", bulletFontSize=10),
    "cell": ParagraphStyle("cell", fontName="Times-Roman", fontSize=8, leading=9.6),
    "cellb": ParagraphStyle("cellb", fontName="Times-Bold", fontSize=8, leading=9.6),
    "tcap": ParagraphStyle("tcap", fontName="Times-Roman", fontSize=8, leading=10, alignment=1, spaceAfter=3),
    "cap": ParagraphStyle("cap", fontName="Times-Roman", fontSize=8, leading=10, alignment=1,
                          spaceBefore=3, spaceAfter=8),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=7.8, leading=9.8, backColor=PALE,
                           borderPadding=5, leftIndent=5, rightIndent=5, spaceBefore=6, spaceAfter=10),
    "ref": ParagraphStyle("ref", fontName="Times-Roman", fontSize=8, leading=9.6, alignment=4,
                          leftIndent=18, bulletIndent=0, spaceAfter=1.5, bulletFontName="Times-Roman", bulletFontSize=8),
}


def footer(canv, doc):
    canv.saveState()
    canv.setFont("Times-Roman", 8)
    canv.drawCentredString(letter[0] / 2, 0.5 * inch, str(doc.page))
    canv.restoreState()


def roman(n: int) -> str:
    out = ""
    for v, s in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"), (100, "C"), (90, "XC"), (50, "L"),
                 (40, "XL"), (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= v:
            out, n = out + s, n - v
    return out


def smallcaps(t: str, big: float = 10, small: float = 8) -> str:
    """IEEE headings and table captions are set in small capitals."""
    out = []
    for word in t.split(" "):
        if not word:
            continue
        out.append(f'<font size="{big}">{word[0].upper()}</font><font size="{small}">{word[1:].upper()}</font>')
    return " ".join(out)


# --------------------------------------------------------------------------- #
# building blocks                                                              #
# Body text is collected in `col` and laid out in two balanced columns; tables, #
# figures and code listings span both columns, as wide floats do in IEEE.       #
# --------------------------------------------------------------------------- #
story: list = []
col: list = []
count = {"h1": 0, "h2": 0, "h3": 0, "table": 0, "fig": 0}
_caption = {"next": None}


def flush():
    """Emit the buffered body text as a two-column band."""
    if not col:
        return
    tail = []
    while col and getattr(col[-1], "_is_heading", False):     # never strand a heading above a float
        tail.insert(0, col.pop())
    if col:
        story.append(BalancedColumns(list(col), nCols=2, needed=60, innerPadding=GUTTER,
                                     leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
                                     spaceBefore=0, spaceAfter=6))
    if tail:
        story.append(CondPageBreak(110))  # a heading needs room for what follows it
    story.extend(tail)
    col.clear()


def _heading(par):
    par._is_heading = True
    par.keepWithNext = True
    col.append(par)


def h1(t):
    t = re.sub(r"^\d+\.\s*", "", t)
    count["h2"] = count["h3"] = 0
    if t.startswith("Appendix"):
        t = re.sub(r"^Appendix \w+\.\s*", "", t)
        _heading(Paragraph(smallcaps("Appendix") + "<br/>" + smallcaps(t), S["h1"]))
        return
    if t == "References":
        _heading(Paragraph(smallcaps(t), S["h1"]))
        return
    count["h1"] += 1
    _heading(Paragraph(f'{roman(count["h1"])}. ' + smallcaps(t), S["h1"]))


def h2(t):
    t = re.sub(r"^\d+\.\d+\s*", "", t)
    count["h2"] += 1
    count["h3"] = 0
    _heading(Paragraph(f'{chr(64 + count["h2"])}. {t}', S["h2"]))


def h3(t):
    count["h3"] += 1
    _heading(Paragraph(f'{count["h3"]}) {t}:', S["h3"]))


def p(t): col.append(Paragraph(t, S["p"]))


def bl(items):
    for i in items:
        col.append(Paragraph(i, S["b"], bulletText="\u2022"))


def steps(items):
    for n, i in enumerate(items, 1):
        col.append(Paragraph(i, S["b"], bulletText=f"{n})"))


def note(t, title="Note"):
    col.append(Paragraph(f"<i>{title}:</i> {t}", S["p"]))


def code(t):
    flush()
    story.append(Preformatted(t.strip("\n"), S["code"]))


def tc(caption: str):
    _caption["next"] = caption


def tbl(header, rows, widths=None):
    flush()
    count["table"] += 1
    n = len(header)
    widths = widths or [WIDTH / n] * n
    scale = WIDTH / sum(widths)
    widths = [w * scale for w in widths]
    data = [[Paragraph(str(c), S["cellb"]) for c in header]]
    data += [[Paragraph(str(c), S["cell"]) for c in r] for r in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("LINEABOVE", (0, 0), (-1, 0), 0.9, BLACK), ("LINEBELOW", (0, 0), (-1, 0), 0.5, BLACK),
                           ("LINEBELOW", (0, -1), (-1, -1), 0.9, BLACK),
                           ("LINEBELOW", (0, 1), (-1, -2), 0.2, colors.HexColor("#bbbbbb")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                           ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5)]))
    capt = _caption["next"] or ""
    _caption["next"] = None
    story.append(CondPageBreak(85))       # caption must not be stranded at a page bottom
    story.append(Spacer(1, 6))
    story.append(Paragraph(f'TABLE {roman(count["table"])}<br/>' + smallcaps(capt, 8, 6.5), S["tcap"]))
    story.extend([t, Spacer(1, 10)])


def figure(flowable, caption):
    flush()
    count["fig"] += 1
    flowable.hAlign = "CENTER"
    story.append(KeepTogether([Spacer(1, 4), flowable, Paragraph(f'Fig. {count["fig"]}.&nbsp;&nbsp;{caption}', S["cap"])]))


def fig(name, caption, width=6.2):
    """Wide plots span both columns; the rest are set one column wide, as in IEEE papers."""
    f = FIG / name
    if not f.exists():
        return
    caption = re.sub(r"^Figure \d+\.\s*", "", caption)
    iw, ih = ImageReader(str(f)).getSize()
    if iw / ih > 2.4:
        w = 6.6 * inch
        figure(Image(str(f), width=w, height=w * ih / iw), caption)
        return
    count["fig"] += 1
    w = (WIDTH - GUTTER) / 2 - 2
    img = Image(str(f), width=w, height=w * ih / iw)
    img.hAlign = "CENTER"
    box = Table([[img], [Paragraph(f'Fig. {count["fig"]}.&nbsp;&nbsp;{caption}', S["cap"])]], colWidths=[w])
    box.setStyle(TableStyle([("NOSPLIT", (0, 0), (-1, -1)), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                             ("LEFTPADDING", (0, 0), (-1, -1), 0), ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                             ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 0)]))
    col.append(box)                       # image and caption can never be separated


def f2(v, d=2): return f"{float(v):,.{d}f}"




def title_block(title: str, author_lines: list[str]) -> None:
    story.append(Paragraph(title, S["title"]))
    story.append(Spacer(1, 12))
    story.append(Paragraph(author_lines[0], S["author"]))
    for a in author_lines[1:]:
        story.append(Paragraph(a, S["affil"]))
    story.append(Spacer(1, 18))


def abstract(text: str, index_terms: str) -> None:
    col.append(Paragraph("<i>Abstract</i>\u2014" + text, S["abstract"]))
    col.append(Paragraph("<i>Index Terms</i>\u2014" + index_terms, S["abstract"]))


def references(items: list[str]) -> None:
    h1("References")
    for n, r in enumerate(items, 1):
        col.append(Paragraph(r, S["ref"], bulletText=f"[{n}]"))


def build(pdf_path, title: str, author: str) -> None:
    flush()
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, leftMargin=MARGIN_X - 6, rightMargin=MARGIN_X - 6,
                            topMargin=0.75 * inch, bottomMargin=0.9 * inch, title=title, author=author)   # frames add 6 pt padding
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print("written", pdf_path)
