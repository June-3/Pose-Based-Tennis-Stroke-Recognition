"""Convert ``report/report.html`` into an editable Word document, ``report/report.docx``.

    uv run --with python-docx --with beautifulsoup4 python scripts/build_report_docx.py

Keeps the paper layout of the HTML/PDF version: US Letter, 10 pt Times New
Roman, single-spaced, a one-column title block, two-column body, a full-width
Fig. 1, booktabs-style Table I, and back matter starting on a new page.  The
Word file is then the copy to edit; export it with File > Save as PDF.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_COLOR_INDEX
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HTML = PROJECT_ROOT / "report" / "report.html"
OUT = PROJECT_ROOT / "report" / "report.docx"

FONT = "Times New Roman"
BODY_PT = 10
COLUMN_GAP_TWIPS = 317  # 0.22 in, as in the HTML
TEXT_WIDTH_IN = 8.5 - 2 * 0.65
COLUMN_WIDTH_IN = (TEXT_WIDTH_IN - 0.22) / 2


# --------------------------------------------------------------------------- layout helpers

def set_columns(section, count):
    """Set the number of text columns of a section (Word ``w:cols``)."""
    sect_pr = section._sectPr
    for old in sect_pr.findall(qn("w:cols")):
        sect_pr.remove(old)
    cols = OxmlElement("w:cols")
    cols.set(qn("w:num"), str(count))
    cols.set(qn("w:space"), str(COLUMN_GAP_TWIPS))
    # Schema order: w:cols must precede these section properties.
    after = ("formProt", "vAlign", "noEndnote", "titlePg", "textDirection", "bidi", "rtlGutter", "docGrid",
             "printerSettings", "sectPrChange")
    following = next((child for child in sect_pr if child.tag in {qn(f"w:{name}") for name in after}), None)
    if following is not None:
        following.addprevious(cols)
    else:
        sect_pr.append(cols)


def set_margins(section):
    section.page_width, section.page_height = Inches(8.5), Inches(11)
    section.top_margin, section.bottom_margin = Inches(0.7), Inches(0.75)
    section.left_margin = section.right_margin = Inches(0.65)


def new_section(doc, columns, start=WD_SECTION.CONTINUOUS):
    section = doc.add_section(start)
    # add_section appends an empty paragraph that carries the previous section's
    # break; shrink it so a column change does not leave a blank line.
    holder = doc.paragraphs[-1]
    holder.paragraph_format.space_before = holder.paragraph_format.space_after = Pt(0)
    holder.paragraph_format.line_spacing = Pt(1)
    set_margins(section)
    set_columns(section, columns)
    return section


def paragraph(doc, *, align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=True, size=BODY_PT, before=0, after=3.5, keep_next=False):
    p = doc.add_paragraph()
    fmt = p.paragraph_format
    fmt.alignment = align
    fmt.first_line_indent = Inches(0.14) if indent else None
    fmt.space_before, fmt.space_after = Pt(before), Pt(after)
    fmt.line_spacing = 1.0
    fmt.keep_with_next = keep_next
    p._size = size  # remembered for inline runs
    return p


def add_text(p, text, *, bold=False, italic=False, code=False, sup=False, sub=False, small_caps=False,
             highlight=False, size=None):
    if not text:
        return
    run = p.add_run(text)
    run.bold, run.italic = bold or None, italic or None
    run.font.size = Pt(size or getattr(p, "_size", BODY_PT) - (1.5 if code else 0))
    run.font.name = "Consolas" if code else FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), run.font.name)
    run.font.superscript, run.font.subscript = sup or None, sub or None
    run.font.small_caps = small_caps or None
    if highlight:
        run.font.highlight_color = WD_COLOR_INDEX.YELLOW


def add_inline(p, node, style=None):
    """Append an HTML element's inline content (b, i, code, sup, sub, todo span) to ``p``."""
    style = dict(style or {})
    for child in node.children:
        if isinstance(child, NavigableString):
            add_text(p, re.sub(r"\s+", " ", str(child)), **style)
            continue
        if not isinstance(child, Tag):
            continue
        inner = dict(style)
        if child.name in ("b", "strong"):
            inner["bold"] = True
        elif child.name in ("i", "em"):
            inner["italic"] = True
        elif child.name == "code":
            inner["code"] = True
        elif child.name == "sup":
            inner["sup"] = True
        elif child.name == "sub":
            inner["sub"] = True
        elif child.name == "span" and "todo" in (child.get("class") or []):
            inner["highlight"] = True
        elif child.name == "br":
            p.add_run().add_break()
            continue
        add_inline(p, child, inner)


def trim(p):
    """Strip leading/trailing whitespace across the paragraph's runs."""
    runs = p.runs
    if runs:
        runs[0].text = runs[0].text.lstrip()
        runs[-1].text = runs[-1].text.rstrip()


def set_borders(cell, edges):
    """Give a table cell single-line borders; ``edges`` maps 'top'/'bottom' to eighths of a point."""
    tc_pr = cell._tc.get_or_add_tcPr()
    borders = OxmlElement("w:tcBorders")
    for edge in ("top", "bottom"):  # schema order: top before bottom
        if edge in edges:
            el = OxmlElement(f"w:{edge}")
            el.set(qn("w:val"), "single")
            el.set(qn("w:sz"), str(edges[edge]))
            el.set(qn("w:color"), "000000")
            borders.append(el)
    tc_pr.append(borders)


# --------------------------------------------------------------------------- block converters

def heading2(doc, text):
    p = paragraph(doc, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, before=7, after=3, keep_next=True)
    add_text(p, text, small_caps=True)


def heading3(doc, text):
    p = paragraph(doc, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, before=4, after=1, keep_next=True)
    add_text(p, text, italic=True)


def body_paragraph(doc, el, size=BODY_PT, bold=False, indent=None):
    no_indent = "noindent" in (el.get("class") or [])
    p = paragraph(doc, indent=(not no_indent) if indent is None else indent, size=size)
    add_inline(p, el, {"bold": True} if bold else None)
    trim(p)


def caption(doc, el):
    p = paragraph(doc, indent=False, size=8, after=6)
    add_inline(p, el)
    trim(p)


def figure(doc, el):
    img = el.find("img")
    wide = "wide" in (el.get("class") or [])
    if wide:
        new_section(doc, 1)
    p = paragraph(doc, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, before=4, after=2, keep_next=True)
    width = TEXT_WIDTH_IN if wide else COLUMN_WIDTH_IN
    scale = re.search(r"width:\s*(\d+)%", img.get("style", ""))
    if scale:
        width *= int(scale.group(1)) / 100
    p.add_run().add_picture(str(HTML.parent / img["src"]), width=Inches(width))
    cap = el.find("figcaption")
    if cap:
        caption(doc, cap)
    if wide:
        new_section(doc, 2)


def table_block(doc, wrap):
    tcap = wrap.find(class_="tcap")
    p = paragraph(doc, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, size=8, before=6, after=1, keep_next=True)
    add_text(p, tcap.get_text(" ", strip=True), small_caps=True)

    rows = wrap.find("table").find_all("tr")
    n_cols = len(rows[0].find_all(["th", "td"]))
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    for r, tr in enumerate(rows):
        cells = tr.find_all(["th", "td"])
        for c, src in enumerate(cells):
            cell = table.cell(r, c)
            cp = cell.paragraphs[0]
            cp.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            cp.paragraph_format.space_after = Pt(0)
            cp.paragraph_format.keep_with_next = True
            cp._size = 8
            add_inline(cp, src, {"bold": True} if src.name == "th" else None)
            trim(cp)
            edges = {}
            if r == 0:
                edges.update(top=8, bottom=4)
            if "sep" in (tr.get("class") or []):
                edges["top"] = 3
            if r == len(rows) - 1:
                edges["bottom"] = 8
            if edges:
                set_borders(cell, edges)
    note = wrap.find("figcaption")
    if note:
        caption(doc, note)


def references(doc, refs):
    for n, li in enumerate(refs.find_all("li"), start=1):
        p = paragraph(doc, align=WD_ALIGN_PARAGRAPH.LEFT, indent=False, size=8, after=2)
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.25)
        add_text(p, f"[{n}]\t")
        add_inline(p, li)
        trim(p)


def convert_children(doc, container):
    for el in container.children:
        if not isinstance(el, Tag):
            continue
        classes = el.get("class") or []
        if el.name == "h2":
            heading2(doc, el.get_text(" ", strip=True))
        elif el.name == "h3":
            heading3(doc, el.get_text(" ", strip=True))
        elif el.name == "p":
            body_paragraph(doc, el)
        elif el.name == "figure":
            figure(doc, el)
        elif "abstract" in classes:
            for p in el.find_all("p"):
                body_paragraph(doc, p, size=9, bold=True, indent=False)
        elif "tablewrap" in classes:
            table_block(doc, el)
        elif "refs" in classes:
            references(doc, el)
        elif "cols" in classes:
            convert_children(doc, el)


# --------------------------------------------------------------------------- main

def main():
    soup = BeautifulSoup(HTML.read_text(encoding="utf-8"), "html.parser")
    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name, normal.font.size = FONT, Pt(BODY_PT)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal.paragraph_format.space_after = Pt(0)
    doc.core_properties.title = soup.title.get_text(strip=True)
    doc.core_properties.author = soup.find(class_="authors").get_text(strip=True)

    first = doc.sections[0]
    set_margins(first)
    set_columns(first, 1)

    title = paragraph(doc, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=6)
    add_text(title, soup.h1.get_text(" ", strip=True), size=20)
    authors = paragraph(doc, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=2)
    add_text(authors, soup.find(class_="authors").get_text(" ", strip=True), size=10.5)
    affil = paragraph(doc, align=WD_ALIGN_PARAGRAPH.CENTER, indent=False, after=10)
    add_text(affil, soup.find(class_="affil").get_text(" ", strip=True), italic=True, size=9.5)

    new_section(doc, 2)
    convert_children(doc, soup.body.find("div", class_="cols", recursive=False))

    back = soup.find(class_="backmatter")
    new_section(doc, 2, start=WD_SECTION.NEW_PAGE)
    convert_children(doc, back)

    # Drop the empty paragraph python-docx starts every document with.
    first_p = doc.paragraphs[0]
    if not first_p.text and not first_p.runs:
        first_p._element.getparent().remove(first_p._element)

    zoom = doc.settings.element.find(qn("w:zoom"))
    if zoom is not None and zoom.get(qn("w:percent")) is None:
        zoom.set(qn("w:percent"), "100")
    doc.save(OUT)
    print("wrote", OUT.relative_to(PROJECT_ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
