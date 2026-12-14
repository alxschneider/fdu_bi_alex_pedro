"""Builds the Deliverable 2 implementation report (.docx) from report/content.py.

    python report/build_report.py

Text lives in content.py (TITLE block, BODY list, REFS list) so it can be edited without touching layout
code. Figures are read from results/, exactly as the notebooks saved them.
"""
import os
import re
import runpy

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
C = runpy.run_path(os.path.join(HERE, "content.py"))
OUT = os.path.join(HERE, C["OUTPUT_NAME"] + ".docx")
FONT = "Times New Roman"

d = docx.Document()
for s in d.sections:
    s.left_margin = s.right_margin = Inches(1)
    s.top_margin = s.bottom_margin = Inches(0.9)
d.styles["Normal"].font.name = FONT
d.styles["Normal"].font.size = Pt(11)


def add_runs(p, text, bold=False, italic=False, size=11):
    for i, chunk in enumerate(re.split(r"\*\*", text)):       # **bold** inline markup
        if not chunk:
            continue
        r = p.add_run(chunk)
        r.font.name = FONT
        r._element.get_or_add_rPr().get_or_add_rFonts().set(qn("w:eastAsia"), FONT)
        r.font.size = Pt(size)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
    return p


def para(text="", bold=False, italic=False, align="justify", size=11, after=4, before=0, keep_next=False,
         style=None):
    p = d.add_paragraph(style=style)
    add_runs(p, text, bold, italic, size)
    f = p.paragraph_format
    f.space_after, f.space_before, f.line_spacing, f.keep_with_next = Pt(after), Pt(before), 1.0, keep_next
    p.alignment = {"center": WD_ALIGN_PARAGRAPH.CENTER, "justify": WD_ALIGN_PARAGRAPH.JUSTIFY,
                   "left": WD_ALIGN_PARAGRAPH.LEFT}[align]
    return p


def shade(cell, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


counters = {"table": 0, "figure": 0}


def table(caption, header, rows, widths=None, size=9):
    counters["table"] += 1
    para(f"Table {counters['table']}. {caption}", bold=True, size=10, keep_next=True, after=2, before=2, align="left")
    t = d.add_table(rows=1 + len(rows), cols=len(header))
    t.style = d.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ri, row in enumerate([header] + rows):
        for ci, val in enumerate(row):
            cell = t.rows[ri].cells[ci]
            p = cell.paragraphs[0]
            add_runs(p, str(val), bold=(ri == 0), size=size)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            if ri == 0:
                shade(cell, "D9D9D9")
            if widths:
                cell.width = Inches(widths[ci])
    para("", after=2, size=4)


def figure(path, caption, width=6.0):
    counters["figure"] += 1
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(0)
    p.add_run().add_picture(os.path.join(ROOT, path), width=Inches(width))
    para(f"Figure {counters['figure']}. {caption}", italic=True, align="center", size=9.5, after=6)


def figure2(left, right, caption, width=3.2):
    """Two images side by side under one caption."""
    counters["figure"] += 1
    p = d.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(0)
    for path in (left, right):
        p.add_run().add_picture(os.path.join(ROOT, path), width=Inches(width))
    para(f"Figure {counters['figure']}. {caption}", italic=True, align="center", size=9.5, after=6)


# ---- title block ----------------------------------------------------------------
for text, size, bold in C["TITLE"]:
    para(text, bold=bold, size=size, align="center", after=2)
para("", after=2, size=4)

# ---- body -----------------------------------------------------------------------
for item in C["BODY"]:
    kind = item[0]
    if kind == "h1":
        para(item[1], bold=True, size=12.5, keep_next=True, after=3, before=8, align="left")
    elif kind == "h2":
        para(item[1], bold=True, size=11, keep_next=True, after=2, before=4, align="left")
    elif kind == "p":
        para(item[1])
    elif kind == "b":
        para(item[1], after=2, style="List Bullet")
    elif kind == "table":
        table(*item[1:])
    elif kind == "figure":
        figure(*item[1:])
    elif kind == "figure2":
        figure2(*item[1:])
    elif kind == "pagebreak":
        d.add_paragraph().add_run().add_break(docx.enum.text.WD_BREAK.PAGE)
    else:
        raise ValueError(f"unknown block {kind}")

# ---- references -------------------------------------------------------------------
para("References", bold=True, size=12.5, keep_next=True, after=3, before=8, align="left")
for i, ref in enumerate(C["REFS"], 1):
    para(f"[{i}] {ref}", size=9.5, after=2, align="left")

d.save(OUT)
print("written", OUT)
