"""Small python-docx helpers used by 08_build_report.py."""
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as AL
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

FONT = "Times New Roman"
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Cm(2.5)
sec.different_first_page_header_footer = True
for name, size, before, after in (("Normal", 11.5, 0, 7), ("Heading 1", 16, 18, 8), ("Heading 2", 13, 12, 5),
                                  ("List Bullet", 11.5, 0, 3), ("List Number", 11.5, 0, 3), ("Caption", 10, 3, 12)):
    s = doc.styles[name]; s.font.name = FONT; s.font.size = Pt(size)
    rf = s.element.get_or_add_rPr().get_or_add_rFonts()
    for a in list(rf.attrib):
        if "Theme" in a or "theme" in a:
            del rf.attrib[a]
    for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
        rf.set(qn(a), FONT)
    s.font.color.rgb = RGBColor(0, 0, 0)
    s.paragraph_format.space_before, s.paragraph_format.space_after = Pt(before), Pt(after)
    if name.startswith("Heading"):
        s.font.bold = True; s.paragraph_format.keep_with_next = True
doc.styles["Normal"].paragraph_format.line_spacing = 1.15
doc.styles["Caption"].font.italic = True; doc.styles["Caption"].font.bold = False
_n = {"Table": 0, "Figure": 0}


def h1(t): doc.add_heading(t, 1)
def h2(t): doc.add_heading(t, 2)


def rich(p, t):
    for i, x in enumerate(t.split("**")):
        p.add_run(x).bold = bool(i % 2)
    return p


def para(t, align=AL.JUSTIFY):
    p = rich(doc.add_paragraph(), t); p.alignment = align; return p


def bullets(items, style="List Bullet"):
    for t in items:
        rich(doc.add_paragraph(style=style), t)


def caption(kind, t):
    _n[kind] += 1
    p = doc.add_paragraph(f"{kind} {_n[kind]}. {t}", style="Caption"); p.alignment = AL.CENTER; return p


def figure(path, t, width=15):
    p = doc.add_paragraph(); p.alignment = AL.CENTER; p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width)); caption("Figure", t)


def table(head, rows, widths, t, left=1, size=9.5):
    caption("Table", t).paragraph_format.keep_with_next = True
    doc.paragraphs[-1].paragraph_format.space_after = Pt(4)
    tb = doc.add_table(rows=1, cols=len(head)); tb.style = "Table Grid"; tb.alignment = WD_TABLE_ALIGNMENT.CENTER
    tb.autofit = False
    for r in rows:
        tb.add_row()
    for i, r in enumerate([head] + list(rows)):
        pr = tb.rows[i]._tr.get_or_add_trPr(); pr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            pr.append(OxmlElement("w:tblHeader"))
        for j, v in enumerate(r):
            c = tb.rows[i].cells[j]; c.width = Cm(widths[j]); p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1); p.paragraph_format.line_spacing = 1
            p.paragraph_format.keep_with_next = i < len(rows)
            p.alignment = AL.LEFT if j < left else AL.CENTER
            rich(p, str(v))
            for run in p.runs:
                run.font.size = Pt(size)
                if i == 0:
                    run.bold = True
            if i == 0:
                sh = OxmlElement("w:shd")
                for k, x in (("val", "clear"), ("color", "auto"), ("fill", "DCE9F9")):
                    sh.set(qn(f"w:{k}"), x)
                c._tc.get_or_add_tcPr().append(sh)
    for j, w in enumerate(widths):
        tb.columns[j].width = Cm(w)
    g = doc.add_paragraph(); g.paragraph_format.space_after = Pt(4)


def field(p, code):
    for typ, txt in (("begin", None), (None, code), ("separate", None), ("end", None)):
        r = p.add_run()
        if typ:
            e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), typ)
        else:
            e = OxmlElement("w:instrText"); e.set(qn("xml:space"), "preserve"); e.text = txt
        r._r.append(e)
