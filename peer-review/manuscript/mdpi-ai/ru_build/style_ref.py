import sys
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

d = Document(sys.argv[1])
def setfont(style, size, bold=None, italic=None, color=True):
    f = style.font
    f.name = "Times New Roman"; f.size = Pt(size)
    if bold is not None: f.bold = bold
    if italic is not None: f.italic = italic
    if color: f.color.rgb = RGBColor(0, 0, 0)
    rpr = style.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts"); rpr.append(fonts)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(a), "Times New Roman")
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if fonts.get(qn(a)) is not None: del fonts.attrib[qn(a)]
    lang = rpr.find(qn("w:lang"))
    if lang is None:
        lang = OxmlElement("w:lang"); rpr.append(lang)
    lang.set(qn("w:val"), "ru-RU"); lang.set(qn("w:eastAsia"), "ru-RU")

st = {x.name: x for x in d.styles}
for name in ("Normal", "Body Text", "First Paragraph", "Compact"):
    if name in st:
        setfont(st[name], 12)
        pf = st[name].paragraph_format
        pf.line_spacing = 1.15
        pf.space_before = Pt(0); pf.space_after = Pt(6)
for name in ("Body Text", "First Paragraph"):
    st[name].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    st[name].paragraph_format.first_line_indent = Cm(0)
setfont(st["Title"], 16, bold=True)
st["Title"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
st["Title"].paragraph_format.space_after = Pt(12)
for name, size in (("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 12)):
    setfont(st[name], size, bold=True, italic=False)
    pf = st[name].paragraph_format
    pf.space_before = Pt(14 if name == "Heading 1" else 10); pf.space_after = Pt(6); pf.keep_with_next = True
for name in ("Source Code", "Verbatim Char"):
    if name in st:
        pass
sec = d.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.0)
sec.top_margin = sec.bottom_margin = Cm(2.0)
d.save(sys.argv[2])
