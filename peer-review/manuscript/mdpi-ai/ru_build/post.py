import sys, re
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

d = Document(sys.argv[1])

def border(el, edges, sz=8):
    b = el.find(qn("w:tblBorders")) if el.tag.endswith("tblPr") else el.find(qn("w:tcBorders"))
    tagname = "w:tblBorders" if el.tag.endswith("tblPr") else "w:tcBorders"
    if b is None:
        b = OxmlElement(tagname); el.append(b)
    for e in edges:
        x = b.find(qn("w:" + e))
        if x is None:
            x = OxmlElement("w:" + e); b.append(x)
        x.set(qn("w:val"), "single"); x.set(qn("w:sz"), str(sz)); x.set(qn("w:space"), "0"); x.set(qn("w:color"), "000000")

for t in d.tables:
    tblPr = t._tbl.tblPr
    border(tblPr, ("top", "bottom"), 8)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    w = tblPr.find(qn("w:tblW"))
    if w is None:
        w = OxmlElement("w:tblW"); tblPr.append(w)
    w.set(qn("w:type"), "pct"); w.set(qn("w:w"), "5000")
    for i, row in enumerate(t.rows):
        for c in row.cells:
            if i == 0:
                border(c._tc.get_or_add_tcPr(), ("bottom",), 6)
            for p in c.paragraphs:
                p.paragraph_format.space_after = Pt(1); p.paragraph_format.space_before = Pt(1)
                p.paragraph_format.line_spacing = 1.0
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT
                for r in p.runs:
                    r.font.size = Pt(10)
                    if i == 0: r.font.bold = True

for p in d.paragraphs:
    txt = p.text.strip()
    if re.match(r"^(Таблица \d+\.|Рисунок \d+\.)", txt):
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for r in p.runs: r.font.size = Pt(10.5)
        if txt.startswith("Таблица"):
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.space_before = Pt(8)
    if p._p.xpath(".//w:drawing"):
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.first_line_indent = Cm(0)
d.save(sys.argv[2])

# ---- schema-order fixes on the saved package
import zipfile, shutil, os, tempfile
from lxml import etree
W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
def q(t): return "{%s}%s" % (W, t)
TBLPR = ["tblStyle","tblpPr","tblOverlap","bidiVisual","tblStyleRowBandSize","tblStyleColBandSize","tblW","jc","tblCellSpacing","tblInd","tblBorders","shd","tblLayout","tblCellMar","tblLook","tblCaption","tblDescription"]
TCPR = ["cnfStyle","tcW","gridSpan","hMerge","vMerge","tcBorders","shd","noWrap","tcMar","textDirection","tcFitText","vAlign","hideMark"]
def reorder(el, order):
    kids = list(el)
    key = {q(n): i for i, n in enumerate(order)}
    kids.sort(key=lambda k: key.get(k.tag, len(order)))
    for k in kids: el.remove(k)
    for k in kids: el.append(k)

path = sys.argv[2]
tmp = path + ".tmp"
with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        if item.filename.endswith("/"):
            continue
        data = zin.read(item.filename)
        if item.filename == "word/document.xml":
            root = etree.fromstring(data)
            for el in root.iter(q("tblPr")): reorder(el, TBLPR)
            for el in root.iter(q("tcPr")): reorder(el, TCPR)
            for el in root.iter(q("pgMar")):
                for a, v in (("header", "708"), ("footer", "708"), ("gutter", "0")):
                    if el.get(q(a)) is None: el.set(q(a), v)
            data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
        elif item.filename == "word/styles.xml":
            root = etree.fromstring(data)
            for el in root.iter(q("rPr")):
                el.text = None
                for k in el: k.tail = None
            data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
        zout.writestr(item, data)
os.replace(tmp, path)

# ---- second pass: generic schema ordering (pandoc quirks)
M = "http://schemas.openxmlformats.org/officeDocument/2006/math"
def mq(t): return "{%s}%s" % (M, t)
PPR = "pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr suppressLineNumbers pBdr shd tabs suppressAutoHyphens kinsoku wordWrap overflowPunct topLinePunct autoSpaceDE autoSpaceDN bidi adjustRightInd snapToGrid spacing ind contextualSpacing mirrorIndents suppressOverlap jc textDirection textAlignment textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange".split()
RPR = "rStyle rFonts b bCs i iCs caps smallCaps strike dstrike outline shadow emboss imprint noProof snapToGrid vanish webHidden color spacing w kern position sz szCs highlight u effect bdr shd fitText vertAlign rtl cs em lang eastAsianLayout specVanish oMath".split()
STYLE = "name aliases basedOn next link autoRedefine hidden uiPriority semiHidden unhideWhenUsed qFormat locked personal personalCompose personalReply rsid pPr rPr tblPr trPr tcPr tblStylePr".split()
def reorder_ns(el, order, f):
    kids = list(el); key = {f(n): i for i, n in enumerate(order)}
    kids.sort(key=lambda k: key.get(k.tag, len(order)))
    for k in kids: el.remove(k)
    for k in kids: el.append(k)
def fix_w(root):
    for el in root.iter(q("pPr")): reorder_ns(el, PPR, q)
    for el in root.iter(q("rPr")): reorder_ns(el, RPR, q)
    for el in root.iter(q("style")): reorder_ns(el, STYLE, q)
    for el in root.iter(q("tblPr")): reorder_ns(el, TBLPR, q)
    for el in root.iter(q("tcPr")): reorder_ns(el, TCPR, q)
def fix_m(root):
    for el in root.iter(mq("dPr")): reorder_ns(el, "begChr sepChr endChr grow shp ctrlPr".split(), mq)
    for el in root.iter(mq("mcPr")): reorder_ns(el, "count mcJc".split(), mq)
    for el in root.iter(mq("rPr")):
        if el.find(mq("nor")) is not None:
            for t in ("scr", "sty"):
                x = el.find(mq(t))
                if x is not None: el.remove(x)
        reorder_ns(el, "lit nor scr sty brk aln".split(), mq)

tmp = path + ".tmp"
with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
    for item in zin.infolist():
        data = zin.read(item.filename)
        name = item.filename
        if name in ("word/document.xml", "word/styles.xml", "word/numbering.xml", "word/settings.xml"):
            root = etree.fromstring(data)
            fix_w(root)
            if name == "word/document.xml": fix_m(root)
            if name == "word/numbering.xml":
                for el in root.iter(q("nsid")):
                    v = el.get(q("val")); el.set(q("val"), v.zfill(8).upper())
            if name == "word/settings.xml":
                SETTINGS = ("writeProtection view zoom removePersonalInformation removeDateAndTime doNotDisplayPageBoundaries "
                            "displayBackgroundShape printPostScriptOverText printFractionalCharacterWidth printFormsData "
                            "embedTrueTypeFonts embedSystemFonts saveSubsetFonts saveFormsData mirrorMargins alignBordersAndEdges "
                            "bordersDoNotSurroundHeader bordersDoNotSurroundFooter gutterAtTop hideSpellingErrors hideGrammaticalErrors "
                            "activeWritingStyle proofState formsDesign attachedTemplate linkStyles stylePaneFormatFilter "
                            "stylePaneSortMethod documentType mailMerge revisionView trackRevisions doNotTrackMoves doNotTrackFormatting "
                            "documentProtection autoFormatOverride styleLockTheme styleLockQFSet defaultTabStop autoHyphenation "
                            "consecutiveHyphenLimit hyphenationZone doNotHyphenateCaps showEnvelope summaryLength clickAndTypeStyle "
                            "defaultTableStyle evenAndOddHeaders bookFoldRevPrinting bookFoldPrinting bookFoldPrintingSheets "
                            "drawingGridHorizontalSpacing drawingGridVerticalSpacing displayHorizontalDrawingGridEvery "
                            "displayVerticalDrawingGridEvery doNotUseMarginsForDrawingGridOrigin drawingGridHorizontalOrigin "
                            "drawingGridVerticalOrigin doNotShadeFormData noPunctuationKerning characterSpacingControl printTwoOnOne "
                            "strictFirstAndLastChars noLineBreaksAfter noLineBreaksBefore savePreviewPicture doNotValidateAgainstSchema "
                            "saveInvalidXml ignoreMixedContent alwaysShowPlaceholderText doNotDemarcateInvalidXml saveXmlDataOnly "
                            "useXSLTWhenSaving saveThroughXslt showXMLTags alwaysMergeEmptyNamespace updateFields hdrShapeDefaults "
                            "footnotePr endnotePr compat docVars rsids mathPr attachedSchema themeFontLang clrSchemeMapping "
                            "doNotIncludeSubdocsInStats doNotAutoCompressPictures forceUpgrade captions readModeInkLockDown smartTagType "
                            "schemaLibrary shapeDefaults doNotEmbedSmartTags decimalSymbol listSeparator").split()
                reorder_ns(root, SETTINGS, lambda n: mq(n) if n == "mathPr" else q(n))
            data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
        zout.writestr(item, data)
os.replace(tmp, path)
