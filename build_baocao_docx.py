"""Populate the retained thesis DOCX with the completed progress report."""

from html.parser import HTMLParser
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.platypus import PageBreak, Paragraph, Spacer, Table
from reportlab.graphics.shapes import Drawing
from PIL import Image as PILImage

from build_baocao_pdf import make_story


TEMPLATE = Path(r"D:\Quan\DATN\CNTT.DAKLTN.1a. Đề cương đồ án tốt nghiệp - Copy.docx")
OUTPUT = Path(r"D:\Quan\AutomatedPipelineSystem\output\docx\CNTT.DAKLTN.1a. BaoCao do an tot nghiep.docx")
DIAGRAM = Path(r"D:\Quan\AutomatedPipelineSystem\.codex-docx-build\flow.png")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
DIAGRAM.parent.mkdir(parents=True, exist_ok=True)
rendered_page = DIAGRAM.parent / "report-page-11.png"
with PILImage.open(rendered_page) as page:
    # Crop the already authored diagram from the report PDF, keeping its caption in DOCX text.
    scale = page.width / 765
    page.crop(tuple(round(v * scale) for v in (105, 457, 670, 825))).save(DIAGRAM)


class StripTags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain(paragraph):
    parser = StripTags()
    parser.feed(paragraph.text)
    return "".join(parser.parts).strip()


def set_font(run, size=13, bold=False, italic=False):
    run.font.name = "Times New Roman"
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.rFonts
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.insert(0, fonts)
    for kind in ("ascii", "hAnsi", "eastAsia", "cs"):
        fonts.set(qn(f"w:{kind}"), "Times New Roman")


doc = Document(TEMPLATE)
body = doc._element.body
for child in list(body):
    if child.tag != qn("w:sectPr"):
        body.remove(child)

normal = doc.styles["Normal"]
normal.font.name = "Times New Roman"
normal.font.size = Pt(13)
normal.paragraph_format.line_spacing = 1.5
normal.paragraph_format.space_after = Pt(6)


def add_para(item):
    style = item.style.name
    text = plain(item)
    if not text:
        return
    p = doc.add_paragraph()
    p.style = "Normal"
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    font_size = 13
    bold = False
    italic = False
    if style == "ReportTitle":
        font_size = 18
        bold = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(12)
    elif style == "ReportSubtitle":
        font_size = 14
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif style == "ReportHeading1":
        font_size = 16
        bold = True
        p.style = "Heading 1"
        p.paragraph_format.space_before = Pt(12)
        p.paragraph_format.keep_with_next = True
    elif style == "ReportHeading2":
        font_size = 13
        bold = True
        p.style = "Heading 2"
        p.paragraph_format.space_before = Pt(10)
        p.paragraph_format.keep_with_next = True
    elif style == "ReportCaption":
        font_size = 11
        italic = True
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif style == "ReportBullet":
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.first_line_indent = Inches(-0.15)
    else:
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        if style == "ReportBody":
            p.paragraph_format.first_line_indent = Inches(0.25)
    run = p.add_run(text)
    set_font(run, font_size, bold, italic)


def add_table(item):
    data = item._cellvalues
    rows, cols = len(data), len(data[0])
    t = doc.add_table(rows=rows, cols=cols)
    t.autofit = False
    usable = doc.sections[0].page_width - doc.sections[0].left_margin - doc.sections[0].right_margin
    proposed = [w for w in item._colWidths]
    total = sum(proposed)
    for col, width in zip(t.columns, proposed):
        col.width = int(usable * width / total)
    for i, row in enumerate(data):
        for j, value in enumerate(row):
            cell = t.cell(i, j)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell.width = int(usable * proposed[j] / total)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(0)
            if i == 0 or (cols == 4 and j in (1, 2)):
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(plain(value) if isinstance(value, Paragraph) else str(value))
            set_font(run, 10.5, i == 0)
            if i == 0:
                tcpr = cell._tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:fill"), "EDEDED")
                tcpr.append(shd)
            tcpr = cell._tc.get_or_add_tcPr()
            borders = tcpr.first_child_found_in("w:tcBorders")
            if borders is None:
                borders = OxmlElement("w:tcBorders")
                tcpr.append(borders)
            for edge in ("top", "left", "bottom", "right"):
                element = OxmlElement(f"w:{edge}")
                element.set(qn("w:val"), "single")
                element.set(qn("w:sz"), "4")
                element.set(qn("w:color"), "888888")
                borders.append(element)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


story = make_story()
while isinstance(story[-1], PageBreak):
    story.pop()

for item in story:
    if isinstance(item, Paragraph):
        add_para(item)
    elif isinstance(item, Table):
        add_table(item)
    elif isinstance(item, Drawing):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture(str(DIAGRAM), width=Inches(6.1))
    elif isinstance(item, PageBreak):
        doc.add_page_break()
    elif isinstance(item, Spacer):
        if item.height >= 15:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(min(item.height, 36))
    else:
        # A compact static contents page keeps the supplied report usable immediately.
        if item.__class__.__name__ == "TableOfContents":
            contents = [
                ("LỜI CẢM ƠN", "2"), ("LỜI CAM ĐOAN", "3"),
                ("TÓM TẮT", "4"), ("CHƯƠNG 1: MỞ ĐẦU", "7"),
                ("CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP", "9"),
                ("CHƯƠNG 3: THỰC TRẠNG VÀ PHÂN TÍCH HỆ THỐNG", "11"),
                ("CHƯƠNG 4: KẾT QUẢ ĐẠT ĐƯỢC", "13"),
                ("CHƯƠNG 5: KẾT LUẬN VÀ ĐỀ XUẤT", "17"),
                ("TÀI LIỆU THAM KHẢO", "19"),
            ]
            for label, page in contents:
                p = doc.add_paragraph()
                p.paragraph_format.space_after = Pt(4)
                p.paragraph_format.line_spacing = 1.5
                tabs = p.paragraph_format.tab_stops
                tabs.add_tab_stop(Inches(6.3), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
                run = p.add_run(f"{label}\t{page}")
                set_font(run, 12)

settings = doc.settings._element
update = settings.find(qn("w:updateFields"))
if update is None:
    update = OxmlElement("w:updateFields")
    settings.append(update)
update.set(qn("w:val"), "true")
doc.core_properties.title = "Báo cáo tiến độ đồ án tốt nghiệp"
doc.save(OUTPUT)
print(OUTPUT)
