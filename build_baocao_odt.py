"""Fill the university ODT report template while retaining its cover artwork."""

from __future__ import annotations

from copy import deepcopy
from html.parser import HTMLParser
from pathlib import Path
from zipfile import ZipFile

from lxml import etree
from reportlab.graphics.shapes import Drawing
from reportlab.platypus import PageBreak, Paragraph, Spacer, Table

from build_baocao_pdf import make_story


ROOT = Path(__file__).resolve().parent
SOURCE = Path(r"C:\Users\JUN\Downloads\CNTT.DAKLTN.01. Báo cáo đồ án tốt nghiệp.odt")
OUTPUT = ROOT / "output" / "docx" / "BaoCao_do_an_tot_nghiep_theo_mau.odt"
FLOW = ROOT / ".codex-docx-build" / "flow.png"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

NS = {
    "office": "urn:oasis:names:tc:opendocument:xmlns:office:1.0",
    "text": "urn:oasis:names:tc:opendocument:xmlns:text:1.0",
    "style": "urn:oasis:names:tc:opendocument:xmlns:style:1.0",
    "fo": "urn:oasis:names:tc:opendocument:xmlns:xsl-fo-compatible:1.0",
    "draw": "urn:oasis:names:tc:opendocument:xmlns:drawing:1.0",
    "svg": "urn:oasis:names:tc:opendocument:xmlns:svg-compatible:1.0",
    "xlink": "http://www.w3.org/1999/xlink",
    "table": "urn:oasis:names:tc:opendocument:xmlns:table:1.0",
    "manifest": "urn:oasis:names:tc:opendocument:xmlns:manifest:1.0",
}


def q(prefix: str, local: str) -> str:
    return f"{{{NS[prefix]}}}{local}"


class TextOnly(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def plain(value) -> str:
    if isinstance(value, Paragraph):
        parser = TextOnly()
        parser.feed(value.text)
        return "".join(parser.parts).strip()
    return str(value).strip()


with ZipFile(SOURCE) as archive:
    content = etree.fromstring(archive.read("content.xml"))
    manifest = etree.fromstring(archive.read("META-INF/manifest.xml"))
    original_entries = [(info, archive.read(info.filename)) for info in archive.infolist()]

body = content.find(".//office:body/office:text", NS)
auto_styles = content.find("office:automatic-styles", NS)
original = list(body)


def replace_visible_text(element, replacement: str) -> None:
    slots = []
    for node in element.iter():
        if node.text and node.text.strip():
            slots.append((node, "text"))
        if node.tail and node.tail.strip():
            slots.append((node, "tail"))
    if not slots:
        element.text = replacement
        return
    first_node, first_kind = slots[0]
    setattr(first_node, first_kind, replacement)
    for node, kind in slots[1:]:
        setattr(node, kind, "")


cover_fields = {
    15: "XÂY DỰNG HỆ THỐNG THU THẬP, PHÂN TÍCH DỮ LIỆU MẠNG XÃ HỘI VÀ GỢI Ý SẢN PHẨM AFFILIATE PHÙ HỢP CHO CONTENT CREATOR",
    20: "Chuyên ngành: Công nghệ dữ liệu",
    25: "HÀ THẾ QUÂN - 2374802010413",
    26: "",
    33: "TP. Hồ Chí Minh – năm 2026",
    51: "XÂY DỰNG HỆ THỐNG THU THẬP, PHÂN TÍCH DỮ LIỆU MẠNG XÃ HỘI VÀ GỢI Ý SẢN PHẨM AFFILIATE PHÙ HỢP CHO CONTENT CREATOR",
    56: "Chuyên ngành: Công nghệ dữ liệu",
    61: "HÀ THẾ QUÂN - 2374802010413",
    62: "",
    66: "ThS. Nguyễn Thái Anh",
    70: "TP. Hồ Chí Minh – năm 2026",
}
for index, value in cover_fields.items():
    replace_visible_text(original[index], value)

# The first 71 blocks contain both decorated cover pages, including their
# vector ornaments, positioned text boxes and embedded university logos.
for element in original[71:]:
    body.remove(element)


def add_style(name: str, *, size="13pt", bold=False, italic=False,
              align="justify", break_before=False, indent="0.25in", margin="0.08in"):
    style = etree.SubElement(auto_styles, q("style", "style"))
    style.set(q("style", "name"), name)
    style.set(q("style", "family"), "paragraph")
    paragraph = etree.SubElement(style, q("style", "paragraph-properties"))
    paragraph.set(q("fo", "text-align"), align)
    paragraph.set(q("fo", "line-height"), "150%")
    paragraph.set(q("fo", "margin-bottom"), margin)
    paragraph.set(q("fo", "text-indent"), indent)
    if break_before:
        paragraph.set(q("fo", "break-before"), "page")
    font = etree.SubElement(style, q("style", "text-properties"))
    font.set(q("style", "font-name"), "Times New Roman")
    font.set(q("style", "font-name-asian"), "Times New Roman")
    font.set(q("fo", "font-size"), size)
    font.set(q("style", "font-size-asian"), size)
    if bold:
        font.set(q("fo", "font-weight"), "bold")
    if italic:
        font.set(q("fo", "font-style"), "italic")


add_style("ReportBody", size="13pt")
add_style("ReportBodyNoIndent", size="13pt", indent="0in")
add_style("ReportHeading1Page", size="16pt", bold=True, align="left", break_before=True, indent="0in", margin="0.15in")
add_style("ReportHeading2", size="14pt", bold=True, align="left", indent="0in", margin="0.1in")
add_style("ReportBullet", size="13pt", indent="0in")
add_style("ReportCaption", size="11pt", italic=True, align="center", indent="0in")
add_style("ReportTable", size="10pt", indent="0in", margin="0.02in")
add_style("ReportTableHead", size="10pt", bold=True, indent="0in", margin="0.02in")
add_style("ReportImage", size="11pt", align="center", indent="0in")

cell_style = etree.SubElement(auto_styles, q("style", "style"))
cell_style.set(q("style", "name"), "ReportCell")
cell_style.set(q("style", "family"), "table-cell")
cell_props = etree.SubElement(cell_style, q("style", "table-cell-properties"))
cell_props.set(q("fo", "border"), "0.5pt solid #777777")
cell_props.set(q("fo", "padding"), "0.05in")


def add_paragraph(value: str, style: str, heading_level: int | None = None):
    tag = q("text", "h") if heading_level else q("text", "p")
    element = etree.SubElement(body, tag)
    element.set(q("text", "style-name"), style)
    if heading_level:
        element.set(q("text", "outline-level"), str(heading_level))
    element.text = value
    return element


def add_table(item):
    table = etree.SubElement(body, q("table", "table"))
    table.set(q("table", "name"), f"ReportTable{len(body)}")
    widths = item._colWidths
    total = sum(widths)
    for width in widths:
        column = etree.SubElement(table, q("table", "table-column"))
        column.set(q("table", "number-columns-repeated"), "1")
    for row_index, values in enumerate(item._cellvalues):
        row = etree.SubElement(table, q("table", "table-row"))
        for value in values:
            cell = etree.SubElement(row, q("table", "table-cell"))
            cell.set(q("table", "style-name"), "ReportCell")
            cell.set(q("office", "value-type"), "string")
            paragraph = etree.SubElement(cell, q("text", "p"))
            paragraph.set(q("text", "style-name"), "ReportTableHead" if row_index == 0 else "ReportTable")
            paragraph.text = plain(value)


def add_diagram():
    paragraph = add_paragraph("", "ReportImage")
    frame = etree.SubElement(paragraph, q("draw", "frame"))
    frame.set(q("draw", "name"), "Hình 3.1 - Luồng xử lý")
    frame.set(q("text", "anchor-type"), "as-char")
    frame.set(q("svg", "width"), "6.0in")
    frame.set(q("svg", "height"), "3.9in")
    img = etree.SubElement(frame, q("draw", "image"))
    img.set(q("xlink", "href"), "media/report-flow.png")
    img.set(q("xlink", "type"), "simple")
    img.set(q("xlink", "show"), "embed")
    img.set(q("xlink", "actuate"), "onLoad")


story = make_story()[18:]
for item in story:
    if isinstance(item, Paragraph):
        value = plain(item)
        if not value:
            continue
        kind = item.style.name
        if kind == "ReportHeading1":
            add_paragraph(value, "ReportHeading1Page", 1)
        elif kind == "ReportHeading2":
            add_paragraph(value, "ReportHeading2", 2)
        elif kind == "ReportCaption":
            add_paragraph(value, "ReportCaption")
        elif kind == "ReportBullet":
            add_paragraph(value, "ReportBullet")
        elif kind == "ReportBodyNoIndent":
            add_paragraph(value, "ReportBodyNoIndent")
        else:
            add_paragraph(value, "ReportBody")
    elif isinstance(item, Table):
        add_table(item)
    elif isinstance(item, Drawing):
        add_diagram()
    elif item.__class__.__name__ == "TableOfContents":
        for label in (
            "LỜI CẢM ƠN", "LỜI CAM ĐOAN", "TÓM TẮT",
            "CHƯƠNG 1: MỞ ĐẦU", "CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP",
            "CHƯƠNG 3: THỰC TRẠNG VÀ PHÂN TÍCH HỆ THỐNG",
            "CHƯƠNG 4: KẾT QUẢ ĐẠT ĐƯỢC", "CHƯƠNG 5: KẾT LUẬN VÀ ĐỀ XUẤT",
            "TÀI LIỆU THAM KHẢO",
        ):
            add_paragraph(label, "ReportBodyNoIndent")
    elif isinstance(item, (Spacer, PageBreak)):
        continue

entry = etree.SubElement(manifest, q("manifest", "file-entry"))
entry.set(q("manifest", "full-path"), "media/report-flow.png")
entry.set(q("manifest", "media-type"), "image/png")

content_bytes = etree.tostring(content, encoding="UTF-8", xml_declaration=True)
manifest_bytes = etree.tostring(manifest, encoding="UTF-8", xml_declaration=True)
with ZipFile(OUTPUT, "w") as output:
    for info, data in original_entries:
        if info.filename == "content.xml":
            data = content_bytes
        elif info.filename == "META-INF/manifest.xml":
            data = manifest_bytes
        output.writestr(info, data)
    output.write(FLOW, "media/report-flow.png")

print(OUTPUT)
