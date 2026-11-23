from __future__ import annotations

import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.graphics.shapes import Drawing, Line, Rect, String


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output" / "pdf" / "BaoCao.pdf"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

FONT_DIR = Path(r"C:\Windows\Fonts")
pdfmetrics.registerFont(TTFont("TimesNewRoman", str(FONT_DIR / "times.ttf")))
pdfmetrics.registerFont(TTFont("TimesNewRoman-Bold", str(FONT_DIR / "timesbd.ttf")))
pdfmetrics.registerFont(TTFont("TimesNewRoman-Italic", str(FONT_DIR / "timesi.ttf")))
pdfmetrics.registerFont(TTFont("TimesNewRoman-BoldItalic", str(FONT_DIR / "timesbi.ttf")))
pdfmetrics.registerFontFamily(
    "TimesNewRoman",
    normal="TimesNewRoman",
    bold="TimesNewRoman-Bold",
    italic="TimesNewRoman-Italic",
    boldItalic="TimesNewRoman-BoldItalic",
)

PAGE_W, PAGE_H = letter
LEFT = 0.95 * inch
RIGHT = 0.78 * inch
TOP = 0.78 * inch
BOTTOM = 0.72 * inch


class ReportDocTemplate(BaseDocTemplate):
    def __init__(self, filename: str, **kwargs):
        super().__init__(filename, **kwargs)
        frame = Frame(LEFT, BOTTOM, PAGE_W - LEFT - RIGHT, PAGE_H - TOP - BOTTOM, id="normal")
        self.addPageTemplates([PageTemplate(id="body", frames=[frame], onPage=draw_page)])

    def afterFlowable(self, flowable: Flowable) -> None:
        if isinstance(flowable, Paragraph):
            style_name = flowable.style.name
            if style_name in {"ReportHeading1", "ReportHeading2"}:
                level = 0 if style_name == "ReportHeading1" else 1
                text = flowable.getPlainText()
                key = f"h{self.page}_{len(text)}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(text, key, level=level, closed=False)
                self.notify("TOCEntry", (level, text, self.page, key))


def draw_page(canvas, doc):
    canvas.saveState()
    canvas.setFont("TimesNewRoman", 10)
    canvas.drawCentredString(PAGE_W / 2, 0.38 * inch, str(doc.page))
    canvas.restoreState()


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="ReportBody", fontName="TimesNewRoman", fontSize=13, leading=19.5,
    alignment=TA_JUSTIFY, firstLineIndent=24, spaceAfter=8,
))
styles.add(ParagraphStyle(
    name="ReportBodyNoIndent", parent=styles["ReportBody"], firstLineIndent=0,
))
styles.add(ParagraphStyle(
    name="ReportHeading1", fontName="TimesNewRoman-Bold", fontSize=16, leading=21,
    alignment=TA_LEFT, spaceBefore=16, spaceAfter=12, keepWithNext=True,
))
styles.add(ParagraphStyle(
    name="ReportHeading2", fontName="TimesNewRoman-Bold", fontSize=14, leading=19,
    alignment=TA_LEFT, spaceBefore=12, spaceAfter=8, keepWithNext=True,
))
styles.add(ParagraphStyle(
    name="ReportTitle", fontName="TimesNewRoman-Bold", fontSize=20, leading=27,
    alignment=TA_CENTER, spaceAfter=18,
))
styles.add(ParagraphStyle(
    name="ReportSubtitle", fontName="TimesNewRoman", fontSize=14, leading=20,
    alignment=TA_CENTER, spaceAfter=10,
))
styles.add(ParagraphStyle(
    name="ReportCaption", fontName="TimesNewRoman-Italic", fontSize=11, leading=15,
    alignment=TA_CENTER, spaceBefore=5, spaceAfter=12,
))
styles.add(ParagraphStyle(
    name="ReportBullet", fontName="TimesNewRoman", fontSize=13, leading=19.5,
    leftIndent=24, firstLineIndent=-14, alignment=TA_JUSTIFY, spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="Small", fontName="TimesNewRoman", fontSize=10.5, leading=14,
    alignment=TA_LEFT,
))
styles.add(ParagraphStyle(
    name="TableText", fontName="TimesNewRoman", fontSize=11, leading=14,
    alignment=TA_LEFT,
))
styles.add(ParagraphStyle(
    name="TableTextCenter", fontName="TimesNewRoman", fontSize=11, leading=14,
    alignment=TA_CENTER,
))


def P(text: str, style: str = "ReportBody") -> Paragraph:
    return Paragraph(text, styles[style])


def bullet(text: str) -> Paragraph:
    return Paragraph(f"• {text}", styles["ReportBullet"])


def heading(text: str, level: int = 1) -> Paragraph:
    return Paragraph(text, styles["ReportHeading1" if level == 1 else "ReportHeading2"])


def table(data, widths, header=True):
    converted = []
    for r, row in enumerate(data):
        converted.append([
            Paragraph(str(cell), styles["TableTextCenter" if r == 0 or (header and len(row) <= 5) else "TableText"])
            for cell in row
        ])
    t = Table(converted, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    commands = [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#777777")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    if header:
        commands += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EDEDED")), ("FONTNAME", (0, 0), (-1, 0), "TimesNewRoman-Bold")]
    t.setStyle(TableStyle(commands))
    return t


def flow_diagram() -> Drawing:
    d = Drawing(470, 350)
    navy = colors.HexColor("#1F2937")
    red = colors.HexColor("#D62828")
    orange = colors.HexColor("#EE6C2D")
    light = colors.HexColor("#FFF5F1")
    line = colors.HexColor("#777777")

    def node(x, y, w, h, title, subtitle, fill, stroke):
        d.add(Rect(x, y, w, h, rx=7, ry=7, fillColor=fill, strokeColor=stroke, strokeWidth=1.2))
        d.add(String(x + w / 2, y + h - 20, title, fontName="TimesNewRoman-Bold", fontSize=10, fillColor=navy, textAnchor="middle"))
        d.add(String(x + w / 2, y + 18, subtitle, fontName="TimesNewRoman", fontSize=8.5, fillColor=navy, textAnchor="middle"))

    def arrow(x1, y1, x2, y2, color=line):
        d.add(Line(x1, y1, x2, y2, strokeColor=color, strokeWidth=1.3))
        d.add(Line(x2, y2, x2 - 5, y2 + 3, strokeColor=color, strokeWidth=1.3))
        d.add(Line(x2, y2, x2 - 5, y2 - 3, strokeColor=color, strokeWidth=1.3))

    node(12, 270, 132, 52, "YouTube API", "metadata + comments", light, red)
    node(169, 270, 132, 52, "PostgreSQL", "videos, Shorts, comments", light, orange)
    node(326, 270, 132, 52, "VN filter", "country + language", light, red)
    arrow(144, 296, 169, 296, red)
    arrow(301, 296, 326, 296, orange)

    node(12, 180, 132, 52, "PhoBERT fine-tune", "POS / NEG / NEU", light, red)
    node(169, 180, 132, 52, "Câu khó", "confidence thấp", light, orange)
    node(326, 180, 132, 52, "Qwen3-1.7B", "LoRA context", light, red)
    arrow(78, 270, 78, 232, red)
    arrow(144, 206, 169, 206, orange)
    arrow(301, 206, 326, 206, red)

    node(12, 90, 132, 52, "Qwen3-4B", "review đang xây", light, red)
    node(169, 90, 132, 52, "Intent score", "POS / NEU / NEG", light, orange)
    node(326, 90, 132, 52, "Affiliate", "catalog + link", light, red)
    arrow(392, 180, 392, 142, red)
    arrow(144, 116, 169, 116, orange)
    arrow(301, 116, 326, 116, red)
    d.add(String(235, 42, "RAG / Vector DB / Dashboard: phần dự kiến tích hợp", fontName="TimesNewRoman-Italic", fontSize=9, fillColor=navy, textAnchor="middle"))
    return d


def make_story():
    story = []
    # Cover
    story += [Spacer(1, 0.9 * inch), P("TRƯỜNG ĐẠI HỌC VĂN LANG", "ReportTitle"), P("TRƯỜNG CÔNG NGHỆ VĂN LANG", "ReportSubtitle"), P("KHOA CÔNG NGHỆ THÔNG TIN", "ReportSubtitle"), Spacer(1, 0.55 * inch)]
    story += [P("BÁO CÁO TIẾN ĐỘ ĐỒ ÁN TỐT NGHIỆP", "ReportTitle"), Spacer(1, 0.15 * inch)]
    story += [P("XÂY DỰNG HỆ THỐNG THU THẬP, PHÂN TÍCH DỮ LIỆU MẠNG XÃ HỘI VÀ GỢI Ý AFFILIATE PHÙ HỢP CHO CONTENT CREATOR", "ReportTitle")]
    story += [Spacer(1, 0.7 * inch), P("Ngành: Công nghệ thông tin", "ReportSubtitle"), P("Chuyên ngành: Công nghệ Dữ liệu", "ReportSubtitle"), Spacer(1, 0.25 * inch), P("Sinh viên thực hiện: Hà Thế Quân", "ReportSubtitle"), P("MSSV: 2374802010413", "ReportSubtitle"), P("Giảng viên hướng dẫn: ThS. Nguyễn Thái Anh", "ReportSubtitle"), Spacer(1, 0.55 * inch), P("TP. Hồ Chí Minh, năm 2026", "ReportSubtitle"), PageBreak()]

    # Acknowledgement and declaration
    story += [heading("LỜI CẢM ƠN"), P("Em xin chân thành cảm ơn Ban Giám hiệu Trường Đại học Văn Lang, Trường Công nghệ Văn Lang và quý thầy cô Khoa Công nghệ Thông tin đã tạo điều kiện học tập và nghiên cứu trong suốt thời gian qua. Đặc biệt, em xin cảm ơn ThS. Nguyễn Thái Anh đã hướng dẫn, góp ý và định hướng chuyên môn cho đề tài."), P("Em cũng xin cảm ơn gia đình và bạn bè đã động viên, hỗ trợ trong quá trình xây dựng hệ thống. Báo cáo này phản ánh tiến độ thực tế của đồ án tại thời điểm hiện tại, trong đó có những hạng mục đã hoàn thành và những hạng mục vẫn đang được phát triển."), P("Em xin chân thành cảm ơn!"), Spacer(1, 0.25 * inch), P("Tp. Hồ Chí Minh, ngày tháng năm 2026", "ReportBodyNoIndent"), P("TÁC GIẢ", "ReportBodyNoIndent"), PageBreak()]
    story += [heading("LỜI CAM ĐOAN"), P("Tôi cam đoan nội dung báo cáo này mô tả trung thực các phần việc đã thực hiện trong đồ án, các số liệu đánh giá được lấy từ output và báo cáo của project tại thời điểm lập báo cáo. Những phần chưa triển khai hoàn chỉnh, như RAG/Vector DB, hệ gợi ý Affiliate và đánh giá độc lập Qwen3-4B, được ghi rõ là kế hoạch hoặc hạng mục đang xây dựng, không trình bày như kết quả đã hoàn thành."), P("Các tài liệu, mô hình và tập dữ liệu bên ngoài được sử dụng cho mục đích nghiên cứu đều cần được ghi nhận trong phần tài liệu tham khảo và tuân thủ điều kiện sử dụng tương ứng."), Spacer(1, 0.25 * inch), P("Tp. Hồ Chí Minh, ngày tháng năm 2026", "ReportBodyNoIndent"), P("TÁC GIẢ", "ReportBodyNoIndent"), PageBreak()]

    # Summary
    story += [heading("TÓM TẮT"), P("Đồ án xây dựng một hệ thống thu thập và phân tích bình luận YouTube nhằm hỗ trợ Content Creator hiểu phản hồi của người xem và định hướng phát triển nội dung, sản phẩm Affiliate. Ở giai đoạn hiện tại, hệ thống đã triển khai được luồng lấy metadata channel, video, Shorts và bình luận bằng YouTube Data API v3; lưu trữ dữ liệu trong PostgreSQL; bổ sung thông tin quốc gia của channel từ snippet.country; lọc channel Việt Nam; và crawl bình luận của cả video dài lẫn Shorts."), P("Đối với xử lý ngôn ngữ, hệ thống sử dụng bộ lọc ứng viên tiếng Việt, PhoBERT fine-tune để phân loại POS, NEG, NEU, sau đó chọn các câu khó để chuyển sang Qwen3-1.7B kết hợp LoRA. Luồng Qwen3-4B review đã có module đánh giá độc lập và cơ chế review có điều kiện, nhưng chưa hoàn tất full evaluation và chưa có accuracy chính thức cho tầng này. Các logic sarcasm, mixed sentiment và aspect sentiment đã được nối vào pipeline ở mức hiện tại, trong khi RAG/Vector DB và recommendation Affiliate vẫn là phần dự kiến tích hợp."), P("Trên test split UIT-VSFC, PhoBERT fine-tune đạt accuracy 93,84% và macro-F1 82,67%; Qwen3-1.7B + LoRA đạt accuracy 89,58% và macro-F1 62,47%. Các số liệu này đánh giá từng mô hình trên dữ liệu có ground truth, không phải accuracy của toàn bộ bình luận YouTube production. Kết quả hiện tại tạo nền tảng cho bước tiếp theo là xây dựng purchase intent detection riêng biệt, sử dụng purchase_intent_score để phân biệt khách hàng có ý định mua, đang phân vân và không có ý định mua, trước khi gợi ý sản phẩm và affiliate link."), P("Từ khóa: YouTube Data API, PostgreSQL, PhoBERT, Qwen3, LoRA, sentiment analysis, purchase intent, Affiliate Marketing."), PageBreak()]

    # TOC
    toc = TableOfContents()
    toc.levelStyles = [
        ParagraphStyle(
            name="TOCLevel1", fontName="TimesNewRoman", fontSize=11.5,
            leading=17, leftIndent=18, firstLineIndent=0, spaceAfter=3,
        ),
        ParagraphStyle(
            name="TOCLevel2", fontName="TimesNewRoman", fontSize=10.5,
            leading=15, leftIndent=40, firstLineIndent=0, spaceAfter=2,
        ),
    ]
    story += [heading("MỤC LỤC"), toc, PageBreak()]

    # Chapter 1
    story += [heading("CHƯƠNG 1: MỞ ĐẦU"), heading("1.1 Lý do chọn đề tài và tính cấp thiết", 2), P("Creator Economy tạo ra lượng dữ liệu lớn từ video, lượt tương tác và bình luận. Tuy nhiên, việc lựa chọn sản phẩm Affiliate thường vẫn dựa vào lượt xem, lượt thích hoặc kinh nghiệm cá nhân. Bình luận của người xem chứa nhiều tín hiệu thực tế hơn, chẳng hạn câu hỏi về giá, nơi mua, kích thước, chất lượng, cách sử dụng hoặc phản hồi sau khi trải nghiệm sản phẩm."), P("Bài toán khó nằm ở chất lượng ngôn ngữ mạng xã hội. Bình luận có thể không dấu, viết tắt, teencode, trộn nhiều ngôn ngữ, dùng emoji, có cấu trúc vừa khen vừa chê hoặc sử dụng mỉa mai. Vì vậy, một mô hình sentiment đơn lẻ dễ đưa ra nhãn không phù hợp ngữ cảnh. Đồ án lựa chọn hướng kết hợp pipeline dữ liệu với nhiều tầng NLP để tạo ra dữ liệu phân tích có thể sử dụng cho bước gợi ý sản phẩm."), heading("1.2 Mục tiêu của đề tài", 2), P("Mục tiêu tổng quát là xây dựng pipeline tự động thu thập, lưu trữ và phân tích dữ liệu YouTube, tập trung vào bình luận tiếng Việt, từ đó tạo nền tảng cho module purchase intent và gợi ý Affiliate phù hợp với channel hoặc video."), bullet("Thu thập channel, video, Shorts và bình luận bằng YouTube Data API v3."), bullet("Lưu dữ liệu có cấu trúc trong PostgreSQL, hỗ trợ crawl tiếp và tránh lấy lặp."), bullet("Lọc channel có country = VN và phân loại source_type là video hoặc short."), bullet("Phân tích sentiment bằng PhoBERT fine-tune và xử lý câu khó bằng Qwen3-1.7B + LoRA."), bullet("Chuẩn bị cơ chế review Qwen3-4B và kế hoạch purchase intent, RAG, Vector DB, recommendation."), heading("1.3 Phạm vi hiện tại", 2), P("Phạm vi triển khai thực tế hiện nay tập trung vào YouTube và PostgreSQL. Dữ liệu Shopee Affiliate, Google Cloud Storage, BigQuery, dbt, Airflow, dashboard và hệ gợi ý content-based mới dừng ở mức kiến trúc mục tiêu hoặc kế hoạch phát triển. Việc phân biệt video và Shorts đã được lưu trong cột source_type của bảng youtube_comments."), heading("1.4 Câu hỏi nghiên cứu", 2), bullet("Làm thế nào thu thập bình luận theo channel Việt Nam nhưng vẫn kiểm soát quota YouTube API?"), bullet("PhoBERT fine-tune và Qwen3-1.7B + LoRA nên được phân vai thế nào trong pipeline?"), bullet("Làm thế nào nhận diện và đánh giá riêng sarcasm, mixed sentiment và purchase intent?"), bullet("Làm thế nào chuyển kết quả NLP thành tín hiệu gợi ý sản phẩm Affiliate có thể giải thích?"), PageBreak()]

    # Chapter 2
    story += [heading("CHƯƠNG 2: CƠ SỞ LÝ THUYẾT VÀ PHƯƠNG PHÁP"), heading("2.1 Kỹ thuật dữ liệu và xử lý theo pipeline", 2), P("Pipeline dữ liệu là chuỗi bước từ thu thập, chuẩn hóa, lưu trữ đến phân tích. Trong project, YouTube Data API v3 cung cấp metadata và commentThreads. PostgreSQL đóng vai trò kho dữ liệu vận hành, gồm các bảng youtube_channels, videos, youtube_shorts, youtube_comments và youtube_comment_crawl_state. Cấu trúc này phù hợp với việc chạy lại theo trạng thái, đồng thời cho phép truy vấn số lượng comment theo source_type hoặc country."), heading("2.2 Phân loại cảm xúc tiếng Việt", 2), P("PhoBERT là mô hình Transformer được huấn luyện cho tiếng Việt. Trong project, PhoBERT fine-tune trên UIT-VSFC được dùng để phân loại ba nhãn POS, NEG và NEU. Accuracy phản ánh tỷ lệ dự đoán đúng trên toàn bộ mẫu; macro-F1 là trung bình F1 của từng nhãn và hữu ích khi các nhãn có số lượng không cân bằng."), P("Kết quả hiện tại cho thấy PhoBERT fine-tune đạt accuracy cao hơn Qwen3-1.7B + LoRA trên UIT-VSFC. Vì vậy, PhoBERT được giữ làm tầng phân loại nền tảng; Qwen3-1.7B + LoRA đảm nhiệm việc đọc ngữ cảnh ở các trường hợp khó thay vì thay thế toàn bộ PhoBERT."), heading("2.3 Sarcasm và mixed sentiment", 2), P("Sarcasm là trường hợp câu chữ bề mặt có thể tích cực nhưng hàm ý thực tế lại tiêu cực hoặc ngược lại. Mixed sentiment là trường hợp một bình luận chứa nhiều khía cạnh hoặc cảm xúc khác nhau. Hai hiện tượng này không nên được suy ra hoàn toàn từ một từ khóa. Project hiện sử dụng các luật và kết quả model để đánh dấu trường hợp cần phân tích sâu; RAG/Vector DB sẽ được bổ sung để cung cấp ví dụ tương tự và ngữ cảnh."), heading("2.4 Purchase intent và gợi ý Affiliate", 2), P("Purchase intent cần được xem là nhiệm vụ riêng với sentiment. Một bình luận tích cực chưa chắc là ý định mua, còn một bình luận trung tính có thể chứa câu hỏi mua hàng rất rõ. Đề xuất hiện tại là tạo purchase_intent_score từ tín hiệu sentiment, từ khóa sản phẩm, câu hỏi về giá/nơi mua, ngữ cảnh của channel và kết quả review. Score cao có thể đưa vào catalog sản phẩm; score trung bình cần review; score thấp không nên gợi ý link."), heading("2.5 Phương pháp nghiên cứu", 2), bullet("Nghiên cứu tài liệu về YouTube API, PhoBERT, Qwen, LoRA, sentiment và recommendation."), bullet("Thực nghiệm bằng cách xây dựng module Python, kết nối PostgreSQL và chạy pipeline trên dữ liệu thực tế."), bullet("Đánh giá mô hình trên UIT-VSFC bằng accuracy, precision, recall, macro-F1 và confusion matrix."), bullet("Kiểm tra dữ liệu production bằng thống kê source_type, country và bộ lọc tiếng Việt."), PageBreak()]

    # Chapter 3
    story += [heading("CHƯƠNG 3: THỰC TRẠNG VÀ PHÂN TÍCH HỆ THỐNG"), heading("3.1 Thực trạng dữ liệu", 2), P("Dữ liệu bình luận được lấy từ nhiều channel và gồm cả video dài lẫn Shorts. Trong quá trình chạy, quotaExceeded và commentsDisabled là hai trở ngại chính. Quota khiến việc lấy hàng loạt bình luận phải chia nhỏ theo channel, giới hạn worker và lưu trạng thái. Video tắt bình luận cần được đánh dấu để không retry vô hạn."), P("Một vấn đề khác là bình luận đa ngôn ngữ. Bộ lọc heuristic dựa trên dấu tiếng Việt và nhóm từ thông dụng giúp tạo ứng viên, nhưng không thể đảm bảo tuyệt đối. Các câu tiếng Anh, Tây Ban Nha, Pháp hoặc Bồ Đào Nha có thể chứa ký tự có dấu hoặc từ trùng với tiếng Việt. Vì vậy, output production cần được kiểm tra bằng model language classifier hoặc review tiếp, thay vì chỉ dựa vào regex."), heading("3.2 Sơ đồ luồng hoạt động hiện tại và mục tiêu", 2), flow_diagram(), P("Hình 3.1. Sơ đồ luồng từ YouTube API đến phân tích sentiment, purchase intent và gợi ý Affiliate.", "ReportCaption"), P("Sơ đồ trên mô tả đúng ranh giới giữa phần đã triển khai và phần dự kiến. Các khối YouTube API, PostgreSQL, country filter, PhoBERT fine-tune, Qwen3-1.7B + LoRA và output NLP đã có trong code. Qwen3-4B review đang được hoàn thiện. RAG/Vector DB, catalog sản phẩm, affiliate link, dashboard và data lakehouse là các hạng mục tiếp theo."), heading("3.3 Kiến trúc module", 2), table([
        ["Module hiện dùng", "Chức năng thực tế"],
        ["api_youtube.py / youtube_api_client.py", "Client YouTube API, API key, rate limit và request helper."],
        ["db_handler.py / postgres_repository.py", "Connection pool, schema helper và thao tác PostgreSQL."],
        ["discover_channels.py / channel_discovery.py", "Tìm channel theo keyword."],
        ["main.py / youtube_metadata_ingestion.py", "Lấy metadata video và Shorts."],
        ["run_comments_by_channel.py / vn_comment_crawler.py", "Crawl comment của channel country = VN, gồm video và Shorts."],
        ["sarcasm.py / sentiment_context_analysis.py", "PhoBERT inference và logic sarcasm, mixed sentiment, aspect."],
        ["qwen_lora_inference.py / qwen_lora_classifier.py", "Nạp Qwen base model cùng LoRA adapter."],
        ["run_test_pipeline.py / nlp_pipeline_runner.py", "Entry point chạy pipeline NLP và ghi output."],
    ], [2.35 * inch, 4.65 * inch]), PageBreak()]

    # Chapter 4
    story += [heading("CHƯƠNG 4: KẾT QUẢ ĐẠT ĐƯỢC"), heading("4.1 Các chức năng đã xây dựng", 2), bullet("Thu thập channel theo nhóm keyword và lưu channel_id, tên channel."), bullet("Lấy metadata video và Shorts, lưu title, channel_id, published_at và source tương ứng."), bullet("Bổ sung country từ snippet của channel và chỉ crawl tiếp các channel country = VN."), bullet("Lấy bình luận theo trang, gồm top-level comment và reply khả dụng; phân biệt source_type video hoặc short."), bullet("Chạy đa luồng theo channel, có giới hạn channel/lần chạy, comment/channel, comment/video và crawl state."), bullet("Lọc ứng viên tiếng Việt, chạy PhoBERT, chọn câu khó, chạy Qwen3-1.7B + LoRA và tạo CSV/JSON output."), bullet("Bổ sung channel_id, channel_name và source_type vào kết quả NLP để truy ngược nguồn."), heading("4.2 Kết quả dữ liệu quan sát", 2), P("Theo các lần kiểm tra gần nhất trong quá trình phát triển, bảng youtube_comments đã chứa dữ liệu của cả video và Shorts. Một lần chạy pipeline ghi nhận 149.404 bình luận trong database, 10.915 ứng viên tiếng Việt, 9.505 bình luận được giữ sau language filter và 1.655 trường hợp được chuyển sang tầng Qwen. Các con số có thể thay đổi khi crawler tiếp tục chạy."), table([
        ["Chỉ số", "Giá trị quan sát", "Ý nghĩa"],
        ["Tổng comment trong DB", "149.404", "Quy mô dữ liệu tại thời điểm kiểm tra"],
        ["Vietnamese candidates", "10.915", "Ứng viên chuyển đến PhoBERT"],
        ["Sau language filter", "9.505", "Mẫu được giữ cho pipeline sentiment"],
        ["Qwen candidates", "1.655", "Mẫu khó hoặc cần context reasoning"],
    ], [1.75 * inch, 1.45 * inch, 3.8 * inch]), heading("4.3 Kết quả đánh giá mô hình", 2), table([
        ["Mô hình", "Accuracy", "Macro-F1", "Vai trò"],
        ["PhoBERT gốc", "76,56%", "63,83%", "Baseline"],
        ["PhoBERT fine-tune", "93,84%", "82,67%", "Tầng sentiment nền tảng"],
        ["Qwen3-1.7B + LoRA", "89,58%", "62,47%", "Tầng đọc ngữ cảnh câu khó"],
        ["Qwen3-4B review", "Chưa có", "Chưa có", "Đang xây dựng đánh giá độc lập"],
    ], [1.8 * inch, 1.1 * inch, 1.1 * inch, 3.0 * inch]), P("PhoBERT fine-tune đạt kết quả cao nhất trên UIT-VSFC. Điều này không mâu thuẫn với việc giữ Qwen3-1.7B + LoRA trong pipeline, vì hai model có vai trò khác nhau: PhoBERT xử lý lớp sentiment cơ bản, còn Qwen hỗ trợ các trường hợp cần đọc ngữ cảnh. Qwen3-4B được thiết kế làm reviewer cuối cho câu nghi ngờ, nhưng chưa được phép kết luận accuracy chính thức trước khi chạy đủ test split. Lần full evaluation hiện được ước tính khoảng 36 đến 45 giờ."), heading("4.4 Confusion matrix của PhoBERT fine-tune", 2), table([
        ["Actual \\ Predicted", "NEG", "POS", "NEU"],
        ["NEG", "1.356", "34", "19"],
        ["POS", "45", "1.538", "7"],
        ["NEU", "27", "63", "77"],
    ], [2.1 * inch, 1.05 * inch, 1.05 * inch, 1.05 * inch]), P("Ma trận cho thấy hai nhãn NEG và POS được nhận diện tốt hơn NEU. Nhãn NEU có recall thấp hơn, phản ánh khó khăn khi bình luận chỉ là câu hỏi, nhận xét ngắn hoặc thiếu tín hiệu cảm xúc rõ ràng."), PageBreak()]

    # Chapter 4 continuation
    story += [heading("4.5 Purchase intent và ý tưởng Affiliate", 2), P("Purchase intent sẽ được xây dựng như một nhánh riêng sau sentiment. Không nên gán trực tiếp POS = chắc chắn mua hoặc NEG = chắc chắn không mua, vì sentiment và ý định mua là hai khái niệm khác nhau. Quy ước ban đầu được đề xuất như sau:"), table([
        ["Nhãn/score", "Diễn giải trong bài toán Affiliate", "Hành động dự kiến"],
        ["POS / score cao", "Khách hàng tiềm năng, có ý định mua", "Đưa vào product matching và gợi ý link"],
        ["NEU / score trung bình", "Đang phân vân, chưa có ý định rõ", "Review hoặc theo dõi thêm ngữ cảnh"],
        ["NEG / score thấp", "Không có ý định, chắc chắn không mua", "Không gợi ý sản phẩm"],
        ["sarcasm", "Có thể chưa hài lòng hoặc hàm ý ngược", "Bắt buộc review context"],
        ["mixed_sentiment", "Đóng góp ý kiến có nhiều khía cạnh", "Tách aspect trước khi gợi ý"],
    ], [1.55 * inch, 3.2 * inch, 2.25 * inch]), P("Một purchase_intent_score ban đầu có thể kết hợp nhãn sentiment, độ tin cậy PhoBERT, từ khóa về giá/nơi mua/kích thước, câu hỏi hành động và ngữ cảnh của channel. Ngưỡng minh họa: score từ 0,70 trở lên có thể xem là tín hiệu mua mạnh; từ 0,45 đến dưới 0,70 là đang phân vân; dưới 0,45 không gợi ý. Các ngưỡng này cần được hiệu chỉnh bằng tập dữ liệu purchase intent có nhãn thật."), heading("4.6 Các chức năng chưa hoàn thành", 2), bullet("Đánh giá full Qwen3-4B review trên test split và báo cáo accuracy độc lập."), bullet("Tích hợp RAG và Vector DB để truy xuất ví dụ mỉa mai hoặc ngữ cảnh tương tự."), bullet("Xây dựng dataset và model purchase intent riêng, không dùng sentiment score làm ground truth thay thế."), bullet("Kết nối catalog Shopee Affiliate, mapping product_id với affiliate_url và tính độ tương đồng nội dung."), bullet("Xây dựng dashboard và lớp dữ liệu Gold phục vụ Content Creator."), bullet("Hoàn thiện Airflow, GCS, BigQuery, dbt và IAM theo kiến trúc đề cương."), heading("4.7 Khó khăn và cách xử lý", 2), bullet("Quota YouTube API: giới hạn số channel, worker, comment/channel và comment/video; lưu crawl state để chạy tiếp."), bullet("Comments disabled hoặc video không tồn tại: ghi trạng thái terminal, không retry vô hạn."), bullet("Ngôn ngữ lẫn tạp: dùng heuristic để tạo ứng viên nhưng cần model language classifier cho bước làm sạch cuối."), bullet("VRAM/RAM: ưu tiên PhoBERT và Qwen 1.7B + LoRA, giảm batch/max length, chỉ gọi Qwen4B cho câu nghi ngờ."), bullet("Câu sarcasm và mixed sentiment: giữ riêng các cờ phân tích, không gộp mù vào sentiment score."), PageBreak()]

    # Chapter 5
    story += [heading("CHƯƠNG 5: KẾT LUẬN VÀ ĐỀ XUẤT"), heading("5.1 Tóm tắt kết quả", 2), P("Đồ án đã hình thành được phần lõi của hệ thống thu thập và phân tích dữ liệu YouTube. Pipeline có thể lấy channel, video, Shorts và comment, lưu PostgreSQL, cập nhật country, giới hạn quota, chạy đa luồng và tiếp tục crawl theo trạng thái. Phần NLP đã có PhoBERT fine-tune làm mô hình nền tảng, Qwen3-1.7B + LoRA cho câu khó, cùng các trường kết quả phục vụ sarcasm, mixed sentiment và source metadata."), P("Kết quả đánh giá trên UIT-VSFC cho thấy PhoBERT fine-tune có accuracy 93,84% và macro-F1 82,67%. Tuy nhiên, kết quả này chỉ phản ánh test split có ground truth, chưa chứng minh toàn bộ pipeline production đã đạt accuracy tương đương. Vì vậy, báo cáo giữ cách diễn đạt thận trọng và tách rõ kết quả model với pseudo-label trên dữ liệu YouTube."), heading("5.2 Đề xuất phát triển", 2), bullet("Hoàn thành đánh giá độc lập Qwen3-4B, sau đó so sánh theo từng nhóm lỗi và chi phí inference."), bullet("Tạo tập nhãn purchase intent bằng con người, đo precision, recall, F1 và độ hữu ích của gợi ý."), bullet("Bổ sung RAG/Vector DB cho các câu sarcasm, mixed sentiment và các câu hỏi sản phẩm có ngữ cảnh dài."), bullet("Xây dựng recommender content-based dựa trên embedding của channel/video/comment và embedding sản phẩm."), bullet("Đưa pipeline lên Airflow, tách Bronze/Silver/Gold và xây dashboard theo quyền truy cập."), bullet("Theo dõi drift ngôn ngữ, tiếng lóng và teencode để cập nhật bộ lọc và dataset theo thời gian."), heading("5.3 Kết luận", 2), P("Hướng triển khai hiện tại đã đi đúng phần lõi của đề tài: thu thập dữ liệu Việt Nam, chuẩn hóa, phân loại cảm xúc và chuẩn bị ngữ cảnh cho các câu khó. Các hạng mục purchase intent, Affiliate recommendation và dashboard vẫn cần được xây dựng trên nền dữ liệu đã làm sạch. Việc tách phần đã hoàn thành khỏi phần dự kiến giúp báo cáo phản ánh đúng tiến độ và tạo cơ sở đo lường rõ ràng cho các giai đoạn tiếp theo."), PageBreak()]

    story += [heading("TÀI LIỆU THAM KHẢO"), P("[1] Google, YouTube Data API v3, tài liệu kỹ thuật và hướng dẫn quota."), P("[2] UIT-VSFC, tập dữ liệu phân loại cảm xúc tiếng Việt được sử dụng cho đánh giá có ground truth."), P("[3] PhoBERT, mô hình ngôn ngữ Transformer tiền huấn luyện cho tiếng Việt."), P("[4] Qwen3, mô hình ngôn ngữ lớn được sử dụng cho phân tích ngữ cảnh và review."), P("[5] Hugging Face PEFT, thư viện Parameter-Efficient Fine-Tuning và LoRA."), P("[6] Mã nguồn, output và báo cáo metric của project AutomatedPipelineSystem, kiểm tra tại thời điểm lập báo cáo."), PageBreak()]
    return story


def main():
    doc = ReportDocTemplate(
        str(OUTPUT), pagesize=letter, leftMargin=LEFT, rightMargin=RIGHT,
        topMargin=TOP, bottomMargin=BOTTOM, title="Báo cáo tiến độ đồ án",
        author="Hà Thế Quân",
    )
    doc.multiBuild(make_story())
    print(OUTPUT)


if __name__ == "__main__":
    main()
