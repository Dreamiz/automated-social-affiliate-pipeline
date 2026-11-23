"""Create controlled Vietnamese sarcasm/mixed examples authored in Codex.

The file is deliberately separate from real YouTube comments.  It is an
augmentation set for the rare-context labels, not evidence that a human has
verified a production comment.  Every row carries its provenance so training
and evaluation reports cannot mistake it for a human-labelled corpus.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT = (
    PROJECT_DIR / "outputs" / "codex_context_dataset" / "codex_controlled_seed_examples.csv"
)
DEFAULT_REPORT = (
    PROJECT_DIR / "outputs" / "codex_context_dataset" / "codex_controlled_seed_report.json"
)


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass


SCENARIOS = [
    {
        "subject": "video hướng dẫn",
        "positive": "phần minh họa thao tác rất rõ",
        "negative": "đoạn quan trọng lại quay mờ và không thấy nút cần bấm",
        "question": "có thể xem lại bước cài plugin ở đâu",
        "action": "bật phụ đề tiếng Việt",
    },
    {
        "subject": "đơn giao hàng",
        "positive": "nhân viên đóng gói cẩn thận",
        "negative": "đơn đã đóng ba ngày mà vẫn chưa có ai tới lấy",
        "question": "trạng thái vận chuyển khi nào được cập nhật",
        "action": "liên hệ bộ phận giao nhận",
    },
    {
        "subject": "ứng dụng mua sắm",
        "positive": "giao diện tìm sản phẩm khá dễ dùng",
        "negative": "mỗi lần bấm thanh toán ứng dụng lại treo ở màn hình xác nhận",
        "question": "làm sao dùng mã giảm giá cho đơn đầu tiên",
        "action": "xóa bộ nhớ đệm ứng dụng",
    },
    {
        "subject": "bộ phim",
        "positive": "bối cảnh và phục trang được đầu tư đẹp",
        "negative": "trailer đã tiết lộ gần hết nút thắt của câu chuyện",
        "question": "phim có phụ đề tiếng Anh không",
        "action": "xem bản chiếu rạp cuối tuần",
    },
    {
        "subject": "khóa học phát âm",
        "positive": "cô giải thích khẩu hình rất dễ theo dõi",
        "negative": "bài tập nghe được nói quá nhanh đối với người mới",
        "question": "có tài liệu luyện thêm cho người mới không",
        "action": "luyện từng âm cơ bản mỗi ngày",
    },
    {
        "subject": "máy lọc không khí",
        "positive": "chế độ ngủ chạy khá êm",
        "negative": "máy báo đầy màng lọc chỉ sau vài ngày sử dụng",
        "question": "bao lâu nên thay màng lọc một lần",
        "action": "vệ sinh cảm biến bụi",
    },
    {
        "subject": "bài tập yoga",
        "positive": "hướng dẫn khởi động rất vừa sức",
        "negative": "đến động tác cuối camera lại cắt mất tư thế chân",
        "question": "có thể thay động tác giãn lưng bằng động tác nào",
        "action": "giảm biên độ khi bị căng cơ",
    },
    {
        "subject": "điện thoại mới",
        "positive": "camera ban ngày cho màu khá tự nhiên",
        "negative": "pin tụt nhanh khi chỉ mở bản đồ trong một giờ",
        "question": "có cách nào tắt ứng dụng chạy nền không",
        "action": "cập nhật hệ điều hành lên bản mới",
    },
    {
        "subject": "máy pha cà phê",
        "positive": "cà phê pha ra thơm và đậm vị",
        "negative": "vòi hơi bị rò nước sau hai tuần dùng",
        "question": "có thể thay gioăng ở nhà không",
        "action": "vệ sinh vòi hơi sau mỗi lần pha",
    },
    {
        "subject": "kênh phân tích chứng khoán",
        "positive": "cách giải thích biểu đồ khá mạch lạc",
        "negative": "video mới dùng số liệu cũ nhưng không ghi rõ thời điểm cập nhật",
        "question": "bảng dữ liệu gốc được lấy từ đâu",
        "action": "đối chiếu số liệu trước khi giao dịch",
    },
]


SARCASM_TEMPLATES = [
    "Đúng là {subject} phục vụ người dùng quá tuyệt: {negative}. Mình được luyện sự kiên nhẫn miễn phí.",
    "Cảm ơn {subject} nhé, {negative}; trải nghiệm này đúng là không thể quên.",
    "Hay lắm {subject}, {negative}. Chắc đây là cách mới để thử lòng người dùng.",
    "Ai cần {positive} nữa, chỉ cần {negative} là đủ thấy {subject} nổi bật rồi.",
    "Quá chuyên nghiệp: {negative}. Thế này thì ai cũng muốn quay lại ngay.",
    "Mình rất ‘ấn tượng’ vì {negative}; {subject} chưa bao giờ làm người ta thất vọng theo cách mới.",
    "Tưởng {subject} sẽ ổn, ai ngờ {negative}. Đỉnh cao luôn.",
    "Không có gì sướng bằng việc {negative}; {subject} nên giữ phong độ này nhé.",
    "Lại thêm một trải nghiệm ‘chất lượng’ với {subject}: {negative}. Xem xong tỉnh ngủ hẳn.",
    "Khen {subject} một câu: {negative}. Cách làm này thật biết tạo cảm xúc.",
    "Tuyệt vời, {negative}; mình chẳng biết phải cảm ơn {subject} bao nhiêu cho đủ.",
    "Nếu mục tiêu là để người dùng gặp cảnh {negative}, thì {subject} làm quá thành công rồi.",
]


MIXED_TEMPLATES = [
    "{subject} {positive}, nhưng {negative}.",
    "Mình thích {positive} ở {subject}; chỉ tiếc {negative}.",
    "{positive} là điểm cộng lớn. Tuy nhiên, {negative} nên trải nghiệm chưa trọn vẹn.",
    "{subject} làm tốt ở chỗ {positive}, còn {negative} thì cần chỉnh thêm.",
    "{subject} nhìn chung ổn: {positive}; nhưng {negative}.",
    "Có thể thấy {positive}, dù vậy {negative}.",
    "{positive}; nếu {negative} được cải thiện thì sẽ thuyết phục hơn.",
    "Mình vẫn hài lòng vì {positive}, nhưng vẫn khó chịu khi {negative}.",
    "Mình vẫn sẽ theo dõi {subject} vì {positive}; tuy nhiên {negative}.",
    "{positive} thật, nhưng {negative}; mong bản sau xử lý kỹ hơn.",
    "{subject} có tiềm năng: {positive}; phần {negative} lại kéo trải nghiệm xuống.",
    "{positive} là điều mình ghi nhận, còn {negative} là điểm cần góp ý.",
]


CONTROL_TEMPLATES = [
    "{subject} có {positive}.",
    "Vấn đề hiện tại là {negative}.",
    "Cho mình hỏi {question}?",
    "Mình đã lưu lại hướng dẫn về {subject} để thực hành sau.",
    "Mong {subject} có thêm nội dung tương tự.",
    "Mình cần hỗ trợ vì {negative}.",
    "Nhờ bạn giải thích cách {action}.",
    "Mình chưa dùng {subject} nên chưa có nhận xét.",
]


FIELDNAMES = [
    "seed_id",
    "text",
    "source_kind",
    "label_source",
    "label_authority",
    "annotation_status",
    "annotation_confidence",
    "annotation_note",
    "sarcasm_ground_truth",
    "mixed_sentiment_ground_truth",
]


def build_rows() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []

    def append_group(
        *,
        prefix: str,
        templates: list[str],
        sarcasm: bool,
        mixed: bool,
        note: str,
    ) -> None:
        for template_index, template in enumerate(templates, start=1):
            for scenario_index, scenario in enumerate(SCENARIOS, start=1):
                rows.append({
                    "seed_id": f"{prefix}-{template_index:02d}-{scenario_index:02d}",
                    "text": template.format(**scenario),
                    "source_kind": "CODEX_AUTHORED_CONTROLLED_SEED",
                    "label_source": "codex_model_annotation",
                    "label_authority": "CODEX_DIRECT_CONTEXTUAL_ANNOTATION",
                    "annotation_status": "ACCEPTED",
                    "annotation_confidence": 0.99,
                    "annotation_note": note,
                    "sarcasm_ground_truth": "TRUE" if sarcasm else "FALSE",
                    "mixed_sentiment_ground_truth": "TRUE" if mixed else "FALSE",
                })

    append_group(
        prefix="sarcasm",
        templates=SARCASM_TEMPLATES,
        sarcasm=True,
        mixed=False,
        note="Ví dụ kiểm soát: nghĩa bề mặt tích cực đảo ngược bởi hậu quả tiêu cực rõ ràng.",
    )
    append_group(
        prefix="mixed",
        templates=MIXED_TEMPLATES,
        sarcasm=False,
        mixed=True,
        note="Ví dụ kiểm soát: cùng bình luận nêu rõ một điểm tích cực và một hạn chế.",
    )
    append_group(
        prefix="control",
        templates=CONTROL_TEMPLATES,
        sarcasm=False,
        mixed=False,
        note="Ví dụ đối chứng: phát biểu trực tiếp, không mỉa mai và không có hai thái cực cùng lúc.",
    )
    texts = [str(row["text"]) for row in rows]
    if len(texts) != len(set(texts)):
        raise RuntimeError("Controlled seed có text trùng; cần giữ mọi mẫu khác nhau.")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tạo seed dữ liệu sarcasm/mixed do Codex trực tiếp soạn và gán nhãn."
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    rows = build_rows()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rows": len(rows),
        "source_kind": "CODEX_AUTHORED_CONTROLLED_SEED",
        "label_source": "codex_model_annotation",
        "label_authority": "CODEX_DIRECT_CONTEXTUAL_ANNOTATION",
        "sarcasm_distribution": dict(Counter(row["sarcasm_ground_truth"] for row in rows)),
        "mixed_distribution": dict(Counter(row["mixed_sentiment_ground_truth"] for row in rows)),
        "warning": (
            "Đây là augmentation do mô hình soạn có kiểm soát, không phải nhãn người "
            "và không thay thế bộ test YouTube thực tế."
        ),
        "output": str(args.output.resolve()),
    }
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
