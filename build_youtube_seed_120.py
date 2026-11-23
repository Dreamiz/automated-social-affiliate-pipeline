"""Create a small, balanced YouTube seed set for human annotation.

This is intentionally not an evaluation set: samples are selected from the
highest PhoBERT confidence scores. Confirm or correct `human_sentiment` before
using the file for any fine-tuning step.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from collections import Counter
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
SOURCE_PATH = PROJECT_DIR / "outputs" / "youtube_sentiment_dataset" / "youtube_comments_10000_pseudo_labeled.csv"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "youtube_seed_120"
OUTPUT_PATH = OUTPUT_DIR / "youtube_120_high_confidence_candidates.csv"
METADATA_PATH = OUTPUT_DIR / "selection_metadata.json"
ARCHIVE_DIR = OUTPUT_DIR / "archive"
HISTORY_PATH = OUTPUT_DIR / "selected_comment_history.csv"
VERIFIED_DIR = PROJECT_DIR / "outputs" / "youtube_human_verified"
VERIFIED_PATH = VERIFIED_DIR / "youtube_verified_sentiment.csv"
LABELS = ("POS", "NEG", "NEU")


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def candidate_rows(rows: list[dict[str, str]], excluded_ids: set[str], per_label: int, max_per_channel: int) -> tuple[list[dict[str, str]], dict[str, int]]:
    selected: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    for label in LABELS:
        candidates = sorted(
            (
                row for row in rows
                if (row.get("sentiment") or "").upper() == label
                and (row.get("comment_id") or "") not in excluded_ids
            ),
            key=lambda row: float(row.get("phobert_score") or 0),
            reverse=True,
        )
        channel_counts: Counter[str] = Counter()
        group: list[dict[str, str]] = []
        for row in candidates:
            channel_id = row.get("channel_id") or "unknown"
            if channel_counts[channel_id] >= args.max_per_channel:
                continue
            channel_counts[channel_id] += 1
            group.append(row)
            if len(group) == per_label:
                break
        if len(group) < per_label:
            raise RuntimeError(f"Không đủ {per_label} mẫu chưa từng chọn cho nhãn {label}.")
        selected.extend(group)
        counts[label] = len(group)
    return selected, counts


def write_candidates(selected: list[dict[str, str]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fields = [
        "seed_id", "comment_id", "video_id", "channel_id", "channel_name", "source_type",
        "text", "published_at", "suggested_sentiment", "phobert_score", "human_sentiment",
        "human_sarcasm", "human_mixed_sentiment", "annotation_note", "annotation_status",
    ]
    with OUTPUT_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(selected, 1):
            writer.writerow(
                {
                    "seed_id": index,
                    "comment_id": row.get("comment_id", ""),
                    "video_id": row.get("video_id", ""),
                    "channel_id": row.get("channel_id", ""),
                    "channel_name": row.get("channel_name", ""),
                    "source_type": row.get("source_type", ""),
                    "text": row.get("text", ""),
                    "published_at": row.get("published_at", ""),
                    "suggested_sentiment": row.get("sentiment", ""),
                    "phobert_score": row.get("phobert_score", ""),
                    "human_sentiment": "",
                    "human_sarcasm": "",
                    "human_mixed_sentiment": "",
                    "annotation_note": "",
                    "annotation_status": "PENDING_HUMAN_REVIEW",
                }
            )


def append_history(rows: list[dict[str, str]], batch_id: str) -> None:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    exists = HISTORY_PATH.exists()
    with HISTORY_PATH.open("a", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["batch_id", "comment_id", "selected_at"])
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({"batch_id": batch_id, "comment_id": row.get("comment_id", ""), "selected_at": datetime.now().isoformat(timespec="seconds")})


def promote_confirmed(per_label: int, max_per_channel: int) -> None:
    if not OUTPUT_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy batch hiện tại: {OUTPUT_PATH}")
    current = load_csv(OUTPUT_PATH)
    missing = [row.get("seed_id", "?") for row in current if (row.get("human_sentiment") or "").upper() not in LABELS]
    if missing:
        preview = ", ".join(missing[:10])
        raise RuntimeError(f"Chưa xác nhận human_sentiment cho {len(missing)} dòng (ví dụ: {preview}).")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    archive_path = ARCHIVE_DIR / f"youtube_seed_120_confirmed_{timestamp}.csv"
    OUTPUT_PATH.replace(archive_path)

    VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
    verified = load_csv(VERIFIED_PATH) if VERIFIED_PATH.exists() else []
    known_ids = {row.get("comment_id", "") for row in verified}
    for row in current:
        comment_id = row.get("comment_id", "")
        if comment_id in known_ids:
            continue
        verified.append({
            "comment_id": comment_id,
            "video_id": row.get("video_id", ""),
            "channel_id": row.get("channel_id", ""),
            "channel_name": row.get("channel_name", ""),
            "source_type": row.get("source_type", ""),
            "text": row.get("text", ""),
            "suggested_sentiment": row.get("suggested_sentiment", ""),
            "phobert_score": row.get("phobert_score", ""),
            "human_sentiment": (row.get("human_sentiment") or "").upper(),
            "human_sarcasm": row.get("human_sarcasm", ""),
            "human_mixed_sentiment": row.get("human_mixed_sentiment", ""),
            "annotation_note": row.get("annotation_note", ""),
            "annotation_status": "HUMAN_VERIFIED",
        })
        known_ids.add(comment_id)

    verified_fields = list(verified[0].keys())
    with VERIFIED_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=verified_fields)
        writer.writeheader()
        writer.writerows(verified)

    append_history(current, f"confirmed_{timestamp}")
    history = load_csv(HISTORY_PATH)
    excluded_ids = {row.get("comment_id", "") for row in history}
    source_rows = load_csv(SOURCE_PATH)
    next_rows, counts = candidate_rows(source_rows, excluded_ids, per_label, max_per_channel)
    write_candidates(next_rows)
    append_history(next_rows, f"pending_{timestamp}")
    print(f"Đã đưa {len(current)} nhãn người xác nhận vào: {VERIFIED_PATH}")
    print(f"Đã archive batch cũ: {archive_path}")
    print(f"Đã tạo {len(next_rows)} candidate chưa từng chọn: {OUTPUT_PATH}")
    print(json.dumps({"next_counts": counts, "verified_total": len(verified)}, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-label", type=int, default=40, help="Số candidate cho mỗi nhãn POS/NEG/NEU.")
    parser.add_argument("--max-per-channel", type=int, default=5, help="Giới hạn mỗi channel trong từng nhãn.")
    parser.add_argument("--promote-confirmed", action="store_true", help="Lưu batch đã có human_sentiment và tạo batch 120 mới.")
    args = parser.parse_args()

    if args.per_label <= 0 or args.max_per_channel <= 0:
        raise ValueError("--per-label và --max-per-channel phải lớn hơn 0.")
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy nguồn pseudo-label: {SOURCE_PATH}")
    if args.promote_confirmed:
        promote_confirmed(args.per_label, args.max_per_channel)
        return

    if OUTPUT_PATH.exists():
        existing = load_csv(OUTPUT_PATH)
        if any((row.get("human_sentiment") or "").strip() for row in existing):
            raise RuntimeError(
                "Batch hiện tại đã có nhãn thủ công. Chạy --promote-confirmed để lưu batch này "
                "và tạo batch mới, tránh ghi đè annotation."
            )

    rows = load_csv(SOURCE_PATH)
    selected, counts = candidate_rows(rows, set(), args.per_label, args.max_per_channel)
    write_candidates(selected)

    metadata = {
        "size": len(selected),
        "counts": counts,
        "selection": "highest PhoBERT confidence per sentiment label, max channel diversity cap",
        "warning": "Not a test set and not train-ready until human_sentiment is reviewed.",
        "source": str(SOURCE_PATH),
    }
    METADATA_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"Candidates: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
