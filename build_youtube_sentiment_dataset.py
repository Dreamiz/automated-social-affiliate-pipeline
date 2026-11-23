"""Build a 10k Vietnamese YouTube comment dataset for model adaptation.

The sentiment label comes from the project's fine-tuned PhoBERT. Sarcasm and
mixed_sentiment are exported as pseudo-labels from explicit lexical/structural
signals and a review flag, so they are not presented as human ground truth.
Aspect sentiment is intentionally left for the Qwen prompt to infer.
"""

from __future__ import annotations

import csv
import json
import os
import re
import time
from pathlib import Path

import psycopg2
from dotenv import load_dotenv

from sarcasm import (
    NEGATIVE_CUES,
    POSITIVE_CUES,
    SARCASM_PATTERNS,
    phobert_predict_batch,
)
from test_qwen_api import is_vietnamese_text


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs" / "youtube_sentiment_dataset"
CSV_PATH = OUTPUT_DIR / "youtube_comments_10000_pseudo_labeled.csv"
JSONL_PATH = OUTPUT_DIR / "youtube_comments_10000_qwen.jsonl"
REVIEW_CSV_PATH = OUTPUT_DIR / "youtube_comments_review_queue.csv"
META_PATH = OUTPUT_DIR / "dataset_metadata.json"
TARGET_SIZE = int(os.getenv("YOUTUBE_DATASET_SIZE", "10000"))
BATCH_SIZE = int(os.getenv("YOUTUBE_DATASET_PHOBERT_BATCH", "16"))


def db_connection():
    load_dotenv()
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", "123456"),
    )


def fetch_vietnamese_comments(limit: int) -> list[dict[str, str | None]]:
    rows: list[dict[str, str | None]] = []
    seen_text: set[str] = set()
    with db_connection() as conn, conn.cursor() as cursor:
        cursor.execute(
            """
            SELECT c.comment_id, c.video_id, c.channel_id, c.source_type,
                   c.text, c.published_at, ch.name
            FROM youtube_comments c
            JOIN youtube_channels ch ON ch.channel_id = c.channel_id
            WHERE UPPER(COALESCE(ch.country, '')) = 'VN'
              AND c.text IS NOT NULL
            ORDER BY c.created_at DESC NULLS LAST, c.comment_id
            """
        )
        for comment_id, video_id, channel_id, source_type, text, published_at, channel_name in cursor.fetchall():
            normalized = (text or "").strip()
            if not normalized or normalized in seen_text or not is_vietnamese_text(normalized):
                continue
            seen_text.add(normalized)
            rows.append(
                {
                    "comment_id": comment_id,
                    "video_id": video_id,
                    "channel_id": channel_id,
                    "channel_name": channel_name,
                    "source_type": source_type,
                    "text": normalized,
                    "published_at": published_at.isoformat() if published_at else "",
                }
            )
            if len(rows) >= limit:
                break
    return rows


def pseudo_context_labels(text: str, sentiment: str) -> tuple[bool, bool, str, bool]:
    lowered = text.lower()
    positive = [cue for cue in POSITIVE_CUES if cue in lowered]
    negative = [cue for cue in NEGATIVE_CUES if cue in lowered]
    contrast = any(marker in lowered for marker in ("nhưng", "tuy nhiên", "mặc dù", "cơ mà", "mỗi tội"))
    sarcasm = any(re.search(pattern, lowered) for pattern in SARCASM_PATTERNS)
    mixed = bool(positive and negative) or bool(contrast and positive and negative)
    reasons = []
    if positive and negative:
        reasons.append("positive_negative_cues")
    if contrast:
        reasons.append("contrast_marker")
    if sarcasm:
        reasons.append("sarcasm_pattern")
    if sentiment == "NEU" and (positive or negative):
        reasons.append("sentiment_context_conflict")
    review = bool(reasons) or sentiment == "NEU"
    return sarcasm, mixed, ";".join(reasons), review


def qwen_record(row: dict, sentiment: str, score: float, sarcasm: bool, mixed: bool) -> dict:
    output = {
        "sentiment": sentiment,
        "sarcasm": sarcasm,
        "mixed_sentiment": mixed,
        "aspect_sentiments": [],
    }
    return {
        "instruction": (
            "Phân loại sentiment POS/NEG/NEU, phát hiện sarcasm và mixed_sentiment. "
            "Suy luận aspect_sentiments từ chính bình luận, chỉ trả JSON hợp lệ."
        ),
        "input": row["text"],
        "output": json.dumps(output, ensure_ascii=False),
        "metadata": {
            "comment_id": row["comment_id"],
            "channel_id": row["channel_id"],
            "source_type": row["source_type"],
            "label_source": "fine_tuned_phobert_plus_heuristic_pseudo_label",
        },
    }


def main() -> None:
    started = time.perf_counter()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = fetch_vietnamese_comments(TARGET_SIZE)
    if not records:
        raise RuntimeError("Không tìm thấy comment tiếng Việt của channel country=VN.")
    print(f"Selected Vietnamese VN comments: {len(records)}")

    predictions: list[dict] = []
    for start in range(0, len(records), BATCH_SIZE):
        batch = records[start : start + BATCH_SIZE]
        batch_predictions = phobert_predict_batch([r["text"] for r in batch], batch_size=BATCH_SIZE)
        for row, prediction in zip(batch, batch_predictions):
            sentiment = prediction["label"]
            sarcasm, mixed, context_reason, needs_review = pseudo_context_labels(row["text"], sentiment)
            predictions.append(
                {
                    **row,
                    "sentiment": sentiment,
                    "phobert_score": prediction["score"],
                    "sarcasm": sarcasm,
                    "mixed_sentiment": mixed,
                    "context_reason": context_reason,
                    "needs_human_review": needs_review,
                    "label_source": "fine_tuned_phobert_plus_heuristic_pseudo_label",
                }
            )
        print(f"PhoBERT labels: {min(start + BATCH_SIZE, len(records))}/{len(records)}")

    fields = list(predictions[0].keys())
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(predictions)

    review_rows = [row for row in predictions if row["needs_human_review"]]
    with REVIEW_CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(review_rows)

    with JSONL_PATH.open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(qwen_record(row, row["sentiment"], row["phobert_score"], row["sarcasm"], row["mixed_sentiment"]), ensure_ascii=False) + "\n")

    counts = {}
    for row in predictions:
        counts[row["sentiment"]] = counts.get(row["sentiment"], 0) + 1
    metadata = {
        "size": len(predictions),
        "sentiment_counts": counts,
        "sarcasm_pseudo_true": sum(bool(row["sarcasm"]) for row in predictions),
        "mixed_sentiment_pseudo_true": sum(bool(row["mixed_sentiment"]) for row in predictions),
        "human_review_required": sum(bool(row["needs_human_review"]) for row in predictions),
        "source_scope": "youtube_comments joined to youtube_channels.country = VN",
        "label_warning": "PhoBERT sentiment and context flags are pseudo-labels until human review.",
        "aspect_sentiment": "left empty for Qwen prompt inference",
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    META_PATH.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    print(f"CSV: {CSV_PATH}")
    print(f"Review queue: {REVIEW_CSV_PATH}")
    print(f"JSONL: {JSONL_PATH}")


if __name__ == "__main__":
    main()
