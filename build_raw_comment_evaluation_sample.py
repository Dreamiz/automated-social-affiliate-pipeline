"""Create a blind 200-row human annotation sheet from newly ingested comments.

This is deliberately read-only against PostgreSQL.  It selects 150 random
Vietnamese-looking raw comments and 50 longer/challenge candidates from rows
inserted after a caller-supplied cutoff.  It does not load a sentiment model,
does not inspect model predictions, and cannot alter training data.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import db_handler


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "evaluation"
ROLE = "YOUTUBE_RAW_HOLDOUT_DO_NOT_TRAIN"


def _row_to_dict(columns: list[str], row: tuple[object, ...], stratum: str) -> dict[str, object]:
    value = dict(zip(columns, row, strict=True))
    value["sampling_stratum"] = stratum
    return value


def select_rows(*, since: str, seed: int, random_count: int, challenge_count: int) -> list[dict[str, object]]:
    db_handler.open_db_connection()
    try:
        if db_handler.db_pool is None:
            raise RuntimeError("PostgreSQL connection pool was not initialized.")
        conn = db_handler.db_pool.getconn()
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    """
                    SELECT yc.comment_id, yc.video_id, yc.channel_id, yc.source_type,
                           yc.text, yc.like_count, yc.published_at, yc.created_at,
                           COALESCE(c.name, '') AS channel_name
                    FROM youtube_comments yc
                    JOIN youtube_channels c ON c.channel_id = yc.channel_id
                    WHERE c.country = 'VN'
                      AND yc.created_at >= %s::timestamptz
                      AND length(trim(COALESCE(yc.text, ''))) >= 3
                    ORDER BY yc.comment_id
                    """,
                    (since,),
                )
                columns = [item.name for item in cursor.description]
                all_rows = list(cursor.fetchall())
        finally:
            db_handler.db_pool.putconn(conn)
    finally:
        db_handler.close_db_connection()

    if len(all_rows) < random_count + challenge_count:
        raise ValueError(
            f"Chỉ có {len(all_rows)} bình luận raw mới từ {since}; cần ít nhất "
            f"{random_count + challenge_count} để tạo mẫu độc lập."
        )

    rng = random.Random(seed)
    random_pool = list(all_rows)
    rng.shuffle(random_pool)
    chosen = random_pool[:random_count]
    chosen_ids = {row[0] for row in chosen}

    # Challenge candidates are longer or have visible interaction.  This is a
    # selection heuristic only; it assigns no sentiment/context label.
    challenge_pool = [row for row in all_rows if row[0] not in chosen_ids]
    challenge_pool.sort(key=lambda row: (len(str(row[4] or "")), int(row[5] or 0)), reverse=True)
    chosen.extend(challenge_pool[:challenge_count])
    return [
        _row_to_dict(columns, row, "random" if index < random_count else "challenge")
        for index, row in enumerate(chosen)
    ]


def write_artifacts(rows: list[dict[str, object]], *, since: str, seed: int, output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    annotation = output_dir / "evaluation_raw_200_annotation.csv"
    metadata = output_dir / "evaluation_raw_200_metadata.json"
    if annotation.exists() or metadata.exists():
        raise FileExistsError(
            "Bộ raw holdout đã tồn tại để tránh thay đổi sample. Đổi --output-dir "
            "nếu muốn tạo một đợt đánh giá mới."
        )
    fields = [
        "evaluation_id", "dataset_role", "sampling_stratum", "comment_id", "video_id",
        "channel_id", "channel_name", "source_type", "text", "like_count", "published_at",
        "created_at", "sentiment_gold", "sarcasm_gold", "mixed_sentiment_gold",
        "information_request_gold", "annotation_notes",
    ]
    with annotation.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            writer.writerow({
                "evaluation_id": f"RAW-{index:03d}", "dataset_role": ROLE,
                **row,
                "sentiment_gold": "", "sarcasm_gold": "", "mixed_sentiment_gold": "",
                "information_request_gold": "", "annotation_notes": "",
            })
    metadata.write_text(json.dumps({
        "dataset_role": ROLE, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "since": since, "seed": seed, "total_rows": len(rows), "random_rows": sum(row["sampling_stratum"] == "random" for row in rows),
        "challenge_rows": sum(row["sampling_stratum"] == "challenge" for row in rows),
        "instruction": "Annotate gold fields before seeing a model prediction. Never use this file for training or rule tuning.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    return annotation, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Trích 200 raw comments mới cho human evaluation.")
    parser.add_argument("--since", required=True, help="UTC/local ISO-8601 cutoff, e.g. 2026-11-30T05:00:00+07:00")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--random-count", type=int, default=150)
    parser.add_argument("--challenge-count", type=int, default=50)
    args = parser.parse_args()
    if args.random_count < 1 or args.challenge_count < 1:
        raise ValueError("Số mẫu random và challenge đều phải lớn hơn 0.")
    rows = select_rows(since=args.since, seed=args.seed, random_count=args.random_count, challenge_count=args.challenge_count)
    annotation, metadata = write_artifacts(rows, since=args.since, seed=args.seed, output_dir=args.output_dir)
    print(f"Created {len(rows)} blind raw evaluation rows.")
    print(f"Annotation: {annotation}")
    print(f"Metadata: {metadata}")


if __name__ == "__main__":
    main()
