"""Backfill official YouTube avatars for stored channels without crawling media.

The dashboard reads a Channel avatar from ``youtube_channels.metadata``.  This
one-off/manual job only calls ``channels.list(part=snippet)`` for selected
channels that are missing that metadata.  It is intentionally assigned to the
separate ``discovery`` quota stage, never the 50/50 Video/Short and comment
budget used by the product ingestion pipeline.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Any

from dotenv import load_dotenv

from api_youtube import API_KEYS, build_youtube_client, rate_limited_request
from db_handler import close_db_connection, open_db_connection, update_channel_thumbnails
from quota_budget import QuotaBudgetExhausted, format_quota_snapshot, quota_snapshot


BATCH_SIZE = 50


def get_channel_ids_missing_thumbnails(*, country: str, limit: int) -> list[str]:
    """Return only target channels that have no usable stored profile image."""
    import db_handler

    if not db_handler.db_pool:
        open_db_connection()
    conn = db_handler.db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            SELECT channel_id
            FROM youtube_channels
            WHERE UPPER(COALESCE(country, '')) = %s
              AND COALESCE(
                    metadata #>> '{thumbnails,high,url}',
                    metadata #>> '{thumbnails,medium,url}',
                    metadata #>> '{thumbnails,default,url}',
                    ''
                  ) = ''
            ORDER BY channel_id
            """,
            [country.upper()],
        )
        channel_ids = [row[0] for row in cursor.fetchall()]
        return channel_ids[:limit] if limit > 0 else channel_ids
    finally:
        if cursor:
            cursor.close()
        db_handler.db_pool.putconn(conn)


def run(*, country: str = "VN", limit: int = 0) -> int:
    """Fetch and persist only missing thumbnails; return the updated count."""
    load_dotenv()
    os.environ["YOUTUBE_QUOTA_STAGE"] = "discovery"
    keys = [key for key in API_KEYS if key]
    if not keys:
        raise RuntimeError("No YouTube API key found in .env")

    started = time.perf_counter()
    open_db_connection()
    try:
        channel_ids = get_channel_ids_missing_thumbnails(country=country, limit=limit)
        print(f"Thumbnail candidates ({country.upper()}): {len(channel_ids)}")
        print(format_quota_snapshot(quota_snapshot("discovery")))
        if not channel_ids:
            return 0

        youtube = build_youtube_client(keys[0])
        updated = 0
        for start in range(0, len(channel_ids), BATCH_SIZE):
            batch = channel_ids[start:start + BATCH_SIZE]
            try:
                response: dict[str, Any] = rate_limited_request(
                    youtube.channels().list(part="snippet", id=",".join(batch), maxResults=BATCH_SIZE)
                )
            except QuotaBudgetExhausted:
                print("Quota discovery đã chạm giới hạn; giữ nguyên các batch chưa xử lý.")
                break

            rows = [
                {"channel_id": item["id"], "thumbnails": item.get("snippet", {}).get("thumbnails")}
                for item in response.get("items", [])
                if isinstance(item.get("snippet", {}).get("thumbnails"), dict)
            ]
            update_channel_thumbnails(rows)
            updated += len(rows)
            print(f"Thumbnail: {min(start + BATCH_SIZE, len(channel_ids))}/{len(channel_ids)} | updated={updated}")

        print(format_quota_snapshot(quota_snapshot("discovery")))
        return updated
    finally:
        close_db_connection()
        elapsed = time.perf_counter() - started
        print(f"Thumbnail backfill elapsed: {elapsed:.2f}s ({elapsed / 60:.2f} phút)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Backfill official YouTube channel thumbnails.")
    parser.add_argument("--country", default=os.getenv("CHANNEL_THUMBNAIL_COUNTRY", "VN"))
    parser.add_argument(
        "--limit",
        type=int,
        default=int(os.getenv("CHANNEL_THUMBNAIL_BACKFILL_LIMIT", "0")),
        help="Số kênh tối đa; 0 nghĩa là toàn bộ kênh thiếu thumbnail.",
    )
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit phải >= 0")
    run(country=args.country, limit=args.limit)
