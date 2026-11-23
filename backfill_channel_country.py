"""Backfill channel country for existing channels using official API data."""

from __future__ import annotations

import os
import time
from typing import Any

from dotenv import load_dotenv

from api_youtube import API_KEYS, build_youtube_client, rate_limited_request
from db_handler import (
    close_db_connection,
    open_db_connection,
    update_channel_countries,
)


BATCH_SIZE = 50


def get_all_channel_ids() -> list[str]:
    # Use a direct DB connection through the existing pool helper.
    import db_handler

    if not db_handler.db_pool:
        open_db_connection()
    conn = db_handler.db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT channel_id
            FROM youtube_channels
            WHERE channel_id IS NOT NULL
            ORDER BY channel_id;
        """)
        return [row[0] for row in cursor.fetchall()]
    finally:
        if cursor:
            cursor.close()
        db_handler.db_pool.putconn(conn)


def run() -> None:
    started = time.perf_counter()
    load_dotenv()
    if not API_KEYS:
        raise RuntimeError("No API key found in .env")

    max_channels = int(os.getenv("COUNTRY_BACKFILL_LIMIT", "0"))
    open_db_connection()
    try:
        channel_ids = get_all_channel_ids()
        if max_channels > 0:
            channel_ids = channel_ids[:max_channels]
        youtube = build_youtube_client(API_KEYS[0])

        updated = 0
        for start in range(0, len(channel_ids), BATCH_SIZE):
            batch = channel_ids[start:start + BATCH_SIZE]
            response: dict[str, Any] = rate_limited_request(
                youtube.channels().list(
                    part="snippet",
                    id=",".join(batch),
                    maxResults=BATCH_SIZE,
                )
            )
            rows = [
                {"channel_id": item["id"], "country": item.get("snippet", {}).get("country")}
                for item in response.get("items", [])
                if item.get("snippet", {}).get("country")
            ]
            update_channel_countries(rows)
            updated += len(rows)
            print(f"Processed {min(start + BATCH_SIZE, len(channel_ids))}/{len(channel_ids)} | updated={updated}")
    finally:
        close_db_connection()
        elapsed = time.perf_counter() - started
        print(f"⏱️ Country backfill elapsed: {elapsed:.2f}s ({elapsed / 60:.2f} phút)")


if __name__ == "__main__":
    run()
