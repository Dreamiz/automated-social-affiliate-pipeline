"""Copy cached official Channel avatars from local Postgres to Render Postgres.

The source stays the local operational database.  The destination must be
provided process-only through ``DATABASE_URL``; this script never stores or
prints that connection string.  It updates only ``metadata.thumbnails`` so a
dashboard visual refresh cannot alter content, comments, NLP, or crawl state.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg2
from dotenv import load_dotenv
from psycopg2.extras import Json, execute_batch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH_SIZE = 500


def _source_connection():
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", "123456"),
        connect_timeout=10,
    )


def _target_connection():
    database_url = os.getenv("DATABASE_URL", "").strip()
    if not database_url:
        raise RuntimeError("DATABASE_URL is required for the Render destination.")
    return psycopg2.connect(database_url, connect_timeout=15, sslmode="require")


def _source_rows(connection, country: str) -> Iterator[tuple[str, dict[str, Any]]]:
    with connection.cursor(name="render_thumbnail_source") as cursor:
        cursor.itersize = DEFAULT_BATCH_SIZE
        cursor.execute(
            """
            SELECT channel_id, metadata -> 'thumbnails' AS thumbnails
            FROM youtube_channels
            WHERE UPPER(COALESCE(country, '')) = UPPER(%s)
              AND COALESCE(
                    metadata #>> '{thumbnails,high,url}',
                    metadata #>> '{thumbnails,medium,url}',
                    metadata #>> '{thumbnails,default,url}',
                    ''
                  ) <> ''
            ORDER BY channel_id
            """,
            [country],
        )
        yield from cursor


def _update_batch(target, rows: list[tuple[str, dict[str, Any]]]) -> None:
    payload = [
        {"channel_id": channel_id, "thumbnails": Json(thumbnails)}
        for channel_id, thumbnails in rows
        if channel_id and isinstance(thumbnails, dict)
    ]
    if not payload:
        return
    try:
        with target.cursor() as cursor:
            execute_batch(
                cursor,
                """
                UPDATE youtube_channels
                SET metadata = jsonb_set(
                        COALESCE(metadata, '{}'::jsonb),
                        '{thumbnails}',
                        %(thumbnails)s::jsonb,
                        true
                    ),
                    updated_at = CURRENT_TIMESTAMP
                WHERE channel_id = %(channel_id)s;
                """,
                payload,
                page_size=DEFAULT_BATCH_SIZE,
            )
        target.commit()
    except Exception:
        target.rollback()
        raise


def sync(*, country: str, batch_size: int) -> int:
    source = _source_connection()
    target = _target_connection()
    try:
        copied = 0
        buffer: list[tuple[str, dict[str, Any]]] = []
        for row in _source_rows(source, country):
            buffer.append(row)
            if len(buffer) >= batch_size:
                _update_batch(target, buffer)
                copied += len(buffer)
                print(f"Channel avatar metadata synced: {copied}")
                buffer.clear()
        if buffer:
            _update_batch(target, buffer)
            copied += len(buffer)
        print(f"Completed channel avatar sync: {copied}")
        return copied
    finally:
        source.close()
        target.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sync cached Channel thumbnails to Render Postgres.")
    parser.add_argument("--country", default="VN")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    sync(country=args.country.strip().upper(), batch_size=args.batch_size)
