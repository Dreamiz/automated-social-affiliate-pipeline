"""Copy the existing country-scoped YouTube corpus into a managed Postgres.

This is an additive, resumable bootstrap for a fresh Render database.  It
avoids re-crawling YouTube and therefore does not consume API quota.  It copies
only the operational data required by the product pipeline:

    VN channels -> their videos/Shorts -> their comments/crawl state

The source uses local ``DB_*`` variables.  The destination is read from the
process-only ``DATABASE_URL`` environment variable; the script never writes a
connection string to a file or prints it.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg2
from psycopg2.extras import Json, execute_values
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH_SIZE = 500


@dataclass(frozen=True)
class TablePlan:
    name: str
    columns: tuple[str, ...]
    primary_key: str
    source_query: str
    json_columns: tuple[str, ...] = ()


TABLE_PLANS = (
    TablePlan(
        name="youtube_channels",
        columns=(
            "channel_id", "category", "name", "country", "subscribers",
            "views", "videos", "metadata", "crawl_status", "updated_at",
        ),
        primary_key="channel_id",
        json_columns=("metadata",),
        source_query="""
            SELECT c.channel_id, c.category, c.name, c.country, c.subscribers,
                   c.views, c.videos, c.metadata, c.crawl_status, c.updated_at
            FROM youtube_channels AS c
            WHERE UPPER(COALESCE(c.country, '')) = UPPER(%s)
            ORDER BY c.channel_id
        """,
    ),
    TablePlan(
        name="videos",
        columns=(
            "video_id", "channel_id", "title", "description", "category", "duration",
            "view_count", "like_count", "published_at", "created_at", "updated_at",
        ),
        primary_key="video_id",
        source_query="""
            SELECT v.video_id, v.channel_id, v.title, v.description, v.category, v.duration,
                   v.view_count, v.like_count, v.published_at, v.created_at, v.updated_at
            FROM videos AS v
            JOIN youtube_channels AS c ON c.channel_id = v.channel_id
            WHERE UPPER(COALESCE(c.country, '')) = UPPER(%s)
            ORDER BY v.video_id
        """,
    ),
    TablePlan(
        name="youtube_shorts",
        columns=(
            "video_id", "channel_id", "title", "description", "category", "duration",
            "view_count", "like_count", "published_at", "created_at", "updated_at",
        ),
        primary_key="video_id",
        source_query="""
            SELECT s.video_id, s.channel_id, s.title, s.description, s.category, s.duration,
                   s.view_count, s.like_count, s.published_at, s.created_at, s.updated_at
            FROM youtube_shorts AS s
            JOIN youtube_channels AS c ON c.channel_id = s.channel_id
            WHERE UPPER(COALESCE(c.country, '')) = UPPER(%s)
            ORDER BY s.video_id
        """,
    ),
    TablePlan(
        name="youtube_comments",
        columns=(
            "comment_id", "video_id", "channel_id", "source_type",
            "parent_comment_id", "author_channel_id", "text", "like_count",
            "published_at", "updated_at", "is_reply", "created_at",
        ),
        primary_key="comment_id",
        source_query="""
            SELECT cm.comment_id, cm.video_id, cm.channel_id, cm.source_type,
                   cm.parent_comment_id, cm.author_channel_id, cm.text,
                   cm.like_count, cm.published_at, cm.updated_at,
                   cm.is_reply, cm.created_at
            FROM youtube_comments AS cm
            JOIN youtube_channels AS c ON c.channel_id = cm.channel_id
            WHERE UPPER(COALESCE(c.country, '')) = UPPER(%s)
            ORDER BY cm.comment_id
        """,
    ),
    TablePlan(
        name="youtube_comment_crawl_state",
        columns=(
            "video_id", "channel_id", "source_type", "next_page_token",
            "backfill_completed", "updated_at",
        ),
        primary_key="video_id",
        source_query="""
            SELECT state.video_id, state.channel_id, state.source_type,
                   state.next_page_token, state.backfill_completed, state.updated_at
            FROM youtube_comment_crawl_state AS state
            JOIN youtube_channels AS c ON c.channel_id = state.channel_id
            WHERE UPPER(COALESCE(c.country, '')) = UPPER(%s)
            ORDER BY state.video_id
        """,
    ),
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bootstrap country-scoped YouTube data from local Postgres to DATABASE_URL."
    )
    parser.add_argument("--country", default="VN", help="snippet.country to copy (default: VN)")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--dry-run", action="store_true", help="Count source rows only; write nothing.")
    return parser.parse_args()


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
        raise RuntimeError("DATABASE_URL is required for the managed Postgres destination.")
    return psycopg2.connect(database_url, connect_timeout=15, sslmode="require")


def _target_relation_exists(connection, table_name: str) -> bool:
    with connection.cursor() as cursor:
        cursor.execute("SELECT to_regclass(%s)", (f"public.{table_name}",))
        return cursor.fetchone()[0] is not None


def _ensure_content_document_columns(connection) -> None:
    """Keep corpus transfer compatible with databases created before Content RAG."""
    with connection.cursor() as cursor:
        cursor.execute("""
            ALTER TABLE videos
                ADD COLUMN IF NOT EXISTS description TEXT NOT NULL DEFAULT '';
            ALTER TABLE videos
                ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP;
            ALTER TABLE youtube_shorts
                ADD COLUMN IF NOT EXISTS description TEXT NOT NULL DEFAULT '';
            ALTER TABLE youtube_shorts
                ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP;
        """)
    connection.commit()


def _prepare_rows(
    rows: Iterable[tuple[Any, ...]],
    columns: tuple[str, ...],
    json_columns: tuple[str, ...],
) -> list[tuple[Any, ...]]:
    json_indexes = {columns.index(column) for column in json_columns}
    prepared: list[tuple[Any, ...]] = []
    for row in rows:
        prepared.append(tuple(
            Json(value) if index in json_indexes and value is not None else value
            for index, value in enumerate(row)
        ))
    return prepared


def _upsert_statement(plan: TablePlan) -> str:
    columns = ", ".join(plan.columns)
    updates = ", ".join(
        f"{column} = EXCLUDED.{column}"
        for column in plan.columns
        if column != plan.primary_key
    )
    return (
        f"INSERT INTO {plan.name} ({columns}) VALUES %s "
        f"ON CONFLICT ({plan.primary_key}) DO UPDATE SET {updates}"
    )


def _source_count(connection, plan: TablePlan, country: str) -> int:
    with connection.cursor() as cursor:
        cursor.execute(f"SELECT COUNT(*) FROM ({plan.source_query}) AS scoped", (country,))
        return int(cursor.fetchone()[0])


def copy_plan(
    source_connection,
    target_connection,
    plan: TablePlan,
    country: str,
    batch_size: int,
    *,
    dry_run: bool,
) -> int:
    expected = _source_count(source_connection, plan, country)
    print(f"{plan.name}: source={expected}")
    if dry_run or expected == 0:
        return expected

    if not _target_relation_exists(target_connection, plan.name):
        raise RuntimeError(
            f"Target is missing {plan.name}. Run python manage.py bootstrap_operational_schema first."
        )

    copied = 0
    statement = _upsert_statement(plan)
    with source_connection.cursor(name=f"copy_{plan.name}") as source_cursor:
        source_cursor.itersize = batch_size
        source_cursor.execute(plan.source_query, (country,))
        while rows := source_cursor.fetchmany(batch_size):
            prepared = _prepare_rows(rows, plan.columns, plan.json_columns)
            try:
                with target_connection.cursor() as target_cursor:
                    execute_values(target_cursor, statement, prepared, page_size=batch_size)
                target_connection.commit()
            except Exception:
                target_connection.rollback()
                raise
            copied += len(prepared)
            print(f"  copied {copied}/{expected}")
    return copied


def main() -> None:
    args = _parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    country = args.country.strip().upper()
    if not country:
        raise ValueError("--country must not be blank")

    source = _source_connection()
    target = _target_connection()
    try:
        _ensure_content_document_columns(source)
        _ensure_content_document_columns(target)
        print(
            f"Bootstrap corpus | country={country} | dry_run={args.dry_run} | "
            f"batch_size={args.batch_size}"
        )
        copied = {
            plan.name: copy_plan(
                source, target, plan, country, args.batch_size, dry_run=args.dry_run
            )
            for plan in TABLE_PLANS
        }
        print("Completed:", copied)
    finally:
        source.close()
        target.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"Bootstrap failed: {error}", file=sys.stderr)
        raise
