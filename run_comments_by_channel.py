"""Run bounded, round-robin comment ingestion across multiple channels.

For each channel, videos are processed sequentially in published_at order:
all comment pages for video A are fetched and saved before video B starts.
The worker pool only parallelizes different channels. Each run processes a
bounded number of channels so one large channel cannot dominate the dataset.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

import psycopg2
from dotenv import load_dotenv
from googleapiclient.errors import HttpError

from api_youtube import API_KEYS, build_youtube_client
from comments_ingestion import fetch_comments_page
from db_handler import (
    close_db_connection,
    get_comment_crawl_state,
    open_db_connection,
    save_comments_to_postgres,
    save_comment_crawl_state,
)
from quota_budget import (
    QuotaBudgetExhausted,
    close_quota_connection,
    format_quota_snapshot,
    quota_snapshot,
    validate_product_budget,
)


DEFAULT_MAX_CHANNEL_WORKERS = 5
DEFAULT_COMMENTS_PER_VIDEO = 100
DEFAULT_MAX_COMMENTS_PER_CHANNEL = 1000
DEFAULT_CHANNELS_PER_RUN = 10


def get_db_connection():
    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url:
        return psycopg2.connect(database_url, connect_timeout=10)
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "localhost"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "postgres"),
        user=os.getenv("DB_USER", "postgres"),
        password=os.getenv("DB_PASSWORD", "123456"),
    )


def get_channel_ids(max_channels: int, country: str = "VN") -> list[str]:
    """Select dashboard-eligible channels that still have unfinished comments.

    A terminal ``backfill_completed`` state means a content item's available
    comment pages were already handled (or comments are disabled).  Excluding
    it here prevents a new run from paying quota for the first page again.
    """
    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT c.channel_id
                FROM youtube_channels c
                LEFT JOIN youtube_comment_crawl_state s
                    ON s.channel_id = c.channel_id
                WHERE c.channel_id IS NOT NULL
                  AND UPPER(COALESCE(c.country, '')) = UPPER(%s)
                  AND (
                      EXISTS (SELECT 1 FROM videos v WHERE v.channel_id = c.channel_id)
                      OR EXISTS (
                          SELECT 1 FROM youtube_shorts s
                          WHERE s.channel_id = c.channel_id
                      )
                  )
                  AND EXISTS (
                      SELECT 1
                      FROM (
                          SELECT video_id FROM videos WHERE channel_id = c.channel_id
                          UNION ALL
                          SELECT video_id FROM youtube_shorts WHERE channel_id = c.channel_id
                      ) AS content
                      LEFT JOIN youtube_comment_crawl_state content_state
                          ON content_state.video_id = content.video_id
                      WHERE content_state.video_id IS NULL
                         OR NOT content_state.backfill_completed
                  )
                GROUP BY c.channel_id
                ORDER BY COALESCE(MAX(s.updated_at), TIMESTAMP 'epoch'), c.channel_id
            LIMIT %s;
            """, (country, max_channels))
            return [row[0] for row in cursor.fetchall()]


def get_video_ids(channel_id: str, country: str = "VN") -> list[tuple[str, str]]:
    """Return only unresolved content, with high-reach items first.

    This does not imply that view count equals comment count.  It is a stable
    prioritization signal available in the stored metadata, so important
    public content is not starved behind a long tail of newer uploads.
    """
    with get_db_connection() as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                SELECT v.video_id, 'video' AS source_type, v.published_at, v.view_count
                FROM videos v
                LEFT JOIN youtube_comment_crawl_state state ON state.video_id = v.video_id
                WHERE v.channel_id = %s
                  AND EXISTS (
                      SELECT 1 FROM youtube_channels c
                      WHERE c.channel_id = v.channel_id
                        AND UPPER(COALESCE(c.country, '')) = UPPER(%s)
                  )
                  AND (state.video_id IS NULL OR NOT state.backfill_completed)
                UNION ALL
                SELECT s.video_id, 'short' AS source_type, s.published_at, s.view_count
                FROM youtube_shorts s
                LEFT JOIN youtube_comment_crawl_state state ON state.video_id = s.video_id
                WHERE s.channel_id = %s
                  AND EXISTS (
                      SELECT 1 FROM youtube_channels c
                      WHERE c.channel_id = s.channel_id
                        AND UPPER(COALESCE(c.country, '')) = UPPER(%s)
                  )
                  AND (state.video_id IS NULL OR NOT state.backfill_completed)
                ORDER BY view_count DESC NULLS LAST, published_at DESC NULLS LAST, video_id;
            """, (channel_id, country, channel_id, country))
            return [(row[0], row[1]) for row in cursor.fetchall()]


def process_channel(
    channel_id: str,
    max_comments_per_channel: int,
    comments_per_video: int,
    country: str = "VN",
) -> dict[str, Any]:
    """Process one channel sequentially, video by video."""
    started = time.perf_counter()
    if not API_KEYS:
        raise RuntimeError("No authorized YouTube API key configured")

    youtube = build_youtube_client(API_KEYS[0])
    video_ids = get_video_ids(channel_id, country=country)
    remaining_comments = max_comments_per_channel
    saved_comments = 0
    skipped_videos = 0
    short_count = sum(1 for _, source_type in video_ids if source_type == "short")
    video_count = len(video_ids) - short_count
    print(
        f"[{channel_id}] targets={len(video_ids)} | "
        f"videos={video_count} | shorts={short_count} | "
        f"run_budget={remaining_comments}"
    )

    for position, (video_id, source_type) in enumerate(video_ids, start=1):
        if remaining_comments <= 0:
            break

        per_video_limit = min(comments_per_video, remaining_comments)
        state = get_comment_crawl_state(video_id)
        page_token = state.get("next_page_token")
        print(
            f"[{channel_id}] video {position}/{len(video_ids)} "
            f"{video_id} ({source_type}): max {per_video_limit} comments"
        )
        try:
            comments, next_page_token = fetch_comments_page(
                youtube,
                video_id,
                channel_id=channel_id,
                source_type=source_type,
                page_token=page_token,
                page_size=per_video_limit,
                order="time",
            )
        except HttpError as error:
            reason = ""
            try:
                reason = error.error_details[0].get("reason", "")
            except (AttributeError, IndexError, TypeError):
                reason = ""

            if reason in {"commentsDisabled", "videoNotFound"} or error.resp.status == 404:
                skipped_videos += 1
                # Persist terminal API errors so deleted/disabled videos are
                # not requested again on every future channel run.
                save_comment_crawl_state(
                    video_id,
                    channel_id,
                    source_type,
                    None,
                    backfill_completed=True,
                )
                print(f"[{channel_id}] skip {video_id}: {reason or error.resp.status}")
                continue
            raise
        if comments:
            save_comments_to_postgres(comments)
            saved_comments += len(comments)
            remaining_comments -= len(comments)

        save_comment_crawl_state(
            video_id,
            channel_id,
            source_type,
            next_page_token,
            backfill_completed=next_page_token is None,
        )

    return {
        "channel_id": channel_id,
        "videos": len(video_ids),
        "comments": saved_comments,
        "skipped_videos": skipped_videos,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }


def run() -> None:
    started = time.perf_counter()
    load_dotenv()
    # This direct entry point owns the comment half of the daily product
    # budget.  Keep it explicit so it cannot accidentally spend metadata's
    # reserved units when launched outside the product runner.
    os.environ["YOUTUBE_QUOTA_STAGE"] = "comments"
    validate_product_budget()
    if not API_KEYS:
        raise RuntimeError("No API key found in .env")

    max_channel_workers = int(os.getenv("COMMENT_CHANNEL_WORKERS", str(DEFAULT_MAX_CHANNEL_WORKERS)))
    comments_per_video = int(os.getenv("COMMENTS_PER_VIDEO", str(DEFAULT_COMMENTS_PER_VIDEO)))
    max_comments_per_channel = int(os.getenv("MAX_COMMENTS_PER_CHANNEL", str(DEFAULT_MAX_COMMENTS_PER_CHANNEL)))
    channels_per_run = int(os.getenv("CHANNELS_PER_RUN", str(DEFAULT_CHANNELS_PER_RUN)))
    country = os.getenv("CHANNEL_COUNTRY", "VN").strip() or "VN"

    open_db_connection()
    try:
        print(format_quota_snapshot(quota_snapshot("comments")))
        channels = get_channel_ids(channels_per_run, country=country)
        print(
            f"Selected {len(channels)} channels this run | "
            f"country={country} | "
            f"workers={max_channel_workers} | "
            f"max/channel={max_comments_per_channel} | "
            f"max/video={comments_per_video}"
        )

        with ThreadPoolExecutor(max_workers=max_channel_workers) as executor:
            futures = [
                executor.submit(
                    process_channel,
                    channel_id,
                    max_comments_per_channel,
                    comments_per_video,
                    country,
                )
                for channel_id in channels
            ]
            for future in as_completed(futures):
                try:
                    print(f"DONE: {future.result()}")
                except QuotaBudgetExhausted:
                    raise
                except Exception as error:
                    print(f"CHANNEL ERROR: {error}")
    finally:
        close_db_connection()
        try:
            print(format_quota_snapshot(quota_snapshot("comments")))
        except Exception as quota_error:
            print(f"QUOTA STATUS ERROR: {quota_error}")
        finally:
            close_quota_connection()
        elapsed = time.perf_counter() - started
        print(f"TOTAL ELAPSED: {elapsed:.2f}s ({elapsed / 60:.2f} min)")


if __name__ == "__main__":
    run()
