"""Read persisted NLP rows without coupling Django models to legacy composite keys."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from django.db import DatabaseError, connection


@dataclass(frozen=True)
class SourceSentimentRow:
    run_id: str
    comment_id: str
    video_id: str
    channel_id: str
    text: str
    final_sentiment: str
    sarcasm: bool
    mixed_sentiment: bool
    content_title: str
    content_category: str


def _rows_as_dicts(cursor: Any) -> list[dict[str, Any]]:
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def latest_completed_run_id() -> str | None:
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT run_id
                FROM sentiment_analysis_runs
                WHERE status = 'COMPLETED'
                ORDER BY finished_at DESC NULLS LAST, started_at DESC
                LIMIT 1
                """
            )
            row = cursor.fetchone()
            return str(row[0]) if row else None
    except DatabaseError:
        return None


def fetch_sentiment_rows(run_id: str, limit: int | None = None) -> list[SourceSentimentRow]:
    """Fetch a stable snapshot of one NLP run from the operational schema."""
    query = """
        SELECT
            result.run_id,
            result.comment_id,
            COALESCE(result.video_id, '') AS video_id,
            COALESCE(result.channel_id, '') AS channel_id,
            comment.text,
            result.final_sentiment,
            COALESCE(result.sarcasm, FALSE) AS sarcasm,
            COALESCE(result.mixed_sentiment, FALSE) AS mixed_sentiment,
            COALESCE(result.result_payload ->> 'video_title', '') AS content_title,
            COALESCE(result.result_payload ->> 'category', '') AS content_category
        FROM sentiment_comment_results AS result
        INNER JOIN youtube_comments AS comment ON comment.comment_id = result.comment_id
        WHERE result.run_id = %s
        ORDER BY result.comment_id
    """
    params: list[Any] = [run_id]
    if limit is not None:
        query += " LIMIT %s"
        params.append(limit)
    try:
        with connection.cursor() as cursor:
            cursor.execute(query, params)
            rows = _rows_as_dicts(cursor)
    except DatabaseError as error:
        raise RuntimeError(
            "Không đọc được dữ liệu NLP. Hãy chạy migrate và "
            "bootstrap_operational_schema, sau đó chạy pipeline NLP trước."
        ) from error
    return [
        SourceSentimentRow(
            run_id=str(row["run_id"]),
            comment_id=str(row["comment_id"]),
            video_id=str(row["video_id"] or ""),
            channel_id=str(row["channel_id"] or ""),
            text=str(row["text"] or ""),
            final_sentiment=str(row["final_sentiment"] or ""),
            sarcasm=bool(row["sarcasm"]),
            mixed_sentiment=bool(row["mixed_sentiment"]),
            content_title=str(row["content_title"] or ""),
            content_category=str(row["content_category"] or ""),
        )
        for row in rows
    ]


def latest_run_overview() -> dict[str, Any] | None:
    """Supply dashboard metrics while gracefully supporting an empty fresh DB."""
    run_id = latest_completed_run_id()
    if not run_id:
        return None
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT
                    COUNT(*) AS total_comments,
                    COUNT(*) FILTER (WHERE final_sentiment = 'POS') AS pos_count,
                    COUNT(*) FILTER (WHERE final_sentiment = 'NEG') AS neg_count,
                    COUNT(*) FILTER (WHERE final_sentiment = 'NEU') AS neu_count,
                    COUNT(*) FILTER (WHERE sarcasm = TRUE) AS sarcasm_count,
                    COUNT(*) FILTER (WHERE mixed_sentiment = TRUE) AS mixed_count,
                    COUNT(*) FILTER (WHERE manual_review_required = TRUE) AS review_count
                FROM sentiment_comment_results
                WHERE run_id = %s
                """,
                [run_id],
            )
            columns = [column[0] for column in cursor.description]
            summary = dict(zip(columns, cursor.fetchone()))
    except DatabaseError:
        return None
    return {"run_id": run_id, **{key: int(value or 0) for key, value in summary.items()}}
