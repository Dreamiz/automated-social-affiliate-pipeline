"""Read operational YouTube/NLP rows without coupling Django models to legacy keys.

The raw ingestion tables intentionally stay outside Django migrations because they are
also written by the GPU worker and the Airflow jobs. This repository is the small,
read-only boundary used by the dashboard. Every public reader degrades to an empty
result when a fresh database has not yet been bootstrapped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final, Iterable

from django.db import DatabaseError, connection


CONTENT_SOURCES: Final[dict[str, tuple[str, str]]] = {
    "video": ("videos", "Video"),
    "short": ("youtube_shorts", "Short"),
}

CHANNEL_FILTERS: Final[frozenset[str]] = frozenset({"video", "short", "empty", "comments"})


@dataclass(frozen=True)
class SourceSentimentRow:
    run_id: str
    comment_id: str
    video_id: str
    channel_id: str
    source_type: str
    text: str
    final_sentiment: str
    sarcasm: bool
    mixed_sentiment: bool
    content_title: str
    content_category: str
    content_description: str
    channel_name: str = ""


def _rows_as_dicts(cursor: Any) -> list[dict[str, Any]]:
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]


def _query_rows(query: str, params: list[Any] | tuple[Any, ...]) -> list[dict[str, Any]]:
    with connection.cursor() as cursor:
        cursor.execute(query, params)
        return _rows_as_dicts(cursor)


def _query_one(query: str, params: list[Any] | tuple[Any, ...]) -> dict[str, Any] | None:
    rows = _query_rows(query, params)
    return rows[0] if rows else None


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _normalise_search(value: str | None) -> str:
    """Keep free-text explorer searches short, predictable and parameterised."""
    return " ".join(str(value or "").split())[:100]


def _normalise_channel_filters(filters: Iterable[str] | None) -> frozenset[str]:
    """Accept dashboard filters while preserving the historic content-only default."""
    if filters is None:
        return frozenset({"video", "short"})
    return frozenset(str(value).lower() for value in (filters or ()) if str(value).lower() in CHANNEL_FILTERS)


def _channel_filter_sql(
    filters: Iterable[str] | None,
    *,
    video_count: str,
    short_count: str,
    comment_count: str,
) -> str:
    """Return a safe SQL predicate for the channel explorer's checkbox filters."""
    selected = _normalise_channel_filters(filters)
    content_choices: list[str] = []
    if "video" in selected:
        content_choices.append(f"{video_count} > 0")
    if "short" in selected:
        content_choices.append(f"{short_count} > 0")
    if "empty" in selected:
        content_choices.append(f"({video_count} = 0 AND {short_count} = 0)")

    predicates: list[str] = []
    if content_choices:
        predicates.append("(" + " OR ".join(content_choices) + ")")
    if "comments" in selected:
        predicates.append(f"{comment_count} > 0")
    return " AND ".join(predicates) if predicates else "TRUE"


def _normalise_rows(rows: list[dict[str, Any]], integer_fields: tuple[str, ...]) -> list[dict[str, Any]]:
    for row in rows:
        for field in integer_fields:
            row[field] = _as_int(row.get(field))
    return rows


def _source(source_type: str) -> tuple[str, str]:
    try:
        return CONTENT_SOURCES[source_type]
    except KeyError as error:
        raise ValueError("source_type phải là 'video' hoặc 'short'.") from error


def latest_completed_run_id() -> str | None:
    try:
        row = _query_one(
            """
            SELECT run_id
            FROM sentiment_analysis_runs
            WHERE status = 'COMPLETED'
            ORDER BY finished_at DESC NULLS LAST, started_at DESC
            LIMIT 1
            """,
            [],
        )
        return str(row["run_id"]) if row else None
    except DatabaseError:
        return None


def latest_run_overview() -> dict[str, Any] | None:
    """Supply NLP metrics while gracefully supporting an empty fresh database."""
    run_id = latest_completed_run_id()
    if not run_id:
        return None
    try:
        summary = _query_one(
            """
            SELECT
                COUNT(*) AS total_comments,
                SUM(CASE WHEN final_sentiment = 'POS' THEN 1 ELSE 0 END) AS pos_count,
                SUM(CASE WHEN final_sentiment = 'NEG' THEN 1 ELSE 0 END) AS neg_count,
                SUM(CASE WHEN final_sentiment = 'NEU' THEN 1 ELSE 0 END) AS neu_count,
                SUM(CASE WHEN sarcasm IS TRUE THEN 1 ELSE 0 END) AS sarcasm_count,
                SUM(CASE WHEN mixed_sentiment IS TRUE THEN 1 ELSE 0 END) AS mixed_count,
                SUM(CASE WHEN manual_review_required IS TRUE THEN 1 ELSE 0 END) AS review_count
            FROM sentiment_comment_results
            WHERE run_id = %s
            """,
            [run_id],
        )
    except DatabaseError:
        return None
    if summary is None:
        return None
    return {"run_id": run_id, **{key: _as_int(value) for key, value in summary.items()}}


def fetch_corpus_scope(
    country: str = "VN",
    *,
    search: str | None = None,
    filters: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Return displayed-source coverage, optionally scoped to a channel search."""
    country = (country or "VN").upper()
    search = _normalise_search(search)
    search_pattern = f"%{search}%"
    coverage_filter = _channel_filter_sql(
        filters,
        video_count="coverage.video_count",
        short_count="coverage.short_count",
        comment_count="coverage.comment_count",
    )
    try:
        row = _query_one(
            """
            WITH matching_channels AS (
                SELECT channel.channel_id
                FROM youtube_channels channel
                WHERE UPPER(COALESCE(channel.country, '')) = %s
                  AND (
                      %s = ''
                      OR channel.name ILIKE %s
                      OR channel.channel_id ILIKE %s
                  )
            ),
            channel_coverage AS (
                SELECT
                    channel.channel_id,
                    (SELECT COUNT(*) FROM videos video WHERE video.channel_id = channel.channel_id) AS video_count,
                    (SELECT COUNT(*) FROM youtube_shorts short WHERE short.channel_id = channel.channel_id) AS short_count,
                    (SELECT COUNT(*) FROM youtube_comments comment WHERE comment.channel_id = channel.channel_id) AS comment_count,
                    (SELECT COUNT(*) FROM youtube_comments comment
                     WHERE comment.channel_id = channel.channel_id
                       AND LOWER(COALESCE(comment.source_type, '')) = 'video') AS video_comment_count,
                    (SELECT COUNT(*) FROM youtube_comments comment
                     WHERE comment.channel_id = channel.channel_id
                       AND LOWER(COALESCE(comment.source_type, '')) = 'short') AS short_comment_count
                FROM matching_channels channel
            ),
            displayed_channels AS (
                SELECT coverage.*
                FROM channel_coverage coverage
                WHERE """ + coverage_filter + """
            )
            SELECT
                (SELECT COUNT(*) FROM displayed_channels) AS channel_count,
                COALESCE((SELECT SUM(video_count) FROM displayed_channels), 0) AS video_count,
                COALESCE((SELECT SUM(short_count) FROM displayed_channels), 0) AS short_count,
                COALESCE((SELECT SUM(comment_count) FROM displayed_channels), 0) AS comment_count,
                COALESCE((SELECT SUM(video_comment_count) FROM displayed_channels), 0) AS video_comment_count,
                COALESCE((SELECT SUM(short_comment_count) FROM displayed_channels), 0) AS short_comment_count
            """,
            [country, search, search_pattern, search_pattern],
        )
    except DatabaseError:
        return {
            "available": False,
            "country": country,
            "channel_count": 0,
            "video_count": 0,
            "short_count": 0,
            "comment_count": 0,
            "video_comment_count": 0,
            "short_comment_count": 0,
        }
    row = row or {}
    return {
        "available": True,
        "country": country,
        "channel_count": _as_int(row.get("channel_count")),
        "video_count": _as_int(row.get("video_count")),
        "short_count": _as_int(row.get("short_count")),
        "comment_count": _as_int(row.get("comment_count")),
        "video_comment_count": _as_int(row.get("video_comment_count")),
        "short_comment_count": _as_int(row.get("short_comment_count")),
    }


def fetch_matching_channel_ids(
    country: str = "VN",
    *,
    search: str = "",
    filters: Iterable[str] | None = None,
) -> list[str] | None:
    """Return all filtered Channel IDs matching an explorer query.

    ``None`` deliberately means no query filter.  An empty list means a query was
    supplied but found no eligible Channel, so callers can distinguish the two
    cases when filtering optional intent/recommendation records.
    """
    search = _normalise_search(search)
    selected_filters = _normalise_channel_filters(filters)
    if not search and selected_filters == frozenset({"video", "short"}):
        return None

    country = (country or "VN").upper()
    search_pattern = f"%{search}%"
    coverage_filter = _channel_filter_sql(
        selected_filters,
        video_count="coverage.video_count",
        short_count="coverage.short_count",
        comment_count="coverage.comment_count",
    )
    try:
        rows = _query_rows(
            f"""
            WITH matching_channels AS (
                SELECT channel.channel_id
                FROM youtube_channels channel
                WHERE UPPER(COALESCE(channel.country, '')) = %s
                  AND (%s = '' OR channel.name ILIKE %s OR channel.channel_id ILIKE %s)
            ), channel_coverage AS (
                SELECT
                    channel.channel_id,
                    (SELECT COUNT(*) FROM videos video WHERE video.channel_id = channel.channel_id) AS video_count,
                    (SELECT COUNT(*) FROM youtube_shorts short WHERE short.channel_id = channel.channel_id) AS short_count,
                    (SELECT COUNT(*) FROM youtube_comments comment WHERE comment.channel_id = channel.channel_id) AS comment_count
                FROM matching_channels channel
            )
            SELECT coverage.channel_id
            FROM channel_coverage coverage
            WHERE """ + coverage_filter + """
            ORDER BY coverage.channel_id ASC
            """,
            [country, search, search_pattern, search_pattern],
        )
    except DatabaseError:
        return []
    return [str(row["channel_id"]) for row in rows if row.get("channel_id")]


def fetch_channel_suggestions(
    *,
    country: str = "VN",
    search: str = "",
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Find a compact eligible channel list for the dashboard typeahead.

    This read-only query never calls YouTube and only returns channels that already
    have a Video or a Short, matching the scope of the explorer table.
    """
    country = (country or "VN").upper()
    search = " ".join(str(search or "").split())[:100]
    if len(search) < 2:
        return []
    limit = min(10, max(1, int(limit)))
    pattern = f"%{search}%"
    prefix = f"{search}%"
    try:
        rows = _query_rows(
            """
            SELECT
                channel.channel_id,
                channel.name,
                COALESCE(
                    channel.metadata #>> '{thumbnails,high,url}',
                    channel.metadata #>> '{thumbnails,medium,url}',
                    channel.metadata #>> '{thumbnails,default,url}',
                    ''
                ) AS thumbnail_url,
                (SELECT COUNT(*) FROM videos video WHERE video.channel_id = channel.channel_id) AS video_count,
                (SELECT COUNT(*) FROM youtube_shorts short WHERE short.channel_id = channel.channel_id) AS short_count
            FROM youtube_channels channel
            WHERE channel.country = %s
              AND (channel.name ILIKE %s OR channel.channel_id ILIKE %s)
              AND (
                  EXISTS (SELECT 1 FROM videos video WHERE video.channel_id = channel.channel_id)
                  OR EXISTS (SELECT 1 FROM youtube_shorts short WHERE short.channel_id = channel.channel_id)
              )
            ORDER BY
                CASE WHEN channel.name ILIKE %s THEN 0 ELSE 1 END,
                CASE WHEN channel.name ILIKE %s THEN 0 ELSE 1 END,
                channel.name ASC,
                channel.channel_id ASC
            LIMIT %s
            """,
            [country, pattern, pattern, search, prefix, limit],
        )
    except DatabaseError:
        return []
    for row in rows:
        row["name"] = str(row.get("name") or "Kênh chưa đặt tên")
        row["thumbnail_url"] = str(row.get("thumbnail_url") or "")
        row["video_count"] = _as_int(row.get("video_count"))
        row["short_count"] = _as_int(row.get("short_count"))
    return rows


def fetch_channel_status_inputs(country: str = "VN") -> list[dict[str, Any]]:
    """Read current channel metrics for category-relative status classification."""
    try:
        return _query_rows(
            """SELECT channel_id, category, views, subscribers
               FROM youtube_channels
               WHERE UPPER(COALESCE(country, '')) = %s""",
            [(country or "VN").upper()],
        )
    except DatabaseError:
        return []


def fetch_channel_page(
    *,
    run_id: str | None,
    country: str = "VN",
    search: str = "",
    filters: Iterable[str] | None = None,
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    """Fetch the channel drill-down table with counts and current NLP evidence."""
    country = (country or "VN").upper()
    page = max(1, int(page))
    page_size = min(100, max(10, int(page_size)))
    offset = (page - 1) * page_size
    selected_run = run_id or ""
    search = _normalise_search(search)
    search_pattern = f"%{search}%"
    coverage_filter = _channel_filter_sql(
        filters,
        video_count="COALESCE(video_counts.video_count, 0)",
        short_count="COALESCE(short_counts.short_count, 0)",
        comment_count="COALESCE(comment_counts.comment_count, 0)",
    )
    try:
        total_row = _query_one(
            f"""
            WITH video_counts AS (
                SELECT channel_id, COUNT(*) AS video_count FROM videos GROUP BY channel_id
            ), short_counts AS (
                SELECT channel_id, COUNT(*) AS short_count FROM youtube_shorts GROUP BY channel_id
            ), comment_counts AS (
                SELECT channel_id, COUNT(*) AS comment_count FROM youtube_comments GROUP BY channel_id
            )
            SELECT COUNT(*) AS total
            FROM youtube_channels channel
            LEFT JOIN video_counts ON video_counts.channel_id = channel.channel_id
            LEFT JOIN short_counts ON short_counts.channel_id = channel.channel_id
            LEFT JOIN comment_counts ON comment_counts.channel_id = channel.channel_id
            WHERE UPPER(COALESCE(channel.country, '')) = %s
              AND """ + coverage_filter + """
              AND (
                  %s = ''
                  OR channel.name ILIKE %s
                  OR channel.channel_id ILIKE %s
              )
            """,
            [country, search, search_pattern, search_pattern],
        )
        rows = _query_rows(
            """
            WITH
            video_counts AS (
                SELECT channel_id, COUNT(*) AS video_count
                FROM videos
                GROUP BY channel_id
            ),
            short_counts AS (
                SELECT channel_id, COUNT(*) AS short_count
                FROM youtube_shorts
                GROUP BY channel_id
            ),
            comment_counts AS (
                SELECT
                    channel_id,
                    COUNT(*) AS comment_count,
                    SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'video' THEN 1 ELSE 0 END) AS video_comment_count,
                    SUM(CASE WHEN LOWER(COALESCE(source_type, '')) = 'short' THEN 1 ELSE 0 END) AS short_comment_count
                FROM youtube_comments
                GROUP BY channel_id
            ),
            label_counts AS (
                SELECT channel_id, final_sentiment, COUNT(*) AS label_count
                FROM sentiment_comment_results
                WHERE run_id = %s AND COALESCE(channel_id, '') <> ''
                GROUP BY channel_id, final_sentiment
            ),
            ranked_labels AS (
                SELECT channel_id, final_sentiment, label_count,
                       ROW_NUMBER() OVER (
                           PARTITION BY channel_id
                           ORDER BY label_count DESC, final_sentiment ASC
                       ) AS label_rank
                FROM label_counts
            ),
            final_labels AS (
                SELECT channel_id, final_sentiment AS final_label,
                       label_count AS labelled_comment_count
                FROM ranked_labels
                WHERE label_rank = 1
            )
            SELECT
                channel.channel_id,
                channel.name,
                COALESCE(
                    channel.metadata #>> '{thumbnails,high,url}',
                    channel.metadata #>> '{thumbnails,medium,url}',
                    channel.metadata #>> '{thumbnails,default,url}',
                    ''
                ) AS thumbnail_url,
                COALESCE(channel.category, '') AS category,
                COALESCE(channel.views, 0) AS total_views,
                COALESCE(channel.subscribers, 0) AS subscribers,
                COALESCE(video_counts.video_count, 0) AS video_count,
                COALESCE(short_counts.short_count, 0) AS short_count,
                COALESCE(comment_counts.comment_count, 0) AS comment_count,
                COALESCE(comment_counts.video_comment_count, 0) AS video_comment_count,
                COALESCE(comment_counts.short_comment_count, 0) AS short_comment_count,
                COALESCE(final_labels.final_label, '') AS final_label,
                COALESCE(final_labels.labelled_comment_count, 0) AS labelled_comment_count
            FROM youtube_channels channel
            LEFT JOIN video_counts ON video_counts.channel_id = channel.channel_id
            LEFT JOIN short_counts ON short_counts.channel_id = channel.channel_id
            LEFT JOIN comment_counts ON comment_counts.channel_id = channel.channel_id
            LEFT JOIN final_labels ON final_labels.channel_id = channel.channel_id
            WHERE UPPER(COALESCE(channel.country, '')) = %s
              AND """ + coverage_filter + """
              AND (
                  %s = ''
                  OR channel.name ILIKE %s
                  OR channel.channel_id ILIKE %s
              )
            ORDER BY COALESCE(comment_counts.comment_count, 0) DESC,
                     (COALESCE(video_counts.video_count, 0) + COALESCE(short_counts.short_count, 0)) DESC,
                     channel.views DESC, channel.subscribers DESC, channel.name ASC
            LIMIT %s OFFSET %s
            """,
            [selected_run, country, search, search_pattern, search_pattern, page_size, offset],
        )
    except DatabaseError:
        return {"available": False, "items": [], "total": 0, "page": page, "page_size": page_size}

    for item in _normalise_rows(
        rows,
        (
            "total_views", "subscribers", "video_count", "short_count", "comment_count",
            "video_comment_count", "short_comment_count",
            "labelled_comment_count",
        ),
    ):
        item["intent_signal_count"] = 0
        item["affiliate_ready_count"] = 0
        item["label_display"] = {
            "POS": "Tích cực",
            "NEG": "Tiêu cực",
            "NEU": "Trung lập/thông tin",
        }.get(item["final_label"], "Đang phân tích")
    return {
        "available": True,
        "items": rows,
        "total": _as_int((total_row or {}).get("total")),
        "page": page,
        "page_size": page_size,
    }


def fetch_channel(channel_id: str, run_id: str | None) -> dict[str, Any] | None:
    """Return one channel and its aggregate counts for its detail page."""
    selected_run = run_id or ""
    try:
        row = _query_one(
            """
            SELECT
                channel.channel_id,
                channel.name,
                COALESCE(
                    channel.metadata #>> '{thumbnails,high,url}',
                    channel.metadata #>> '{thumbnails,medium,url}',
                    channel.metadata #>> '{thumbnails,default,url}',
                    ''
                ) AS thumbnail_url,
                COALESCE(channel.category, '') AS category,
                COALESCE(channel.country, '') AS country,
                COALESCE(channel.views, 0) AS total_views,
                COALESCE(channel.subscribers, 0) AS subscribers,
                (SELECT COUNT(*) FROM videos WHERE channel_id = channel.channel_id) AS video_count,
                (SELECT COUNT(*) FROM youtube_shorts WHERE channel_id = channel.channel_id) AS short_count,
                (SELECT COUNT(*) FROM youtube_comments WHERE channel_id = channel.channel_id) AS comment_count,
                (SELECT COUNT(*) FROM youtube_comments
                 WHERE channel_id = channel.channel_id
                   AND LOWER(COALESCE(source_type, '')) = 'video') AS video_comment_count,
                (SELECT COUNT(*) FROM youtube_comments
                 WHERE channel_id = channel.channel_id
                   AND LOWER(COALESCE(source_type, '')) = 'short') AS short_comment_count,
                COALESCE((
                    SELECT final_sentiment
                    FROM sentiment_comment_results result
                    WHERE result.run_id = %s AND result.channel_id = channel.channel_id
                    GROUP BY final_sentiment
                    ORDER BY COUNT(*) DESC, final_sentiment ASC
                    LIMIT 1
                ), '') AS final_label,
                0 AS intent_signal_count,
                0 AS affiliate_ready_count
            FROM youtube_channels channel
            WHERE channel.channel_id = %s
            """,
            [selected_run, channel_id],
        )
    except DatabaseError:
        return None
    if row is None:
        return None
    _normalise_rows(
        [row],
        (
            "total_views", "subscribers", "video_count", "short_count", "comment_count",
            "video_comment_count", "short_comment_count",
            "intent_signal_count", "affiliate_ready_count",
        ),
    )
    row["label_display"] = {"POS": "Tích cực", "NEG": "Tiêu cực", "NEU": "Trung lập/thông tin"}.get(
        row["final_label"], "Đang phân tích"
    )
    return row


def fetch_content_page(
    *,
    channel_id: str,
    source_type: str,
    run_id: str | None,
    search: str = "",
    sort: str = "views_desc",
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    """List a channel's Videos or Shorts. The table name is always whitelisted."""
    table, source_name = _source(source_type)
    page = max(1, int(page))
    page_size = min(100, max(1, int(page_size)))
    offset = (page - 1) * page_size
    selected_run = run_id or ""
    search = _normalise_search(search)
    search_pattern = f"%{search}%"
    order_by = {
        "newest": "item.published_at DESC NULLS LAST, item.view_count DESC, item.title ASC",
        "views_desc": "item.view_count DESC, item.published_at DESC NULLS LAST, item.title ASC",
        "views_asc": "item.view_count ASC, item.published_at DESC NULLS LAST, item.title ASC",
        "comments_desc": "COALESCE(comment_counts.comment_count, 0) DESC, item.published_at DESC NULLS LAST, item.title ASC",
        "comments_asc": "COALESCE(comment_counts.comment_count, 0) ASC, item.published_at DESC NULLS LAST, item.title ASC",
    }.get(sort, "item.view_count DESC, item.published_at DESC NULLS LAST, item.title ASC")
    try:
        total_row = _query_one(
            f"""
            SELECT COUNT(*) AS total
            FROM {table} item
            WHERE item.channel_id = %s
              AND (%s = '' OR item.title ILIKE %s OR item.video_id ILIKE %s)
            """,
            [channel_id, search, search_pattern, search_pattern],
        )
        rows = _query_rows(
            f"""
            WITH comment_counts AS (
                SELECT video_id, COUNT(*) AS comment_count
                FROM youtube_comments
                WHERE channel_id = %s AND source_type = %s
                GROUP BY video_id
            ),
            label_counts AS (
                SELECT video_id, final_sentiment, COUNT(*) AS label_count
                FROM sentiment_comment_results
                WHERE run_id = %s AND channel_id = %s
                GROUP BY video_id, final_sentiment
            ),
            ranked_labels AS (
                SELECT video_id, final_sentiment,
                       ROW_NUMBER() OVER (
                           PARTITION BY video_id
                           ORDER BY label_count DESC, final_sentiment ASC
                       ) AS label_rank
                FROM label_counts
            ),
            sentiment_counts AS (
                SELECT
                    result.video_id,
                    COUNT(*) FILTER (WHERE result.final_sentiment = 'POS') AS pos_count,
                    COUNT(*) FILTER (WHERE result.final_sentiment = 'NEU') AS neu_count,
                    COUNT(*) FILTER (WHERE result.final_sentiment = 'NEG') AS neg_count
                FROM sentiment_comment_results result
                JOIN youtube_comments comment ON comment.comment_id = result.comment_id
                  AND comment.video_id = result.video_id AND comment.channel_id = result.channel_id
                  AND comment.source_type = %s
                WHERE result.run_id = %s AND result.channel_id = %s
                GROUP BY result.video_id
            )
            SELECT
                item.video_id,
                item.channel_id,
                item.title,
                COALESCE(item.category, '') AS category,
                COALESCE(item.duration, 0) AS duration,
                COALESCE(item.view_count, 0) AS view_count,
                COALESCE(item.like_count, 0) AS like_count,
                item.published_at,
                COALESCE(comment_counts.comment_count, 0) AS comment_count,
                COALESCE(sentiment_counts.pos_count, 0) AS pos_count,
                COALESCE(sentiment_counts.neu_count, 0) AS neu_count,
                COALESCE(sentiment_counts.neg_count, 0) AS neg_count,
                COALESCE(ranked_labels.final_sentiment, '') AS final_label
            FROM {table} item
            LEFT JOIN comment_counts ON comment_counts.video_id = item.video_id
            LEFT JOIN ranked_labels ON ranked_labels.video_id = item.video_id AND ranked_labels.label_rank = 1
            LEFT JOIN sentiment_counts ON sentiment_counts.video_id = item.video_id
            WHERE item.channel_id = %s
              AND (%s = '' OR item.title ILIKE %s OR item.video_id ILIKE %s)
            ORDER BY {order_by}
            LIMIT %s OFFSET %s
            """,
            [
                channel_id,
                source_type,
                selected_run,
                channel_id,
                source_type,
                selected_run,
                channel_id,
                channel_id,
                search,
                search_pattern,
                search_pattern,
                page_size,
                offset,
            ],
        )
    except DatabaseError:
        return {
            "available": False,
            "items": [],
            "total": 0,
            "page": page,
            "page_size": page_size,
            "source_name": source_name,
        }
    _normalise_rows(rows, ("duration", "view_count", "like_count", "comment_count", "pos_count", "neu_count", "neg_count"))
    for item in rows:
        sentiment_total = item["pos_count"] + item["neu_count"] + item["neg_count"]
        item["sentiment_total"] = sentiment_total
        item["pending_count"] = max(0, item["comment_count"] - sentiment_total)
        denominator = item["comment_count"]
        for label in ("pos", "neu", "neg", "pending"):
            count = item[f"{label}_count"]
            item[f"{label}_percent"] = round((count / denominator) * 100, 1) if denominator else 0
        item["label_display"] = {"POS": "Tích cực", "NEG": "Tiêu cực", "NEU": "Trung lập/thông tin"}.get(
            item["final_label"], "Đang phân tích"
        )
    return {
        "available": True,
        "items": rows,
        "total": _as_int((total_row or {}).get("total")),
        "page": page,
        "page_size": page_size,
        "source_name": source_name,
        "sort": sort,
    }


def fetch_content_detail(*, content_id: str, source_type: str) -> dict[str, Any] | None:
    """Return immutable source metadata and raw comment count for one content item."""
    table, _ = _source(source_type)
    try:
        row = _query_one(
            f"""
            SELECT
                item.video_id,
                item.channel_id,
                item.title,
                COALESCE(item.category, '') AS category,
                COALESCE(item.duration, 0) AS duration,
                COALESCE(item.view_count, 0) AS view_count,
                COALESCE(item.like_count, 0) AS like_count,
                item.published_at,
                (SELECT COUNT(*) FROM youtube_comments comment
                 WHERE comment.video_id = item.video_id AND comment.source_type = %s) AS comment_count
            FROM {table} item
            WHERE item.video_id = %s
            """,
            [source_type, content_id],
        )
    except DatabaseError:
        return None
    if row is None:
        return None
    _normalise_rows([row], ("duration", "view_count", "like_count", "comment_count"))
    return row


def fetch_content_comments(
    *,
    content_id: str,
    source_type: str,
    run_id: str | None,
    sort: str = "newest",
    label_filter: str = "all",
    flag_filter: str = "all",
    intent_filter: str = "all",
    page: int = 1,
    page_size: int = 50,
) -> dict[str, Any]:
    """Get a paginated comment table; the order is strictly whitelisted."""
    selected_run = run_id or ""
    page = max(1, int(page))
    page_size = min(100, max(1, int(page_size)))
    offset = (page - 1) * page_size
    filter_sql = ""
    filter_params: list[Any] = []
    if label_filter in {"POS", "NEU", "NEG"}:
        filter_sql += " AND COALESCE(result.final_sentiment, '') = %s"
        filter_params.append(label_filter)
    if flag_filter == "sarcasm":
        filter_sql += " AND COALESCE(result.sarcasm, FALSE) IS TRUE"
    elif flag_filter == "mixed":
        filter_sql += " AND COALESCE(result.mixed_sentiment, FALSE) IS TRUE"
    elif flag_filter == "any":
        filter_sql += " AND (COALESCE(result.sarcasm, FALSE) IS TRUE OR COALESCE(result.mixed_sentiment, FALSE) IS TRUE)"
    if intent_filter in {"purchase", "no_intent"}:
        intent_condition = "assessment.intent_label <> 'NO_INTENT'" if intent_filter == "purchase" else "assessment.intent_label = 'NO_INTENT'"
        filter_sql += f" AND EXISTS (SELECT 1 FROM insights_purchaseintentassessment assessment WHERE assessment.comment_id = comment.comment_id AND assessment.run_id = %s AND {intent_condition})"
        filter_params.append(selected_run)
    count_filter_sql = ""
    count_params: list[Any] = [content_id, source_type]
    if label_filter in {"POS", "NEU", "NEG"}:
        count_filter_sql += " AND EXISTS (SELECT 1 FROM sentiment_comment_results filtered_result WHERE filtered_result.comment_id = comment.comment_id AND filtered_result.run_id = %s AND filtered_result.final_sentiment = %s)"
        count_params.extend([selected_run, label_filter])
    if flag_filter == "sarcasm":
        count_filter_sql += " AND EXISTS (SELECT 1 FROM sentiment_comment_results filtered_result WHERE filtered_result.comment_id = comment.comment_id AND filtered_result.run_id = %s AND filtered_result.sarcasm IS TRUE)"
        count_params.append(selected_run)
    elif flag_filter == "mixed":
        count_filter_sql += " AND EXISTS (SELECT 1 FROM sentiment_comment_results filtered_result WHERE filtered_result.comment_id = comment.comment_id AND filtered_result.run_id = %s AND filtered_result.mixed_sentiment IS TRUE)"
        count_params.append(selected_run)
    elif flag_filter == "any":
        count_filter_sql += " AND EXISTS (SELECT 1 FROM sentiment_comment_results filtered_result WHERE filtered_result.comment_id = comment.comment_id AND filtered_result.run_id = %s AND (filtered_result.sarcasm IS TRUE OR filtered_result.mixed_sentiment IS TRUE))"
        count_params.append(selected_run)
    if intent_filter in {"purchase", "no_intent"}:
        intent_condition = "assessment.intent_label <> 'NO_INTENT'" if intent_filter == "purchase" else "assessment.intent_label = 'NO_INTENT'"
        count_filter_sql += f" AND EXISTS (SELECT 1 FROM insights_purchaseintentassessment assessment WHERE assessment.comment_id = comment.comment_id AND assessment.run_id = %s AND {intent_condition})"
        count_params.append(selected_run)
    order_by = {
        "newest": "comment.published_at DESC NULLS LAST, comment.like_count DESC, comment.comment_id ASC",
        "likes_desc": "comment.like_count DESC, comment.published_at DESC NULLS LAST, comment.comment_id ASC",
    }.get(sort, "comment.published_at DESC NULLS LAST, comment.like_count DESC, comment.comment_id ASC")
    try:
        total_row = _query_one(
            f"""
            SELECT COUNT(*) AS total
            FROM youtube_comments comment
            WHERE comment.video_id = %s AND comment.source_type = %s
            {count_filter_sql}
            """,
            count_params,
        )
        rows = _query_rows(
            f"""
            SELECT
                comment.comment_id,
                comment.text,
                COALESCE(comment.like_count, 0) AS like_count,
                comment.published_at,
                COALESCE(comment.is_reply, FALSE) AS is_reply,
                COALESCE(result.final_sentiment, '') AS final_label,
                COALESCE(result.sarcasm, FALSE) AS sarcasm,
                COALESCE(result.mixed_sentiment, FALSE) AS mixed_sentiment
            FROM youtube_comments comment
            LEFT JOIN sentiment_comment_results result
                ON result.comment_id = comment.comment_id AND result.run_id = %s
            WHERE comment.video_id = %s AND comment.source_type = %s
            {filter_sql}
            ORDER BY {order_by}
            LIMIT %s OFFSET %s
            """,
            [selected_run, content_id, source_type, *filter_params, page_size, offset],
        )
    except DatabaseError:
        return {"available": False, "items": [], "total": 0, "page": page, "page_size": page_size, "sort": sort}
    _normalise_rows(rows, ("like_count",))
    for item in rows:
        item["intent_label"] = ""
        item["intent_score"] = 0
        item["affiliate_eligible"] = False
        item["label_display"] = {"POS": "Tích cực", "NEG": "Tiêu cực", "NEU": "Trung lập/thông tin"}.get(
            item["final_label"], "Đang phân tích"
        )
    return {
        "available": True,
        "items": rows,
        "total": _as_int((total_row or {}).get("total")),
        "page": page,
        "page_size": page_size,
        "sort": sort,
    }


def fetch_content_activity(*, content_id: str, source_type: str) -> list[dict[str, Any]]:
    """Comment frequency by calendar day for the line chart."""
    try:
        rows = _query_rows(
            """
            SELECT CAST(published_at AS DATE) AS activity_date, COUNT(*) AS comment_count
            FROM youtube_comments
            WHERE video_id = %s AND source_type = %s AND published_at IS NOT NULL
            GROUP BY CAST(published_at AS DATE)
            ORDER BY activity_date ASC
            """,
            [content_id, source_type],
        )
    except DatabaseError:
        return []
    _normalise_rows(rows, ("comment_count",))
    for item in rows:
        item["activity_date"] = str(item.get("activity_date") or "")
    return rows


def fetch_content_sentiment(*, content_id: str, run_id: str | None) -> dict[str, int]:
    """Sentiment distribution for bar/pie charts in the selected completed run."""
    if not run_id:
        return {"POS": 0, "NEG": 0, "NEU": 0, "sarcasm": 0, "mixed": 0}
    try:
        row = _query_one(
            """
            SELECT
                SUM(CASE WHEN final_sentiment = 'POS' THEN 1 ELSE 0 END) AS pos_count,
                SUM(CASE WHEN final_sentiment = 'NEG' THEN 1 ELSE 0 END) AS neg_count,
                SUM(CASE WHEN final_sentiment = 'NEU' THEN 1 ELSE 0 END) AS neu_count,
                SUM(CASE WHEN sarcasm IS TRUE THEN 1 ELSE 0 END) AS sarcasm_count,
                SUM(CASE WHEN mixed_sentiment IS TRUE THEN 1 ELSE 0 END) AS mixed_count
            FROM sentiment_comment_results
            WHERE run_id = %s AND video_id = %s
            """,
            [run_id, content_id],
        )
    except DatabaseError:
        row = None
    row = row or {}
    return {
        "POS": _as_int(row.get("pos_count")),
        "NEG": _as_int(row.get("neg_count")),
        "NEU": _as_int(row.get("neu_count")),
        "sarcasm": _as_int(row.get("sarcasm_count")),
        "mixed": _as_int(row.get("mixed_count")),
    }


def fetch_channel_titles(channel_id: str, limit: int = 30) -> list[dict[str, Any]]:
    """Small content sample used only for transparent fallback product matching."""
    limit = min(80, max(1, int(limit)))
    try:
        rows = _query_rows(
            """
            SELECT title, category
            FROM (
                SELECT title, category, view_count, published_at FROM videos WHERE channel_id = %s
                UNION ALL
                SELECT title, category, view_count, published_at FROM youtube_shorts WHERE channel_id = %s
            ) content
            ORDER BY view_count DESC, published_at DESC NULLS LAST, title ASC
            LIMIT %s
            """,
            [channel_id, channel_id, limit],
        )
    except DatabaseError:
        return []
    return rows


def fetch_comment_contexts(comment_ids: list[str]) -> dict[str, dict[str, Any]]:
    """Resolve persisted comment origin in one query; never infer missing source types."""
    ids = list(dict.fromkeys(str(value) for value in comment_ids if value))
    if not ids:
        return {}
    placeholders = ", ".join(["%s"] * len(ids))
    try:
        from django.db import transaction
        with transaction.atomic():
            rows = _query_rows(
                f"""SELECT c.comment_id, c.source_type, COALESCE(ch.name, '') AS channel_name,
                    COALESCE(v.title, s.title, '') AS content_title
                    FROM youtube_comments c
                    LEFT JOIN youtube_channels ch ON ch.channel_id = c.channel_id
                    LEFT JOIN videos v ON c.source_type = 'video' AND v.video_id = c.video_id
                    LEFT JOIN youtube_shorts s ON c.source_type = 'short' AND s.video_id = c.video_id
                    WHERE c.comment_id IN ({placeholders})""", ids,
            )
    except DatabaseError:
        return {}
    return {str(row["comment_id"]): row for row in rows}


def fetch_sentiment_rows(run_id: str, limit: int | None = None) -> list[SourceSentimentRow]:
    """Fetch a stable snapshot of one NLP run for downstream intent scoring."""
    query = """
        SELECT
            result.run_id,
            result.comment_id,
            COALESCE(result.video_id, '') AS video_id,
            COALESCE(result.channel_id, '') AS channel_id,
            COALESCE(channel.name, '') AS channel_name,
            COALESCE(comment.source_type, '') AS source_type,
            comment.text,
            result.final_sentiment,
            COALESCE(result.sarcasm, FALSE) AS sarcasm,
            COALESCE(result.mixed_sentiment, FALSE) AS mixed_sentiment,
            COALESCE(
                NULLIF(result.result_payload ->> 'video_title', ''),
                video.title,
                short.title,
                ''
            ) AS content_title,
            COALESCE(
                NULLIF(result.result_payload ->> 'category', ''),
                video.category,
                short.category,
                ''
            ) AS content_category,
            COALESCE(video.description, short.description, '') AS content_description
        FROM sentiment_comment_results AS result
        INNER JOIN youtube_comments AS comment ON comment.comment_id = result.comment_id
        LEFT JOIN youtube_channels AS channel ON channel.channel_id = result.channel_id
        LEFT JOIN videos AS video
            ON comment.source_type = 'video' AND video.video_id = result.video_id
        LEFT JOIN youtube_shorts AS short
            ON comment.source_type = 'short' AND short.video_id = result.video_id
        WHERE result.run_id = %s
        ORDER BY result.comment_id
    """
    params: list[Any] = [run_id]
    if limit is not None:
        query += " LIMIT %s"
        params.append(limit)
    try:
        rows = _query_rows(query, params)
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
            source_type=str(row["source_type"] or ""),
            text=str(row["text"] or ""),
            final_sentiment=str(row["final_sentiment"] or ""),
            sarcasm=bool(row["sarcasm"]),
            mixed_sentiment=bool(row["mixed_sentiment"]),
            content_title=str(row["content_title"] or ""),
            content_category=str(row["content_category"] or ""),
            content_description=str(row["content_description"] or ""),
            channel_name=str(row["channel_name"] or ""),
        )
        for row in rows
    ]
