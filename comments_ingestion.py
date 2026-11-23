"""Quota-aware YouTube comment ingestion.

This module uses only the official YouTube Data API. It deliberately does not
rotate API keys, scrape web pages, or discover an unbounded number of videos.
Pass an already-authorized YouTube client and an explicit video/channel scope.
"""

from __future__ import annotations

import time
from typing import Any, Iterable, Optional

from api_youtube import rate_limited_request
from db_handler import save_comments_to_postgres


def _video_record(video_id: str, source_type: str, channel_id: Optional[str] = None) -> dict[str, Any]:
    return {
        "video_id": video_id,
        "channel_id": channel_id,
        "source_type": source_type,
    }


def resolve_channel_videos(
    youtube_client: Any,
    channel_id: str,
    *,
    max_videos: int = 20,
) -> list[dict[str, Any]]:
    """Resolve at most ``max_videos`` uploads for a channel.

    This uses the channel's uploads playlist instead of search, which is more
    predictable and avoids an expensive unbounded discovery operation.
    """
    if max_videos <= 0:
        return []

    response = rate_limited_request(
        youtube_client.channels().list(
            part="contentDetails",
            id=channel_id,
            maxResults=1,
        )
    )
    items = response.get("items", [])
    if not items:
        return []

    uploads_playlist_id = (
        items[0].get("contentDetails", {})
        .get("relatedPlaylists", {})
        .get("uploads")
    )
    if not uploads_playlist_id:
        return []

    videos: list[dict[str, Any]] = []
    page_token: Optional[str] = None
    while len(videos) < max_videos:
        page = rate_limited_request(
            youtube_client.playlistItems().list(
                part="snippet,contentDetails",
                playlistId=uploads_playlist_id,
                maxResults=min(50, max_videos - len(videos)),
                pageToken=page_token,
            )
        )
        for item in page.get("items", []):
            video_id = item.get("contentDetails", {}).get("videoId")
            if video_id:
                videos.append(_video_record(video_id, "channel", channel_id))
                if len(videos) >= max_videos:
                    break
        page_token = page.get("nextPageToken")
        if not page_token:
            break
    return videos


def fetch_comments_page(
    youtube_client: Any,
    video_id: str,
    *,
    channel_id: Optional[str] = None,
    source_type: str = "video",
    page_token: Optional[str] = None,
    page_size: int = 100,
    order: str = "time",
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """Fetch one durable API page and return its next page token."""
    page = rate_limited_request(
        youtube_client.commentThreads().list(
            part="snippet,replies",
            videoId=video_id,
            maxResults=min(100, page_size),
            pageToken=page_token,
            textFormat="plainText",
            order=order,
        )
    )

    comments: list[dict[str, Any]] = []
    for thread in page.get("items", []):
        snippet = thread.get("snippet", {}).get("topLevelComment", {}).get("snippet", {})
        comment_id = thread.get("snippet", {}).get("topLevelComment", {}).get("id")
        text = snippet.get("textDisplay") or snippet.get("textOriginal")
        if not comment_id or not text:
            continue

        comments.append({
            "comment_id": comment_id,
            "video_id": video_id,
            "channel_id": channel_id,
            "source_type": source_type,
            "parent_comment_id": None,
            "author_channel_id": (snippet.get("authorChannelId") or {}).get("value"),
            "text": text,
            "like_count": int(snippet.get("likeCount", 0) or 0),
            "published_at": snippet.get("publishedAt"),
            "updated_at": snippet.get("updatedAt"),
            "is_reply": False,
        })

        for reply in thread.get("replies", {}).get("comments", []):
            reply_snippet = reply.get("snippet", {})
            reply_id = reply.get("id")
            reply_text = reply_snippet.get("textDisplay") or reply_snippet.get("textOriginal")
            if not reply_id or not reply_text:
                continue
            comments.append({
                "comment_id": reply_id,
                "video_id": video_id,
                "channel_id": channel_id,
                "source_type": source_type,
                "parent_comment_id": comment_id,
                "author_channel_id": (reply_snippet.get("authorChannelId") or {}).get("value"),
                "text": reply_text,
                "like_count": int(reply_snippet.get("likeCount", 0) or 0),
                "published_at": reply_snippet.get("publishedAt"),
                "updated_at": reply_snippet.get("updatedAt"),
                "is_reply": True,
            })

    return comments, page.get("nextPageToken")


def fetch_comments_for_video(
    youtube_client: Any,
    video_id: str,
    *,
    channel_id: Optional[str] = None,
    source_type: str = "video",
    max_comments: Optional[int] = 100,
    page_delay_seconds: float = 0.2,
) -> list[dict[str, Any]]:
    """Fetch a bounded number of top-level comments and replies for one video."""
    if max_comments is not None and max_comments <= 0:
        return []

    comments: list[dict[str, Any]] = []
    page_token: Optional[str] = None

    while max_comments is None or len(comments) < max_comments:
        page_size = 100 if max_comments is None else min(100, max_comments - len(comments))
        page_comments, next_page_token = fetch_comments_page(
            youtube_client,
            video_id,
            channel_id=channel_id,
            source_type=source_type,
            page_token=page_token,
            page_size=page_size,
            order="relevance",
        )
        comments.extend(page_comments)

        page_token = next_page_token
        if not page_token or (max_comments is not None and len(comments) >= max_comments):
            break
        if page_delay_seconds:
            time.sleep(page_delay_seconds)

    return comments if max_comments is None else comments[:max_comments]


def collect_and_save_comments(
    youtube_client: Any,
    *,
    channel_id: Optional[str] = None,
    video_ids: Optional[Iterable[str]] = None,
    short_ids: Optional[Iterable[str]] = None,
    max_videos: int = 20,
    max_comments_per_video: int = 100,
    save_batch_size: int = 500,
) -> int:
    """Collect comments for an explicit scope and save them in DB batches.

    ``video_ids`` and ``short_ids`` are treated identically by the API; the
    separate arguments preserve the source type for downstream analytics.
    When only ``channel_id`` is supplied, at most ``max_videos`` uploads are
    resolved and processed.
    """
    if max_videos <= 0 or max_comments_per_video <= 0:
        return 0

    targets: list[dict[str, Any]] = []
    for video_id in video_ids or []:
        targets.append(_video_record(video_id, "video", channel_id))
    for short_id in short_ids or []:
        targets.append(_video_record(short_id, "short", channel_id))
    if channel_id and not targets:
        targets = resolve_channel_videos(youtube_client, channel_id, max_videos=max_videos)

    targets = targets[:max_videos]
    pending: list[dict[str, Any]] = []
    saved = 0

    for target in targets:
        pending.extend(fetch_comments_for_video(
            youtube_client,
            target["video_id"],
            channel_id=target.get("channel_id"),
            source_type=target["source_type"],
            max_comments=max_comments_per_video,
        ))
        if len(pending) >= save_batch_size:
            save_comments_to_postgres(pending)
            saved += len(pending)
            pending = []

    if pending:
        save_comments_to_postgres(pending)
        saved += len(pending)
    return saved


if __name__ == "__main__":
    raise SystemExit(
        "Import collect_and_save_comments() and pass an authorized YouTube client; "
        "the module does not create credentials or discover an unbounded scope."
    )
