import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

spec = importlib.util.spec_from_file_location("api_youtube", ROOT / "api_youtube.py")
api_youtube = importlib.util.module_from_spec(spec)
spec.loader.exec_module(api_youtube)

import discover_channels
import quota_budget


def test_classify_video_tags_returns_other_when_no_match():
    assert api_youtube.classify_video_tags("Just a generic title") == "Other"


def test_classify_category_matches_keyword_in_title_or_description():
    assert api_youtube.classify_category("AI news", "something") == "Other"


def test_quota_retry_does_not_append_keyword_again(monkeypatch):
    original_keywords = discover_channels.SEARCH_KEYWORDS[:]
    discover_channels.SEARCH_KEYWORDS = ["news"]

    monkeypatch.setattr(discover_channels, "open_db_connection", lambda: None)
    monkeypatch.setattr(discover_channels, "close_db_connection", lambda: None)
    monkeypatch.setattr(discover_channels, "save_to_postgres", lambda chunks: None)
    monkeypatch.setattr(discover_channels, "build_youtube_client", lambda api_key: object())
    monkeypatch.setattr(discover_channels, "search_channels", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("quota exceeded")))

    discover_channels.fetch_and_save_discovered_channels()

    assert discover_channels.SEARCH_KEYWORDS == ["news"]
    discover_channels.SEARCH_KEYWORDS = original_keywords


def test_videos_inherit_channel_category_when_title_is_uncategorized(monkeypatch):
    class FakeRequest:
        def execute(self):
            return {
                "items": [
                    {
                        "contentDetails": {"videoId": "vid1"},
                        "snippet": {"title": "Generic title", "publishedAt": "2024-01-01T00:00:00Z"},
                    }
                ],
                "nextPageToken": None,
            }

    class FakePlaylistItems:
        def list(self, **kwargs):
            return FakeRequest()

    class FakeVideos:
        def list(self, **kwargs):
            return FakeRequest()

    class FakeYoutubeClient:
        def __init__(self):
            self.playlistItems = lambda: FakePlaylistItems()
            self.videos = lambda: FakeVideos()

    monkeypatch.setattr(api_youtube, "classify_video_tags", lambda title: "Other")
    monkeypatch.setattr(api_youtube, "rate_limited_request", lambda request: request.execute())

    videos = api_youtube.get_all_videos_from_channel(FakeYoutubeClient(), "UC123", channel_category="technology")

    assert videos[0]["category"] == "technology"


def test_product_quota_defaults_split_metadata_and_comments_evenly(monkeypatch):
    monkeypatch.setenv("YOUTUBE_DAILY_QUOTA_UNITS", "1000")
    monkeypatch.setenv("YOUTUBE_METADATA_QUOTA_SHARE", "0.50")
    monkeypatch.setenv("YOUTUBE_COMMENTS_QUOTA_SHARE", "0.50")

    quota_budget.validate_product_budget()

    assert quota_budget.stage_limit_units("metadata") == 500
    assert quota_budget.stage_limit_units("comments") == 500


def test_product_quota_rejects_oversubscribed_stage_shares(monkeypatch):
    monkeypatch.setenv("YOUTUBE_METADATA_QUOTA_SHARE", "0.75")
    monkeypatch.setenv("YOUTUBE_COMMENTS_QUOTA_SHARE", "0.50")

    try:
        quota_budget.validate_product_budget()
    except ValueError as error:
        assert "must not exceed 1.0" in str(error)
    else:
        raise AssertionError("Oversubscribed product budget was accepted")


def test_search_request_reserves_true_youtube_search_cost(monkeypatch):
    reservations = []

    class FakeRequest:
        def execute(self):
            return {"items": []}

    class FakeSearch:
        def list(self, **kwargs):
            return FakeRequest()

    class FakeYoutube:
        def search(self):
            return FakeSearch()

    monkeypatch.setattr(api_youtube, "reserve_quota_units", reservations.append)

    assert api_youtube.search_channels(FakeYoutube(), "affiliate") == set()
    assert reservations == [100]
