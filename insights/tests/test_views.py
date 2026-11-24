from unittest.mock import patch

from django.test import TestCase
from django.urls import reverse


class DashboardViewTests(TestCase):
    def test_dashboard_renders_when_no_operational_nlp_tables_exist_yet(self):
        response = self.client.get(reverse("dashboard"))

        assert response.status_code == 200
        assert "Phân tích phản hồi" in response.content.decode()

    def test_health_and_summary_expose_machine_readable_status(self):
        health = self.client.get(reverse("health"))
        summary = self.client.get(reverse("summary_api"))

        assert health.status_code == 200
        assert health.json()["database"] == "connected"
        assert summary.status_code == 200
        assert "affiliate" in summary.json()

    @patch("insights.views.fetch_channel_page")
    @patch("insights.views.fetch_corpus_scope")
    @patch("insights.views.latest_run_overview")
    def test_dashboard_renders_channel_drilldown_table(
        self,
        latest_run_overview,
        fetch_corpus_scope,
        fetch_channel_page,
    ):
        latest_run_overview.return_value = None
        fetch_corpus_scope.return_value = {
            "available": True,
            "country": "VN",
            "channel_count": 1,
            "video_count": 2,
            "short_count": 3,
            "comment_count": 5,
        }
        fetch_channel_page.return_value = {
            "available": True,
            "total": 1,
            "page": 1,
            "page_size": 50,
            "items": [{
                "channel_id": "UC-test",
                "name": "Kênh kiểm thử",
                "thumbnail_url": "https://example.test/channel-thumbnail.jpg",
                "category": "technology",
                "total_views": 100,
                "subscribers": 20,
                "video_count": 2,
                "short_count": 3,
                "comment_count": 5,
                "final_label": "POS",
                "label_display": "Tích cực",
                "labelled_comment_count": 5,
                "intent_signal_count": 1,
                "affiliate_ready_count": 1,
            }],
        }

        response = self.client.get(reverse("dashboard"))

        assert response.status_code == 200
        body = response.content.decode()
        assert "Kênh kiểm thử" in body
        assert "https://example.test/channel-thumbnail.jpg" in body
        assert reverse("channel_content", args=["UC-test", "video"]) in body
        assert "Intent / affiliate" in body

    @patch("insights.views.fetch_content_page")
    @patch("insights.views.fetch_channel")
    @patch("insights.views.latest_completed_run_id")
    def test_channel_content_renders_scrollable_list(
        self,
        latest_completed_run_id,
        fetch_channel,
        fetch_content_page,
    ):
        latest_completed_run_id.return_value = None
        fetch_channel.return_value = {
            "channel_id": "UC-test",
            "name": "Kênh kiểm thử",
            "thumbnail_url": "https://example.test/channel-thumbnail.jpg",
            "total_views": 100,
            "subscribers": 20,
            "comment_count": 5,
            "video_count": 1,
            "short_count": 0,
            "final_label": "",
            "label_display": "Chờ NLP",
            "category": "technology",
            "intent_signal_count": 0,
            "affiliate_ready_count": 0,
        }
        fetch_content_page.return_value = {
            "available": True,
            "source_name": "Video",
            "total": 1,
            "page": 1,
            "page_size": 50,
            "items": [{
                "video_id": "video-test",
                "title": "Video kiểm thử",
                "category": "technology",
                "view_count": 100,
                "like_count": 5,
                "comment_count": 3,
                "published_at": None,
                "final_label": "",
                "label_display": "Chưa có NLP",
            }],
        }

        response = self.client.get(reverse("channel_content", args=["UC-test", "video"]))

        assert response.status_code == 200
        body = response.content.decode()
        assert "Video kiểm thử" in body
        assert "scroll-table" in body
        assert reverse("content_detail", args=["video", "video-test"]) in body
        assert "https://i.ytimg.com/vi/video-test/hqdefault.jpg" in body

    @patch("insights.views._recommendations_for_context", return_value=[])
    @patch("insights.views.fetch_channel")
    @patch("insights.views.latest_completed_run_id")
    def test_channel_profile_renders_official_thumbnail(
        self,
        latest_completed_run_id,
        fetch_channel,
        _recommendations_for_context,
    ):
        latest_completed_run_id.return_value = None
        fetch_channel.return_value = {
            "channel_id": "UC-test",
            "name": "Kênh kiểm thử",
            "thumbnail_url": "https://example.test/channel-thumbnail.jpg",
            "total_views": 100,
            "subscribers": 20,
            "comment_count": 5,
            "video_count": 1,
            "short_count": 0,
            "final_label": "POS",
            "label_display": "Tích cực",
            "category": "technology",
            "intent_signal_count": 0,
            "affiliate_ready_count": 0,
        }

        response = self.client.get(reverse("channel_detail", args=["UC-test"]))

        assert response.status_code == 200
        assert "https://example.test/channel-thumbnail.jpg" in response.content.decode()
