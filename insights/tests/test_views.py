from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.test import TestCase
from django.urls import reverse

from insights.access import DASHBOARD_VIEWER_GROUP, ensure_dashboard_roles


class DashboardViewTests(TestCase):
    def setUp(self):
        ensure_dashboard_roles()
        self.user = get_user_model().objects.create_user(
            username="dashboard-viewer",
            password="test-password",
        )
        self.user.groups.add(Group.objects.get(name=DASHBOARD_VIEWER_GROUP))
        self.client.force_login(self.user)

    def test_dashboard_requires_admin_issued_role_but_health_stays_public(self):
        self.client.logout()

        dashboard = self.client.get(reverse("dashboard"))
        summary = self.client.get(reverse("summary_api"))
        health = self.client.get(reverse("health"))

        assert dashboard.status_code == 302
        assert dashboard.url.startswith(reverse("login"))
        assert summary.status_code == 302
        assert health.status_code == 200

    def test_authenticated_user_without_role_is_forbidden(self):
        no_role = get_user_model().objects.create_user(
            username="not-issued",
            password="test-password",
        )
        self.client.force_login(no_role)

        response = self.client.get(reverse("dashboard"))

        assert response.status_code == 403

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

        response = self.client.get(reverse("dashboard"), {"q": "Kênh kiểm thử"})

        assert response.status_code == 200
        body = response.content.decode()
        assert "Kênh kiểm thử" in body
        assert "https://example.test/channel-thumbnail.jpg" in body
        assert reverse("channel_content", args=["UC-test", "video"]) in body
        assert "Intent / affiliate" in body
        assert 'name="q"' in body
        assert fetch_channel_page.call_args.kwargs["search"] == "Kênh kiểm thử"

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

        response = self.client.get(
            reverse("channel_content", args=["UC-test", "video"]),
            {"q": "Video kiểm thử"},
        )

        assert response.status_code == 200
        body = response.content.decode()
        assert "Video kiểm thử" in body
        assert "scroll-table" in body
        assert reverse("content_detail", args=["video", "video-test"]) in body
        assert "https://i.ytimg.com/vi/video-test/hqdefault.jpg" in body
        assert fetch_content_page.call_args.kwargs["search"] == "Video kiểm thử"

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
        body = response.content.decode()
        assert "https://example.test/channel-thumbnail.jpg" in body
        assert "data-initial" not in body
