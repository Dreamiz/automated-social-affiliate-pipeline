from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.db import connection
from django.test import TestCase
from django.urls import reverse

from insights.access import DASHBOARD_VIEWER_GROUP, ensure_dashboard_roles
from insights.models import AffiliateProduct, PurchaseIntentAssessment
from insights.views import _active_catalog_breakdown
from insights.services.pipeline_repository import fetch_comment_contexts


class DashboardDetailTests(TestCase):
    def setUp(self):
        ensure_dashboard_roles()
        user = get_user_model().objects.create_user(username="review-viewer", password="test")
        user.groups.add(Group.objects.get(name=DASHBOARD_VIEWER_GROUP))
        self.client.force_login(user)

    def test_active_marketplaces_match_catalog_classifier_and_exclude_inactive(self):
        for external_id, merchant, active in [("1", "Shopee", True), ("2", "Shopee", True), ("3", "Tiki", True), ("4", "", True), ("5", "Tiki", False)]:
            AffiliateProduct.objects.create(external_id=external_id, name="Sản phẩm", category="books", keywords="", merchant=merchant, is_active=active)
        total, groups = _active_catalog_breakdown()
        self.assertEqual(total, 4)
        self.assertEqual({r["label"]: (r["count"], r["percent"]) for r in groups}, {
            "Shopee": (2, 50.0), "Tiki": (1, 25.0), "Khác / chưa xác định": (1, 25.0),
        })

    def test_empty_catalog_does_not_divide_by_zero(self):
        self.assertEqual(_active_catalog_breakdown(), (0, []))

    def test_origin_lookup_joins_comment_to_its_short_and_channel(self):
        created = []
        with connection.cursor() as cursor:
            try:
                cursor.execute("CREATE TEMPORARY TABLE youtube_channels (channel_id TEXT, name TEXT)")
                created.append("youtube_channels")
                cursor.execute("CREATE TEMPORARY TABLE youtube_comments (comment_id TEXT, channel_id TEXT, source_type TEXT, video_id TEXT)")
                created.append("youtube_comments")
                cursor.execute("CREATE TEMPORARY TABLE videos (video_id TEXT, title TEXT)")
                created.append("videos")
                cursor.execute("CREATE TEMPORARY TABLE youtube_shorts (video_id TEXT, title TEXT)")
                created.append("youtube_shorts")
                cursor.execute("INSERT INTO youtube_channels VALUES (%s, %s)", ["ch1", "Kênh thử"])
                cursor.execute("INSERT INTO youtube_comments VALUES (%s, %s, %s, %s)", ["c1", "ch1", "short", "s1"])
                cursor.execute("INSERT INTO youtube_shorts VALUES (%s, %s)", ["s1", "Short thử"])
                origins = fetch_comment_contexts(["c1", "missing"])
                self.assertEqual(origins["c1"]["source_type"], "short")
                self.assertEqual(origins["c1"]["channel_name"], "Kênh thử")
                self.assertEqual(origins["c1"]["content_title"], "Short thử")
                self.assertNotIn("missing", origins)
            finally:
                for name in reversed(created):
                    cursor.execute(f"DROP TABLE {name}")

    @patch("insights.views.fetch_comment_contexts")
    @patch("insights.views.fetch_matching_channel_ids", return_value=None)
    def test_long_comment_shows_origin_and_escaped_expandable_text(self, _channels, origins):
        comment = PurchaseIntentAssessment.objects.create(run_id="run", comment_id="c1", video_id="v1", channel_id="channel1", content_title="Video kiểm thử", comment_text="Nội dung " * 30 + "<script>alert(1)</script>", intent_label="READY_TO_BUY", intent_score=90, confidence=0.9)
        origins.return_value = {"c1": {"source_type": "short", "channel_name": "Kênh kiểm thử"}}
        response = self.client.get(reverse("dashboard"), {"run_id": "run"})
        self.assertEqual(response.status_code, 200)
        body = response.content.decode()
        self.assertIn("Kênh kiểm thử", body)
        self.assertIn("Short · Video kiểm thử", body)
        self.assertIn("https://www.youtube.com/shorts/v1", body)
        self.assertIn("Xem thêm", body)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", body)
        self.assertNotIn("<script>alert(1)</script>", body)
        self.assertIn('href="/" aria-label="Social Affiliate Insights - trang chủ"', body)
