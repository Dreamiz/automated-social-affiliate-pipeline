from unittest.mock import patch

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.test import TestCase
from django.urls import reverse

from insights.access import DASHBOARD_VIEWER_GROUP, ensure_dashboard_roles
from insights.models import AffiliateProduct, PurchaseIntentAssessment
from insights.views import _assessment_dashboard_data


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

    def test_login_keeps_password_hidden_but_offers_an_accessible_toggle_and_theme(self):
        self.client.logout()

        response = self.client.get(reverse("login"))

        assert response.status_code == 200
        body = response.content.decode()
        assert 'type="password"' in body
        assert "data-password-toggle" in body
        assert "theme-radio" in body

    def test_private_pages_and_login_are_not_cached_in_browser_history(self):
        dashboard = self.client.get(reverse("dashboard"))
        assert "no-store" in dashboard["Cache-Control"]
        assert dashboard["Pragma"] == "no-cache"

        self.client.logout()
        login = self.client.get(reverse("login"))
        assert "no-store" in login["Cache-Control"]

    def test_signed_in_user_is_redirected_away_from_login_page(self):
        response = self.client.get(reverse("login"))
        assert response.status_code == 302
        assert response.url == reverse("dashboard")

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
    @patch("insights.views.fetch_matching_channel_ids", return_value=["UC-test"])
    def test_dashboard_renders_channel_drilldown_table(
        self,
        fetch_matching_channel_ids,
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
            "video_comment_count": 3,
            "short_comment_count": 2,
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
                "video_comment_count": 3,
                "short_comment_count": 2,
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
        assert "3 bình luận" in body
        assert "2 bình luận" in body
        assert "content-scope-card" in body
        assert "https://www.youtube.com/channel/UC-test" in body
        assert "https://example.test/channel-thumbnail.jpg" in body
        assert reverse("channel_content", args=["UC-test", "video"]) in body
        assert "Intent / affiliate" in body
        assert 'name="q"' in body
        assert "data-live-search" in body
        assert reverse("channel_suggestions") in body
        assert 'id="channel-suggestions"' in body
        assert "search-input-icon" in body
        assert "channel-thumbnail" in body
        assert "insights/pagination.css" in body
        assert "YOUTUBE → NLP → AFFILIATE" not in body
        assert "Copyright ©2026 Social Affiliate Insights" in body
        assert "Bình luận Video" in body
        assert "Bình luận Short" in body
        assert "Trạng thái" in body
        assert "Cảm xúc<br>(Sentiment)" not in body
        assert "Phân tích kênh" in body
        assert 'name="has" value="all"' in body
        assert "Cập nhật catalog" not in body
        assert fetch_channel_page.call_args.kwargs["search"] == "Kênh kiểm thử"
        assert fetch_channel_page.call_args.kwargs["filters"] == ("video", "short")
        assert fetch_corpus_scope.call_args.kwargs["search"] == "Kênh kiểm thử"
        assert fetch_corpus_scope.call_args.kwargs["filters"] == ("video", "short")
        assert fetch_matching_channel_ids.call_args.kwargs["search"] == "Kênh kiểm thử"
        assert fetch_matching_channel_ids.call_args.kwargs["filters"] == ("video", "short")

    @patch("insights.views.fetch_channel_suggestions")
    def test_channel_suggestions_are_compact_and_do_not_need_dashboard_reload(self, fetch_channel_suggestions):
        fetch_channel_suggestions.return_value = [{
            "channel_id": "UC-suggested",
            "name": "Kênh gợi ý",
            "thumbnail_url": "https://example.test/channel.jpg",
            "video_count": 7,
            "short_count": 3,
        }]

        response = self.client.get(reverse("channel_suggestions"), {"q": "Kênh"})

        assert response.status_code == 200
        assert response.json() == {
            "query": "Kênh",
            "suggestions": [{
                "channel_id": "UC-suggested",
                "name": "Kênh gợi ý",
                "thumbnail_url": "https://example.test/channel.jpg",
                "video_count": 7,
                "short_count": 3,
                "url": reverse("channel_detail", args=["UC-suggested"]),
            }],
        }
        assert fetch_channel_suggestions.call_args.kwargs == {"country": "VN", "search": "Kênh"}

    @patch("insights.views.fetch_channel_page")
    @patch("insights.views.fetch_corpus_scope")
    @patch("insights.views.latest_run_overview", return_value=None)
    @patch("insights.views.fetch_matching_channel_ids", return_value=[])
    def test_dashboard_passes_checkbox_filters_to_data_readers(
        self,
        fetch_matching_channel_ids,
        _latest_run_overview,
        fetch_corpus_scope,
        fetch_channel_page,
    ):
        fetch_corpus_scope.return_value = {
            "available": True, "country": "VN", "channel_count": 0,
            "video_count": 0, "short_count": 0, "comment_count": 0,
            "video_comment_count": 0, "short_comment_count": 0,
        }
        fetch_channel_page.return_value = {
            "available": True, "items": [], "total": 0, "page": 1, "page_size": 50,
        }

        response = self.client.get(reverse("dashboard"), {"has": ["empty", "comments"]})

        assert response.status_code == 200
        expected = ("empty", "comments")
        assert fetch_channel_page.call_args.kwargs["filters"] == expected
        assert fetch_corpus_scope.call_args.kwargs["filters"] == expected
        assert fetch_matching_channel_ids.call_args.kwargs["filters"] == expected

    @patch("insights.views.fetch_channel_suggestions")
    def test_channel_suggestions_wait_for_two_characters(self, fetch_channel_suggestions):
        response = self.client.get(reverse("channel_suggestions"), {"q": "K"})

        assert response.status_code == 200
        assert response.json() == {"query": "K", "suggestions": []}
        fetch_channel_suggestions.assert_not_called()

    def test_django_admin_uses_project_theme_and_has_dashboard_return_link(self):
        admin = get_user_model().objects.create_superuser(
            username="dashboard-admin",
            password="test-password",
            email="admin@example.test",
        )
        self.client.force_login(admin)

        response = self.client.get(reverse("admin:index"))

        assert response.status_code == 200
        body = response.content.decode()
        assert "admin-theme.css" in body
        assert "Về dashboard" in body
        assert "admin-theme-radio" in body
        assert "Copyright ©2026 Social Affiliate Insights" in body

    def test_catalog_displays_access_trade_product_metadata_safely(self):
        AffiliateProduct.objects.create(
            external_id="accesstrade:test:headphones",
            name="Tai nghe không dây",
            category="Điện tử",
            keywords="tai nghe, bluetooth",
            catalog_source="accesstrade_datafeeds",
            merchant="test-merchant",
            price="500000.00",
            discount_price="450000.00",
            image_url="https://images.example.test/headphones.jpg",
            affiliate_url="https://go.example.test/headphones",
        )

        response = self.client.get(reverse("catalog"))

        assert response.status_code == 200
        body = response.content.decode()
        assert "Tai nghe không dây" in body
        assert "https://images.example.test/headphones.jpg" in body
        assert "450.000 VND" in body
        assert "accesstrade_datafeeds" in body
        assert "Xem thêm" in body
        assert "Mở trên Khác" in body
        assert reverse("product_detail", args=[AffiliateProduct.objects.get(external_id="accesstrade:test:headphones").id]) in body

    def test_catalog_filters_by_search_marketplace_and_price(self):
        AffiliateProduct.objects.create(
            external_id="accesstrade:test:lazada",
            name="Máy đo nhiệt kế",
            category="health_and_beauty",
            merchant="lazada_kol",
            price="120000.00",
            affiliate_url="https://c.lazada.vn/t/custom",
        )
        AffiliateProduct.objects.create(
            external_id="accesstrade:test:shopee",
            name="Tai nghe thể thao",
            category="technology",
            merchant="shopee",
            price="90000.00",
            affiliate_url="https://shopee.vn/product/custom",
        )

        response = self.client.get(reverse("catalog"), {"marketplace": "lazada", "price_sort": "price_desc"})
        body = response.content.decode()
        assert "Máy đo nhiệt kế" in body
        assert "Tai nghe thể thao" not in body
        assert "Mở trên Lazada" in body

    def test_product_detail_uses_custom_affiliate_url(self):
        product = AffiliateProduct.objects.create(
            external_id="accesstrade:test:detail",
            name="Sản phẩm chi tiết",
            category="technology",
            product_url="https://lazada.vn/products/original",
            affiliate_url="https://c.lazada.vn/t/tracked-custom",
        )
        response = self.client.get(reverse("product_detail", args=[product.id]))
        assert response.status_code == 200
        assert "https://lazada.vn/products/original" in response.content.decode()

    def test_catalog_limits_pages_to_twelve_and_filters_gender(self):
        for index in range(13):
            AffiliateProduct.objects.create(
                external_id=f"accesstrade:test:catalog-{index}",
                name=f"Sản phẩm công nghệ {index}",
                category="technology",
                merchant="shopee",
                product_url=f"https://shopee.vn/product/{index}",
            )
        AffiliateProduct.objects.create(
            external_id="accesstrade:test:female",
            name="Áo bầu nữ",
            category="fashion",
            merchant="shopee",
            product_url="https://shopee.vn/product/female",
        )

        response = self.client.get(reverse("catalog"), {"gender": "female"})
        body = response.content.decode()
        assert "Áo bầu nữ" in body
        assert "Trang" not in body

        response = self.client.get(reverse("catalog"))
        assert response.context["page_obj"].paginator.count == 14
        assert response.context["page_obj"].paginator.per_page == 12
        assert response.context["page_obj"].has_next() is True

    def test_product_suggestions_return_catalog_matches(self):
        product = AffiliateProduct.objects.create(
            external_id="accesstrade:test:suggestion",
            name="Bình giữ nhiệt công nghệ",
            category="technology",
            merchant="tgdd",
            product_url="https://thegioididong.com/product/suggestion",
            price="250000.00",
        )
        response = self.client.get(reverse("product_suggestions"), {"q": "bình"})
        assert response.status_code == 200
        payload = response.json()
        match = next(item for item in payload["suggestions"] if item["name"] == product.name)
        assert match["url"] == reverse("product_detail", args=[product.id])
        assert match["marketplace"] == "Thế Giới Di Động"

    def test_search_scope_limits_intent_and_recommendation_rows_to_matching_channels(self):
        PurchaseIntentAssessment.objects.create(
            run_id="run-search-scope",
            comment_id="comment-match",
            channel_id="UC-match",
            comment_text="Tôi muốn mua sản phẩm này.",
            final_sentiment="POS",
            intent_label="READY_TO_BUY",
            intent_score=92,
            confidence="0.910",
        )
        PurchaseIntentAssessment.objects.create(
            run_id="run-search-scope",
            comment_id="comment-other",
            channel_id="UC-other",
            comment_text="Chưa có nhu cầu mua.",
            final_sentiment="NEG",
            intent_label="NO_INTENT",
            intent_score=8,
            confidence="0.880",
        )

        metrics, high_intent, assessment_count = _assessment_dashboard_data(
            "run-search-scope",
            ["UC-match"],
        )

        assert assessment_count == 1
        assert metrics["ready_to_buy"] == 1
        assert metrics["no_intent"] == 0
        assert [item.comment_id for item in high_intent] == ["comment-match"]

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
            "label_display": "Đang phân tích",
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
                "label_display": "Đang phân tích",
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
        assert "paginated-table-wrap" in body
        assert "insights/pagination.css" in body
        assert "https://www.youtube.com/watch?v=video-test" in body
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

    @patch("insights.views._recommendations_for_context")
    @patch("insights.views.fetch_channel")
    @patch("insights.views.latest_completed_run_id", return_value=None)
    def test_channel_recommendations_link_to_product_and_keep_scrollable_rows(
        self, _run, fetch_channel, recommendations,
    ):
        fetch_channel.return_value = {"channel_id": "UC-test", "name": "Kênh kiểm thử", "category": "books"}
        recommendations.return_value = [
            {"product": AffiliateProduct(name=f"Sách {i}", product_url=f"https://shop.example/item/{i}",
                                         affiliate_url=f"https://tracking.example/broken/{i}"),
             "relevance_score": 0.8, "source": "content_rag", "matched_terms": []}
            for i in range(6)
        ]
        recommendations.return_value.append({
            "product": AffiliateProduct(name="Không có link", affiliate_url="https://tracking.example/only"),
            "relevance_score": 0.5, "source": "content_rag", "matched_terms": [],
        })
        response = self.client.get(reverse("channel_detail", args=["UC-test"]))
        body = response.content.decode()
        assert response.status_code == 200
        assert 'href="https://shop.example/item/0"' in body
        assert "https://tracking.example/broken/0" not in body
        assert "https://tracking.example/only" not in body
        assert "Chưa có link sản phẩm" in body
        assert "Sách 5" in body
        assert "recommendation-table-wrap" in body
