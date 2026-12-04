from dataclasses import dataclass

from django.test import TestCase

from insights.models import AffiliateProduct, ContentRagProfile
from insights.services.content_rag_pipeline import refresh_content_rag


@dataclass
class SentimentRow:
    source_type: str
    video_id: str
    channel_id: str
    content_title: str
    content_category: str
    content_description: str
    comment_id: str = ""
    text: str = ""


class ContentRagPersistenceTests(TestCase):
    def test_refresh_persists_one_profile_per_content_with_catalog_evidence(self):
        product = AffiliateProduct.objects.create(
            external_id="keyboard-1",
            name="Bàn phím cơ gaming",
            category="technology",
            description="Bàn phím dùng switch bền cho game",
            keywords="ban phim co, keyboard, switch, gaming",
        )
        rows = [
            SentimentRow(
                source_type="video",
                video_id="video-1",
                channel_id="channel-1",
                content_title="Review bàn phím cơ gaming",
                content_category="technology",
                content_description="So sánh switch và độ bền bàn phím.",
            ),
            SentimentRow(
                source_type="video",
                video_id="video-1",
                channel_id="channel-1",
                content_title="Review bàn phím cơ gaming",
                content_category="technology",
                content_description="So sánh switch và độ bền bàn phím.",
            ),
        ]

        matches, report = refresh_content_rag(rows=rows, products=[product], top_k=3)

        profile = ContentRagProfile.objects.get(source_type="video", content_id="video-1")
        retrieval = profile.retrievals.get(product=product)
        assert report.profiles == 1
        assert report.retrievals == 1
        assert report.skipped == 1
        assert matches[("video", "video-1")][0].product == product
        assert retrieval.evidence["retrieval_version"] == "content-rag-catalog-v4-channel-topic-gate"
        assert retrieval.evidence["matched_terms"]

    def test_intent_comments_are_persisted_as_rag_evidence(self):
        product = AffiliateProduct.objects.create(
            external_id="english-book-1",
            name="Sách học tiếng Anh giao tiếp",
            category="books",
            description="Tài liệu học tiếng Anh giao tiếp.",
            keywords="tieng anh, giao tiep",
        )
        row = SentimentRow(
            source_type="video",
            video_id="video-2",
            channel_id="channel-education",
            content_title="Video mới nhất",
            content_category="education",
            content_description="",
            comment_id="comment-intent-1",
            text="Xin thông tin sách học tiếng Anh giao tiếp ở đâu?",
        )

        matches, report = refresh_content_rag(
            rows=[row],
            products=[product],
            top_k=3,
            purchase_intent_by_comment={row.comment_id: row.text},
        )

        profile = ContentRagProfile.objects.get(source_type="video", content_id="video-2")
        retrieval = profile.retrievals.get(product=product)
        assert report.retrievals == 1
        assert matches[("video", "video-2")][0].product == product
        assert "audience_purchase_intent" in retrieval.evidence["matched_fields"]
        assert profile.profile["sources"]["audience_purchase_intent"] is True
