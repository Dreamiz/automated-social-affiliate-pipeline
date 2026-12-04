from dataclasses import dataclass

from insights.services.content_rag import ContentDocument, build_profile, retrieve_catalog_products


@dataclass
class Product:
    id: int
    name: str
    category: str
    description: str
    keywords: str


def test_content_rag_prefers_catalog_product_matching_title_and_description():
    keyboard = Product(
        1,
        "Bàn phím cơ gaming",
        "technology",
        "Switch bền cho gaming và gõ văn bản",
        "ban phim co, keyboard, switch, gaming",
    )
    yoga_mat = Product(
        2,
        "Thảm yoga",
        "fitness",
        "Thảm tập tại nhà",
        "yoga, the thao, gym",
    )
    document = ContentDocument(
        content_id="video-1",
        source_type="video",
        channel_id="channel-1",
        title="Top bàn phím cơ gaming dưới 1 triệu",
        category="technology",
        description="So sánh switch, độ bền và trải nghiệm gõ bàn phím.",
    )

    ranked = retrieve_catalog_products(document, [yoga_mat, keyboard])

    assert ranked[0].product == keyboard
    assert "co_gaming" in ranked[0].matched_terms
    assert "title" in ranked[0].matched_fields
    assert "catalog" in ranked[0].evidence()["grounded_rationale"]


def test_content_rag_profile_does_not_claim_a_transcript_when_none_exists():
    profile = build_profile(ContentDocument(
        content_id="short-1",
        source_type="short",
        channel_id="channel-1",
        title="Review máy ảnh",
        category="technology",
    ))

    assert profile["sources"]["title"] is True
    assert profile["sources"]["transcript"] is False
    assert len(profile["source_fingerprint"]) == 64


def test_content_rag_uses_channel_name_when_content_title_is_vague():
    product = Product(3, "Sữa rửa mặt dịu nhẹ", "health_and_beauty", "Chăm sóc da", "da, lam dep")
    document = ContentDocument(
        content_id="video-2",
        source_type="video",
        channel_id="channel-2",
        title="Tập mới nhất",
        category="",
        channel_name="Beauty và chăm sóc da",
    )

    ranked = retrieve_catalog_products(document, [product])

    assert ranked
    assert "channel_name" in ranked[0].matched_fields
