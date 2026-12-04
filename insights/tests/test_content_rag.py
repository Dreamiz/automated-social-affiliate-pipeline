from dataclasses import dataclass

from insights.services.content_rag import ContentDocument, build_channel_profile, build_profile, retrieve_catalog_products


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


def test_language_learning_content_does_not_rank_health_products_from_generic_words():
    book = Product(4, "Sách luyện phát âm tiếng Anh giao tiếp", "books", "Học tiếng Anh", "phat am, tieng anh")
    health = Product(5, "Máy đo huyết áp giọng nói tiếng Việt", "health_and_beauty", "Theo dõi huyết áp", "tieng noi")
    document = ContentDocument(
        content_id="moon-esl-1",
        source_type="video",
        channel_id="moon-esl",
        title="Phát âm tiếng Anh chuẩn Mỹ",
        category="language_learning",
        channel_name="Moon ESL - Phát âm tiếng Anh",
    )

    ranked = retrieve_catalog_products(document, [health, book])

    assert ranked
    assert ranked[0].product == book
    assert all(item.product != health for item in ranked)
    assert "category_affinity" in ranked[0].matched_fields


def test_channel_profile_gates_music_channel_from_unrelated_catalog_categories():
    document = ContentDocument(
        content_id="tro-1",
        source_type="video",
        channel_id="tro",
        title="Một bài blues rock cực hay",
        category="Other",
        channel_name="TRO - Music",
    )
    profile = build_channel_profile([document])
    health = Product(6, "Viên uống bổ gan", "health_and_beauty", "Sức khỏe", "gan")
    audio = Product(7, "Tai nghe Bluetooth", "audio", "Âm thanh", "music")

    ranked = retrieve_catalog_products(document, [health, audio], channel_profile=profile)

    assert profile["primary_topic"] == "music"
    assert ranked and ranked[0].product == audio
    assert all(item.product != health for item in ranked)


def test_purchase_intent_comment_is_used_as_rag_evidence():
    book = Product(8, "Sách học tiếng Anh giao tiếp", "books", "Học tiếng Anh", "tieng anh, giao tiep")
    document = ContentDocument(
        content_id="education-1",
        source_type="video",
        channel_id="education-channel",
        title="Video mới nhất",
        category="education",
        channel_name="Moon ESL - Phát âm tiếng Anh",
        audience_intent_texts=("xin thông tin sách học tiếng Anh giao tiếp",),
    )

    ranked = retrieve_catalog_products(document, [book])

    assert ranked and ranked[0].product == book
    assert "audience_purchase_intent" in ranked[0].matched_fields
