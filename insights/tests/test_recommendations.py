from dataclasses import dataclass

from insights.services.recommendations import rank_products


@dataclass
class Product:
    id: int
    name: str
    category: str
    description: str
    keywords: str


def test_content_recommender_prefers_overlap_with_comment_and_title():
    laptop = Product(1, "Laptop học tập", "technology", "Máy tính xách tay", "laptop, ram, ssd, học tập")
    gym = Product(2, "Thảm tập yoga", "fitness", "Tập luyện tại nhà", "yoga, gym, thể thao")

    ranked = rank_products(
        text="Cho em xin link mua laptop RAM 16GB để học tập.",
        content_title="Review laptop học tập",
        content_category="technology",
        intent_score=88,
        products=[gym, laptop],
    )

    assert ranked[0].product == laptop
    terms = set(ranked[0].matched_terms)
    assert "laptop" in terms
    assert {"hoc", "hoc_tap"} & terms  # Optional Vietnamese tokenizer can join the phrase.


def test_content_recommender_never_returns_product_without_explainable_overlap():
    gym = Product(2, "Thảm tập yoga", "fitness", "Tập luyện tại nhà", "yoga, gym, thể thao")

    ranked = rank_products(
        text="Máy ảnh này có giá bao nhiêu?",
        intent_score=80,
        products=[gym],
    )

    assert ranked == []
