"""Transparent content-based matching from comment/content text to catalog products."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Protocol


STOP_WORDS = {
    "anh", "chi", "cho", "cua", "duoc", "em", "la", "minh", "mot", "nay", "nhung",
    "qua", "rat", "the", "thi", "toi", "va", "voi", "video", "youtube",
}


class ProductLike(Protocol):
    id: int
    name: str
    category: str
    description: str
    keywords: str


@dataclass(frozen=True)
class RankedProduct:
    product: ProductLike
    relevance_score: float
    matched_terms: tuple[str, ...]


def tokenize(value: str) -> set[str]:
    normalized = unicodedata.normalize("NFD", (value or "").lower())
    normalized = "".join(character for character in normalized if not unicodedata.combining(character))
    return {
        token for token in re.findall(r"[a-z0-9]{2,}", normalized)
        if token not in STOP_WORDS
    }


def rank_products(
    *,
    text: str,
    content_title: str = "",
    content_category: str = "",
    intent_score: int = 0,
    products: Iterable[ProductLike],
    limit: int = 3,
    minimum_score: float = 0.14,
) -> list[RankedProduct]:
    """Return product recommendations only when there is explainable content overlap."""
    query_terms = tokenize(" ".join((text or "", content_title or "", content_category or "")))
    category_terms = tokenize(content_category)
    ranked: list[RankedProduct] = []
    for product in products:
        product_terms = tokenize(" ".join((
            product.name,
            product.category,
            product.description,
            product.keywords,
        )))
        matched = query_terms.intersection(product_terms)
        if not matched:
            continue
        overlap = len(matched) / max(1, len(query_terms))
        category_bonus = 0.18 if category_terms.intersection(tokenize(product.category)) else 0.0
        intent_bonus = min(max(intent_score, 0), 100) / 1000
        score = min(1.0, overlap * 1.9 + category_bonus + intent_bonus)
        if score >= minimum_score:
            ranked.append(RankedProduct(
                product=product,
                relevance_score=round(score, 4),
                matched_terms=tuple(sorted(matched)),
            ))
    return sorted(ranked, key=lambda item: (-item.relevance_score, item.product.name))[:limit]
