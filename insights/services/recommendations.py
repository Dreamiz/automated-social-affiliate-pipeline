"""Transparent content-based matching from comment/content text to catalog products."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Protocol

try:
    from underthesea import word_tokenize
except Exception:  # pragma: no cover - the fallback keeps lightweight scripts usable
    word_tokenize = None


STOP_WORDS = {
    "anh", "chi", "cho", "cua", "duoc", "em", "la", "minh", "mot", "nay", "nhung",
    "qua", "rat", "the", "thi", "toi", "va", "voi", "video", "youtube", "other",
    # High-frequency discourse words create false catalog matches. Keep
    # meaningful compounds (e.g. ``tieng_anh``) when Underthesea emits them.
    "at", "ban", "cach", "cao", "co", "di", "goi", "hang", "it", "khi", "moi",
    "nam", "ngay", "noi", "phien", "phut", "so", "sau", "tao", "thoi", "tieng",
    "trong", "tu", "ung", "vay", "vietnam", "10", "12", "20", "30", "90", "1001",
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
    normalized = unicodedata.normalize("NFKC", (value or "").lower())
    if word_tokenize is not None and normalized.strip():
        try:
            # Preserve Vietnamese multi-word units (for example ``bàn_phím_cơ``)
            # before accent removal. This avoids treating every stopword-like
            # fragment as independent retrieval evidence.
            normalized = word_tokenize(normalized, format="text")
        except Exception:
            pass
    normalized = unicodedata.normalize("NFD", normalized)
    normalized = "".join(character for character in normalized if not unicodedata.combining(character))
    return {
        token for token in re.findall(r"[a-z0-9_]{2,}", normalized)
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
