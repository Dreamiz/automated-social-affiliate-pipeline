"""Explainable Vietnamese purchase-intent scoring independent of sentiment labels."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Iterable

from social_text_normalizer import normalize_social_text


SCORER_VERSION = "intent-rules-2026.12"

READY_PATTERNS = (
    r"\b(chốt|đặt|order|mua)\s+(luôn|ngay|liền|mẫu này|cái này|con này)\b",
    r"\bcho (mình|em|tôi)\s+(chốt|đặt)\b",
    r"\bmai (mình|em|tôi)\s+mua\b",
)
CONSIDERING_PATTERNS = (
    r"\b(mua|đặt|ban|bán)\s+(ở đâu|o dau|chỗ nào|cho nao|shop nào|shop nao)\b",
    r"\b(có|co)\s+(bán|ban)\b",
    r"\b(đang|dang)\s+(tính|tinh|định|dinh)\s+mua\b",
    r"\b(giá|bao nhiêu|mấy tiền|còn hàng|có hàng)\b",
    r"\b(cho|cho minh|cho em|cho toi)\s+(mình|em|tôi)?\s*xin\s+(link|địa chỉ|dia chi|shop|thông tin|thong tin|tên|ten)\b",
    r"\bxin\s+(link|địa chỉ|dia chi|shop|thông tin|thong tin|tên|ten)\b",
    r"\blink\s*(mua|sản phẩm|shop)?\b",
    r"\bso sánh\b.*\b(mua|chọn)\b",
)
RESEARCH_PATTERNS = (
    r"\b(review|trải nghiệm|dùng có tốt|có bền|có ổn)\b",
    r"\b(tư vấn|gợi ý|nên chọn|nên mua)\b",
    r"\b(thông số|thong so)\b",
    r"\b(tên|ten)\s+(sản phẩm|san pham|mẫu|mau|shop|cái này|cai nay)\b",
)
COMMERCE_CONTEXT_PATTERNS = (
    r"\b(sản phẩm|san pham|sp|mẫu|mau|shop|giá|gia|mua|bán|ban|đặt|dat|order|link|"
    r"địa chỉ|dia chi|chốt|chon|shopee|tiki|lazada|affiliate)\b",
)
GENERIC_CONSIDERING_PATTERNS = (
    r"\b(ở đâu|o dau|chỗ nào|cho nao)\b",
    r"\b(giá|gia|bao nhiêu|bao nhieu|còn hàng|con hang)\b",
)
GENERIC_RESEARCH_PATTERNS = (
    r"\b(thông tin|thong tin|tên|ten)\b",
)
NO_BUY_PATTERNS = (
    r"\b(không|ko|chẳng|chua)\s+(mua|đặt|cần mua)\b",
    r"\bkhông bao giờ mua\b",
    r"\bđừng mua\b",
    r"\bchưa có ý định mua\b",
)


@dataclass(frozen=True)
class PurchaseIntentResult:
    label: str
    score: int
    confidence: float
    affiliate_eligible: bool
    requires_review: bool
    reasons: tuple[str, ...]

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


def _matches(patterns: Iterable[str], text: str) -> list[str]:
    return [pattern for pattern in patterns if re.search(pattern, text, flags=re.IGNORECASE)]


def analyse_purchase_intent(
    text: str,
    *,
    final_sentiment: str = "",
    sarcasm: bool = False,
    mixed_sentiment: bool = False,
) -> PurchaseIntentResult:
    """Score intent from explicit behavior signals, not positive sentiment alone."""
    normalized = " ".join(normalize_social_text(text or "").text.lower().split())
    sentiment = (final_sentiment or "").upper()
    reasons: list[str] = []
    score = {"POS": 12, "NEU": 8, "NEG": -25}.get(sentiment, 0)
    if sentiment:
        reasons.append(f"sentiment={sentiment}")

    no_buy = _matches(NO_BUY_PATTERNS, normalized)
    ready = _matches(READY_PATTERNS, normalized)
    considering = _matches(CONSIDERING_PATTERNS, normalized)
    researching = _matches(RESEARCH_PATTERNS, normalized)
    has_commerce_context = bool(_matches(COMMERCE_CONTEXT_PATTERNS, normalized))
    if has_commerce_context:
        considering.extend(_matches(GENERIC_CONSIDERING_PATTERNS, normalized))
        researching.extend(_matches(GENERIC_RESEARCH_PATTERNS, normalized))

    if no_buy:
        score -= 90
        reasons.append("explicit_no_purchase")
    if ready:
        score += 65
        reasons.append("explicit_ready_to_buy")
    if considering:
        score += 42
        reasons.append("purchase_question_or_link_request")
    if researching:
        score += 20
        reasons.append("product_research_signal")
    if "?" in normalized and (considering or researching):
        score += 5
        reasons.append("purchase_related_question")
    if sarcasm:
        score -= 25
        reasons.append("sarcasm_risk")
    if mixed_sentiment:
        score -= 10
        reasons.append("mixed_sentiment_risk")
    if sentiment == "NEG" and not (ready or considering):
        score = min(score, 15)
        reasons.append("negative_without_purchase_signal")

    score = max(0, min(100, score))
    if score >= 70:
        label = "READY_TO_BUY"
    elif score >= 45:
        label = "CONSIDERING"
    elif score >= 20:
        label = "RESEARCHING"
    else:
        label = "NO_INTENT"

    requires_review = bool((sarcasm or mixed_sentiment) and label != "NO_INTENT")
    affiliate_eligible = label == "READY_TO_BUY" and not requires_review
    evidence_count = len(ready) + len(considering) + len(researching) + len(no_buy)
    confidence = min(0.98, round(0.48 + evidence_count * 0.14 + abs(score - 50) / 170, 3))
    if requires_review:
        confidence = min(confidence, 0.68)

    return PurchaseIntentResult(
        label=label,
        score=score,
        confidence=confidence,
        affiliate_eligible=affiliate_eligible,
        requires_review=requires_review,
        reasons=tuple(reasons),
    )
