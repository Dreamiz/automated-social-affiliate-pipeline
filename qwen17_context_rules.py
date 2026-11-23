"""Context-routing rules surrounding the Qwen3-1.7B sentiment LoRA.

The 1.7B adapter was fine-tuned to emit only ``POS``, ``NEG`` or ``NEU``.
It must therefore not be asked to invent a JSON sarcasm/mixed analysis.  This
module keeps those two responsibilities separate:

* before Qwen1.7B: send structurally difficult comments to the adapter;
* after Qwen1.7B: send sarcasm/mixed/ambiguous cases to Qwen3-4B review.

The rules are explainable routing signals, not human ground truth.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field

from sentiment_review_rules import (
    LABELS,
    RULE_PROFILE_BASELINE,
    RuleReview,
    analyse_review_rules,
)


# These patterns are intentionally used only together with an opposite signal.
# A simple "hay quá" is praise, not sarcasm.
SURFACE_PRAISE = (
    "hay quá", "tuyệt vời", "đỉnh thật", "đỉnh quá", "quá đỉnh",
    "đúng là", "cảm ơn nhé", "cảm ơn nhiều", "quá tốt", "hoàn hảo",
)
NEGATIVE_EVENT = (
    "lỗi", "hỏng", "đơ", "đứng máy", "lag", "giật", "chậm", "rác",
    "thất vọng", "không xem được", "không dùng được", "không vào được",
    "không trả lời", "mất tiền", "quá nhiều quảng cáo", "quảng cáo quá nhiều",
)
IRONIC_TONE = (
    r"\b(?:hay|tuyệt|đỉnh|tốt)\s+(?:quá|ghê|thật|nhỉ|ha)\b",
    r"\b(?:đúng là|cảm ơn)\b.{0,45}\b(?:lỗi|hỏng|đơ|lag|rác|thất vọng)\b",
    r"(?:=\)\)|:\)\)|😂|🤣|🙃).{0,35}\b(?:lỗi|hỏng|đơ|lag|rác)\b",
)


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "").lower()).strip()


def _valid_score(value: float | str | None) -> float | None:
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


@dataclass
class Qwen17ContextDecision:
    """Explain why a comment moves through the Qwen1.7B/Qwen4B cascade."""

    review: RuleReview
    complexity_score: float
    pre_route_to_qwen17: bool
    route_to_qwen4: bool
    pre_route_reasons: list[str] = field(default_factory=list)
    qwen4_review_reasons: list[str] = field(default_factory=list)


def analyse_qwen17_context(
    text: str,
    *,
    phobert_label: str = "",
    phobert_score: float | str | None = None,
    qwen17_label: str = "",
    rule_profile: str = RULE_PROFILE_BASELINE,
) -> Qwen17ContextDecision:
    """Score contextual complexity and decide which cascade stage must review it."""
    review = analyse_review_rules(
        text,
        phobert_label=phobert_label,
        phobert_score=phobert_score,
        qwen_label=qwen17_label,
        rule_profile=rule_profile,
    )
    normalised = _normalise(text)
    has_surface_praise = any(phrase in normalised for phrase in SURFACE_PRAISE)
    has_negative_event = any(phrase in normalised for phrase in NEGATIVE_EVENT)
    ironic_patterns = [pattern for pattern in IRONIC_TONE if re.search(pattern, normalised)]
    emphatic_punctuation = bool(re.search(r"[!?]{2,}", normalised))
    score = _valid_score(phobert_score)

    complexity = 0.0
    pre_reasons: list[str] = []
    if review.sarcasm_label == "TRUE":
        complexity += 0.68
        pre_reasons.append("rule xác nhận dấu hiệu sarcasm")
    elif review.sarcasm_label == "UNCERTAIN":
        complexity += 0.38
        pre_reasons.append("rule nghi ngờ sarcasm")
    if review.mixed_label == "TRUE":
        complexity += 0.60
        pre_reasons.append("rule xác nhận cảm xúc hỗn hợp")
    elif review.mixed_label == "UNCERTAIN":
        complexity += 0.34
        pre_reasons.append("rule nghi ngờ cảm xúc hỗn hợp")
    if review.information_request_override_eligible:
        complexity += 0.56
        pre_reasons.append("rule xác nhận câu hỏi/xin thông tin cần bảo vệ nhãn NEU")
    if has_surface_praise and has_negative_event:
        complexity += 0.30
        pre_reasons.append("lời khen bề mặt đi cùng sự cố/than phiền")
    if ironic_patterns:
        complexity += 0.20
        pre_reasons.append("mẫu giọng điệu mỉa mai hoặc cường điệu")
    if emphatic_punctuation and (has_surface_praise or has_negative_event):
        complexity += 0.08
        pre_reasons.append("dấu câu nhấn mạnh trong ngữ cảnh cảm xúc")
    if score is not None and score < 0.65:
        complexity += 0.18
        pre_reasons.append("độ tin cậy PhoBERT dưới 0.65")

    complexity = round(min(1.0, complexity), 4)
    p_label = phobert_label.strip().upper()
    q_label = qwen17_label.strip().upper()
    disagreement = p_label in LABELS and q_label in LABELS and p_label != q_label

    pre_route = bool(pre_reasons)
    qwen4_reasons: list[str] = []
    if disagreement:
        qwen4_reasons.append("PhoBERT và Qwen3-1.7B dự đoán nhãn khác nhau")
    if review.sarcasm_label in {"TRUE", "UNCERTAIN"}:
        qwen4_reasons.append(f"sarcasm={review.sarcasm_label} theo rule ngữ cảnh")
    if review.mixed_label in {"TRUE", "UNCERTAIN"}:
        qwen4_reasons.append(f"mixed_sentiment={review.mixed_label} theo rule ngữ cảnh")
    if review.information_request_override_eligible:
        qwen4_reasons.append("NEU_INFORMATION_REQUEST theo rule")
    if has_surface_praise and has_negative_event:
        qwen4_reasons.append("cần Qwen3-4B phân giải khen ngược/sự cố")
    if score is not None and score < 0.55:
        qwen4_reasons.append("độ tin cậy PhoBERT rất thấp (<0.55)")

    return Qwen17ContextDecision(
        review=review,
        complexity_score=complexity,
        pre_route_to_qwen17=pre_route,
        route_to_qwen4=bool(qwen4_reasons),
        pre_route_reasons=pre_reasons,
        qwen4_review_reasons=qwen4_reasons,
    )
