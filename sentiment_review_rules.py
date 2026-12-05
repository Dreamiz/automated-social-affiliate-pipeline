"""Deterministic review rules for Vietnamese social-media sentiment.

The rules are deliberately independent from PhoBERT/Qwen so they can be used
as a third signal for production validation.  They do not manufacture human
ground truth: ambiguous cases are routed to a small manual-audit queue.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable


LABELS = {"POS", "NEG", "NEU"}

# ``baseline`` preserves the behaviour of the currently deployed pipeline.
# ``candidate_20261122`` is deliberately opt-in while it is being evaluated on
# a no-save sample.  This lets us compare rule behaviour before changing a
# production batch.
RULE_PROFILE_BASELINE = "baseline"
RULE_PROFILE_CANDIDATE = "candidate_20261122"
RULE_PROFILES = {RULE_PROFILE_BASELINE, RULE_PROFILE_CANDIDATE}

# Links are metadata, not natural-language sentiment.  In particular a
# Shopee short link such as ``https://s.shopee.vn/...`` previously contained
# the literal string ``/s`` and was incorrectly treated as a sarcasm marker.
URL_PATTERN = re.compile(r"(?:https?://|www\.)[^\s<>()]+", flags=re.IGNORECASE)
SOCIAL_NEGATION_ALIASES = ("k", "ko", "kh", "hok", "hong", "hông", "khum")
# ``thấy`` is intentionally included here: phrases such as ``chẳng thấy
# chán`` negate the negative cue ``chán`` and express a positive experience.
NEGATION_BRIDGE_WORDS = ("bị", "hư", "còn", "hề", "bao", "giờ", "được", "có", "thể", "thấy")

CONTRAST_MARKERS = (
    "nhưng", "nhưng mà", "tuy nhiên", "thế nhưng", "tuy vậy", "mặc dù",
    "dù", "cơ mà", "mỗi tội", "song", "trái lại", "ngược lại",
)

POSITIVE_CUES = (
    "tốt", "hay", "đẹp", "tuyệt", "tuyệt vời", "xuất sắc", "ưng", "ưng ý",
    "hài lòng", "thích", "yêu thích", "cảm ơn", "đáng tiền", "xịn", "đỉnh",
    "ổn", "mượt", "nhanh", "bền", "hữu ích", "dễ hiểu", "nhiệt tình",
    "chất lượng", "chuẩn", "hoàn hảo", "recommend", "đáng mua",
)

NEGATIVE_CUES = (
    "tệ", "dở", "xấu", "chán", "thất vọng", "khó chịu", "hỏng", "lỗi",
    "sai", "không đúng", "không giống", "không xem được", "không dùng được",
    "không hiểu", "khó hiểu", "chậm", "lag", "đơ", "đứng máy", "giật",
    "yếu", "nóng máy", "nóng ran", "nóng bất thường", "ồn", "mờ", "rác", "lừa đảo", "quá mắc", "đắt",
    "trễ", "giao sai", "thiếu", "phàn nàn", "bất cập", "tệ hại", "vô dụng",
    "không hài lòng", "quá nhiều quảng cáo", "mất tiền", "không đáng",
)

NEGATIONS = (
    "không", "chẳng", "chả", "chưa", "đâu có", "không hề", "không còn",
)

HYPERBOLE_CUES = (
    "tuyệt vời", "hoàn hảo", "đỉnh cao", "điểm 10", "quá hay", "hay quá",
    "xịn quá", "tốt quá", "đẹp quá", "cảm ơn quá", "đáng đồng tiền",
)

# This is an explainable routing label, not a fourth model-training label.
# It protects factual questions and information requests from the observed
# NEG bias of the Qwen adapters.
INFORMATION_QUESTION_PATTERNS = (
    r"\b(?:bao nhiêu|ở đâu|trên đâu|khi nào|làm sao|cách nào|như thế nào|loại nào|vì sao|tại sao)\b",
    r"\b(?:có phải|phải không|được không)\b",
    r"\b(?:có|còn).{0,35}\b(?:không|ko|k)\b",
    r"\b(?:đã|chưa)\s*(?:\?|$)",
    # Vietnamese social comments often omit ``?`` and close a question with
    # a conversational particle instead.
    r"\b(?:hay sao|đúng không|phải không|à bạn|ạ bạn|nhỉ|hả)\b",
    r"\b(?:cho mình hỏi|mình hỏi|xin hỏi|cho hỏi|hỏi thật)\b",
)

INFORMATION_REQUEST_PATTERNS = (
    r"\b(?:cho|xin).{0,28}\b(?:link|giáo trình|tư vấn|hỏi|biết|hướng dẫn|số điện thoại|sdt)\b",
    r"\b(?:mong|nhờ).{0,32}\b(?:trả lời|giúp|tư vấn|hướng dẫn)\b",
    r"\b(?:câu hỏi|xin hỏi|cho hỏi)\b",
)

# Technical facts such as "không hiện" are not enough to make a question
# negative.  These cues express actual dissatisfaction or an adverse outcome.
STRONG_NEGATIVE_AFFECT_CUES = (
    "tệ", "tệ quá", "thất vọng", "khó chịu", "bực", "rác", "lừa đảo",
    "không hài lòng", "chán quá", "quá chán", "lỗi liên tục", "lỗi hoài",
    "hỏng liên tục", "hỏng hoài", "trễ hoài", "giao trễ", "mất tiền", "đổi trả",
)

STRONG_POSITIVE_AFFECT_CUES = (
    "hay quá", "rất hay", "tuyệt vời", "cảm ơn", "đỉnh", "xuất sắc",
    "hài lòng", "yêu thích", "đáng tiền",
)

EXPLICIT_SARCASM_CUES = (
    "/s", "mỉa mai", "cà khịa", "khen đểu", "khen ngược", "hay quá ha",
    "tuyệt vời chưa", "đỉnh chưa", "xin cảm ơn vì", "đúng là tuyệt",
)

LAUGHTER_CUES = ("haha", "hahaha", "kkk", "=))", ":))", "😂", "🤣", "🙂", "🙃")

NEGATIVE_OUTCOME_PATTERNS = (
    r"vừa.+(?:đã|thì).+(?:hỏng|lỗi|đơ|tắt|rách|bung|mất)",
    r"(?:mua|dùng|xem).+(?:mà|thì).+(?:không|chẳng|chả)",
    r"(?:được|chạy).{0,18}(?:\d+\s*(?:phút|ngày|lần)).+(?:hỏng|lỗi|đơ|đứng máy|tắt)",
    r"(?:cảm ơn|tuyệt|hay|đỉnh).{0,35}(?:hỏng|lỗi|đơ|rác|thất vọng|không xem được)",
)

# A mention of an old problem is not automatically dissatisfaction. These
# patterns identify a comment whose author explicitly says that the problem is
# already understood or resolved (for example: "đã biết khắc phục lỗi"). They
# are only used by the opt-in candidate profile and neutralise negative cues in
# the resolved clause or its immediately preceding problem clause; a later
# unresolved problem remains active.
RESOLVED_ISSUE_PATTERNS = (
    r"\b(?:đã|vừa|mới)\s+(?:biết\s+)?(?:khắc phục|sửa|xử lý|giải quyết)\b",
    r"\b(?:đã|vừa|mới)\s+(?:tìm được|biết được)\s+(?:cách|cách thức)\b",
)

# A constructive suggestion can carry a mild negative assessment even when the
# writer phrases it politely. It becomes mixed sentiment only when paired with
# a separate positive acknowledgement, not merely because a sentence has words
# from both sentiment lexicons.
CONSTRUCTIVE_IMPROVEMENT_PATTERNS = (
    r"\b(?:nếu|giá mà|có)\b.{0,45}\b(?:hay|tốt|rõ|dễ hiểu|ổn|mượt)\s+hơn\b",
    r"\b(?:nên|cần|mong|ước gì)\b.{0,45}\b(?:thêm|hơn)\b",
)

ASPECT_CUES: dict[str, tuple[str, ...]] = {
    "quality": ("chất lượng", "bền", "hỏng", "lỗi", "tệ", "tốt", "xịn"),
    "design": ("thiết kế", "màu", "đẹp", "xấu", "màn hình", "giao diện"),
    "battery": ("pin", "sạc", "hao pin", "tụt pin"),
    "performance": ("nhanh", "chậm", "lag", "giật", "đơ", "mượt", "nóng"),
    "delivery": ("giao hàng", "ship", "đóng gói", "trễ", "giao sai"),
    "service": ("nhân viên", "tư vấn", "hỗ trợ", "phục vụ", "rep"),
    "price": ("giá", "rẻ", "đắt", "mắc", "đáng tiền"),
    "content": ("video", "bài", "nội dung", "giảng", "hướng dẫn", "quảng cáo"),
    "audio": ("âm thanh", "tiếng", "nhạc", "mic"),
}


@dataclass(frozen=True)
class CueHit:
    cue: str
    polarity: str
    clause: int
    negated: bool = False
    aspect: str = "general"


@dataclass
class RuleReview:
    sarcasm_score: float
    sarcasm_label: str
    mixed_score: float
    mixed_label: str
    information_request_score: float
    information_request_label: str
    information_request_override_eligible: bool
    positive_evidence: list[str] = field(default_factory=list)
    negative_evidence: list[str] = field(default_factory=list)
    sarcasm_evidence: list[str] = field(default_factory=list)
    mixed_evidence: list[str] = field(default_factory=list)
    information_request_evidence: list[str] = field(default_factory=list)
    aspects: list[str] = field(default_factory=list)
    data_quality_flags: list[str] = field(default_factory=list)
    model_agreement: str = "NOT_AVAILABLE"
    validation_status: str = "PASS"
    evaluation_bucket: str = "SIMPLE_CASE"
    manual_review_required: bool = False
    decision_reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_csv_dict(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for key, value in self.to_dict().items():
            if isinstance(value, list):
                result[key] = json.dumps(value, ensure_ascii=False)
            elif isinstance(value, bool):
                result[key] = str(value)
            else:
                result[key] = str(value)
        return result


def _validate_rule_profile(rule_profile: str) -> str:
    if rule_profile not in RULE_PROFILES:
        choices = ", ".join(sorted(RULE_PROFILES))
        raise ValueError(f"rule_profile phải là một trong: {choices}")
    return rule_profile


def _normalise(
    text: str,
    *,
    rule_profile: str = RULE_PROFILE_BASELINE,
) -> str:
    """Normalize social text without silently changing the baseline profile."""
    _validate_rule_profile(rule_profile)
    text = unicodedata.normalize("NFKC", text or "")
    if rule_profile == RULE_PROFILE_CANDIDATE:
        # URL fragments must never be interpreted as language cues.
        text = URL_PATTERN.sub(" ", text)
    text = re.sub(r"(.)\1{4,}", r"\1\1\1", text, flags=re.IGNORECASE)
    text = text.lower()
    if rule_profile == RULE_PROFILE_CANDIDATE:
        aliases = "|".join(re.escape(alias) for alias in SOCIAL_NEGATION_ALIASES)
        text = re.sub(rf"(?<!\w)(?:{aliases})(?!\w)", "không", text)
    return re.sub(r"\s+", " ", text).strip()


def _contains_phrase(text: str, phrase: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text))


def _detect_aspect(clause: str) -> str:
    for aspect, cues in ASPECT_CUES.items():
        if any(_contains_phrase(clause, cue) for cue in cues):
            return aspect
    return "general"


def _clauses(text: str) -> tuple[list[str], list[str]]:
    markers = [marker for marker in CONTRAST_MARKERS if _contains_phrase(text, marker)]
    contrast_pattern = "|".join(re.escape(marker) for marker in sorted(CONTRAST_MARKERS, key=len, reverse=True))
    parts = re.split(rf"[.!?;:\n]+|,\s*|\b(?:{contrast_pattern})\b", text)
    return [part.strip() for part in parts if part.strip()], markers


def _is_negated(
    clause: str,
    start: int,
    *,
    rule_profile: str = RULE_PROFILE_BASELINE,
) -> bool:
    prefix = clause[max(0, start - 22):start]
    if any(re.search(rf"(?:^|\s){re.escape(token)}\s*$", prefix) for token in NEGATIONS):
        return True
    if rule_profile != RULE_PROFILE_CANDIDATE:
        return False

    # Vietnamese colloquial text commonly inserts a small bridge before the
    # affected word: ``không hư hỏng``, ``không bị lag``, ``chưa có lỗi``.
    # Treat it as a negation only when every intervening token is in this
    # short allow-list; this avoids swallowing a full independent clause.
    negation_pattern = "|".join(re.escape(token) for token in NEGATIONS)
    bridge_pattern = "|".join(re.escape(token) for token in NEGATION_BRIDGE_WORDS)
    return bool(
        re.search(
            rf"(?:^|\s)(?:{negation_pattern})(?:\s+(?:{bridge_pattern})){{1,3}}\s*$",
            prefix,
        )
    )


def _is_conjunctive_hay(
    clause: str,
    match: re.Match[str],
    *,
    rule_profile: str,
) -> bool:
    """Return true when ``hay`` means the conjunction "or", not "good".

    The distinction matters in requests such as ``dùng Gmail hay Zalo``.  A
    positive hit there falsely combines with a later problem description and
    can manufacture a sarcasm signal.  We keep common sentiment forms such as
    ``rất hay``, ``hay quá``, ``hay và hữu ích`` and ``hay, dễ hiểu``.
    """
    if rule_profile != RULE_PROFILE_CANDIDATE:
        return False
    before = clause[:match.start()].strip()
    after = clause[match.end():]
    if not before or not after:
        return False
    if re.search(r"\b(?:rất|khá|cực|siêu|quá|thật)\s*$", before):
        return False
    if re.match(r"\s*[,.;!?]", after):
        return False
    if re.match(r"\s*(?:và|nhưng|mà|quá|lắm|ghê|thật|đó|nha|nhỉ|ạ|vậy|phết|chứ)\b", after):
        return False
    return bool(re.search(r"\w$", before) and re.match(r"\s*\w", after))


def _is_non_negative_cue_usage(
    clause: str,
    match: re.Match[str],
    cue: str,
    *,
    rule_profile: str,
) -> bool:
    """Return true when a lexically negative cue is non-negative in context."""
    if rule_profile != RULE_PROFILE_CANDIDATE:
        return False
    # ``chậm rãi`` describes a deliberate/relaxed pace, unlike ``video chậm``.
    return cue == "chậm" and bool(re.match(r"\s+rãi\b", clause[match.end():]))


def _resolved_issue_clause_indexes(
    clauses: list[str],
    *,
    rule_profile: str,
) -> set[int]:
    """Find resolved clauses and the directly preceding issue they close."""
    if rule_profile != RULE_PROFILE_CANDIDATE:
        return set()
    resolved = {
        index
        for index, clause in enumerate(clauses)
        if any(re.search(pattern, clause) for pattern in RESOLVED_ISSUE_PATTERNS)
    }
    # The clause splitter separates on ``nhưng``. In “bị lỗi nhưng đã khắc
    # phục”, the problem and its resolution therefore sit next to each other.
    # Treat the immediately previous clause as closed by that resolution.
    return resolved | {index - 1 for index in resolved if index > 0}


def _has_constructive_improvement(
    text: str,
    *,
    rule_profile: str,
) -> bool:
    """Recognise a polite improvement request without treating it as sarcasm."""
    return (
        rule_profile == RULE_PROFILE_CANDIDATE
        and any(re.search(pattern, text) for pattern in CONSTRUCTIVE_IMPROVEMENT_PATTERNS)
    )


def _find_hits(
    clauses: list[str],
    *,
    rule_profile: str = RULE_PROFILE_BASELINE,
) -> list[CueHit]:
    hits: list[CueHit] = []
    for clause_index, clause in enumerate(clauses):
        aspect = _detect_aspect(clause)
        for polarity, cues in (("POS", POSITIVE_CUES), ("NEG", NEGATIVE_CUES)):
            for cue in cues:
                match = re.search(rf"(?<!\w){re.escape(cue)}(?!\w)", clause)
                if not match:
                    continue
                if polarity == "POS" and cue == "hay" and _is_conjunctive_hay(
                    clause,
                    match,
                    rule_profile=rule_profile,
                ):
                    continue
                if polarity == "NEG" and _is_non_negative_cue_usage(
                    clause,
                    match,
                    cue,
                    rule_profile=rule_profile,
                ):
                    continue
                negated = _is_negated(clause, match.start(), rule_profile=rule_profile)
                effective = polarity
                if negated:
                    effective = "NEG" if polarity == "POS" else "POS"
                hits.append(CueHit(cue, effective, clause_index, negated, aspect))
    # A longer phrase and its sub-word may both match; de-duplicate semantically.
    unique: dict[tuple[str, int, str], CueHit] = {}
    for hit in sorted(hits, key=lambda item: len(item.cue), reverse=True):
        key = (hit.polarity, hit.clause, hit.aspect)
        if key not in unique:
            unique[key] = hit
    return list(unique.values())


def _quality_flags(raw_text: str, normalised: str) -> list[str]:
    flags: list[str] = []
    if not normalised:
        flags.append("EMPTY_TEXT")
        return flags
    if "\ufffd" in raw_text:
        flags.append("UNICODE_REPLACEMENT_CHARACTER")
    alpha = sum(char.isalpha() for char in normalised)
    if alpha < 2:
        flags.append("TOO_LITTLE_TEXT")
    # Repeated question marks are normal emphasis in social comments.  Only a
    # question mark replacing a character inside a word is a mojibake signal.
    suspicious_question_marks = len(re.findall(r"(?<=\w)\?(?=\w)", normalised))
    if suspicious_question_marks >= 2:
        flags.append("POSSIBLE_MOJIBAKE")
    return flags


def _clamp(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 4)


def _tri_label(score: float, true_threshold: float, uncertain_threshold: float) -> str:
    if score >= true_threshold:
        return "TRUE"
    if score >= uncertain_threshold:
        return "UNCERTAIN"
    return "FALSE"


def _valid_score(value: float | str | None) -> float | None:
    try:
        score = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return score if math.isfinite(score) else None


def _has_explicit_sarcasm_cue(
    text: str,
    cue: str,
    *,
    rule_profile: str,
) -> bool:
    """Match ``/s`` only as a standalone social-media marker in the candidate profile."""
    if cue != "/s" or rule_profile == RULE_PROFILE_BASELINE:
        return _contains_phrase(text, cue)
    return bool(re.search(r"(?:^|[\s(\[{])/s(?=$|[\s,;!?\)\]\}.:])", text))


def analyse_review_rules(
    text: str,
    *,
    phobert_label: str = "",
    phobert_score: float | str | None = None,
    qwen_label: str = "",
    rule_profile: str = RULE_PROFILE_BASELINE,
) -> RuleReview:
    """Analyse one comment and return explainable review/validation signals."""
    rule_profile = _validate_rule_profile(rule_profile)
    normalised = _normalise(text, rule_profile=rule_profile)
    quality = _quality_flags(text or "", normalised)
    clauses, contrast = _clauses(normalised)
    hits = _find_hits(clauses, rule_profile=rule_profile)
    pos_hits = [hit for hit in hits if hit.polarity == "POS"]
    neg_hits = [hit for hit in hits if hit.polarity == "NEG"]
    resolved_issue_clauses = _resolved_issue_clause_indexes(
        clauses,
        rule_profile=rule_profile,
    )
    active_neg_hits = [hit for hit in neg_hits if hit.clause not in resolved_issue_clauses]
    resolved_negative_suppressed = len(active_neg_hits) != len(neg_hits)
    phobert_positive_conflict = (
        phobert_label.strip().upper() == "NEG"
        and bool(pos_hits)
        and not active_neg_hits
    )
    aspects = sorted({hit.aspect for hit in hits if hit.aspect != "general"})

    sarcasm_score = 0.0
    sarcasm_evidence: list[str] = []
    explicit = [
        cue
        for cue in EXPLICIT_SARCASM_CUES
        if _has_explicit_sarcasm_cue(normalised, cue, rule_profile=rule_profile)
    ]
    hyperbole = [cue for cue in HYPERBOLE_CUES if _contains_phrase(normalised, cue)]
    outcome = [pattern for pattern in NEGATIVE_OUTCOME_PATTERNS if re.search(pattern, normalised)]
    laughter = [cue for cue in LAUGHTER_CUES if cue in normalised]

    if explicit:
        sarcasm_score += 0.62
        sarcasm_evidence.append(f"explicit_marker={','.join(explicit)}")
    if hyperbole and active_neg_hits:
        sarcasm_score += 0.34
        sarcasm_evidence.append(f"hyperbolic_praise_vs_negative={','.join(hyperbole)}")
    if outcome and pos_hits and active_neg_hits:
        sarcasm_score += 0.38
        sarcasm_evidence.append("positive_surface_followed_by_negative_outcome")
    if laughter and pos_hits and active_neg_hits:
        # Emoji/laughter is only supporting evidence.  It must never be the
        # reason a comment crosses the sarcasm threshold by itself.
        sarcasm_evidence.append(f"supporting_laughter_or_emoji={','.join(laughter)}")
    if pos_hits and active_neg_hits and len(clauses) == 1:
        sarcasm_score += 0.16
        sarcasm_evidence.append("opposite_polarities_in_one_clause")
    if phobert_label.upper() == "POS" and len(active_neg_hits) >= 1:
        sarcasm_score += 0.12
        sarcasm_evidence.append("phobert_pos_conflicts_with_negative_language")
    if resolved_negative_suppressed:
        sarcasm_evidence.append("resolved_issue_suppressed_negative")
    sarcasm_score = _clamp(sarcasm_score)
    sarcasm_label = _tri_label(sarcasm_score, 0.58, 0.35)

    mixed_score = 0.0
    mixed_evidence: list[str] = []
    pos_clauses = {hit.clause for hit in pos_hits}
    neg_clauses = {hit.clause for hit in active_neg_hits}
    distinct_polarity_clauses = bool(pos_clauses and neg_clauses and pos_clauses != neg_clauses)
    polarity_aspects = {
        (hit.polarity, hit.aspect)
        for hit in [*pos_hits, *active_neg_hits]
        if hit.aspect != "general"
    }
    distinct_aspects = len({aspect for _, aspect in polarity_aspects}) >= 2

    if pos_hits and active_neg_hits:
        mixed_score += 0.28
        mixed_evidence.append("positive_and_negative_evidence")
    if distinct_polarity_clauses:
        mixed_score += 0.34
        mixed_evidence.append("opposite_polarities_in_distinct_clauses")
    if contrast and pos_hits and active_neg_hits:
        mixed_score += 0.25
        mixed_evidence.append(f"contrast={','.join(contrast)}")
    if distinct_aspects and pos_hits and active_neg_hits:
        mixed_score += 0.22
        mixed_evidence.append(f"different_aspects={','.join(aspects)}")
    constructive_improvement = _has_constructive_improvement(
        normalised,
        rule_profile=rule_profile,
    )
    positive_acknowledgement = bool(
        pos_hits
        and (
            contrast
            or len({hit.clause for hit in pos_hits}) >= 2
        )
    )
    if constructive_improvement and positive_acknowledgement:
        # "Nếu có thuyết minh thì hay hơn" plus a separate acknowledgement is
        # mixed even if the writer avoids harsh words.
        mixed_score = max(mixed_score, 0.62)
        mixed_evidence.append("constructive_improvement_with_positive_acknowledgement")
    if resolved_negative_suppressed:
        mixed_evidence.append("resolved_issue_suppressed_negative")
    # A positive phrase used only as an ironic surface form is not automatically mixed.
    if sarcasm_label == "TRUE" and not distinct_aspects and not contrast:
        mixed_score -= 0.22
        mixed_evidence.append("reduced_because_positive_cue_is_likely_ironic_surface")
    mixed_score = _clamp(mixed_score)
    mixed_label = _tri_label(mixed_score, 0.62, 0.35)

    information_score = 0.0
    information_evidence: list[str] = []
    question_matches = [
        pattern for pattern in INFORMATION_QUESTION_PATTERNS
        if re.search(pattern, normalised)
    ]
    request_matches = [
        pattern for pattern in INFORMATION_REQUEST_PATTERNS
        if re.search(pattern, normalised)
    ]
    strong_negative = [
        cue for cue in STRONG_NEGATIVE_AFFECT_CUES if _contains_phrase(normalised, cue)
    ]
    strong_positive = [
        cue for cue in STRONG_POSITIVE_AFFECT_CUES if _contains_phrase(normalised, cue)
    ]
    if question_matches:
        # A direct wh-question such as "ở đâu" or "bao nhiêu" is enough
        # to identify information-seeking even when social-media punctuation
        # is omitted.
        information_score += 0.56
        information_evidence.append("question_pattern")
    if request_matches:
        information_score += 0.42
        information_evidence.append("information_request_pattern")
    if "?" in normalised:
        information_score += 0.12
        information_evidence.append("question_mark")
    if strong_negative:
        information_score -= 0.80
        information_evidence.append(f"excluded_strong_negative={','.join(strong_negative)}")
    if strong_positive:
        information_score -= 0.55
        information_evidence.append(f"excluded_explicit_positive={','.join(strong_positive)}")
    information_score = _clamp(information_score)
    information_label = _tri_label(information_score, 0.55, 0.35)
    information_override_eligible = bool(
        information_label == "TRUE"
        and not strong_negative
        and not strong_positive
        and not (pos_hits and active_neg_hits)
        and mixed_label == "FALSE"
        and sarcasm_label != "TRUE"
    )

    p_label = phobert_label.strip().upper()
    q_label = qwen_label.strip().upper()
    if p_label in LABELS and q_label in LABELS:
        model_agreement = "AGREE" if p_label == q_label else "DISAGREE"
    else:
        model_agreement = "NOT_AVAILABLE"

    score = _valid_score(phobert_score)
    reasons: list[str] = []
    manual = False
    if quality:
        validation_status = "REJECT_DATA_QUALITY"
        evaluation_bucket = "DATA_QUALITY_ERROR"
        manual = True
        reasons.append("Văn bản có dấu hiệu rỗng hoặc lỗi mã hóa")
    elif information_override_eligible:
        validation_status = "RULE_NEU_INFORMATION"
        evaluation_bucket = "NEU_INFORMATION_REQUEST"
        reasons.append("Rule xác nhận đây là câu hỏi/xin thông tin thuần túy")
    elif model_agreement == "DISAGREE":
        validation_status = "REVIEW_MODEL_DISAGREEMENT"
        evaluation_bucket = "MODEL_DISAGREEMENT"
        manual = True
        reasons.append("PhoBERT và Qwen dự đoán khác nhau")
    elif phobert_positive_conflict:
        validation_status = "REVIEW_PHOBERT_POSITIVE_CONFLICT"
        evaluation_bucket = "PHOBERT_NEGATIVE_POSITIVE_CUE_CONFLICT"
        manual = True
        reasons.append("PhoBERT NEG nhưng rule phát hiện tín hiệu tích cực rõ ràng")
    elif sarcasm_label == "UNCERTAIN" or mixed_label == "UNCERTAIN":
        validation_status = "REVIEW_RULE_UNCERTAIN"
        evaluation_bucket = "COMPLEX_UNCERTAIN"
        manual = True
        reasons.append("Bộ rule phát hiện tín hiệu phức tạp nhưng chưa đủ mạnh")
    elif score is not None and score < 0.65:
        validation_status = "REVIEW_LOW_CONFIDENCE"
        evaluation_bucket = "LOW_MODEL_CONFIDENCE"
        manual = True
        reasons.append("Độ tin cậy PhoBERT thấp hơn 0.65")
    elif sarcasm_label == "TRUE" or mixed_label == "TRUE":
        validation_status = "PASS_WITH_COMPLEX_FLAGS"
        evaluation_bucket = "COMPLEX_RULE_CONFIRMED"
        reasons.append("Rule có bằng chứng mạnh cho sarcasm hoặc mixed sentiment")
    else:
        validation_status = "PASS"
        evaluation_bucket = "MODEL_AGREEMENT" if model_agreement == "AGREE" else "SIMPLE_CASE"
        reasons.append("Không phát hiện xung đột đáng kể")

    return RuleReview(
        sarcasm_score=sarcasm_score,
        sarcasm_label=sarcasm_label,
        mixed_score=mixed_score,
        mixed_label=mixed_label,
        information_request_score=information_score,
        information_request_label=information_label,
        information_request_override_eligible=information_override_eligible,
        positive_evidence=[f"{hit.cue}@clause{hit.clause + 1}:{hit.aspect}" for hit in pos_hits],
        negative_evidence=[f"{hit.cue}@clause{hit.clause + 1}:{hit.aspect}" for hit in neg_hits],
        sarcasm_evidence=sarcasm_evidence,
        mixed_evidence=mixed_evidence,
        information_request_evidence=information_evidence,
        aspects=aspects,
        data_quality_flags=quality,
        model_agreement=model_agreement,
        validation_status=validation_status,
        evaluation_bucket=evaluation_bucket,
        manual_review_required=manual,
        decision_reason="; ".join(reasons),
    )


def boolean_value(value: str | bool | None) -> bool | None:
    if isinstance(value, bool):
        return value
    normalised = str(value or "").strip().lower()
    if normalised in {"true", "1", "yes", "y", "có", "co"}:
        return True
    if normalised in {"false", "0", "no", "n", "không", "khong"}:
        return False
    return None


def human_evaluation_fields(
    *,
    phobert_label: str,
    qwen_label: str,
    human_sentiment: str = "",
    human_sarcasm: str | bool | None = None,
    human_mixed: str | bool | None = None,
    rule_review: RuleReview,
) -> dict[str, str]:
    """Compare predictions only when genuine human reference labels exist."""
    human_label = human_sentiment.strip().upper()
    human_sarcasm_value = boolean_value(human_sarcasm)
    human_mixed_value = boolean_value(human_mixed)
    has_reference = human_label in LABELS
    result = {
        "has_human_reference": str(has_reference),
        "phobert_correct_vs_human": "NOT_EVALUABLE",
        "qwen_correct_vs_human": "NOT_EVALUABLE",
        "rule_sarcasm_correct_vs_human": "NOT_EVALUABLE",
        "rule_mixed_correct_vs_human": "NOT_EVALUABLE",
    }
    if has_reference:
        result["phobert_correct_vs_human"] = str(phobert_label.strip().upper() == human_label)
        if qwen_label.strip().upper() in LABELS:
            result["qwen_correct_vs_human"] = str(qwen_label.strip().upper() == human_label)
    if human_sarcasm_value is not None and rule_review.sarcasm_label != "UNCERTAIN":
        result["rule_sarcasm_correct_vs_human"] = str(
            (rule_review.sarcasm_label == "TRUE") == human_sarcasm_value
        )
    if human_mixed_value is not None and rule_review.mixed_label != "UNCERTAIN":
        result["rule_mixed_correct_vs_human"] = str(
            (rule_review.mixed_label == "TRUE") == human_mixed_value
        )
    return result
