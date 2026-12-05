import re
import os
import time
import gc
from pathlib import Path
from typing import Any

import torch
import psycopg2
from dotenv import load_dotenv
from transformers import pipeline
from underthesea import word_tokenize, pos_tag
from nlp_text_preprocessing import prepare_model_text


# ============================================================
# 1. PHOBERT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_PHOBERT_MODEL = "wonrax/phobert-base-vietnamese-sentiment"
FINETUNED_PHOBERT_MODEL = PROJECT_DIR / "outputs" / "phobert_uit_vsfc_finetuned"

# Ưu tiên model đã fine-tune của project. Có thể ghi đè bằng PHOBERT_MODEL
# trong .env; nếu model fine-tune chưa tồn tại thì dùng model gốc.
PHOBERT_MODEL = os.getenv(
    "PHOBERT_MODEL",
    str(FINETUNED_PHOBERT_MODEL)
    if (FINETUNED_PHOBERT_MODEL / "config.json").exists()
    else DEFAULT_PHOBERT_MODEL,
)
PHOBERT_BATCH_SIZE = 16
# Pipeline Hugging Face có thể nhận toàn bộ list, nhưng việc tokenization trước
# đó sẽ giữ tất cả text/tensor trong RAM. Chia input lớn thành phần nhỏ để chạy
# ổn định với full crawl trên máy 4 GB VRAM.
PHOBERT_INPUT_CHUNK_SIZE = max(1, int(os.getenv("PHOBERT_INPUT_CHUNK_SIZE", "256")))

print(f"PhoBERT model: {PHOBERT_MODEL}")

device = 0 if torch.cuda.is_available() else -1

emotion_analyzer = pipeline(
    "text-classification",
    model=PHOBERT_MODEL,
    device=device
)


def release_phobert_resources() -> None:
    """Release PhoBERT GPU memory once stage 1 has completed.

    The full pipeline never calls PhoBERT again after `analyze_first_stage`.
    Releasing it before Qwen prevents 1.7B/4B inference from competing for a
    4 GB GPU and falling back to very slow paging.
    """
    global emotion_analyzer
    if emotion_analyzer is None:
        return
    emotion_analyzer = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Released PhoBERT GPU resources before Qwen inference.", flush=True)


# ============================================================
# 2. LEXICON / STRUCTURAL CONFIGURATION
# ============================================================

# Các liên từ bổ sung hoặc lựa chọn:
# Không tự động coi chúng là dấu hiệu mixed sentiment.
IGNORE_CONJUNCTIONS = {
    "và", "với", "cùng", "hay",
    "hoặc", "lẫn"
}

# Các dấu hiệu tương phản / nhượng bộ.
CONTRAST_MARKERS = [
    "mặc dù",
    "tuy nhiên",
    "thế nhưng",
    "nhưng mà",
    "cơ mà",
    "nhưng",
    "tuy vậy",
    "tuy thế",
    "dù",
    "mỗi tội",
    "trái lại",
    "ngược lại",
    "song"
]

POSITIVE_CUES = [
    "tuyệt vời", "đẹp", "mềm mại", "chắc chắn",
    "nhanh", "tôn dáng", "ưng ý", "vượt mong đợi",
    "nhiệt tình", "mát mẻ", "sang", "bền",
    "điểm 10", "thông minh", "đáng tiền",
    "đỉnh cao", "xịn", "hời", "kĩ", "chuẩn", "hay", "tốt", "hữu ích",
    "mát rượi"
]

NEGATIVE_CUES = [
    "bung hết chỉ", "bung chỉ", "rách", "ngứa",
    "chậm", "trễ", "3 ngày", "thèm rep",
    "rùa bò", "hóa thạch", "lò bát quái",
    "cái bang", "bay màu", "âm", "đứt",
    "không đựng được gì", "chùi chân",
    "lỏng lẻo", "hỏng", "sai màu", "co rút",
    "phai màu", "bẹp", "thất vọng",
    "không giống", "lừa đảo", "chờ",
    "tệ", "xù lông", "không vừa",
    "bóp méo", "khó chịu", "xà lơ"
]

SARCASM_PATTERNS = [
    r"\by như\b",
    r"\bnhư rùa\b",
    r"\bđiểm\s*10\b.*\bâm\b",
    r"\bxứng đáng\b.*\bâm\b",
    r"\bchờ muốn hóa thạch\b"
]

CONTEXTUAL_SLANG_CUES = [
    "cảm lạnh",
    "xà lơ",
    "xu cà na",
    "ô dề",
    "chằm kẽm",
    "báo thủ",
    "phèn chúa",
    "cái bang",
    "lùa gà",
    "dẻ chùi chân"
]

LOW_CONFIDENCE_THRESHOLD = 0.55


# ============================================================
# 3. PHOBERT BATCH PREDICTION
# ============================================================

def tokenize_for_phobert(text: str) -> str:
    """
    PhoBERT yêu cầu văn bản được word-segment trước.
    """
    return word_tokenize(text, format="text")


def phobert_predict_batch(
    texts: list[str],
    batch_size: int = PHOBERT_BATCH_SIZE
) -> list[dict[str, Any]]:

    if not texts:
        return []

    results = []
    total = len(texts)
    started = time.perf_counter()

    for chunk_start in range(0, total, PHOBERT_INPUT_CHUNK_SIZE):
        chunk = texts[chunk_start:chunk_start + PHOBERT_INPUT_CHUNK_SIZE]
        processed_texts = [
            tokenize_for_phobert(prepare_model_text(text))
            for text in chunk
        ]
        predictions = emotion_analyzer(
            processed_texts,
            batch_size=batch_size,
            truncation=True,
        )

        if isinstance(predictions, dict):
            predictions = [predictions]

        results.extend({
            "label": prediction["label"].upper(),
            "score": round(float(prediction["score"]), 4),
        } for prediction in predictions)

        completed = min(chunk_start + len(chunk), total)
        if (
            total > PHOBERT_INPUT_CHUNK_SIZE
            and (completed == total or completed % 512 == 0)
        ):
            elapsed = time.perf_counter() - started
            rate = completed / elapsed if elapsed > 0 else 0.0
            print(
                f"PhoBERT inference: {completed:,}/{total:,} | "
                f"{rate:.2f} comment/s",
                flush=True,
            )

    return results


# ============================================================
# 4. STRUCTURAL ANALYSIS
# ============================================================

def analyze_structure(text: str) -> dict[str, Any]:

    try:
        tags = pos_tag(text)

        conjunctions = [
            word.lower().strip(".,!?;:")
            for word, tag in tags
            if tag == "C"
        ]

    except Exception:
        conjunctions = []

    ignored = [
        word for word in conjunctions
        if word in IGNORE_CONJUNCTIONS
    ]

    contrast_hits = [
        marker
        for marker in CONTRAST_MARKERS
        if re.search(
            rf"(?<!\w){re.escape(marker)}(?!\w)",
            text.lower()
        )
    ]

    return {
        "conjunctions": conjunctions,
        "ignored_conjunctions": ignored,
        "contrast_markers": contrast_hits
    }


# ============================================================
# 5. SARCASM / CONTEXT CANDIDATE SCREENING
# ============================================================

def contains_any(text: str, phrases: list[str]) -> list[str]:

    lowered = text.lower()

    return [
        phrase
        for phrase in phrases
        if phrase in lowered
    ]



def should_route_to_qwen(
    text: str,
    phobert_label: str,
    phobert_score: float
) -> tuple[bool, str, dict[str, Any]]:

    structure = analyze_structure(text)

    positive_hits = contains_any(text, POSITIVE_CUES)
    negative_hits = contains_any(text, NEGATIVE_CUES)

    sarcasm_hits = [
        pattern
        for pattern in SARCASM_PATTERNS
        if re.search(pattern, text.lower())
    ]

    slang_hits = contains_any(
        text,
        CONTEXTUAL_SLANG_CUES
    )

    reasons = []

    # 1. Cấu trúc tương phản / nhượng bộ
    if structure["contrast_markers"]:
        reasons.append("Contrast/concession structure")

    # 2. Có đồng thời dấu hiệu POS và NEG
    if positive_hits and negative_hits:
        reasons.append("Positive-negative polarity conflict")

    # 3. Có cấu trúc sarcasm đáng nghi
    if sarcasm_hits:
        reasons.append("Potential sarcasm pattern")

    # 4. Có tiếng lóng cần suy luận ngữ cảnh
    if slang_hits:
        reasons.append(
            "Contextual slang requiring analysis"
        )

    # 5. Nhãn PhoBERT xung đột với tín hiệu cảm xúc
    if phobert_label == "POS" and negative_hits:
        reasons.append(
            "PhoBERT POS conflicts with negative cues"
        )

    elif phobert_label == "NEG" and positive_hits:
        reasons.append(
            "PhoBERT NEG conflicts with positive cues"
        )

    # 6. PhoBERT có độ tự tin thấp
    if phobert_score < LOW_CONFIDENCE_THRESHOLD:
        reasons.append("Low PhoBERT confidence")

    # The first Qwen stage is only trained for POS/NEG/NEU.  A dedicated,
    # explainable rule layer identifies sarcasm/mixed context before it reaches
    # that adapter; the same rule layer will later decide Qwen4B review.
    from qwen17_context_rules import analyse_qwen17_context

    qwen17_context = analyse_qwen17_context(
        text,
        phobert_label=phobert_label,
        phobert_score=phobert_score,
    )
    for rule_reason in qwen17_context.pre_route_reasons:
        tagged_reason = f"Qwen1.7B context rule: {rule_reason}"
        if tagged_reason not in reasons:
            reasons.append(tagged_reason)

    should_route = bool(reasons) or qwen17_context.pre_route_to_qwen17

    metadata = {
        **structure,
        "positive_cues": positive_hits,
        "negative_cues": negative_hits,
        "sarcasm_patterns": sarcasm_hits,
        "slang_hits": slang_hits,
        "qwen17_pre_rule": {
            "complexity_score": qwen17_context.complexity_score,
            "sarcasm_label": qwen17_context.review.sarcasm_label,
            "mixed_label": qwen17_context.review.mixed_label,
            "reasons": qwen17_context.pre_route_reasons,
        },
    }

    return should_route, "; ".join(reasons), metadata


# ============================================================
# 6. FIRST-STAGE ANALYSIS
# ============================================================

def analyze_first_stage(
    texts: list[str]
) -> list[dict[str, Any]]:

    predictions = phobert_predict_batch(texts)

    rows = []
    total = len(texts)
    routing_started = time.perf_counter()

    for index, (text, prediction) in enumerate(
        zip(texts, predictions),
        start=1
    ):

        label = prediction["label"]
        score = prediction["score"]

        route, reason, metadata = should_route_to_qwen(
            text,
            label,
            score
        )

        rows.append({
            "index": index,
            "text": text,
            "phobert_label": label,
            "phobert_score": score,
            "send_to_qwen": route,
            "route_reason": reason,
            "metadata": metadata
        })

        if total > 500 and (index == total or index % 500 == 0):
            elapsed = time.perf_counter() - routing_started
            rate = index / elapsed if elapsed > 0 else 0.0
            print(
                f"PhoBERT routing rules: {index:,}/{total:,} | "
                f"{rate:.2f} comment/s",
                flush=True,
            )

    return rows


# Giữ lại interface cũ để những nơi khác trong dự án
# vẫn có thể gọi dynamic_mixed_sentiment_detector(text).

def dynamic_mixed_sentiment_detector(text: str):

    result = phobert_predict_batch([text])[0]

    return result["label"], result["score"]


# ============================================================
# 7. LOAD REAL COMMENTS FROM POSTGRESQL
# ============================================================

VIETNAMESE_WORDS = {
    "thi", "rat", "hay", "nhu",
    "nay", "dau", "nhieu", "khong", "bao", "lau",
    "duoc", "tat", "lam", "nhau", "vi", "sao",
    "noi", "minh", "ban", "mua", "hang", "dep", "cam",
    "xin", "chao", "thay", "xem", "nghe", "nghi", "biet", "muon", "dang",
    "roi", "qua", "nhe", "cho", "gio", "anh"
}

VIETNAMESE_DIACRITICS = set("ăâđêôơưĂÂĐÊÔƠƯ")


def _looks_like_vietnamese(text: str) -> bool:
    """Fast candidate filter; final sentiment remains PhoBERT's job."""
    if not text or not text.strip():
        return False
    if VIETNAMESE_DIACRITICS.intersection(text):
        return True
    words = set(re.findall(r"[a-zA-ZÀ-ỹ]+", text.lower()))
    return len(words.intersection(VIETNAMESE_WORDS)) >= 2


def load_comments_from_postgres(
    max_comments: int | None = None,
    *,
    required_country: str | None = None,
) -> list[dict[str, str | None]]:
    """Load deduplicated comments with optional channel-country scope.

    Language identity is decided by the fastText gate in ``run_test_pipeline``.
    The old keyword heuristic must not discard records before that model can
    make and record an auditable decision.
    """
    load_dotenv()
    country = (required_country or "").strip().upper() or None
    country_filter_sql = (
        "AND UPPER(TRIM(COALESCE(ch.country, ''))) = %s"
        if country
        else ""
    )
    query_params = (country,) if country else ()
    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url:
        # The GPU worker may live outside Render while the dashboard is
        # deployed there.  A single DSN keeps both sides on the same source of
        # truth instead of silently reading an unrelated local database.
        connection = psycopg2.connect(database_url, connect_timeout=10)
    else:
        connection = psycopg2.connect(
            host=os.getenv("DB_HOST", "localhost"),
            port=os.getenv("DB_PORT", "5432"),
            dbname=os.getenv("DB_NAME", "postgres"),
            user=os.getenv("DB_USER", "postgres"),
            password=os.getenv("DB_PASSWORD", "123456"),
            connect_timeout=10,
        )
    try:
        with connection.cursor() as count_cursor:
            count_cursor.execute(
                f"""
                SELECT COUNT(*)
                FROM youtube_comments c
                LEFT JOIN videos v
                    ON c.source_type = 'video'
                    AND c.video_id = v.video_id
                LEFT JOIN youtube_shorts s
                    ON c.source_type = 'short'
                    AND c.video_id = s.video_id
                LEFT JOIN youtube_channels ch
                    ON ch.channel_id = COALESCE(c.channel_id, v.channel_id, s.channel_id)
                WHERE c.text IS NOT NULL
                {country_filter_sql};
                """,
                query_params,
            )
            total = count_cursor.fetchone()[0]

        # A named cursor is server-side in psycopg2. A regular cursor can
        # still buffer the entire SQL result despite iteration, which defeats
        # the RAM protection for a large production crawl.
        with connection.cursor(name="youtube_comment_stream") as cursor:
            cursor.execute(f"""
                SELECT
                    c.comment_id,
                    c.video_id,
                    COALESCE(c.channel_id, v.channel_id, s.channel_id) AS channel_id,
                    c.source_type,
                    ch.name AS channel_name,
                    c.text
                FROM youtube_comments c
                LEFT JOIN videos v
                    ON c.source_type = 'video'
                    AND c.video_id = v.video_id
                LEFT JOIN youtube_shorts s
                    ON c.source_type = 'short'
                    AND c.video_id = s.video_id
                LEFT JOIN youtube_channels ch
                    ON ch.channel_id = COALESCE(c.channel_id, v.channel_id, s.channel_id)
                WHERE c.text IS NOT NULL
                {country_filter_sql};
            """, query_params)
            # Không dùng fetchall(): full crawl có hàng trăm nghìn comment,
            # còn pipeline chỉ cần giữ các ứng viên tiếng Việt đã loại trùng.
            # Cursor server-side streaming giảm peak RAM nhưng giữ nguyên
            # điều kiện chọn.
            cursor.itersize = 1_000
            seen_texts: set[str] = set()
            selected: list[dict[str, str | None]] = []
            rows_read = 0
            load_started = time.perf_counter()
            for row in cursor:
                rows_read += 1
                raw_text = row[5]
                if not raw_text or not raw_text.strip():
                    pass
                else:
                    text = raw_text.strip()
                    if text not in seen_texts:
                        seen_texts.add(text)
                        selected.append({
                            "comment_id": row[0],
                            "video_id": row[1],
                            "channel_id": row[2],
                            "source_type": row[3],
                            "channel_name": row[4],
                            "text": text,
                        })
                        if max_comments is not None and len(selected) >= max_comments:
                            break
                if rows_read % 10_000 == 0:
                    print(
                        "DB load progress: "
                        f"{rows_read:,}/{total:,} rows | "
                        f"Unique candidates: {len(selected):,} | "
                        f"elapsed: {time.perf_counter() - load_started:.2f}s",
                        flush=True,
                    )
    finally:
        connection.close()

    scope = f"channel.country={country}" if country else "all channel countries"
    print(f"Total comments in database scope ({scope}): {total}")
    print(f"Unique comment candidates before language ID: {len(selected)}")

    if max_comments is not None:
        selected = selected[:max_comments]
        print(f"Comments sent to language ID: {len(selected)} (limit={max_comments})")
    else:
        print(f"Comments sent to language ID: {len(selected)}")
    return selected


# ============================================================
# 8. ALLOW DIRECT EXECUTION WITHOUT SIDE EFFECT ON IMPORT
# ============================================================

if __name__ == "__main__":

    comment_records = load_comments_from_postgres(
        max_comments=int(os.getenv("NLP_MAX_COMMENTS", "1000"))
    )
    results = analyze_first_stage([record["text"] for record in comment_records])

    for row in results:
        print(
            f"{row['phobert_label']:<5} | "
            f"{row['phobert_score']:<7} | "
            f"{row['text'][:60]}"
        )
