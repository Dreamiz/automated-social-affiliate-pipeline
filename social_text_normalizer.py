"""Conservative Vietnamese social-media abbreviation normalization.

The raw comment is never modified.  Only model input receives safe expansions;
ambiguous forms are preserved and exposed as audit tags instead of being
silently mapped to the wrong meaning.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class NormalizationResult:
    text: str
    tags: tuple[str, ...] = ()


_SAFE_REPLACEMENTS = {
    "sp": "sản phẩm",
    "mn": "mọi người",
    "ae": "anh em",
    "ib": "inbox",
    "inb": "inbox",
    "rep": "trả lời",
    "sdt": "số điện thoại",
    "avt": "ảnh đại diện",
    "vid": "video",
    "ko": "không",
    "kh": "không",
    "hok": "không",
    "hong": "không",
    "hông": "không",
    "khum": "không",
    "roi": "rồi",
    "z": "vậy",
    "dzậy": "vậy",
    "chx": "chưa",
    "anqp": "an ninh quốc phòng",
    "qp": "quốc phòng",
    "qg": "quốc gia",
    "tgian": "thời gian",
    "dth": "dễ thương",
    "gdgt": "giáo dục giới tính",
    "gdcd": "giáo dục công dân",
    "tgdđ": "Thế Giới Di Động",
}

_AMBIGUOUS = {
    "k": "NEGATION_OR_OTHER",
    "dc": "DUOC_OR_DIA_CHI",
    "đc": "DUOC_OR_DIA_CHI",
    "vs": "VOI_OR_VE_SINH",
    "mk": "MINH_OR_MAT_KHAU",
    "m": "MAY_OR_MINH",
    "t": "TAO_OR_TOI_OR_TO",
    "b": "BAN_OR_OTHER",
    "h": "GIO_OR_OTHER",
    "hn": "HOM_NAY_OR_HA_NOI",
    "hp": "HANH_PHUC_OR_HAI_PHONG",
    "gd": "GIA_DINH_OR_GIAM_DOC",
    "dl": "DEADLINE_OR_DA_LAT",
    # Do not force these unaccented forms to one meaning; nearby context is
    # required and an incorrect expansion can change the model label.
    "ngu": "NGU_OR_NGU",
    "khung": "KHUNG_OR_KHUNG",
    "dien": "DIEN_OR_DIEN",
    "dt": "DIEN_THOAI_OR_DOI_TAC",
    "thu": "THU_OR_THU",
    "han": "HAN_OR_HAN",
    "kg": "KHONG_OR_KILOGRAM",
    "pbct": "PHAN_BIET_CHUNG_TOC",
    "pbgt": "PHAN_BIET_GIOI_TINH",
    "pbtg": "PHAN_BIET_THEO_NGU_CANH",
    "dk": "DANG_KY_OR_DIEU_KIEN",
    "ntn": "NHU_THE_NAO_OR_NAY",
    "s": "SAO_OR_SO",
    "v": "VAY_OR_OTHER",
    "ch": "CHUA_OR_OTHER",
    "c": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "cac": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "cak": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "kak": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "l": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "lon": "LON_OR_LON_OR_LON",
    "loz": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "đ": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "d": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "del": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "dell": "DELL_BRAND_OR_POSSIBLE_PROFANITY",
    "bv": "BAO VE_OR_BENH VIEN",
    "tg": "THE GIOI_OR_THOI GIAN",
    "cx": "CUNG_OR_CAM XUC",
    "td": "THE DUC_OR_TINH DUC",
    "cd": "CD_OR_CONG DAN_OR_POSSIBLE_PROFANITY",
    "vv": "VUI VE_OR_VAN VAN",
    "dg": "DANG_OR_DUONG",
    "đg": "DANG_OR_DUONG",
    "cc": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "cl": "POSSIBLE_PROFANITY_OR_CONTEXT",
    "xl": "XIN_LOI_OR_POSSIBLE_PROFANITY",
    "xaoloz": "POSSIBLE_PROFANITY",
    "chos": "POSSIBLE_PROFANITY",
    "clm": "KINH_TE_OR_POSSIBLE_PROFANITY",
    "kt": "KINH_TE_OR_KIEN_TRUC_OR_KY_THUAT",
    "bn": "BAN_OR_BENH_NHAN",
}

_NEGATION_TARGETS = {
    "tốt", "hay", "đẹp", "ổn", "thích", "muốn", "có", "được", "phải",
    "nên", "dùng", "mua", "xem", "hiểu", "biết", "giống", "hợp",
}
_QUESTION_FOLLOWING = {"cô", "co", "ạ", "a", "nha", "nhé", "ha", "hả", "vậy", "vay", "?", "!", ".", ","}
_LOCATION_PREPOSITIONS = {"đi", "ở", "tại", "về", "đến", "qua", "từ"}
_TIME_TARGETS = {"nay", "hôm", "mai", "qua", "phải", "đã", "sẽ"}
_DEADLINE_TARGETS = {"trễ", "sát", "quá", "qua", "gần", "chạy"}
_KG_NEGATION_PREVIOUS = {"ok", "co", "có", "duoc", "được"}
_KG_NEGATION_FOLLOWING = {"co", "có", "biet", "biết", "can", "cần", "muon", "muốn"}
_CAC_FOLLOWING = {
    "san", "pham", "kenh", "ban", "nguoi", "loai", "mat", "hang", "video",
    "cau", "binh", "luan", "thong", "tin", "tu", "mon", "bai", "link",
    "shop", "cau", "hoi", "chu", "chuong", "danh", "muc",
}
_HAPPY_TARGETS = {"chúc", "sống", "mãi", "luôn", "được", "tình", "gia"}
_PROFANITY = {"dcm", "dmm", "clgt", "vl", "vcl", "vaiz", "vãi"}
_POSSIBLE_PROFANITY = {
    "c", "cac", "cak", "kak", "l", "lon", "loz", "đ", "d", "del", "dell", "cd",
    "cc", "cl", "xl", "xaoloz", "chos", "clm",
}
_IDENTITY_TERMS = {"lgbt", "lgbtq", "lgbtq_plus"}


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def normalize_social_text(text: str) -> NormalizationResult:
    """Expand only safe or strongly contextual abbreviations."""
    value = re.sub(r"(?i)(?<!\w)đ\s*/\s*c(?!\w)", "địa chỉ", text or "")
    value = re.sub(r"(?i)(?<!\w)lgbtq\+(?!\w)", "lgbtq_plus", value)
    tokens = _tokens(value)
    lowered = [token.lower() for token in tokens]
    tags: set[str] = set()
    output: list[str] = []

    for index, token in enumerate(tokens):
        lower = lowered[index]
        previous = lowered[index - 1] if index else ""
        following = lowered[index + 1] if index + 1 < len(tokens) else ""

        if lower in _SAFE_REPLACEMENTS:
            output.append(_SAFE_REPLACEMENTS[lower])
            tags.add(f"expanded:{lower}")
            continue

        if lower in _PROFANITY:
            tags.add(f"profanity:{lower}")
            output.append(token)
            continue

        if lower in _POSSIBLE_PROFANITY:
            tags.add(f"possible_profanity:{lower}")

        if lower in _IDENTITY_TERMS:
            tags.add(f"identity:{lower}")
            output.append(token)
            continue

        if lower == "tphcm":
            output.append("thành phố hồ chí minh")
            tags.add("expanded:tphcm")
            continue

        if lower == "k" and (following in _QUESTION_FOLLOWING or not following):
            output.append("không")
            tags.add("expanded:k=question")
            continue

        if lower == "k" and (following in _NEGATION_TARGETS or previous in {"này", "đó", "nó"}):
            output.append("không")
            tags.add("expanded:k")
            continue

        if lower in {"dc", "đc"} and following in {"không", "ko", "k", "chưa", "rồi", "quá"}:
            output.append("được")
            tags.add(f"expanded:{lower}")
            continue

        if lower == "h" and (previous.isdigit() or following in {"sáng", "chiều", "tối"}):
            output.append("giờ")
            tags.add("expanded:h")
            continue

        if lower == "hn":
            if previous in _LOCATION_PREPOSITIONS:
                output.append("hà nội")
                tags.add("expanded:hn=ha_noi")
                continue
            if following in _TIME_TARGETS or previous in {"từ", "đến", "hết"}:
                output.append("hôm nay")
                tags.add("expanded:hn=hom_nay")
                continue

        if lower == "hp":
            if previous in _LOCATION_PREPOSITIONS:
                output.append("hải phòng")
                tags.add("expanded:hp=hai_phong")
                continue
            if previous in _HAPPY_TARGETS or following in {"nhé", "nha", "thôi"}:
                output.append("hạnh phúc")
                tags.add("expanded:hp=hanh_phuc")
                continue

        if lower == "dl":
            if previous in _LOCATION_PREPOSITIONS:
                output.append("đà lạt")
                tags.add("expanded:dl=da_lat")
                continue
            if previous in _DEADLINE_TARGETS or following in _DEADLINE_TARGETS:
                output.append("deadline")
                tags.add("expanded:dl=deadline")
                continue

        if lower == "kg":
            if previous.isdigit() or following in {"g", "gram", "gam"}:
                output.append("ki-lô-gram")
                tags.add("expanded:kg=kilogram")
                continue
            if previous in _KG_NEGATION_PREVIOUS or following in _KG_NEGATION_FOLLOWING:
                output.append("không")
                tags.add("expanded:kg=khong")
                continue

        if lower == "cac" and following in _CAC_FOLLOWING:
            output.append("các")
            tags.add("expanded:cac=cac")
            continue

        if lower in _AMBIGUOUS:
            tags.add(f"ambiguous:{lower}={_AMBIGUOUS[lower]}")
        output.append(token)

    normalized = " ".join(output)
    normalized = re.sub(r"\s+([,.!?;:])", r"\1", normalized)
    normalized = re.sub(r"([(/])\s+", r"\1", normalized)
    return NormalizationResult(normalized.strip(), tuple(sorted(tags)))
