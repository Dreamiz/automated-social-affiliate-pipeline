"""Auditable language identification before Vietnamese sentiment inference.

The sentiment models are trained for Vietnamese.  This module therefore uses
fastText's compact ``lid.176.ftz`` model as a strict gate before PhoBERT,
instead of treating a small keyword list as proof that a comment is Vietnamese.
"""

from __future__ import annotations

import os
import re
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = PROJECT_DIR / "models" / "language_id" / "lid.176.ftz"
VIETNAMESE_DIACRITICS = frozenset(
    "ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệ"
    "ìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
)
# The fallback intentionally contains grammatical and conversational words,
# rather than sentiment labels alone.  It only exists to preserve code-switched
# Vietnamese comments when fastText is uncertain or is distracted by a few
# common English insertions ("ok", "yes", "anyway", ...).
VIETNAMESE_MIXED_MARKERS = frozenset({
    "ạ", "à", "àh", "bạn", "bị", "cái", "cảm", "cho", "có", "của",
    "cũng", "đẹp", "được", "đi", "em", "ghê", "hay", "không", "là",
    "mà", "mọi", "mình", "này", "nha", "nhé", "nó", "quá", "rất",
    "rồi", "sao", "thật", "thì", "thôi", "tôi", "vậy", "vì", "với",
    "yêu", "xem", "đúng",
})
TOKEN_RE = re.compile(r"[\wÀ-ỹ]+", re.UNICODE)


class LanguageIdentifierUnavailable(RuntimeError):
    """Raised when the enabled language gate has no usable model."""


@dataclass(frozen=True)
class LanguageDecision:
    """One deterministic gate decision retained in NLP output provenance."""

    language_label: str
    language_confidence: float
    accepted_for_vietnamese_nlp: bool
    language_source: str
    language_reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _enabled() -> bool:
    return os.getenv("LANGUAGE_ID_ENABLED", "1").strip().lower() not in {
        "0", "false", "no"
    }


def _minimum_confidence() -> float:
    try:
        value = float(os.getenv("LANGUAGE_ID_MIN_CONFIDENCE", "0.70"))
    except ValueError:
        value = 0.70
    return min(0.99, max(0.0, value))


def _allow_mixed_vietnamese() -> bool:
    return os.getenv("LANGUAGE_ID_ALLOW_MIXED_VI", "1").strip().lower() not in {
        "0", "false", "no"
    }


def _mixed_vietnamese_evidence(text: str) -> tuple[bool, int, tuple[str, ...]]:
    """Return a conservative local-language signal for code-switched text.

    A single token such as ``quá`` must not turn an English sentence into
    Vietnamese.  We require either several Vietnamese diacritics plus one
    conversational marker, or two distinct Vietnamese markers.
    """
    diacritic_count = sum(character.lower() in VIETNAMESE_DIACRITICS for character in text)
    tokens = {token.lower() for token in TOKEN_RE.findall(text)}
    markers = tuple(sorted(tokens.intersection(VIETNAMESE_MIXED_MARKERS)))
    accepted = (diacritic_count >= 3 and bool(markers)) or len(markers) >= 2
    return accepted, diacritic_count, markers


def configured_model_path() -> Path:
    value = os.getenv("LANGUAGE_ID_MODEL_PATH", "").strip()
    if not value:
        return DEFAULT_MODEL_PATH
    configured_path = Path(value)
    return configured_path if configured_path.is_absolute() else PROJECT_DIR / configured_path


class FastTextLanguageIdentifier:
    """Lazy CPU-only wrapper around fastText LID with explicit provenance."""

    def __init__(
        self,
        *,
        model_path: Path | None = None,
        minimum_confidence: float | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_path = model_path or configured_model_path()
        self.minimum_confidence = (
            _minimum_confidence()
            if minimum_confidence is None
            else min(0.99, max(0.0, float(minimum_confidence)))
        )
        self._model = model

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.model_path.is_file():
            raise LanguageIdentifierUnavailable(
                "Không tìm thấy fastText language-ID model tại "
                f"{self.model_path}. Chạy: "
                "venv\\Scripts\\python.exe scripts\\download_language_id_model.py"
            )
        try:
            import fasttext
        except ImportError as error:
            raise LanguageIdentifierUnavailable(
                "Thiếu dependency fasttext-community. Cài requirements.txt trước khi chạy NLP."
            ) from error
        self._model = fasttext.load_model(str(self.model_path))
        return self._model

    def classify(self, text: str) -> LanguageDecision:
        cleaned = " ".join(str(text or "").split())
        if not cleaned:
            return LanguageDecision(
                language_label="UNKNOWN",
                language_confidence=0.0,
                accepted_for_vietnamese_nlp=False,
                language_source="fasttext-lid.176",
                language_reason="EMPTY_TEXT",
            )
        labels, probabilities = self._load_model().predict(cleaned, k=1)
        raw_label = str(labels[0]).removeprefix("__label__").lower()
        label = raw_label
        confidence = float(probabilities[0])
        accepted = label == "vi" and confidence >= self.minimum_confidence
        mixed_evidence, diacritic_count, markers = _mixed_vietnamese_evidence(cleaned)
        if (
            not accepted
            and _allow_mixed_vietnamese()
            and mixed_evidence
            # A very certain foreign-language decision should win.  This only
            # rescues ambiguous/code-switched text, not ordinary English.
            and confidence < 0.90
        ):
            return LanguageDecision(
                language_label="vi-mixed",
                language_confidence=round(confidence, 6),
                accepted_for_vietnamese_nlp=True,
                language_source="fasttext-lid.176+mixed-vi-evidence",
                language_reason=(
                    f"VI_MIXED_OVERRIDE:fasttext={raw_label}:{confidence:.3f};"
                    f"diacritics={diacritic_count};markers={','.join(markers)}"
                ),
            )
        if label != "vi" and confidence >= self.minimum_confidence:
            reason = f"NON_VI_TOP_LABEL:{label}"
        elif label != "vi":
            label = "UNCERTAIN"
            reason = f"LOW_CONFIDENCE_TOP_LABEL:{raw_label}:{confidence:.3f}"
        elif not accepted:
            reason = f"VI_BELOW_CONFIDENCE:{confidence:.3f}<{self.minimum_confidence:.3f}"
        else:
            reason = f"VI_CONFIDENT:{confidence:.3f}"
        return LanguageDecision(
            language_label=label,
            language_confidence=round(confidence, 6),
            accepted_for_vietnamese_nlp=accepted,
            language_source="fasttext-lid.176",
            language_reason=reason,
        )


@lru_cache(maxsize=1)
def get_language_identifier() -> FastTextLanguageIdentifier:
    """Return the single model instance used for a pipeline run."""
    return FastTextLanguageIdentifier()


def classify_for_vietnamese_nlp(text: str) -> LanguageDecision:
    """Classify one comment, or make an explicit bypass decision when disabled."""
    if not _enabled():
        return LanguageDecision(
            language_label="BYPASSED",
            language_confidence=1.0,
            accepted_for_vietnamese_nlp=True,
            language_source="disabled-by-configuration",
            language_reason="LANGUAGE_ID_ENABLED=0",
        )
    return get_language_identifier().classify(text)
