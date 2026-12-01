from pathlib import Path

from language_identification import FastTextLanguageIdentifier


class _FakeModel:
    def __init__(self, label: str, score: float):
        self.label = label
        self.score = score

    def predict(self, text: str, k: int = 1):
        return ([f"__label__{self.label}"], [self.score])


def test_accepts_confident_vietnamese_without_loading_a_real_model():
    identifier = FastTextLanguageIdentifier(
        model_path=Path("unused.ftz"),
        minimum_confidence=0.70,
        model=_FakeModel("vi", 0.93),
    )

    decision = identifier.classify("Video này rất hay")

    assert decision.accepted_for_vietnamese_nlp is True
    assert decision.language_label == "vi"
    assert decision.language_reason.startswith("VI_CONFIDENT")


def test_rejects_non_vietnamese_before_sentiment():
    identifier = FastTextLanguageIdentifier(
        model_path=Path("unused.ftz"),
        minimum_confidence=0.70,
        model=_FakeModel("en", 0.98),
    )

    decision = identifier.classify("This video is amazing")

    assert decision.accepted_for_vietnamese_nlp is False
    assert decision.language_label == "en"
    assert decision.language_reason == "NON_VI_TOP_LABEL:en"


def test_rejects_low_confidence_vietnamese_for_auditable_review():
    identifier = FastTextLanguageIdentifier(
        model_path=Path("unused.ftz"),
        minimum_confidence=0.70,
        model=_FakeModel("vi", 0.42),
    )

    decision = identifier.classify("hay")

    assert decision.accepted_for_vietnamese_nlp is False
    assert decision.language_reason.startswith("VI_BELOW_CONFIDENCE")


def test_marks_low_confidence_non_vietnamese_as_uncertain_not_verified_non_vi():
    identifier = FastTextLanguageIdentifier(
        model_path=Path("unused.ftz"),
        minimum_confidence=0.70,
        model=_FakeModel("en", 0.42),
    )

    decision = identifier.classify("Đẹp quá, thank you")

    assert decision.accepted_for_vietnamese_nlp is True
    assert decision.language_label == "vi-mixed"
    assert decision.language_reason.startswith("VI_MIXED_OVERRIDE:fasttext=en")


def test_does_not_turn_an_english_sentence_with_one_vietnamese_word_into_vi():
    identifier = FastTextLanguageIdentifier(
        model_path=Path("unused.ftz"),
        minimum_confidence=0.70,
        model=_FakeModel("en", 0.56),
    )

    decision = identifier.classify("This video is too quá cool")

    assert decision.accepted_for_vietnamese_nlp is False
    assert decision.language_label == "UNCERTAIN"


def test_does_not_override_a_very_confident_foreign_language_prediction():
    identifier = FastTextLanguageIdentifier(
        model_path=Path("unused.ftz"),
        minimum_confidence=0.70,
        model=_FakeModel("en", 0.96),
    )

    decision = identifier.classify("This is very đẹp and good")

    assert decision.accepted_for_vietnamese_nlp is False
    assert decision.language_label == "en"
