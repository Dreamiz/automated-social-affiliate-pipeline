from qwen17_context_rules import analyse_qwen17_context
from qwen_lora_inference import build_prompt, parse_label


def test_qwen17_uses_the_label_only_training_prompt():
    prompt = build_prompt("Máy dùng ổn.")
    assert prompt.endswith("Nhãn:")
    assert "đúng một nhãn NEG, POS hoặc NEU" in prompt
    assert parse_label("NEGUU") == "NEG"


def test_mixed_case_is_sent_through_both_context_stages():
    result = analyse_qwen17_context(
        "Thiết kế đẹp nhưng pin yếu và máy hơi nóng.",
        phobert_label="POS",
        phobert_score=0.91,
        qwen17_label="POS",
    )
    assert result.pre_route_to_qwen17 is True
    assert result.review.mixed_label == "TRUE"
    assert result.route_to_qwen4 is True


def test_ironic_surface_praise_is_forced_to_qwen4_review():
    result = analyse_qwen17_context(
        "Hay quá, xem được 2 phút thì đứng máy luôn.",
        phobert_label="POS",
        phobert_score=0.93,
        qwen17_label="POS",
    )
    assert result.review.sarcasm_label == "TRUE"
    assert result.route_to_qwen4 is True


def test_simple_high_confidence_praise_stops_after_qwen17():
    result = analyse_qwen17_context(
        "Video rất hay, cảm ơn bạn đã chia sẻ.",
        phobert_label="POS",
        phobert_score=0.96,
        qwen17_label="POS",
    )
    assert result.pre_route_to_qwen17 is False
    assert result.route_to_qwen4 is False


def test_model_disagreement_is_forced_to_qwen4_review():
    result = analyse_qwen17_context(
        "Sản phẩm dùng ổn.",
        phobert_label="POS",
        phobert_score=0.95,
        qwen17_label="NEG",
    )
    assert result.route_to_qwen4 is True
    assert any("khác nhau" in reason for reason in result.qwen4_review_reasons)


def test_information_request_is_forced_through_the_qwen_cascade():
    result = analyse_qwen17_context(
        "Anh đăng plugin trên đâu vậy, cho em xin với.",
        phobert_label="NEG",
        phobert_score=0.97,
        qwen17_label="NEG",
    )
    assert result.review.information_request_override_eligible is True
    assert result.pre_route_to_qwen17 is True
    assert result.route_to_qwen4 is True
