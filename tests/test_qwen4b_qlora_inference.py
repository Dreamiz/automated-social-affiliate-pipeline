import pytest

from qwen4b_qlora_inference import (
    build_contextual_review_parts,
    build_contextual_review_prompt,
    build_prompt,
    parse_label,
    resolve_prompt_parts,
)


def test_qwen4b_prompt_uses_training_format():
    prompt = build_prompt("Máy dùng ổn.")
    assert "NEG, POS hoặc NEU" in prompt
    assert prompt.endswith("Nhãn:")


def test_qwen4b_label_parser_is_safe():
    assert parse_label(" pos\n") == "POS"
    assert parse_label("negative") == "NEG"
    with pytest.raises(ValueError):
        parse_label("không hợp lệ")


def test_qwen4b_contextual_prompt_keeps_three_label_contract():
    prompt = build_contextual_review_prompt(
        "Hay quá, xem được 2 phút thì đứng máy.",
        {
            "sarcasm_signal": "TRUE",
            "mixed_signal": "FALSE",
            "information_request_signal": "TRUE",
            "sarcasm_evidence": ["positive_surface_followed_by_negative_outcome"],
        },
    )
    assert "Sarcasm có thể là lời khen" in prompt
    assert "sarcasm=TRUE" in prompt
    assert "information_request=TRUE" in prompt
    assert "chỉ trả đúng một nhãn POS, NEG hoặc NEU" in prompt
    assert prompt.endswith("Nhãn:")


def test_contextual_prompt_parts_keep_comment_and_label_boundaries():
    prefix, suffix = build_contextual_review_parts({"sarcasm_signal": "FALSE"})
    assert prefix.endswith("<comment>")
    assert suffix == "</comment>\nNhãn:"


def test_label_only_mode_ignores_context_and_matches_training_prompt_parts():
    prefix, suffix, mode = resolve_prompt_parts(
        {"sarcasm_signal": "TRUE"},
        prompt_mode="label_only",
    )
    assert mode == "label_only"
    assert "Sarcasm có thể" not in prefix
    assert prefix.endswith("Bình luận: ")
    assert suffix == "\nNhãn:"
