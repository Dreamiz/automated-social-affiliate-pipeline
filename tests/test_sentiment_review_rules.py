from sentiment_review_rules import (
    RULE_PROFILE_CANDIDATE,
    analyse_review_rules,
    human_evaluation_fields,
)


def test_clear_mixed_sentiment_uses_distinct_aspects():
    result = analyse_review_rules("Thiết kế đẹp nhưng pin yếu và máy hơi nóng.")
    assert result.mixed_label == "TRUE"
    assert result.sarcasm_label == "FALSE"
    assert {"design", "battery"}.issubset(set(result.aspects))


def test_sarcasm_needs_contradictory_negative_outcome():
    result = analyse_review_rules("Hay quá, xem được 2 phút thì đứng máy luôn.", phobert_label="POS", phobert_score=0.93)
    assert result.sarcasm_label == "TRUE"
    assert result.mixed_label != "TRUE"


def test_emoji_is_not_sufficient_evidence_for_sarcasm():
    result = analyse_review_rules(
        "Hay quá 😂 nhưng máy hơi lag.",
        phobert_label="POS",
        phobert_score=0.60,
    )
    assert result.sarcasm_label != "TRUE"
    assert any("supporting_laughter_or_emoji" in item for item in result.sarcasm_evidence)


def test_neutral_question_is_not_mixed_or_sarcasm():
    result = analyse_review_rules("Máy này giá bao nhiêu vậy shop?")
    assert result.sarcasm_label == "FALSE"
    assert result.mixed_label == "FALSE"
    assert result.information_request_label == "TRUE"
    assert result.information_request_override_eligible is True

def test_technical_question_is_neu_information_request_not_sarcasm():
    result = analyse_review_rules(
        "Có cách nào xem FOS tiêu chuẩn không? Máy em không hiện như vậy."
    )
    assert result.information_request_label == "TRUE"
    assert result.information_request_override_eligible is True
    assert result.sarcasm_label != "TRUE"


def test_negative_question_does_not_get_neu_information_override():
    result = analyse_review_rules("Sản phẩm tệ quá, xử lý sao vậy shop?")
    assert result.information_request_override_eligible is False


def test_but_alone_does_not_trigger_mixed():
    result = analyse_review_rules("Mình hỏi nhưng chưa thấy shop trả lời.")
    assert result.mixed_label == "FALSE"
    assert result.sarcasm_label == "FALSE"


def test_model_disagreement_requires_review():
    result = analyse_review_rules(
        "Sản phẩm dùng ổn.",
        phobert_label="POS",
        phobert_score=0.95,
        qwen_label="NEG",
    )
    assert result.validation_status == "REVIEW_MODEL_DISAGREEMENT"
    assert result.manual_review_required is True


def test_negative_phobert_with_clear_positive_cue_requires_review():
    result = analyse_review_rules(
        "Hay, làm clip dài hơn tí chị nhé",
        phobert_label="NEG",
        phobert_score=0.95,
    )

    assert result.positive_evidence == ["hay@clause1:general"]
    assert result.validation_status == "REVIEW_PHOBERT_POSITIVE_CONFLICT"
    assert result.manual_review_required is True


def test_negated_positive_word_does_not_create_positive_conflict():
    result = analyse_review_rules(
        "Không hay như video trước",
        phobert_label="NEG",
        phobert_score=0.95,
    )

    assert result.positive_evidence == []
    assert result.validation_status != "REVIEW_PHOBERT_POSITIVE_CONFLICT"


def test_human_evaluation_is_not_fabricated_without_reference():
    result = analyse_review_rules("Video hay và hữu ích.", phobert_label="POS", qwen_label="POS")
    fields = human_evaluation_fields(
        phobert_label="POS",
        qwen_label="POS",
        rule_review=result,
    )
    assert fields["has_human_reference"] == "False"
    assert fields["phobert_correct_vs_human"] == "NOT_EVALUABLE"


def test_human_evaluation_compares_when_reference_exists():
    result = analyse_review_rules("Video hay và hữu ích.", phobert_label="POS", qwen_label="POS")
    fields = human_evaluation_fields(
        phobert_label="POS",
        qwen_label="POS",
        human_sentiment="POS",
        human_sarcasm="false",
        human_mixed="false",
        rule_review=result,
    )
    assert fields["phobert_correct_vs_human"] == "True"
    assert fields["qwen_correct_vs_human"] == "True"
    assert fields["rule_sarcasm_correct_vs_human"] == "True"


def test_repeated_question_marks_are_not_mojibake():
    result = analyse_review_rules("Shop trả lời giúp mình được không ????", phobert_label="NEU", phobert_score=0.9)
    assert "POSSIBLE_MOJIBAKE" not in result.data_quality_flags


def test_candidate_profile_does_not_read_url_slash_s_as_sarcasm():
    result = analyse_review_rules(
        "Bạn có thể đặt mua tại https://s.shopee.vn/abc nhé",
        rule_profile=RULE_PROFILE_CANDIDATE,
    )
    assert result.sarcasm_label == "FALSE"
    assert not result.sarcasm_evidence


def test_candidate_profile_keeps_standalone_slash_s_marker():
    result = analyse_review_rules(
        "Hay quá /s",
        rule_profile=RULE_PROFILE_CANDIDATE,
    )
    assert result.sarcasm_label == "TRUE"
    assert "explicit_marker=/s" in result.sarcasm_evidence


def test_candidate_profile_understands_social_negation_ko_chan():
    result = analyse_review_rules(
        "Các bài tập này rất hay, nghe ko chán lun.",
        rule_profile=RULE_PROFILE_CANDIDATE,
    )
    assert result.mixed_label == "FALSE"
    assert not result.negative_evidence


def test_candidate_profile_understands_khong_hu_hong_as_positive():
    result = analyse_review_rules(
        "Mình mua máy rồi, vẫn tốt, không hư hỏng gì hết.",
        rule_profile=RULE_PROFILE_CANDIDATE,
    )
    assert result.mixed_label == "FALSE"
    assert not result.negative_evidence


def test_candidate_profile_understands_chang_thay_chan_as_positive():
    result = analyse_review_rules(
        "Các bạn nhảy hay quá, tớ xem mà chẳng thấy chán.",
        phobert_label="POS",
        rule_profile=RULE_PROFILE_CANDIDATE,
    )
    assert result.sarcasm_label == "FALSE"
    assert result.mixed_label == "FALSE"
    assert not result.negative_evidence


def test_candidate_profile_ignores_a_resolved_problem_for_complex_flags():
    result = analyse_review_rules(
        "Em cảm ơn thầy đã chia sẻ, rất hay ạ! Em đang bị sai lỗi 2 nhưng đã biết khắc phục như thế nào rồi ạ! Em biết ơn Thầy.",
        phobert_label="POS",
        rule_profile=RULE_PROFILE_CANDIDATE,
    )
    assert result.sarcasm_label == "FALSE"
    assert result.mixed_label == "FALSE"
    assert "resolved_issue_suppressed_negative" in result.mixed_evidence


def test_candidate_profile_marks_constructive_praise_as_mixed():
    result = analyse_review_rules(
        "Video nếu có thuyết minh thì hay hơn, nhưng như thế cũng khá dễ hiểu rồi. Chậm rãi, cảm ơn bạn chia sẻ nhé.",
        phobert_label="POS",
        rule_profile=RULE_PROFILE_CANDIDATE,
    )
    assert result.sarcasm_label == "FALSE"
    assert result.mixed_label == "TRUE"
    assert "constructive_improvement_with_positive_acknowledgement" in result.mixed_evidence


def test_candidate_profile_does_not_treat_hay_as_positive_when_it_means_or():
    result = analyse_review_rules(
        "Bạn dùng gmail hay zalo cho mình hỏi một tí được không?",
        rule_profile=RULE_PROFILE_CANDIDATE,
    )
    assert result.sarcasm_label == "FALSE"
    assert not result.positive_evidence
    assert result.information_request_override_eligible is True


def test_conversational_question_without_question_mark_is_neutral():
    result = analyse_review_rules(
        "Mùa đông cũng mang phơi giá à bạn",
        phobert_label="NEG",
        phobert_score=0.9,
        qwen_label="NEG",
    )
    assert result.information_request_label == "TRUE"
    assert result.information_request_override_eligible is True


def test_hay_sao_question_without_question_mark_is_neutral():
    result = analyse_review_rules(
        "Cho mình hỏi bước tiếp theo mới để cây vào hay sao ạ",
        phobert_label="NEG",
        phobert_score=0.9,
        qwen_label="NEG",
    )
    assert result.information_request_label == "TRUE"
    assert result.information_request_override_eligible is True


def test_weather_heat_is_not_negative_cue():
    result = analyse_review_rules(
        "Nếu mùa hè nóng quá thì để chỗ râm mát thôi",
        phobert_label="NEG",
        phobert_score=0.9,
    )
    assert not result.negative_evidence
