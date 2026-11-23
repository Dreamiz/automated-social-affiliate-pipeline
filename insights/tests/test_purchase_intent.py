from insights.services.purchase_intent import analyse_purchase_intent


def test_ready_to_buy_requires_explicit_purchase_behavior():
    result = analyse_purchase_intent(
        "Cho em chốt luôn mẫu laptop này, gửi link mua giúp em.",
        final_sentiment="POS",
    )

    assert result.label == "READY_TO_BUY"
    assert result.affiliate_eligible is True
    assert result.score >= 70


def test_neutral_price_question_is_consideration_not_no_intent():
    result = analyse_purchase_intent(
        "Máy này giá bao nhiêu, còn hàng không shop?",
        final_sentiment="NEU",
    )

    assert result.label in {"CONSIDERING", "READY_TO_BUY"}
    assert result.score >= 45


def test_negative_no_purchase_phrase_blocks_affiliate_link():
    result = analyse_purchase_intent(
        "Sản phẩm tệ, không bao giờ mua nữa.",
        final_sentiment="NEG",
    )

    assert result.label == "NO_INTENT"
    assert result.affiliate_eligible is False


def test_complex_context_stays_auditable_and_requires_review():
    result = analyse_purchase_intent(
        "Thiết kế đẹp nhưng pin yếu, em đang tính mua nên còn phân vân.",
        final_sentiment="POS",
        mixed_sentiment=True,
    )

    assert result.requires_review is True
    assert result.affiliate_eligible is False
