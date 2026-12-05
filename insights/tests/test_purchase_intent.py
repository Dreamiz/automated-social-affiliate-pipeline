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


def test_unaccented_purchase_questions_are_research_or_consideration():
    result = analyse_purchase_intent(
        "xin thong tin sp nay, ten gi va mua o dau?",
        final_sentiment="NEU",
    )
    assert result.label in {"CONSIDERING", "RESEARCHING", "READY_TO_BUY"}
    assert (
        "purchase_question_or_link_request" in result.reasons
        or "product_research_signal" in result.reasons
    )


def test_educational_where_question_is_not_purchase_intent():
    result = analyse_purchase_intent(
        "Âm /l/ khó quá cô ạ, em không nghe rõ cô nói để lưỡi ở đâu.",
        final_sentiment="NEU",
    )

    assert result.label == "NO_INTENT"
    assert "purchase_question_or_link_request" not in result.reasons


def test_terminal_k_is_question_not_purchase_negation():
    from social_text_normalizer import normalize_social_text

    normalized = normalize_social_text("chữ P phát ra gần giống chữ ph tiếng Việt k cô?")

    assert "không cô?" in normalized.text
    assert "expanded:k=question" in normalized.tags
    result = analyse_purchase_intent("chữ P phát ra gần giống chữ ph tiếng Việt k cô?", final_sentiment="NEU")
    assert result.label == "NO_INTENT"
    assert "explicit_no_purchase" not in result.reasons

def test_ambiguous_unaccented_words_are_not_forced_to_one_meaning():
    from social_text_normalizer import normalize_social_text

    result = normalize_social_text("ngu khung dien dt thu han")

    assert "ambiguous:ngu=NGU_OR_NGU" in result.tags
    assert "ambiguous:dien=DIEN_OR_DIEN" in result.tags
    assert "ambiguous:dt=DIEN_THOAI_OR_DOI_TAC" in result.tags
    assert "ngu khung dien dt thu han" in result.text


def test_kg_uses_local_context_for_negation_or_weight():
    from social_text_normalizer import normalize_social_text

    assert normalize_social_text("ban hang tren shoppe co ok kg ban").text.endswith("không ban")
    assert normalize_social_text("mua 5 kg gao").text == "mua 5 ki-lô-gram gao"


def test_social_abbreviations_are_recorded_without_forcing_ambiguous_meanings():
    from social_text_normalizer import normalize_social_text

    result = normalize_social_text("dk ntn s v z dzậy ch chx")

    assert "ambiguous:dk=DANG_KY_OR_DIEU_KIEN" in result.tags
    assert "ambiguous:ntn=NHU_THE_NAO_OR_NAY" in result.tags
    assert "ambiguous:s=SAO_OR_SO" in result.tags
    assert "ambiguous:v=VAY_OR_OTHER" in result.tags
    assert "expanded:z" in result.tags
    assert "expanded:dzậy" in result.tags
    assert "expanded:chx" in result.tags


def test_short_tokens_are_only_profanity_candidates_and_keep_original_text():
    from social_text_normalizer import normalize_social_text

    result = normalize_social_text("dell lon l del cac")

    assert result.text == "dell lon l del cac"
    assert "possible_profanity:dell" in result.tags
    assert "possible_profanity:lon" in result.tags
    assert "ambiguous:dell=DELL_BRAND_OR_POSSIBLE_PROFANITY" in result.tags


def test_domain_abbreviations_expand_and_ambiguous_forms_are_tagged():
    from social_text_normalizer import normalize_social_text

    result = normalize_social_text("anqp qp qg tgian dth gdgt gdcd bv tg cx td cd vv dg đg")

    assert "an ninh quốc phòng" in result.text
    assert "quốc phòng" in result.text
    assert "quốc gia" in result.text
    assert "thời gian" in result.text
    assert "dễ thương" in result.text
    assert "giáo dục giới tính" in result.text
    assert "giáo dục công dân" in result.text
    assert "ambiguous:bv=BAO VE_OR_BENH VIEN" in result.tags
    assert "ambiguous:tg=THE GIOI_OR_THOI GIAN" in result.tags
    assert "ambiguous:cx=CUNG_OR_CAM XUC" in result.tags
    assert "possible_profanity:cd" in result.tags


def test_additional_profanity_candidates_are_preserved_for_contextual_review():
    from social_text_normalizer import normalize_social_text

    result = normalize_social_text("cc cl xl xaoloz chos")

    assert result.text == "cc cl xl xaoloz chos"
    assert "possible_profanity:cc" in result.tags
    assert "possible_profanity:xl" in result.tags
    assert "ambiguous:xl=XIN_LOI_OR_POSSIBLE_PROFANITY" in result.tags


def test_domain_and_brand_abbreviations_are_not_confused_with_profanity():
    from social_text_normalizer import normalize_social_text

    result = normalize_social_text("clm kt bn tgdđ")

    assert "Thế Giới Di Động" in result.text
    assert "ambiguous:clm=KINH_TE_OR_POSSIBLE_PROFANITY" in result.tags
    assert "ambiguous:kt=KINH_TE_OR_KIEN_TRUC_OR_KY_THUAT" in result.tags
    assert "ambiguous:bn=BAN_OR_BENH_NHAN" in result.tags
    assert "possible_profanity:clm" in result.tags


def test_cac_expands_to_cac_only_in_plural_noun_context():
    from social_text_normalizer import normalize_social_text

    result = normalize_social_text("cac san pham cac dmm")

    assert result.text == "các san pham cac dmm"
    assert "expanded:cac=cac" in result.tags
    assert "ambiguous:cac=POSSIBLE_PROFANITY_OR_CONTEXT" in result.tags
    assert "profanity:dmm" in result.tags
