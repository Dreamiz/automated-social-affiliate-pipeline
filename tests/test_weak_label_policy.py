from weak_label_policy import adjudicate_weak_label


def base_row(**overrides):
    row = {
        "text": "Video này rất hay và hữu ích.",
        "final_sentiment": "POS",
        "phobert_label": "POS",
        "phobert_score": 0.93,
        "qwen1_7b_label": "POS",
        "qwen4b_label": "POS",
        "send_to_qwen": True,
        "rule_sarcasm_label": "FALSE",
        "rule_mixed_label": "FALSE",
        "rule_information_request_override_eligible": False,
        "rule_data_quality_flags": [],
    }
    row.update(overrides)
    return row


def test_three_model_consensus_is_eligible_weak_label():
    decision = adjudicate_weak_label(base_row())
    assert decision.eligible_for_training is True
    assert decision.label == "POS"
    assert decision.source == "PHOBERT_QWEN17_QWEN4_CONSENSUS"


def test_information_request_requires_neu_model_support():
    decision = adjudicate_weak_label(
        base_row(
            text="Máy này giá bao nhiêu vậy shop?",
            final_sentiment="NEU",
            phobert_label="NEU",
            phobert_score=0.89,
            # The legacy 1.7B adapter is known to over-predict NEG for plain
            # information requests. PhoBERT + the final Qwen4 reviewer carry
            # this specific protected NEU path.
            qwen1_7b_label="NEG",
            qwen4b_label="NEU",
            rule_information_request_override_eligible=True,
        )
    )
    assert decision.eligible_for_training is True
    assert decision.label == "NEU"
    assert decision.source == "RULE_NEU_INFORMATION_PHOBERT_QWEN4_CONSENSUS"


def test_information_request_is_rejected_when_qwen4_disagrees_with_neu():
    decision = adjudicate_weak_label(
        base_row(
            text="Máy này giá bao nhiêu vậy shop?",
            final_sentiment="NEU",
            phobert_label="NEU",
            phobert_score=0.89,
            qwen1_7b_label="NEG",
            qwen4b_label="NEG",
            rule_information_request_override_eligible=True,
        )
    )
    assert decision.eligible_for_training is False
    assert decision.status == "REJECTED_NEU_RULE_MODEL_CONFLICT"


def test_model_disagreement_is_rejected():
    decision = adjudicate_weak_label(base_row(qwen4b_label="NEG", final_sentiment="NEG"))
    assert decision.eligible_for_training is False
    assert decision.status == "REJECTED_MODEL_DISAGREEMENT"


def test_sarcasm_or_mixed_context_is_never_automatically_weak_labeled():
    decision = adjudicate_weak_label(base_row(rule_sarcasm_label="TRUE"))
    assert decision.eligible_for_training is False
    assert decision.status == "REJECTED_COMPLEX_CONTEXT"


def test_simple_high_confidence_phobert_case_is_eligible():
    decision = adjudicate_weak_label(
        base_row(
            phobert_score=0.99,
            qwen1_7b_label="",
            qwen4b_label="",
            send_to_qwen=False,
        )
    )
    assert decision.eligible_for_training is True
    assert decision.source == "PHOBERT_HIGH_CONFIDENCE_SIMPLE"


def test_low_confidence_simple_case_is_not_promoted():
    decision = adjudicate_weak_label(
        base_row(
            phobert_score=0.96,
            qwen1_7b_label="",
            qwen4b_label="",
            send_to_qwen=False,
        )
    )
    assert decision.eligible_for_training is False
    assert decision.status == "REJECTED_INSUFFICIENT_EVIDENCE"
