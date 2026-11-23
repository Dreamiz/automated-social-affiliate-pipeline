import json

import pytest

from gpt56_context_dataset import (
    make_response_body,
    parse_annotation_payload,
    select_candidates,
    split_for_training,
)


def _row(index, *, sarcasm=False, mixed=False, hard=False):
    return {
        "comment_id": f"comment-{index}",
        "channel_id": f"channel-{index % 8}",
        "text": f"Bình luận kiểm thử số {index}",
        "phobert_score": "0.91",
        "rule_sarcasm_label": "TRUE" if sarcasm else "FALSE",
        "rule_sarcasm_score": "0.90" if sarcasm else "0.0",
        "rule_mixed_label": "TRUE" if mixed else "FALSE",
        "rule_mixed_score": "0.90" if mixed else "0.0",
        "manual_review_required": "True" if hard else "False",
        "model_agreement": "FALSE" if hard else "TRUE",
        "validation_status": "REVIEW_RULE_UNCERTAIN" if hard else "PASS",
    }


def test_select_candidates_is_unique_and_keeps_context_and_controls():
    rows = []
    rows.extend(_row(index, sarcasm=True) for index in range(10))
    rows.extend(_row(index + 10, mixed=True) for index in range(10))
    rows.extend(_row(index + 20, hard=True) for index in range(10))
    rows.extend(_row(index + 30) for index in range(20))

    selected = select_candidates(rows, limit=20, seed=7, max_per_channel=10)

    assert len(selected) == 20
    assert len({row["comment_id"] for row in selected}) == 20
    buckets = {row["selection_bucket"] for row in selected}
    assert "sarcasm_signal" in buckets
    assert "mixed_signal" in buckets
    assert "control" in buckets


def test_context_response_body_uses_structured_schema():
    body = make_response_body(
        {"dataset_id": "CTX-00001", "text": "Video hay quá"},
        model="gpt-5.6-terra",
        reasoning_effort="max",
    )

    assert body["model"] == "gpt-5.6-terra"
    assert body["reasoning"] == {"effort": "max"}
    assert body["text"]["format"]["type"] == "json_schema"


def test_annotation_parser_accepts_valid_strict_payload():
    parsed = parse_annotation_payload(json.dumps({
        "sentiment": "NEG",
        "sarcasm": True,
        "mixed_sentiment": False,
        "sarcasm_evidence": ["hay quá cơ"],
        "mixed_evidence": [],
        "confidence": 0.92,
    }))

    assert parsed["sentiment"] == "NEG"
    assert parsed["sarcasm"] is True
    assert parsed["mixed_sentiment"] is False


def test_annotation_parser_rejects_non_boolean_context_flag():
    with pytest.raises(ValueError, match="boolean"):
        parse_annotation_payload(json.dumps({
            "sentiment": "POS",
            "sarcasm": "true",
            "mixed_sentiment": False,
            "sarcasm_evidence": [],
            "mixed_evidence": [],
            "confidence": 0.8,
        }))


def test_training_split_is_stable_per_channel():
    first = split_for_training({"channel_id": "same-channel", "dataset_id": "CTX-1"}, 42)
    second = split_for_training({"channel_id": "same-channel", "dataset_id": "CTX-2"}, 42)
    assert first == second
