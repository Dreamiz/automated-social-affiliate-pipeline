from build_weak_label_batches import (
    eligible_sentiment_rows,
    select_balanced_sentiment,
    select_context_candidates,
)


def row(comment_id, label, score=0.99, channel_id="channel-a", **overrides):
    value = {
        "comment_id": comment_id,
        "channel_id": channel_id,
        "text": f"Bình luận {comment_id}",
        "weak_label": label,
        "weak_label_status": "ELIGIBLE",
        "weak_label_eligible_for_training": "True",
        "weak_label_selection_score": str(score),
        "phobert_score": str(score),
        "rule_sarcasm_label": "FALSE",
        "rule_sarcasm_score": "0",
        "rule_mixed_label": "FALSE",
        "rule_mixed_score": "0",
    }
    value.update(overrides)
    return value


def test_balanced_weak_label_selection_respects_channel_cap():
    rows = [
        row("p1", "POS", 0.99, "p-channel-1"),
        row("p2", "POS", 0.98, "p-channel-2"),
        row("n1", "NEG", 0.99, "n-channel-1"),
        row("n2", "NEG", 0.98, "n-channel-2"),
        row("u1", "NEU", 0.99, "u-channel-1"),
        row("u2", "NEU", 0.98, "u-channel-2"),
    ]
    selected, counts, shortfall = select_balanced_sentiment(
        eligible_sentiment_rows(rows),
        per_label=2,
        max_per_channel=1,
    )
    assert len(selected) == 6
    assert counts == {"POS": 2, "NEG": 2, "NEU": 2}
    assert shortfall == {"POS": 0, "NEG": 0, "NEU": 0}


def test_context_selection_never_reuses_one_comment_for_two_context_types():
    rows = [
        row("both", "POS", rule_sarcasm_label="TRUE", rule_sarcasm_score="0.9", rule_mixed_label="TRUE", rule_mixed_score="0.9"),
        row("mixed", "NEG", channel_id="channel-b", rule_mixed_label="TRUE", rule_mixed_score="0.8"),
    ]
    selected, counts, shortfall, cap_relaxed = select_context_candidates(
        rows,
        per_context_type=1,
        max_per_channel=5,
    )
    assert counts == {"SARCASM_RULE_AUDIT": 1, "MIXED_SENTIMENT_RULE_AUDIT": 1}
    assert shortfall == {"SARCASM_RULE_AUDIT": 0, "MIXED_SENTIMENT_RULE_AUDIT": 0}
    assert cap_relaxed == {"SARCASM_RULE_AUDIT": 0, "MIXED_SENTIMENT_RULE_AUDIT": 0}
    assert {item[1]["comment_id"] for item in selected} == {"both", "mixed"}
