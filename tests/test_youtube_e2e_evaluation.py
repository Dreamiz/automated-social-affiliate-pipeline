from build_youtube_e2e_holdout import LABELS, select_holdout_rows
from db_handler import _optional_bool
from evaluate_youtube_e2e import classification_metrics, evaluate


def _row(label, suffix, *, stratum):
    row = {
        "comment_id": f"{label}-{stratum}-{suffix}",
        "final_sentiment": label,
        "analysis_source": "PhoBERT",
        "manual_review_required": "False",
        "rule_sarcasm_label": "FALSE",
        "rule_mixed_label": "FALSE",
        "qwen4b_label": "",
    }
    if stratum == "context":
        row["manual_review_required"] = "True"
        row["rule_sarcasm_label"] = "UNCERTAIN"
    elif stratum == "qwen":
        row["analysis_source"] = "Qwen3-4B-QLoRA-review"
        row["qwen4b_label"] = label
    return row


def test_holdout_selection_is_balanced_and_unique():
    rows = []
    for label in LABELS:
        rows.extend(_row(label, index, stratum="context") for index in range(3))
        rows.extend(_row(label, index, stratum="qwen") for index in range(4))
        rows.extend(_row(label, index, stratum="phobert") for index in range(5))

    selected = select_holdout_rows(rows, per_label=10, seed=42)

    assert len(selected) == 30
    assert {row["final_sentiment"] for row in selected} == set(LABELS)
    assert len({row["comment_id"] for row in selected}) == len(selected)
    for label in LABELS:
        assert sum(row["final_sentiment"] == label for row in selected) == 10


def test_classification_metrics_use_fixed_three_label_macro_f1():
    metrics = classification_metrics([
        ("POS", "POS"),
        ("POS", "NEG"),
        ("NEG", "NEG"),
        ("NEU", "NEU"),
    ])

    assert metrics["evaluated_rows"] == 4
    assert metrics["accuracy"] == 0.75
    assert metrics["per_class"]["POS"]["recall"] == 0.5
    assert len(metrics["confusion_matrix"]) == 3


def test_evaluation_waits_for_human_sentiment_not_model_labels():
    joined = [{
        "evaluation_id": "E2E-001",
        "human_sentiment": "",
        "final_sentiment": "POS",
        "phobert_label": "POS",
        "qwen1_7b_label": "",
        "qwen4b_label": "",
        "human_sarcasm": "",
        "human_mixed_sentiment": "",
        "rule_sarcasm_label": "FALSE",
        "rule_mixed_label": "FALSE",
    }]

    report, metrics = evaluate(joined)

    assert report["human_sentiment_labeled_rows"] == 0
    assert metrics["final_sentiment"]["evaluated_rows"] == 0


def test_postgres_boolean_normalisation_does_not_treat_false_text_as_true():
    assert _optional_bool("False") is False
    assert _optional_bool("true") is True
    assert _optional_bool("") is None
