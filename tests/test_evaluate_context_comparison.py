from evaluate_context_comparison import binary_metrics, reference_label_provenance


def test_binary_metrics_reports_per_label_and_exact_match():
    actual = [[1, 0], [0, 1], [0, 0]]
    predicted = [[1, 0], [1, 1], [0, 0]]

    metrics = binary_metrics(actual, predicted)

    assert metrics["evaluated_rows"] == 3
    assert metrics["exact_match_accuracy"] == 0.666667
    assert metrics["per_label"]["sarcasm"]["f1"] == 0.666667
    assert metrics["per_label"]["mixed_sentiment"]["f1"] == 1.0
    assert metrics["macro_f1"] == 0.833333


def test_reference_provenance_marks_project_owner_approval_without_claiming_independence():
    provenance = reference_label_provenance([
        {
            "human_review_status": "APPROVED_BY_PROJECT_OWNER",
            "human_reviewer_role": "PROJECT_OWNER",
            "human_reviewed_at": "2026-11-23",
        }
    ])

    assert provenance["reference_type"] == "PROJECT_OWNER_APPROVED_INTERNAL_REFERENCE"
    assert "đa người gán độc lập" in provenance["important_limitation"]
