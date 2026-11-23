from collections import Counter

from build_codex_context_dataset import (
    assign_stratified_splits,
    output_fields,
    read_project_owner_approval,
)
from build_codex_controlled_context_seed import build_rows


def test_controlled_context_seed_is_unique_and_has_expected_label_balance():
    rows = build_rows()

    assert len(rows) == 320
    assert len({row["text"] for row in rows}) == len(rows)
    assert Counter(row["sarcasm_ground_truth"] for row in rows) == {
        "FALSE": 200,
        "TRUE": 120,
    }
    assert Counter(row["mixed_sentiment_ground_truth"] for row in rows) == {
        "FALSE": 200,
        "TRUE": 120,
    }
    assert {row["source_kind"] for row in rows} == {"CODEX_AUTHORED_CONTROLLED_SEED"}


def test_split_keeps_rare_direct_sarcasm_in_each_evaluation_partition():
    rows = [
        {
            "source_kind": "YOUTUBE_COMMENT_DIRECT_CODEX_ANNOTATION",
            "sarcasm_ground_truth": "TRUE",
            "mixed_sentiment_ground_truth": "FALSE",
        }
        for _ in range(7)
    ]

    assign_stratified_splits(rows, seed=123)

    assert Counter(row["training_split"] for row in rows) == {
        "train": 5,
        "valid": 1,
        "test": 1,
    }


def test_output_fields_preserve_provenance_columns():
    fields = output_fields(["batch_id", "text"])

    for expected in (
        "dataset_id",
        "seed_id",
        "source_kind",
        "label_source",
        "annotation_status",
        "human_review_status",
        "human_reviewer_role",
        "sarcasm_ground_truth",
        "mixed_sentiment_ground_truth",
        "training_status",
    ):
        assert expected in fields


def test_project_owner_approval_preserves_original_label_provenance(tmp_path):
    manifest = tmp_path / "approval.json"
    manifest.write_text(
        """{
          \"approval_status\": \"APPROVED\",
          \"reviewed_at\": \"2026-11-23\",
          \"reviewer_role\": \"PROJECT_OWNER\",
          \"review_scope\": \"ALL_ROWS_IN_DATASET\",
          \"approval_note\": \"Reviewed all rows.\"
        }""",
        encoding="utf-8",
    )

    approval = read_project_owner_approval(manifest)

    assert approval["human_review_status"] == "APPROVED_BY_PROJECT_OWNER"
    assert approval["human_reviewer_role"] == "PROJECT_OWNER"
