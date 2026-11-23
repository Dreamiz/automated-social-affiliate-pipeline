"""Compare context rules and the trained Codex context detector fairly.

The evaluator uses the held-out rows of the auditable context dataset.  It
keeps controlled examples and real YouTube comments separate in its report so
synthetic coverage cannot inflate the operational claim for real comments.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from sentiment_review_rules import (
    RULE_PROFILE_BASELINE,
    RULE_PROFILE_CANDIDATE,
    analyse_review_rules,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = (
    PROJECT_DIR / "outputs" / "codex_context_dataset" / "youtube_codex_sarcasm_mixed_dataset.csv"
)
DEFAULT_PREDICTIONS = (
    PROJECT_DIR / "outputs" / "phobert_codex_context_detector" / "test_predictions.csv"
)
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "context_evaluation"

LABELS = ("sarcasm", "mixed_sentiment")


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass


def as_bool(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def binary_metrics(
    actual: list[list[int]],
    predicted: list[list[int]],
) -> dict[str, Any]:
    per_label: dict[str, Any] = {}
    for index, label in enumerate(LABELS):
        tp = sum(1 for truth, guess in zip(actual, predicted) if truth[index] and guess[index])
        fp = sum(1 for truth, guess in zip(actual, predicted) if not truth[index] and guess[index])
        fn = sum(1 for truth, guess in zip(actual, predicted) if truth[index] and not guess[index])
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_label[label] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support_positive": sum(truth[index] for truth in actual),
        }
    exact = sum(truth == guess for truth, guess in zip(actual, predicted)) / max(1, len(actual))
    return {
        "evaluated_rows": len(actual),
        "exact_match_accuracy": round(exact, 6),
        "macro_f1": round(sum(item["f1"] for item in per_label.values()) / len(LABELS), 6),
        "per_label": per_label,
    }


def evaluate_by_source(rows: Iterable[dict[str, Any]], prediction_key: str) -> dict[str, Any]:
    rows = list(rows)
    report: dict[str, Any] = {"overall": metric_for_rows(rows, prediction_key)}
    sources = sorted({str(row["source_kind"]) for row in rows})
    report["by_source_kind"] = {
        source: metric_for_rows(
            [row for row in rows if row["source_kind"] == source], prediction_key
        )
        for source in sources
    }
    return report


def metric_for_rows(rows: list[dict[str, Any]], prediction_key: str) -> dict[str, Any]:
    actual = [[row["actual_sarcasm"], row["actual_mixed_sentiment"]] for row in rows]
    predicted = [row[prediction_key] for row in rows]
    return binary_metrics(actual, predicted)


def rule_prediction(row: dict[str, str], rule_profile: str) -> list[int]:
    review = analyse_review_rules(
        row["text"],
        phobert_label=row.get("phobert_label", ""),
        phobert_score=row.get("phobert_score", ""),
        qwen_label=row.get("qwen4b_label", ""),
        rule_profile=rule_profile,
    )
    return [
        int(review.sarcasm_label == "TRUE"),
        int(review.mixed_label == "TRUE"),
    ]


def reference_label_provenance(rows: Iterable[dict[str, str]]) -> dict[str, Any]:
    rows = list(rows)
    review_statuses = sorted({
        str(row.get("human_review_status") or "NOT_REVIEWED") for row in rows
    })
    reviewer_roles = sorted({
        str(row.get("human_reviewer_role") or "") for row in rows
    }.difference({""}))
    reviewed_dates = sorted({
        str(row.get("human_reviewed_at") or "") for row in rows
    }.difference({""}))
    all_project_owner_approved = review_statuses == ["APPROVED_BY_PROJECT_OWNER"]
    return {
        "original_label_source": "codex_model_annotation",
        "human_review_statuses": review_statuses,
        "reviewer_roles": reviewer_roles,
        "reviewed_dates": reviewed_dates,
        "reference_type": (
            "PROJECT_OWNER_APPROVED_INTERNAL_REFERENCE"
            if all_project_owner_approved
            else "MODEL_ANNOTATED_INTERNAL_REFERENCE"
        ),
        "important_limitation": (
            "Đây là nhãn đã được chủ đồ án duyệt, nhưng chưa phải benchmark "
            "đa người gán độc lập. Seed kiểm soát vẫn không đại diện cho comment YouTube tự nhiên."
        ),
    }


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "dataset_id",
        "source_kind",
        "text",
        "actual_sarcasm",
        "actual_mixed_sentiment",
        "baseline_sarcasm",
        "baseline_mixed_sentiment",
        "candidate_sarcasm",
        "candidate_mixed_sentiment",
        "detector_sarcasm",
        "detector_mixed_sentiment",
        "detector_sarcasm_probability",
        "detector_mixed_probability",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({
                **row,
                "baseline_sarcasm": row["baseline_prediction"][0],
                "baseline_mixed_sentiment": row["baseline_prediction"][1],
                "candidate_sarcasm": row["candidate_prediction"][0],
                "candidate_mixed_sentiment": row["candidate_prediction"][1],
                "detector_sarcasm": row["detector_prediction"][0],
                "detector_mixed_sentiment": row["detector_prediction"][1],
            })


def main() -> None:
    parser = argparse.ArgumentParser(
        description="So sánh context detector với baseline/candidate rules trên split giữ lại."
    )
    parser.add_argument("--dataset-csv", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--predictions-csv", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--split", default="test", choices=("train", "valid", "test"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    dataset = read_csv(args.dataset_csv)
    predictions = {
        str(row["dataset_id"]): row
        for row in read_csv(args.predictions_csv)
    }
    held_out = [
        row for row in dataset
        if str(row.get("training_split", "")).lower() == args.split
    ]
    missing_predictions = [row["dataset_id"] for row in held_out if row["dataset_id"] not in predictions]
    if missing_predictions:
        raise RuntimeError(
            f"Thiếu {len(missing_predictions)} prediction cho split {args.split}; "
            "hãy train/evaluate context detector lại trước."
        )

    comparison_rows: list[dict[str, Any]] = []
    for row in held_out:
        prediction = predictions[row["dataset_id"]]
        comparison_rows.append({
            "dataset_id": row["dataset_id"],
            "source_kind": row.get("source_kind", "unknown"),
            "text": row["text"],
            "actual_sarcasm": int(as_bool(row["sarcasm_ground_truth"])),
            "actual_mixed_sentiment": int(as_bool(row["mixed_sentiment_ground_truth"])),
            "baseline_prediction": rule_prediction(row, RULE_PROFILE_BASELINE),
            "candidate_prediction": rule_prediction(row, RULE_PROFILE_CANDIDATE),
            "detector_prediction": [
                int(prediction["predicted_sarcasm"]),
                int(prediction["predicted_mixed_sentiment"]),
            ],
            "detector_sarcasm_probability": prediction["sarcasm_probability"],
            "detector_mixed_probability": prediction["mixed_sentiment_probability"],
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_csv": str(args.dataset_csv.resolve()),
        "predictions_csv": str(args.predictions_csv.resolve()),
        "split": args.split,
        "rows": len(comparison_rows),
        "source_kind_distribution": dict(sorted(Counter(
            row["source_kind"] for row in comparison_rows
        ).items())),
        "reference_label_provenance": reference_label_provenance(held_out),
        "methods": {
            "baseline_rules": evaluate_by_source(comparison_rows, "baseline_prediction"),
            "candidate_rules": evaluate_by_source(comparison_rows, "candidate_prediction"),
            "phobert_context_detector": evaluate_by_source(comparison_rows, "detector_prediction"),
        },
        "interpretation": (
            "Các nhãn gốc do Codex tạo và đã được chủ đồ án duyệt toàn bộ. "
            "Metrics là kiểm tra nội bộ có human approval, không phải benchmark "
            "đa người gán độc lập; phải đọc riêng kết quả YouTube thật và seed kiểm soát."
        ),
    }
    report_path = args.output_dir / f"context_comparison_{args.split}.json"
    rows_path = args.output_dir / f"context_comparison_{args.split}_rows.csv"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    save_csv(rows_path, comparison_rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report: {report_path}")
    print(f"Rows: {rows_path}")


if __name__ == "__main__":
    main()
