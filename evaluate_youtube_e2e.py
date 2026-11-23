"""Evaluate the full sentiment cascade against blind human labels from YouTube.

This script never treats a model or rule prediction as human truth.  It joins
the independently completed annotation CSV with the protected prediction CSV
created by ``build_youtube_e2e_holdout.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "evaluation"
DEFAULT_ANNOTATION = DEFAULT_OUTPUT_DIR / "youtube_e2e_holdout_annotation_300.csv"
DEFAULT_PREDICTIONS = DEFAULT_OUTPUT_DIR / "youtube_e2e_holdout_predictions_300.csv"
LABELS = ("POS", "NEG", "NEU")
PREDICTION_COLUMNS = (
    "phobert_label",
    "qwen1_7b_label",
    "qwen4b_label",
    "final_sentiment",
)


def normalise_label(value: object) -> str:
    return str(value or "").strip().upper()


def normalise_human_bool(value: object) -> bool | None:
    value = str(value or "").strip().lower()
    if value in {"1", "true", "yes", "y", "có", "co"}:
        return True
    if value in {"0", "false", "no", "n", "không", "khong"}:
        return False
    return None


def classification_metrics(
    pairs: list[tuple[str, str]],
) -> dict:
    """Compute fixed-label accuracy, per-class metrics and confusion matrix."""
    matrix = {actual: {predicted: 0 for predicted in LABELS} for actual in LABELS}
    for actual, predicted in pairs:
        if actual in LABELS and predicted in LABELS:
            matrix[actual][predicted] += 1

    per_class = {}
    f1_values = []
    correct = 0
    for label in LABELS:
        true_positive = matrix[label][label]
        false_positive = sum(matrix[actual][label] for actual in LABELS if actual != label)
        false_negative = sum(matrix[label][predicted] for predicted in LABELS if predicted != label)
        support = sum(matrix[label].values())
        precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        correct += true_positive
        f1_values.append(f1)
        per_class[label] = {
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "support": support,
        }
    total = sum(sum(row.values()) for row in matrix.values())
    return {
        "evaluated_rows": total,
        "accuracy": round(correct / total, 6) if total else None,
        "macro_f1": round(sum(f1_values) / len(LABELS), 6) if total else None,
        "per_class": per_class,
        "confusion_matrix": [[matrix[actual][predicted] for predicted in LABELS] for actual in LABELS],
    }


def binary_metrics(pairs: list[tuple[bool, bool]]) -> dict:
    if not pairs:
        return {"evaluated_rows": 0, "accuracy": None, "precision": None, "recall": None, "f1": None}
    true_positive = sum(actual and predicted for actual, predicted in pairs)
    false_positive = sum((not actual) and predicted for actual, predicted in pairs)
    false_negative = sum(actual and (not predicted) for actual, predicted in pairs)
    correct = sum(actual == predicted for actual, predicted in pairs)
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "evaluated_rows": len(pairs),
        "accuracy": round(correct / len(pairs), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
    }


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def join_annotation_and_predictions(
    annotations: list[dict[str, str]],
    predictions: list[dict[str, str]],
) -> list[dict[str, str]]:
    by_id: dict[str, dict[str, str]] = {}
    for row in predictions:
        evaluation_id = str(row.get("evaluation_id") or "").strip()
        if not evaluation_id or evaluation_id in by_id:
            raise ValueError("Prediction file has missing or duplicated evaluation_id.")
        by_id[evaluation_id] = row

    joined = []
    for annotation in annotations:
        evaluation_id = str(annotation.get("evaluation_id") or "").strip()
        prediction = by_id.pop(evaluation_id, None)
        if prediction is None:
            raise ValueError(f"Không tìm thấy prediction khớp evaluation_id={evaluation_id!r}.")
        if annotation.get("comment_id") != prediction.get("comment_id"):
            raise ValueError(f"comment_id không khớp ở {evaluation_id}.")
        joined.append({**prediction, **annotation})
    if by_id:
        raise ValueError("Prediction file có dòng không xuất hiện trong annotation file.")
    return joined


def write_confusion_matrix(path: Path, metrics: dict) -> None:
    matrix = metrics["confusion_matrix"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual\\predicted", *LABELS])
        for actual, values in zip(LABELS, matrix):
            writer.writerow([actual, *values])


def evaluate(joined_rows: list[dict[str, str]]) -> tuple[dict, dict[str, dict]]:
    human_rows = [
        row for row in joined_rows
        if normalise_label(row.get("human_sentiment")) in LABELS
    ]
    invalid_human_labels = sorted({
        normalise_label(row.get("human_sentiment"))
        for row in joined_rows
        if row.get("human_sentiment") and normalise_label(row.get("human_sentiment")) not in LABELS
    })

    sentiment_metrics = {}
    for column in PREDICTION_COLUMNS:
        pairs = [
            (normalise_label(row["human_sentiment"]), normalise_label(row.get(column)))
            for row in human_rows
            if normalise_label(row.get(column)) in LABELS
        ]
        if pairs:
            sentiment_metrics[column] = classification_metrics(pairs)
            sentiment_metrics[column]["coverage_of_human_labels"] = round(
                len(pairs) / len(human_rows), 6
            )
        else:
            sentiment_metrics[column] = {
                "evaluated_rows": 0,
                "coverage_of_human_labels": 0.0,
                "accuracy": None,
                "macro_f1": None,
                "per_class": {},
                "confusion_matrix": [],
            }

    rule_metrics = {}
    for human_column, rule_column in (
        ("human_sarcasm", "rule_sarcasm_label"),
        ("human_mixed_sentiment", "rule_mixed_label"),
    ):
        pairs = []
        for row in joined_rows:
            human_value = normalise_human_bool(row.get(human_column))
            rule_value = normalise_label(row.get(rule_column))
            if human_value is not None and rule_value in {"TRUE", "FALSE"}:
                pairs.append((human_value, rule_value == "TRUE"))
        rule_metrics[rule_column] = binary_metrics(pairs)

    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_holdout_rows": len(joined_rows),
        "human_sentiment_labeled_rows": len(human_rows),
        "human_sentiment_coverage": round(len(human_rows) / len(joined_rows), 6) if joined_rows else 0.0,
        "invalid_human_sentiment_labels": invalid_human_labels,
        "human_label_distribution": dict(sorted(Counter(
            normalise_label(row.get("human_sentiment")) for row in human_rows
        ).items())),
        "sentiment_metrics": sentiment_metrics,
        "rule_metrics_vs_human": rule_metrics,
        "notes": [
            "Metric chỉ dùng dòng có human_sentiment hợp lệ POS/NEG/NEU.",
            "Qwen metrics có thể có coverage thấp hơn vì Qwen chỉ chạy cho câu được route.",
            "Holdout này không được dùng để train trước khi báo metric độc lập.",
        ],
    }
    return report, sentiment_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a YouTube holdout after human annotators complete labels."
    )
    parser.add_argument("--annotation-csv", type=Path, default=DEFAULT_ANNOTATION)
    parser.add_argument("--prediction-csv", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    annotation_path = args.annotation_csv.resolve()
    prediction_path = args.prediction_csv.resolve()
    if not annotation_path.exists() or not prediction_path.exists():
        raise FileNotFoundError(
            "Cần cả annotation CSV và prediction CSV được tạo từ holdout cùng một batch."
        )

    joined = join_annotation_and_predictions(
        load_csv(annotation_path), load_csv(prediction_path)
    )
    report, sentiment_metrics = evaluate(joined)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "youtube_e2e_evaluation_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    for prediction_column, metrics in sentiment_metrics.items():
        if metrics["evaluated_rows"]:
            write_confusion_matrix(
                output_dir / f"youtube_e2e_{prediction_column}_confusion_matrix.csv",
                metrics,
            )

    human_count = report["human_sentiment_labeled_rows"]
    print(f"Human sentiment labels: {human_count}/{report['total_holdout_rows']}")
    if not human_count:
        print("Chưa có nhãn người; report chỉ ghi trạng thái chờ đánh giá.")
    else:
        for column, metrics in sentiment_metrics.items():
            print(
                f"{column}: n={metrics['evaluated_rows']} | "
                f"accuracy={metrics['accuracy']} | macro-F1={metrics['macro_f1']}"
            )
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
