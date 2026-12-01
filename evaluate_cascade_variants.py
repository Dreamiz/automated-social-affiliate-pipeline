"""Compare two Qwen adapters behind the identical PhoBERT/rule router.

This evaluator accepts an independently human-labelled raw YouTube comment CSV
or UIT-VSFC_test.csv, runs PhoBERT once, then compares both alternatives on
exactly the same routed rows.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_DIR / "data" / "uit_vsfc" / "UIT-VSFC_test.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "cascade_variant_evaluation"
LABELS = ("NEG", "POS", "NEU")
LABEL_ALIASES = {"NEGATIVE": "NEG", "POSITIVE": "POS", "NEUTRAL": "NEU"}


def normalise_label(value: object) -> str:
    label = str(value or "").strip().upper()
    return LABEL_ALIASES.get(label, label)


def load_labelled_rows(path: Path, limit: int = 0) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    selected = []
    for row in rows:
        gold = row.get("sentiment_gold") or row.get("human_sentiment") or row.get("label")
        selected.append({
            "text": str(row.get("text") or "").strip(),
            "gold_label": normalise_label(gold),
        })
    selected = [row for row in selected if row["text"] and row["gold_label"] in LABELS]
    return selected[:limit] if limit else selected


def metrics(gold: list[str], predicted: list[str]) -> dict[str, Any]:
    return {
        "evaluated_rows": len(gold),
        "accuracy": round(float(accuracy_score(gold, predicted)), 6) if gold else None,
        "macro_f1": round(float(f1_score(gold, predicted, labels=list(LABELS), average="macro", zero_division=0)), 6) if gold else None,
        "confusion_matrix": confusion_matrix(gold, predicted, labels=list(LABELS)).tolist() if gold else [],
    }


def write_confusion_matrix(path: Path, result: dict[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["actual\\predicted", *LABELS])
        for label, row in zip(LABELS, result["confusion_matrix"]):
            writer.writerow([label, *row])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-test", type=int, default=0, help="Chỉ dùng để smoke-test pipeline.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = args.dataset.resolve()
    rows = load_labelled_rows(dataset_path, max(0, args.max_test))
    if not rows:
        raise RuntimeError(f"Không có dòng POS/NEG/NEU hợp lệ trong {dataset_path}")

    # Deferred imports keep --help and unit tests free from GPU/model loading.
    from qwen_lora_inference import QwenLoRAAnalyzer
    from qwen4b_qlora_inference import Qwen4BQLoRAAnalyzer
    from sarcasm import analyze_first_stage, release_phobert_resources
    from sentiment_review_rules import RULE_PROFILE_BASELINE

    stage_rows = analyze_first_stage([row["text"] for row in rows])
    phobert_labels = [normalise_label(row["phobert_label"]) for row in stage_rows]
    qwen17_labels = list(phobert_labels)
    qwen4_labels = list(phobert_labels)
    candidates = [row for row in stage_rows if row["send_to_qwen"]]
    qwen17_errors = 0
    qwen4_errors = 0

    # Both alternatives receive the same router and only replace the same hard
    # rows. Easy rows retain PhoBERT in both cascades.
    if candidates:
        release_phobert_resources()
        qwen17 = QwenLoRAAnalyzer()
        try:
            for row in candidates:
                try:
                    qwen17_labels[row["index"] - 1] = normalise_label(qwen17.analyze(
                        row["text"], phobert_label=row["phobert_label"],
                        phobert_score=row["phobert_score"], rule_profile=RULE_PROFILE_BASELINE,
                    )["sentiment"])
                except Exception as error:
                    qwen17_errors += 1
                    print(f"Qwen1.7B error at row {row['index']}: {error}", flush=True)
        finally:
            qwen17.close()

        qwen4 = Qwen4BQLoRAAnalyzer()
        try:
            for row in candidates:
                try:
                    # Identical UIT-VSFC label-only prompt family as Qwen1.7B.
                    qwen4_labels[row["index"] - 1] = normalise_label(
                        qwen4.analyze(row["text"], prompt_mode="label_only")["sentiment"]
                    )
                except Exception as error:
                    qwen4_errors += 1
                    print(f"Qwen4B error at row {row['index']}: {error}", flush=True)
        finally:
            qwen4.close()

    gold = [row["gold_label"] for row in rows]
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset": str(dataset_path),
        "prompt_mode": "uit_vsfc_label_only",
        "router_rule_profile": "baseline",
        "test_rows": len(rows),
        "routed_to_qwen": len(candidates),
        "routed_share": round(len(candidates) / len(rows), 6),
        "gold_distribution": dict(sorted(Counter(gold).items())),
        "models": {
            "phobert_only": metrics(gold, phobert_labels),
            "phobert_qwen3_1_7b_lora": {**metrics(gold, qwen17_labels), "qwen_errors": qwen17_errors},
            "phobert_qwen3_4b_qlora": {**metrics(gold, qwen4_labels), "qwen_errors": qwen4_errors},
        },
        "notes": [
            "Cùng UIT-VSFC test split, cùng router/rule baseline và cùng prompt label-only.",
            "Qwen chỉ thay nhãn trên cùng tập difficult rows; các row khác giữ PhoBERT.",
            "Không dùng nhãn gold trong prompt hoặc route.",
        ],
    }

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "cascade_variant_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8-sig") as handle:
        fields = ["index", "text", "gold_label", "phobert_label", "routed_to_qwen", "route_reason", "qwen17_cascade_label", "qwen4_cascade_label"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for source, stage, phobert, qwen17_label, qwen4_label in zip(rows, stage_rows, phobert_labels, qwen17_labels, qwen4_labels):
            writer.writerow({
                "index": stage["index"], "text": source["text"], "gold_label": source["gold_label"],
                "phobert_label": phobert, "routed_to_qwen": stage["send_to_qwen"],
                "route_reason": stage["route_reason"], "qwen17_cascade_label": qwen17_label,
                "qwen4_cascade_label": qwen4_label,
            })
    for name, result in report["models"].items():
        write_confusion_matrix(output_dir / f"{name}_confusion_matrix.csv", result)
    report_path = output_dir / "cascade_variant_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, result in report["models"].items():
        print(f"{name}: accuracy={result['accuracy']}, macro_f1={result['macro_f1']}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
