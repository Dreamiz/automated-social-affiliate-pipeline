"""Train a local PhoBERT multi-label detector for sarcasm and mixed sentiment.

The detector is deliberately separate from the existing POS/NEG/NEU PhoBERT
head.  Sarcasm and mixed sentiment can overlap and therefore must not be
forced into a mutually exclusive five-class sentiment taxonomy.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from underthesea import word_tokenize


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = (
    PROJECT_DIR / "outputs" / "codex_context_dataset" / "youtube_codex_sarcasm_mixed_dataset.csv"
)
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "phobert_codex_context_detector"
DEFAULT_BASE_MODEL = "wonrax/phobert-base-vietnamese-sentiment"
TASK_LABELS = ("sarcasm", "mixed_sentiment")


def as_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    value = str(value or "").strip().lower()
    if value in {"1", "true", "yes", "y", "có", "co"}:
        return True
    if value in {"0", "false", "no", "n", "không", "khong"}:
        return False
    return None


def load_rows(path: Path, split: str) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset context: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    required = {
        "text",
        "annotation_status",
        "training_split",
        "sarcasm_ground_truth",
        "mixed_sentiment_ground_truth",
    }
    missing = sorted(required.difference(source_rows[0] if source_rows else {}))
    if missing:
        raise RuntimeError("Dataset context thiếu cột: " + ", ".join(missing))
    result = []
    for row in source_rows:
        sarcasm = as_bool(row.get("sarcasm_ground_truth"))
        mixed = as_bool(row.get("mixed_sentiment_ground_truth"))
        text = str(row.get("text") or "").strip()
        if (
            text
            and str(row.get("annotation_status") or "").upper() == "ACCEPTED"
            and str(row.get("training_split") or "").lower() == split
            and sarcasm is not None
            and mixed is not None
        ):
            result.append({
                "text": text,
                "labels": [float(sarcasm), float(mixed)],
                "dataset_id": row.get("dataset_id", ""),
                "comment_id": row.get("comment_id", ""),
                "source_kind": row.get("source_kind", "unknown"),
            })
    return result


def dataset_provenance(path: Path) -> dict[str, int]:
    """Return persisted label sources without implying they are human labels."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return dict(sorted(Counter(
        str(row.get("label_source") or "unspecified") for row in rows
    ).items()))


class ContextDataset(Dataset):
    def __init__(self, rows: list[dict[str, Any]], tokenizer, max_length: int):
        self.rows = rows
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        return {
            "text": word_tokenize(row["text"], format="text"),
            "labels": row["labels"],
            "dataset_id": row["dataset_id"],
            "comment_id": row["comment_id"],
            "source_kind": row["source_kind"],
        }

    def collate(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        encoded = self.tokenizer(
            [item["text"] for item in batch],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor(
            [item["labels"] for item in batch], dtype=torch.float32
        )
        encoded["dataset_id"] = [item["dataset_id"] for item in batch]
        encoded["comment_id"] = [item["comment_id"] for item in batch]
        encoded["source_kind"] = [item["source_kind"] for item in batch]
        encoded["text"] = [item["text"] for item in batch]
        return encoded


def make_loader(dataset: ContextDataset, batch_size: int, workers: int, shuffle: bool) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=dataset.collate,
        num_workers=workers,
        persistent_workers=workers > 0,
    )


def train_model(
    model,
    dataset: ContextDataset,
    device: torch.device,
    *,
    batch_size: int,
    epochs: int,
    learning_rate: float,
    workers: int,
) -> list[float]:
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    losses: list[float] = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        loader = make_loader(dataset, batch_size, workers, shuffle=True)
        for batch in loader:
            labels = batch.pop("labels").to(device)
            batch.pop("dataset_id")
            batch.pop("comment_id")
            batch.pop("source_kind")
            batch.pop("text")
            inputs = {key: value.to(device) for key, value in batch.items()}
            loss = model(**inputs, labels=labels).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            epoch_loss += float(loss.item())
        average = epoch_loss / max(1, len(loader))
        losses.append(average)
        print(f"Epoch {epoch + 1}/{epochs} | loss={average:.4f}")
    return losses


def evaluate_model(
    model,
    dataset: ContextDataset,
    device: torch.device,
    *,
    batch_size: int,
    workers: int,
    threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    actual: list[list[int]] = []
    predicted: list[list[int]] = []
    probabilities: list[list[float]] = []
    records: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for batch in make_loader(dataset, batch_size, workers, shuffle=False):
            labels = batch.pop("labels")
            dataset_ids = batch.pop("dataset_id")
            comment_ids = batch.pop("comment_id")
            source_kinds = batch.pop("source_kind")
            texts = batch.pop("text")
            inputs = {key: value.to(device) for key, value in batch.items()}
            probs = torch.sigmoid(model(**inputs).logits).cpu().numpy()
            truth = labels.numpy().astype(int)
            pred = (probs >= threshold).astype(int)
            actual.extend(truth.tolist())
            predicted.extend(pred.tolist())
            probabilities.extend(probs.tolist())
            for index, text in enumerate(texts):
                records.append({
                    "dataset_id": dataset_ids[index],
                    "comment_id": comment_ids[index],
                    "source_kind": source_kinds[index],
                    "text": text,
                    "actual_sarcasm": truth[index][0],
                    "predicted_sarcasm": pred[index][0],
                    "sarcasm_probability": round(float(probs[index][0]), 6),
                    "actual_mixed_sentiment": truth[index][1],
                    "predicted_mixed_sentiment": pred[index][1],
                    "mixed_sentiment_probability": round(float(probs[index][1]), 6),
                })
    actual_np = np.asarray(actual, dtype=int)
    predicted_np = np.asarray(predicted, dtype=int)
    metrics = calculate_metrics(actual_np, predicted_np, threshold)
    metrics["evaluated_rows"] = len(actual)
    metrics["by_source_kind"] = {}
    for source_kind in sorted({str(record["source_kind"]) for record in records}):
        source_records = [record for record in records if record["source_kind"] == source_kind]
        source_actual = np.asarray([
            [record["actual_sarcasm"], record["actual_mixed_sentiment"]]
            for record in source_records
        ], dtype=int)
        source_predicted = np.asarray([
            [record["predicted_sarcasm"], record["predicted_mixed_sentiment"]]
            for record in source_records
        ], dtype=int)
        source_metrics = calculate_metrics(source_actual, source_predicted, threshold)
        source_metrics["evaluated_rows"] = len(source_records)
        metrics["by_source_kind"][source_kind] = source_metrics
    return metrics, records


def calculate_metrics(
    actual_np: np.ndarray,
    predicted_np: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    per_label: dict[str, Any] = {}
    for index, label in enumerate(TASK_LABELS):
        precision, recall, f1, support = precision_recall_fscore_support(
            actual_np[:, index], predicted_np[:, index], average="binary", zero_division=0
        )
        per_label[label] = {
            "precision": round(float(precision), 6),
            "recall": round(float(recall), 6),
            "f1": round(float(f1), 6),
            # sklearn returns ``support=None`` when average="binary".
            # Count it explicitly so a completed training run cannot fail
            # only while writing its otherwise valid metric report.
            "support_positive": int(actual_np[:, index].sum()),
        }
    return {
        "subset_accuracy": round(float(accuracy_score(actual_np, predicted_np)), 6),
        "macro_f1": round(float(f1_score(actual_np, predicted_np, average="macro", zero_division=0)), 6),
        "per_label": per_label,
        "threshold": threshold,
    }


def save_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune PhoBERT detector from an auditable sarcasm/mixed context dataset."
    )
    parser.add_argument("--dataset-csv", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=int(os.getenv("DATA_LOADER_WORKERS", "0")))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.threshold < 1:
        raise ValueError("--threshold phải nằm trong khoảng 0..1.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_rows = load_rows(args.dataset_csv, "train")
    valid_rows = load_rows(args.dataset_csv, "valid")
    test_rows = load_rows(args.dataset_csv, "test")
    if not train_rows or not valid_rows or not test_rows:
        raise RuntimeError(
            f"Dataset split không đủ: train={len(train_rows)}, valid={len(valid_rows)}, test={len(test_rows)}"
        )
    print(f"Context labels train={len(train_rows)} | valid={len(valid_rows)} | test={len(test_rows)}")
    print("Train positives:", Counter(
        label for row in train_rows for label, value in zip(TASK_LABELS, row["labels"]) if value
    ))

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        problem_type="multi_label_classification",
        id2label={0: "sarcasm", 1: "mixed_sentiment"},
        label2id={"sarcasm": 0, "mixed_sentiment": 1},
        ignore_mismatched_sizes=True,
    ).to(device)
    train_dataset = ContextDataset(train_rows, tokenizer, args.max_length)
    valid_dataset = ContextDataset(valid_rows, tokenizer, args.max_length)
    test_dataset = ContextDataset(test_rows, tokenizer, args.max_length)
    started = time.perf_counter()
    losses = train_model(
        model,
        train_dataset,
        device,
        batch_size=args.batch_size,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        workers=args.workers,
    )
    validation_metrics, _ = evaluate_model(
        model, valid_dataset, device, batch_size=args.batch_size,
        workers=args.workers, threshold=args.threshold,
    )
    test_metrics, predictions = evaluate_model(
        model, test_dataset, device, batch_size=args.batch_size,
        workers=args.workers, threshold=args.threshold,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    save_csv(args.output_dir / "test_predictions.csv", predictions)
    report = {
        "base_model": args.base_model,
        "task": "multi_label_sarcasm_mixed_sentiment",
        "dataset_csv": str(args.dataset_csv.resolve()),
        "label_sources": dataset_provenance(args.dataset_csv),
        "train_rows": len(train_rows),
        "validation_rows": len(valid_rows),
        "test_rows": len(test_rows),
        "epoch_losses": losses,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "threshold": args.threshold,
    }
    (args.output_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print(f"Model: {args.output_dir}")


if __name__ == "__main__":
    main()
