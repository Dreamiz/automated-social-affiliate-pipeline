"""Fine-tune Qwen for Vietnamese sentiment with LoRA.

Uses UIT-VSFC ground-truth labels only. The project's YouTube output is not
used as training labels by default because those are pseudo-labels.

GPU example:
    python train_qwen_lora.py --model-name Qwen/Qwen3-1.7B --epochs 1

Smoke test:
    python train_qwen_lora.py --model-name Qwen/Qwen3-0.6B --max-train 500 --max-test 100
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "uit_vsfc"
OUTPUT_DIR = PROJECT_DIR / "outputs"
LABELS = ["NEG", "POS", "NEU"]
ALIASES = {"NEGATIVE": "NEG", "POSITIVE": "POS", "NEUTRAL": "NEU"}
MODEL_OPTIONS = {
    "1": ("Qwen3-0.6B", "Qwen/Qwen3-0.6B"),
    "2": ("Qwen3-1.7B", "Qwen/Qwen3-1.7B"),
    "3": ("Qwen3-4B", "Qwen/Qwen3-4B"),
}


def load_split(path: Path, limit: int = 0) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    result = []
    for row in rows:
        text = (row.get("text") or "").strip()
        raw = (row.get("label") or "").strip().upper()
        label = ALIASES.get(raw, raw)
        if text and label in LABELS:
            result.append({"text": text, "label": label})
    random.shuffle(result)
    return result[:limit] if limit > 0 else result


def build_prompt(text: str) -> str:
    return (
        "Phân loại cảm xúc của bình luận tiếng Việt thành đúng một nhãn NEG, "
        "POS hoặc NEU. Câu hỏi/xin thông tin không có cảm xúc rõ ràng là NEU.\n"
        f"Bình luận: {text}\nNhãn:"
    )


class SentimentDataset(Dataset):
    def __init__(self, rows, tokenizer, max_length: int):
        self.items = []
        for row in rows:
            prompt_ids = tokenizer(build_prompt(row["text"]), add_special_tokens=True, truncation=True, max_length=max_length - 2)["input_ids"]
            answer_ids = tokenizer(f" {row['label']}", add_special_tokens=False)["input_ids"]
            input_ids = (prompt_ids + answer_ids)[:max_length]
            labels = ([-100] * len(prompt_ids) + answer_ids)[:max_length]
            self.items.append({
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]

    @staticmethod
    def collate(batch):
        size = max(item["input_ids"].numel() for item in batch)
        result = {}
        for key in ("input_ids", "labels", "attention_mask"):
            fill = -100 if key == "labels" else 0
            result[key] = torch.stack([
                torch.nn.functional.pad(item[key], (0, size - item[key].numel()), value=fill)
                for item in batch
            ])
        return result


def train(model, dataset, device, batch_size: int, epochs: int, learning_rate: float, data_workers: int) -> None:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=dataset.collate,
        num_workers=data_workers,
        persistent_workers=data_workers > 0,
    )
    optimizer = AdamW((p for p in model.parameters() if p.requires_grad), lr=learning_rate)
    model.train()
    for epoch in range(epochs):
        total_loss = 0.0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_loss += float(loss.item())
        print(f"Epoch {epoch + 1}/{epochs} | loss={total_loss / max(1, len(loader)):.4f}")


def predict(model, tokenizer, rows, device, max_length: int) -> list[str]:
    model.eval()
    predictions = []
    with torch.no_grad():
        for row in rows:
            encoded = tokenizer(build_prompt(row["text"]), return_tensors="pt", truncation=True, max_length=max_length).to(device)
            generated = model.generate(**encoded, max_new_tokens=3, do_sample=False, pad_token_id=tokenizer.eos_token_id)
            answer = tokenizer.decode(generated[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip().upper()
            predictions.append(next((label for label in LABELS if answer.startswith(label)), "NEU"))
    return predictions


def evaluate(model, tokenizer, rows, device, max_length: int) -> dict[str, Any]:
    actual = [row["label"] for row in rows]
    predicted = predict(model, tokenizer, rows, device, max_length)
    report = classification_report(actual, predicted, labels=LABELS, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "per_class": report,
        "confusion_matrix": confusion_matrix(actual, predicted, labels=LABELS).tolist(),
    }


def choose_model() -> str:
    print("\nChọn phiên bản Qwen:")
    for key, (label, model_name) in MODEL_OPTIONS.items():
        print(f"  {key}. {label} ({model_name})")
    while True:
        choice = input("Nhập lựa chọn [1-3]: ").strip()
        if choice in MODEL_OPTIONS:
            label, model_name = MODEL_OPTIONS[choice]
            print(f"Đã chọn: {label}")
            return model_name
        print("Lựa chọn không hợp lệ. Vui lòng nhập 1, 2 hoặc 3.")


def main() -> None:
    total_started = time.perf_counter()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-name",
        default=None,
        help="Tên model Hugging Face; bỏ qua để chọn 0.6B/1.7B/4B khi khởi động.",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-valid", type=int, default=0)
    parser.add_argument("--max-test", type=int, default=0)
    parser.add_argument(
        "--data-workers",
        type=int,
        default=int(os.getenv("DATA_LOADER_WORKERS", "0")),
        help="Worker tải/collate dữ liệu; trên Windows nên bắt đầu với 0 hoặc 2.",
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=int(os.getenv("TORCH_NUM_THREADS", "0")),
        help="Số CPU threads PyTorch; 0 = giữ mặc định.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Thư mục output; bỏ qua để tự tạo theo phiên bản model.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.model_name = args.model_name or choose_model()
    if args.output_dir is None:
        model_slug = args.model_name.rsplit("/", 1)[-1].lower().replace("qwen", "qwen")
        args.output_dir = str(OUTPUT_DIR / f"{model_slug}_lora_sentiment")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)
    if not torch.cuda.is_available():
        print("WARNING: CUDA không khả dụng; Qwen trên CPU sẽ rất chậm hoặc thiếu RAM.")

    train_rows = load_split(DATA_DIR / "UIT-VSFC_train.csv", args.max_train)
    valid_rows = load_split(DATA_DIR / "UIT-VSFC_valid.csv", args.max_valid)
    test_rows = load_split(DATA_DIR / "UIT-VSFC_test.csv", args.max_test)
    if not train_rows or not test_rows:
        raise RuntimeError("Dataset train/test rỗng.")
    print(f"Ground-truth train: {len(train_rows)} | validation: {len(valid_rows)} | test: {len(test_rows)}")
    print(f"DataLoader workers: {args.data_workers} | PyTorch threads: {torch.get_num_threads()}")

    try:
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise RuntimeError("Thiếu peft. Chạy: pip install peft==0.18.0") from exc

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.config.pad_token_id = tokenizer.pad_token_id
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    ))
    model.print_trainable_parameters()

    started = time.perf_counter()
    train(
        model,
        SentimentDataset(train_rows, tokenizer, args.max_length),
        device,
        args.batch_size,
        args.epochs,
        args.learning_rate,
        args.data_workers,
    )
    metrics = evaluate(model, tokenizer, test_rows, device, args.max_length)
    elapsed = time.perf_counter() - started
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    total_elapsed = time.perf_counter() - total_started
    report = {
        "model": args.model_name,
        "train_ground_truth": len(train_rows),
        "validation_size": len(valid_rows),
        "test_size": len(test_rows),
        "metrics": metrics,
        "elapsed_seconds": elapsed,
        "total_elapsed_seconds": total_elapsed,
        "data_workers": args.data_workers,
        "torch_threads": torch.get_num_threads(),
        "pseudo_labels_used": 0,
    }
    (output_dir / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Test accuracy: {metrics['accuracy']:.4f} | macro-F1: {metrics['macro_f1']:.4f}")
    print(f"Train/eval elapsed: {elapsed:.2f}s")
    print(f"Total elapsed: {total_elapsed:.2f}s ({total_elapsed / 60:.2f} min) | Report: {output_dir / 'training_report.json'}")


if __name__ == "__main__":
    main()
