"""Review the 120 human-annotation candidates with the UIT-only Qwen3-4B QLoRA adapter.

This is an external YouTube check, not a replacement for the UIT-VSFC test
metrics.  It writes a separate review CSV and never changes the candidate CSV
or any human annotations.

Typical Colab usage after downloading/importing the adapter:
    python review_seed_120_qwen4b.py --device cuda
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from peft import PeftConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "outputs" / "youtube_seed_120" / "youtube_120_high_confidence_candidates.csv"
DEFAULT_SOURCE = PROJECT_DIR / "outputs" / "youtube_sentiment_dataset" / "youtube_comments_10000_pseudo_labeled.csv"
DEFAULT_ADAPTER = PROJECT_DIR / "outputs" / "qwen3-4b_uit_qlora"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "qwen3-4b_uit_qlora" / "youtube_120_pretrain_review.csv"
LABELS = ("NEG", "POS", "NEU")


def read_csv(path: Path, delimiter: str = ",") -> list[dict[str, str]]:
    """Read UTF-8 first; accept an Excel ANSI copy only for its ASCII IDs/labels.

    The original comment text is always restored from SOURCE when possible.
    This avoids reviewing mojibake if a candidate CSV was opened and re-saved by
    Excel with a legacy encoding.
    """
    for encoding in ("utf-8-sig", "utf-8", "cp1258", "cp1252"):
        try:
            with path.open(encoding=encoding, newline="") as handle:
                return list(csv.DictReader(handle, delimiter=delimiter))
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("unknown", b"", 0, 1, f"Không thể đọc CSV: {path}")


def prompt(text: str) -> str:
    return (
        "Phân loại cảm xúc của bình luận tiếng Việt thành đúng một nhãn NEG, POS hoặc NEU. "
        "Câu hỏi hoặc xin thông tin không có cảm xúc rõ ràng là NEU.\n"
        f"Bình luận: {text}\nNhãn:"
    )


def parse_label(value: str) -> str:
    upper = value.strip().upper()
    return next((label for label in LABELS if upper.startswith(label)), "NEU")


def load_rows(input_path: Path, source_path: Path) -> list[dict[str, str]]:
    candidates = read_csv(input_path, delimiter="\t")
    source_rows = read_csv(source_path)
    source_by_id = {row.get("comment_id", ""): row for row in source_rows}
    resolved: list[dict[str, str]] = []
    for row in candidates:
        original = source_by_id.get(row.get("comment_id", ""), {})
        merged = dict(row)
        # Source data is UTF-8 and is authoritative for the original text/model result.
        for key in ("text", "sentiment", "phobert_score", "channel_name"):
            if original.get(key):
                merged[key] = original[key]
        merged["suggested_sentiment"] = merged.get("suggested_sentiment") or merged.get("sentiment", "")
        if not merged.get("text", "").strip():
            raise ValueError(f"Không tìm được text cho comment_id={row.get('comment_id')}")
        resolved.append(merged)
    return resolved


def load_model(adapter_path: Path, base_model: str | None, device: str):
    if not torch.cuda.is_available() and device == "cuda":
        raise RuntimeError("Không có CUDA. Chạy bước review 4B này trên Colab T4 hoặc GPU phù hợp.")
    if not adapter_path.exists():
        raise FileNotFoundError(f"Chưa có adapter Qwen3-4B: {adapter_path}")
    config = PeftConfig.from_pretrained(adapter_path)
    model_name = base_model or config.base_model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs: dict = {"trust_remote_code": True, "low_cpu_mem_usage": True}
    if device == "cuda":
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        kwargs["device_map"] = "auto"
    else:
        kwargs["torch_dtype"] = torch.float32
    base = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    model = PeftModel.from_pretrained(base, adapter_path).eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    return model_name, tokenizer, model


def predict(tokenizer, model, text: str) -> tuple[str, str]:
    encoded = tokenizer(prompt(text), return_tensors="pt", truncation=True, max_length=256)
    device = next(model.parameters()).device
    encoded = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=4,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    raw = tokenizer.decode(generated[0][encoded["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    return parse_label(raw), raw


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen3-4B QLoRA review riêng cho batch YouTube 120 câu.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Nguồn UTF-8 để khôi phục nội dung gốc.")
    parser.add_argument("--adapter", type=Path, default=DEFAULT_ADAPTER)
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()

    rows = load_rows(args.input, args.source)
    model_name, tokenizer, model = load_model(args.adapter, args.base_model, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    output_rows: list[dict[str, str]] = []
    for index, row in enumerate(rows, 1):
        label, raw = predict(tokenizer, model, row["text"])
        suggested = (row.get("suggested_sentiment") or row.get("sentiment") or "").upper()
        output_rows.append({
            "seed_id": row.get("seed_id", ""),
            "comment_id": row.get("comment_id", ""),
            "channel_id": row.get("channel_id", ""),
            "channel_name": row.get("channel_name", ""),
            "text": row["text"],
            "phobert_suggested_sentiment": suggested,
            "phobert_score": row.get("phobert_score", ""),
            "human_sentiment": row.get("human_sentiment", ""),
            "qwen4b_uit_label": label,
            "qwen4b_raw_output": raw,
            "model_agrees_with_phobert": str(label == suggested),
            "reviewed_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
        print(f"Qwen3-4B review: {index}/{len(rows)} | seed={row.get('seed_id')} | {label}")

    fields = list(output_rows[0])
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    valid_human = [row for row in output_rows if row["human_sentiment"].upper() in LABELS]
    report = {
        "model": model_name,
        "adapter": str(args.adapter),
        "input_rows": len(output_rows),
        "human_labeled_rows": len(valid_human),
        "agreement_with_phobert": sum(row["model_agrees_with_phobert"] == "True" for row in output_rows) / len(output_rows),
        "elapsed_seconds": time.perf_counter() - started,
        "warning": "This YouTube batch is not an independent test if it is later used to fine-tune this model.",
    }
    (args.output.with_suffix(".json")).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Review CSV: {args.output}")


if __name__ == "__main__":
    main()
