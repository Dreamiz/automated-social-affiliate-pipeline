"""Inference for the locally fine-tuned Qwen LoRA adapter."""

from __future__ import annotations

import os
import gc
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

from qwen17_context_rules import analyse_qwen17_context
from sentiment_review_rules import RULE_PROFILE_BASELINE


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_BASE_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_ADAPTER = PROJECT_DIR / "outputs" / "qwen3-1.7b_lora_sentiment"

LABELS = ("NEG", "POS", "NEU")


def build_prompt(text: str) -> str:
    """Use exactly the label-only prompt family seen during LoRA training."""
    return (
        "Phân loại cảm xúc của bình luận tiếng Việt thành đúng một nhãn NEG, "
        "POS hoặc NEU. Câu hỏi/xin thông tin không có cảm xúc rõ ràng là NEU.\n"
        f"Bình luận: {text}\nNhãn:"
    )


def parse_label(raw: str) -> str:
    """Extract a valid trained label, even if generation contains trailing tokens."""
    upper = (raw or "").strip().upper()
    for label in LABELS:
        if upper.startswith(label):
            return label
    for label in LABELS:
        if label in upper:
            return label
    raise ValueError(f"Qwen3-1.7B không sinh được nhãn hợp lệ: {raw!r}")


class QwenLoRAAnalyzer:
    """Loads the base model and its adapter once for sequential GPU inference."""

    def __init__(
        self,
        base_model: str | None = None,
        adapter_path: str | Path | None = None,
        max_length: int | None = None,
    ) -> None:
        self.base_model_name = base_model or os.getenv("QWEN_LORA_BASE_MODEL", DEFAULT_BASE_MODEL)
        self.adapter_path = Path(
            adapter_path or os.getenv("QWEN_LORA_ADAPTER", str(DEFAULT_ADAPTER))
        )
        self.max_length = max_length or int(os.getenv("QWEN_LORA_MAX_LENGTH", "768"))
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32

        if not self.adapter_path.exists():
            raise FileNotFoundError(
                f"Chưa có LoRA adapter tại {self.adapter_path}. "
                "Hãy chạy train_qwen_lora.py hoàn tất trước."
            )

        print(
            f"Loading local Qwen LoRA: base={self.base_model_name} "
            f"| adapter={self.adapter_path} | device={self.device}"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        base = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            dtype=dtype,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.model = PeftModel.from_pretrained(base, self.adapter_path).eval()
        self.model.config.pad_token_id = self.tokenizer.pad_token_id

    def _encode(self, text: str) -> dict[str, torch.Tensor]:
        return self.tokenizer(
            build_prompt(text),
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

    def analyze(
        self,
        text: str,
        *,
        phobert_label: str = "",
        phobert_score: float | None = None,
        rule_profile: str = RULE_PROFILE_BASELINE,
    ) -> dict[str, Any]:
        """Predict a trained sentiment label; rules handle sarcasm/mixed routing."""
        encoded = self._encode(text)
        with torch.inference_mode():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=4,
                do_sample=False,
                use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,
            )
        new_tokens = generated[0, encoded["input_ids"].shape[1]:]
        raw = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        sentiment = parse_label(raw)
        context = analyse_qwen17_context(
            text,
            phobert_label=phobert_label,
            phobert_score=phobert_score,
            qwen17_label=sentiment,
            rule_profile=rule_profile,
        )
        reason = "Qwen3-1.7B+LoRA dự đoán nhãn theo prompt đã fine-tune."
        if context.qwen4_review_reasons:
            reason += " Chuyển Qwen3-4B: " + "; ".join(context.qwen4_review_reasons)
        return {
            "sentiment": sentiment,
            "mixed_sentiment": context.review.mixed_label == "TRUE",
            "sarcasm": context.review.sarcasm_label == "TRUE",
            "aspect_sentiments": context.review.aspects,
            "reason": reason,
            "raw_output": raw,
            "qwen17_complexity_score": context.complexity_score,
            "qwen17_sarcasm_label": context.review.sarcasm_label,
            "qwen17_mixed_label": context.review.mixed_label,
            "qwen17_rule_reasons": context.pre_route_reasons,
            "qwen17_sarcasm_evidence": context.review.sarcasm_evidence,
            "qwen17_mixed_evidence": context.review.mixed_evidence,
            "qwen17_information_request_label": context.review.information_request_label,
            "qwen17_information_request_evidence": context.review.information_request_evidence,
            "qwen4_review_required": context.route_to_qwen4,
            "qwen4_review_reasons": context.qwen4_review_reasons,
        }

    def close(self) -> None:
        del self.model
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
