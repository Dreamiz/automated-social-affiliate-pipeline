"""Strict, auditable weak-label policy for YouTube sentiment data.

The policy is intentionally conservative.  A weak label is an automated,
traceable training candidate -- it is *not* a human label and it must never be
reported as ground truth.  Sarcasm and mixed-sentiment cases are deliberately
excluded because the three sentiment models were trained only for POS/NEG/NEU.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping


LABELS = {"POS", "NEG", "NEU"}
WEAK_LABEL_POLICY_VERSION = "weak_label_policy_v1"

# A PhoBERT score is the only calibrated-ish numeric signal currently stored in
# the pipeline.  Qwen generation is label-only, so we do not invent a combined
# probability from the three models.
SIMPLE_PHOBERT_MIN_SCORE = 0.98
NEU_RULE_MIN_PHOBERT_SCORE = 0.80
TRI_MODEL_MIN_PHOBERT_SCORE = 0.75

WEAK_LABEL_FIELDS = (
    "weak_label",
    "weak_label_status",
    "weak_label_source",
    "weak_label_policy_version",
    "weak_label_reason",
    "weak_label_selection_score",
    "weak_label_eligible_for_training",
)


@dataclass(frozen=True)
class WeakLabelDecision:
    """The complete audit record for one automated training candidate."""

    label: str
    status: str
    source: str
    policy_version: str
    reason: str
    selection_score: float | None
    eligible_for_training: bool

    def to_dict(self) -> dict[str, Any]:
        """Return names that can be written directly to pipeline outputs."""
        return {
            "weak_label": self.label,
            "weak_label_status": self.status,
            "weak_label_source": self.source,
            "weak_label_policy_version": self.policy_version,
            "weak_label_reason": self.reason,
            "weak_label_selection_score": self.selection_score,
            "weak_label_eligible_for_training": self.eligible_for_training,
        }


def _normalise_label(value: object) -> str:
    label = str(value or "").strip().upper()
    return label if label in LABELS else ""


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "có", "co"}


def _as_float(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_list(value: object) -> list[str]:
    if isinstance(value, (list, tuple, set)):
        return [str(item) for item in value if str(item).strip()]
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return []
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return [raw]
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item).strip()]
        return [str(parsed)] if str(parsed).strip() else []
    return []


def _reject(status: str, reason: str, score: float | None) -> WeakLabelDecision:
    return WeakLabelDecision(
        label="",
        status=status,
        source="NOT_ELIGIBLE",
        policy_version=WEAK_LABEL_POLICY_VERSION,
        reason=reason,
        selection_score=score,
        eligible_for_training=False,
    )


def adjudicate_weak_label(row: Mapping[str, Any]) -> WeakLabelDecision:
    """Decide whether a final pipeline row is a safe weak-label candidate.

    Priority order deliberately favours precision over coverage:

    1. Reject data-quality and sarcasm/mixed-context cases.
    2. Accept a clear information request only when PhoBERT and the final
       Qwen4B reviewer support NEU. Qwen1.7B is logged but does not veto this
       path because it has a measured legacy NEU-to-NEG bias.
    3. Accept full PhoBERT/Qwen1.7B/Qwen4B agreement for routed difficult
       cases.
    4. Accept a non-routed, very-high-confidence simple PhoBERT prediction.

    Calling code must still opt in explicitly when it trains on these rows.
    """
    final_label = _normalise_label(row.get("final_sentiment"))
    phobert_label = _normalise_label(row.get("phobert_label"))
    qwen17_label = _normalise_label(row.get("qwen1_7b_label"))
    qwen4_label = _normalise_label(row.get("qwen4b_label"))
    phobert_score = _as_float(row.get("phobert_score"))
    selection_score = phobert_score

    if not str(row.get("text") or "").strip():
        return _reject("REJECTED_EMPTY_TEXT", "Không có nội dung bình luận.", selection_score)
    if not final_label or not phobert_label or phobert_score is None:
        return _reject(
            "REJECTED_INCOMPLETE_SIGNALS",
            "Thiếu nhãn cuối, nhãn PhoBERT hoặc score PhoBERT hợp lệ.",
            selection_score,
        )

    quality_flags = _as_list(row.get("rule_data_quality_flags"))
    if quality_flags:
        return _reject(
            "REJECTED_DATA_QUALITY",
            "Loại vì dữ liệu có cờ chất lượng: " + ", ".join(quality_flags),
            selection_score,
        )

    sarcasm_label = str(row.get("rule_sarcasm_label") or "").upper()
    mixed_label = str(row.get("rule_mixed_label") or "").upper()
    if sarcasm_label in {"TRUE", "UNCERTAIN"} or mixed_label in {"TRUE", "UNCERTAIN"}:
        return _reject(
            "REJECTED_COMPLEX_CONTEXT",
            "Loại khỏi weak-label train vì có tín hiệu sarcasm/mixed chưa có nhãn train riêng "
            f"(sarcasm={sarcasm_label or 'UNKNOWN'}, mixed={mixed_label or 'UNKNOWN'}).",
            selection_score,
        )

    routed_to_qwen = _as_bool(row.get("send_to_qwen"))
    information_eligible = _as_bool(row.get("rule_information_request_override_eligible"))
    if information_eligible:
        phobert_supports_neu = (
            final_label == "NEU"
            and phobert_label == "NEU"
            and phobert_score >= NEU_RULE_MIN_PHOBERT_SCORE
        )
        if phobert_supports_neu and qwen4_label == "NEU":
            return WeakLabelDecision(
                label="NEU",
                status="ELIGIBLE",
                source="RULE_NEU_INFORMATION_PHOBERT_QWEN4_CONSENSUS",
                policy_version=WEAK_LABEL_POLICY_VERSION,
                reason=(
                    "Rule xác nhận câu hỏi/xin thông tin thuần túy; PhoBERT và Qwen3-4B "
                    "đồng thuận NEU. Qwen3-1.7B được ghi nhận nhưng không phủ quyết nhánh "
                    "này vì bias NEU-to-NEG đã được quan sát."
                ),
                selection_score=selection_score,
                eligible_for_training=True,
            )
        if phobert_supports_neu and not routed_to_qwen and not qwen4_label:
            return WeakLabelDecision(
                label="NEU",
                status="ELIGIBLE",
                source="RULE_NEU_INFORMATION_PHOBERT_CONSENSUS",
                policy_version=WEAK_LABEL_POLICY_VERSION,
                reason=(
                    "Rule xác nhận câu hỏi/xin thông tin thuần túy và PhoBERT dự đoán NEU "
                    "với score cao; câu không route sang Qwen."
                ),
                selection_score=selection_score,
                eligible_for_training=True,
            )
        return _reject(
            "REJECTED_NEU_RULE_MODEL_CONFLICT",
            "Rule thông tin yêu cầu NEU nhưng PhoBERT và Qwen3-4B không đủ đồng thuận NEU để tạo weak label.",
            selection_score,
        )

    model_labels = (phobert_label, qwen17_label, qwen4_label)
    if all(model_labels):
        if len(set(model_labels)) != 1 or final_label != phobert_label:
            return _reject(
                "REJECTED_MODEL_DISAGREEMENT",
                "PhoBERT, Qwen3-1.7B hoặc Qwen3-4B không đồng thuận cùng một nhãn.",
                selection_score,
            )
        if phobert_score < TRI_MODEL_MIN_PHOBERT_SCORE:
            return _reject(
                "REJECTED_LOW_PHOBERT_SCORE",
                f"Đồng thuận ba mô hình nhưng score PhoBERT {phobert_score:.4f} dưới ngưỡng {TRI_MODEL_MIN_PHOBERT_SCORE:.2f}.",
                selection_score,
            )
        return WeakLabelDecision(
            label=phobert_label,
            status="ELIGIBLE",
            source="PHOBERT_QWEN17_QWEN4_CONSENSUS",
            policy_version=WEAK_LABEL_POLICY_VERSION,
            reason="PhoBERT, Qwen3-1.7B+LoRA và Qwen3-4B+QLoRA đồng thuận; không có cờ context phức tạp.",
            selection_score=selection_score,
            eligible_for_training=True,
        )

    if routed_to_qwen:
        return _reject(
            "REJECTED_INCOMPLETE_QWEN_REVIEW",
            "Câu đã route sang Qwen nhưng thiếu nhãn từ một tầng review, nên không đủ đồng thuận ba mô hình.",
            selection_score,
        )

    if (
        not qwen17_label
        and not qwen4_label
        and final_label == phobert_label
        and phobert_score >= SIMPLE_PHOBERT_MIN_SCORE
    ):
        return WeakLabelDecision(
            label=phobert_label,
            status="ELIGIBLE",
            source="PHOBERT_HIGH_CONFIDENCE_SIMPLE",
            policy_version=WEAK_LABEL_POLICY_VERSION,
            reason=(
                "PhoBERT xử lý câu đơn giản không route Qwen với score rất cao; "
                "không có cờ context phức tạp."
            ),
            selection_score=selection_score,
            eligible_for_training=True,
        )

    return _reject(
        "REJECTED_INSUFFICIENT_EVIDENCE",
        "Không đạt điều kiện ba mô hình đồng thuận hoặc PhoBERT score rất cao cho câu đơn giản.",
        selection_score,
    )
