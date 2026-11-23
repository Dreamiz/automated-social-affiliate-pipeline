"""Create a blind, human-label holdout for end-to-end YouTube NLP evaluation.

The current model metrics are based on UIT-VSFC.  This script intentionally
separates model predictions from the annotation sheet so that a reviewer does
not see PhoBERT/Qwen labels while assigning the human reference label.

The resulting holdout is evaluation-only.  Never use any of its rows for
fine-tuning unless a *new* untouched holdout is created first.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable


try:
    # VS Code/PowerShell sessions on Windows can still expose cp1252 even when
    # the CSV itself is UTF-8.  Keep progress messages safe for Vietnamese.
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "outputs" / "sentiment_results.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "evaluation"
LABELS = ("POS", "NEG", "NEU")
DATASET_ROLE = "E2E_HOLDOUT_DO_NOT_TRAIN"


def normalise_label(value: object) -> str:
    return str(value or "").strip().upper()


def normalise_bool(value: object) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "y"}


def resolved_model_label(row: dict[str, str], label_column: str, raw_column: str) -> str:
    """Support historical exports that kept only a model's raw label text."""
    label = normalise_label(row.get(label_column))
    if label in LABELS:
        return label
    raw = normalise_label(row.get(raw_column))
    for candidate in LABELS:
        if raw.startswith(candidate):
            return candidate
    return ""


def is_qwen4_reviewed(row: dict[str, str]) -> bool:
    return (
        resolved_model_label(row, "qwen4b_label", "qwen4b_raw_output") in LABELS
        or str(row.get("analysis_source") or "").startswith("Qwen3-4B")
    )


def has_sarcasm_signal(row: dict[str, str]) -> bool:
    return normalise_label(row.get("rule_sarcasm_label")) in {"TRUE", "UNCERTAIN"}


def has_mixed_signal(row: dict[str, str]) -> bool:
    return normalise_label(row.get("rule_mixed_label")) in {"TRUE", "UNCERTAIN"}


def is_context_flagged(row: dict[str, str]) -> bool:
    return (
        normalise_bool(row.get("manual_review_required"))
        or has_sarcasm_signal(row)
        or has_mixed_signal(row)
    )


def sampling_stratum(row: dict[str, str]) -> str:
    """Assign one mutually exclusive stratum for a representative audit set."""
    if is_qwen4_reviewed(row):
        return "qwen4_reviewed"
    if is_context_flagged(row):
        return "context_flagged"
    if str(row.get("analysis_source") or "").startswith("PhoBERT"):
        return "phobert_only"
    return "other"


def _take(pool: list[dict[str, str]], count: int, rng: random.Random) -> list[dict[str, str]]:
    candidates = sorted(pool, key=lambda row: str(row.get("comment_id") or ""))
    rng.shuffle(candidates)
    return candidates[:count]


def select_holdout_rows(
    rows: Iterable[dict[str, str]],
    *,
    per_label: int = 100,
    seed: int = 20261122,
) -> list[dict[str, str]]:
    """Select balanced POS/NEG/NEU rows while retaining easy and hard cases."""
    if per_label < 3:
        raise ValueError("per_label must be at least 3.")

    by_label: dict[str, list[dict[str, str]]] = {label: [] for label in LABELS}
    seen_comment_ids: set[str] = set()
    for row in rows:
        label = normalise_label(row.get("final_sentiment"))
        comment_id = str(row.get("comment_id") or "").strip()
        if label not in by_label or not comment_id or comment_id in seen_comment_ids:
            continue
        seen_comment_ids.add(comment_id)
        copied = dict(row)
        copied["sampling_stratum"] = sampling_stratum(copied)
        by_label[label].append(copied)

    missing = [label for label, values in by_label.items() if len(values) < per_label]
    if missing:
        details = {label: len(by_label[label]) for label in LABELS}
        raise ValueError(
            f"Not enough distinct rows for a balanced holdout: {details}; "
            f"missing target={per_label} for {missing}."
        )

    rng = random.Random(seed)
    selected: list[dict[str, str]] = []
    # These targets overlap intentionally.  A difficult Qwen4-reviewed row
    # can also cover sarcasm/mixed context.  This avoids a misleading holdout
    # with a Qwen subgroup but almost no contextual cases.
    context_target = round(per_label * 0.25)
    qwen4_target = round(per_label * 0.35)
    phobert_only_target = per_label - context_target - qwen4_target
    rare_context_target = max(1, round(per_label * 0.05))
    for label in LABELS:
        label_rows = by_label[label]
        selected_for_label: list[dict[str, str]] = []
        used_ids: set[str] = set()

        def pick_until(predicate, target: int) -> None:
            existing = sum(1 for row in selected_for_label if predicate(row))
            needed = max(0, target - existing)
            eligible = [
                row for row in label_rows
                if row["comment_id"] not in used_ids and predicate(row)
            ]
            picked = _take(eligible, needed, rng)
            selected_for_label.extend(picked)
            used_ids.update(str(row["comment_id"]) for row in picked)

        # Sarcasm/mixed are rare.  Reserve a small number of examples for
        # each flag per sentiment class so their rules can be audited rather
        # than disappearing inside a generic "manual review" stratum.
        pick_until(has_sarcasm_signal, rare_context_target)
        pick_until(has_mixed_signal, rare_context_target)
        pick_until(is_context_flagged, context_target)
        pick_until(is_qwen4_reviewed, qwen4_target)
        pick_until(
            lambda row: row["sampling_stratum"] == "phobert_only",
            phobert_only_target,
        )

        remainder = per_label - len(selected_for_label)
        if remainder > 0:
            fallback = [
                row for row in label_rows if row["comment_id"] not in used_ids
            ]
            picked = _take(fallback, remainder, rng)
            selected_for_label.extend(picked)
            used_ids.update(str(row["comment_id"]) for row in picked)

        if len(selected_for_label) != per_label:
            raise RuntimeError(f"Unable to select {per_label} rows for {label}.")
        selected.extend(selected_for_label)

    # Mixing labels makes blind annotation less susceptible to the reviewer
    # inferring a group label from adjacent rows.
    rng.shuffle(selected)
    return selected


def _source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_holdout_artifacts(
    selected: list[dict[str, str]],
    *,
    source_path: Path,
    annotation_path: Path,
    prediction_path: Path,
    metadata_path: Path,
    seed: int,
) -> None:
    annotation_path.parent.mkdir(parents=True, exist_ok=True)
    prediction_path.parent.mkdir(parents=True, exist_ok=True)

    annotation_fields = [
        "evaluation_id",
        "dataset_role",
        "comment_id",
        "video_id",
        "channel_id",
        "channel_name",
        "source_type",
        "text",
        "human_sentiment",
        "human_sarcasm",
        "human_mixed_sentiment",
        "human_reviewer",
        "human_reviewed_at",
        "human_notes",
    ]
    prediction_fields = [
        "evaluation_id",
        "dataset_role",
        "sampling_stratum",
        "comment_id",
        "video_id",
        "channel_id",
        "channel_name",
        "source_type",
        "text",
        "phobert_label",
        "phobert_score",
        "qwen1_7b_label",
        "qwen4b_label",
        "final_sentiment",
        "analysis_source",
        "send_to_qwen",
        "route_reason",
        "rule_sarcasm_label",
        "rule_mixed_label",
        "rule_information_request_label",
        "manual_review_required",
    ]

    with annotation_path.open("w", newline="", encoding="utf-8-sig") as annotation_file, \
         prediction_path.open("w", newline="", encoding="utf-8-sig") as prediction_file:
        annotation_writer = csv.DictWriter(annotation_file, fieldnames=annotation_fields)
        prediction_writer = csv.DictWriter(prediction_file, fieldnames=prediction_fields)
        annotation_writer.writeheader()
        prediction_writer.writeheader()
        for index, row in enumerate(selected, start=1):
            evaluation_id = f"E2E-{index:03d}"
            shared = {
                "evaluation_id": evaluation_id,
                "dataset_role": DATASET_ROLE,
                "comment_id": row.get("comment_id", ""),
                "video_id": row.get("video_id", ""),
                "channel_id": row.get("channel_id", ""),
                "channel_name": row.get("channel_name", ""),
                "source_type": row.get("source_type", ""),
                "text": row.get("text", ""),
            }
            annotation_writer.writerow({
                **shared,
                "human_sentiment": "",
                "human_sarcasm": "",
                "human_mixed_sentiment": "",
                "human_reviewer": "",
                "human_reviewed_at": "",
                "human_notes": "",
            })
            prediction_writer.writerow({
                **shared,
                "sampling_stratum": row.get("sampling_stratum", ""),
                "phobert_label": row.get("phobert_label", ""),
                "phobert_score": row.get("phobert_score", ""),
                "qwen1_7b_label": resolved_model_label(
                    row, "qwen1_7b_label", "qwen1_7b_raw_output"
                ),
                "qwen4b_label": resolved_model_label(
                    row, "qwen4b_label", "qwen4b_raw_output"
                ),
                "final_sentiment": row.get("final_sentiment", ""),
                "analysis_source": row.get("analysis_source", ""),
                "send_to_qwen": row.get("send_to_qwen", ""),
                "route_reason": row.get("route_reason", ""),
                "rule_sarcasm_label": row.get("rule_sarcasm_label", ""),
                "rule_mixed_label": row.get("rule_mixed_label", ""),
                "rule_information_request_label": row.get(
                    "rule_information_request_label", ""
                ),
                "manual_review_required": row.get("manual_review_required", ""),
            })

    counts = Counter(normalise_label(row.get("final_sentiment")) for row in selected)
    stratum_counts = Counter(row.get("sampling_stratum", "") for row in selected)
    context_counts = {
        "sarcasm_true_or_uncertain": sum(
            normalise_label(row.get("rule_sarcasm_label")) in {"TRUE", "UNCERTAIN"}
            for row in selected
        ),
        "mixed_true_or_uncertain": sum(
            normalise_label(row.get("rule_mixed_label")) in {"TRUE", "UNCERTAIN"}
            for row in selected
        ),
        "manual_review_required": sum(
            normalise_bool(row.get("manual_review_required")) for row in selected
        ),
        "qwen4_reviewed": sum(is_qwen4_reviewed(row) for row in selected),
    }
    metadata = {
        "dataset_role": DATASET_ROLE,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "seed": seed,
        "source_csv": str(source_path),
        "source_sha256": _source_sha256(source_path),
        "total_rows": len(selected),
        "model_predicted_label_distribution": dict(sorted(counts.items())),
        "sampling_strata": dict(sorted(stratum_counts.items())),
        "context_signal_coverage": context_counts,
        "annotation_file": str(annotation_path),
        "prediction_file": str(prediction_path),
        "instructions": (
            "Only annotate human_* fields in the blind annotation file. "
            "Do not use this holdout to train any model."
        ),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a blind human-label YouTube holdout for end-to-end evaluation."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--per-label", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing holdout only when you deliberately want a new selection.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Không tìm thấy pipeline output: {input_path}")

    output_dir = args.output_dir.resolve()
    annotation_path = output_dir / "youtube_e2e_holdout_annotation_300.csv"
    prediction_path = output_dir / "youtube_e2e_holdout_predictions_300.csv"
    metadata_path = output_dir / "youtube_e2e_holdout_metadata.json"
    existing = [path for path in (annotation_path, prediction_path, metadata_path) if path.exists()]
    if existing and not args.overwrite:
        paths = ", ".join(str(path) for path in existing)
        raise FileExistsError(
            "Holdout đã tồn tại để tránh vô tình thay đổi test set: "
            f"{paths}. Dùng --overwrite nếu thực sự muốn tạo batch mới."
        )

    with input_path.open("r", newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))
    selected = select_holdout_rows(rows, per_label=args.per_label, seed=args.seed)
    write_holdout_artifacts(
        selected,
        source_path=input_path,
        annotation_path=annotation_path,
        prediction_path=prediction_path,
        metadata_path=metadata_path,
        seed=args.seed,
    )

    print(f"Đã tạo {len(selected)} dòng holdout blind để gán nhãn người.")
    print(f"Annotation (không có dự đoán model): {annotation_path}")
    print(f"Predictions (chỉ dùng sau khi gán nhãn): {prediction_path}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
