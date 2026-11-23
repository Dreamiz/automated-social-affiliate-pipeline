"""Assemble the direct Codex-model annotation set for sarcasm/mixed training.

This script never copies a rule flag into a training label.  Labels are read
from a separately versioned JSONL file produced by direct contextual review in
this Codex task.  It creates the same schema expected by
``train_context_detector.py``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = PROJECT_DIR / "outputs" / "weak_label_batches" / "context_rule_audit_240.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "codex_context_dataset"
DEFAULT_LABELS = DEFAULT_OUTPUT_DIR / "codex_context_labels.jsonl"
DEFAULT_DATASET = DEFAULT_OUTPUT_DIR / "youtube_codex_sarcasm_mixed_dataset.csv"
DEFAULT_REPORT = DEFAULT_OUTPUT_DIR / "codex_context_dataset_report.json"
DEFAULT_CONTROLLED_SEED = DEFAULT_OUTPUT_DIR / "codex_controlled_seed_examples.csv"
DEFAULT_PROJECT_OWNER_APPROVAL = DEFAULT_OUTPUT_DIR / "project_owner_context_approval.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    raw = str(value or "").strip().lower()
    if raw in {"1", "true", "yes", "y"}:
        return True
    if raw in {"0", "false", "no", "n"}:
        return False
    raise ValueError(f"Boolean không hợp lệ: {value!r}")


def read_labels(path: Path) -> dict[str, dict[str, Any]]:
    labels: dict[str, dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            row = json.loads(raw)
            batch_id = str(row.get("batch_id") or "").strip()
            if not batch_id or batch_id in labels:
                raise ValueError(f"batch_id thiếu/trùng ở labels JSONL dòng {line_number}.")
            labels[batch_id] = {
                "sarcasm": as_bool(row.get("sarcasm")),
                "mixed_sentiment": as_bool(row.get("mixed_sentiment")),
                "confidence": float(row.get("confidence", 0.90)),
                "note": str(row.get("note") or ""),
            }
    return labels


def assign_stratified_splits(rows: list[dict[str, Any]], seed: int) -> None:
    """Split by source and flags so controlled and YouTube rows stay auditable."""
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(
            str(row.get("source_kind") or "unknown"),
            row["sarcasm_ground_truth"],
            row["mixed_sentiment_ground_truth"],
        )].append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
        count = len(group)
        if count >= 20:
            valid_count = max(1, round(count * 0.10))
            test_count = max(1, round(count * 0.10))
        elif count >= 3:
            valid_count = 1
            test_count = 1
        else:
            valid_count = 0
            test_count = 0
        train_count = max(1, count - valid_count - test_count)
        for index, row in enumerate(group):
            row["training_split"] = (
                "train" if index < train_count
                else "valid" if index < train_count + valid_count
                else "test"
            )


def output_fields(source_headers: Iterable[str]) -> list[str]:
    extras = [
        "dataset_id",
        "seed_id",
        "source_kind",
        "label_source",
        "label_authority",
        "annotation_status",
        "annotation_confidence",
        "annotation_note",
        "human_review_status",
        "human_reviewer_role",
        "human_reviewed_at",
        "human_review_scope",
        "human_review_note",
        "sarcasm_ground_truth",
        "mixed_sentiment_ground_truth",
        "training_split",
        "training_status",
    ]
    return list(source_headers) + [field for field in extras if field not in source_headers]


def read_project_owner_approval(path: Path) -> dict[str, str]:
    """Load an explicit human approval without overwriting original provenance."""
    if not path.exists():
        return {
            "human_review_status": "NOT_REVIEWED",
            "human_reviewer_role": "",
            "human_reviewed_at": "",
            "human_review_scope": "",
            "human_review_note": "",
        }
    payload = json.loads(path.read_text(encoding="utf-8"))
    if str(payload.get("approval_status", "")).upper() != "APPROVED":
        raise ValueError("Approval manifest phải có approval_status=APPROVED.")
    if str(payload.get("review_scope", "")).upper() != "ALL_ROWS_IN_DATASET":
        raise ValueError("Approval manifest hiện chỉ hỗ trợ review_scope=ALL_ROWS_IN_DATASET.")
    reviewed_at = str(payload.get("reviewed_at", "")).strip()
    reviewer_role = str(payload.get("reviewer_role", "")).strip()
    if not reviewed_at or not reviewer_role:
        raise ValueError("Approval manifest thiếu reviewed_at hoặc reviewer_role.")
    return {
        "human_review_status": "APPROVED_BY_PROJECT_OWNER",
        "human_reviewer_role": reviewer_role,
        "human_reviewed_at": reviewed_at,
        "human_review_scope": "ALL_ROWS_IN_DATASET",
        "human_review_note": str(payload.get("approval_note", "")).strip(),
    }


def read_controlled_seed(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy controlled seed: {path}. "
            "Hãy chạy build_codex_controlled_context_seed.py trước."
        )
    rows = read_csv(path)
    required = {
        "seed_id",
        "text",
        "source_kind",
        "label_source",
        "label_authority",
        "annotation_status",
        "annotation_confidence",
        "annotation_note",
        "sarcasm_ground_truth",
        "mixed_sentiment_ground_truth",
    }
    missing = sorted(required.difference(rows[0] if rows else {}))
    if missing:
        raise RuntimeError("Controlled seed thiếu cột: " + ", ".join(missing))
    seed_ids = [str(row.get("seed_id") or "").strip() for row in rows]
    if not all(seed_ids) or len(seed_ids) != len(set(seed_ids)):
        raise RuntimeError("Controlled seed có seed_id trống hoặc trùng.")
    for row in rows:
        as_bool(row.get("sarcasm_ground_truth"))
        as_bool(row.get("mixed_sentiment_ground_truth"))
    return rows


def write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def source_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Kết hợp nhãn trực tiếp từ Codex thành dataset sarcasm/mixed để train."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--controlled-seed", type=Path, default=DEFAULT_CONTROLLED_SEED)
    parser.add_argument(
        "--project-owner-approval",
        type=Path,
        default=DEFAULT_PROJECT_OWNER_APPROVAL,
        help="JSON manifest ghi nhận việc chủ đồ án đã duyệt toàn bộ dataset.",
    )
    parser.add_argument(
        "--without-controlled-seed",
        action="store_true",
        help="Chỉ xuất tập YouTube đã được Codex đọc trực tiếp, không thêm seed kiểm soát.",
    )
    parser.add_argument("--seed", type=int, default=20261123)
    args = parser.parse_args()

    source = args.source.resolve()
    label_file = args.labels.resolve()
    if not source.exists() or not label_file.exists():
        raise FileNotFoundError("Cần source audit CSV và labels JSONL.")
    source_rows = read_csv(source)
    labels = read_labels(label_file)
    approval = read_project_owner_approval(args.project_owner_approval.resolve())
    source_ids = {str(row.get("batch_id") or "").strip() for row in source_rows}
    missing = sorted(source_ids.difference(labels), key=lambda value: int(value))
    unexpected = sorted(set(labels).difference(source_ids), key=lambda value: int(value))
    if missing or unexpected:
        raise RuntimeError(
            f"Nhãn không khớp source: missing={missing[:10]} ({len(missing)}), "
            f"unexpected={unexpected[:10]} ({len(unexpected)})"
        )

    source_headers = list(source_rows[0].keys())
    annotated: list[dict[str, Any]] = []
    for source_row in source_rows:
        batch_id = str(source_row["batch_id"])
        label = labels[batch_id]
        annotated.append({
            **source_row,
            "dataset_id": f"youtube-context-audit-{batch_id}",
            "seed_id": "",
            "source_kind": "YOUTUBE_COMMENT_DIRECT_CODEX_ANNOTATION",
            "label_source": "codex_model_annotation",
            "label_authority": "CODEX_DIRECT_CONTEXTUAL_ANNOTATION",
            "annotation_status": "ACCEPTED",
            "annotation_confidence": label["confidence"],
            "annotation_note": label["note"],
            **approval,
            "sarcasm_ground_truth": "TRUE" if label["sarcasm"] else "FALSE",
            "mixed_sentiment_ground_truth": "TRUE" if label["mixed_sentiment"] else "FALSE",
            "training_status": "DIRECT_CODEX_CONTEXTUAL_ANNOTATION",
        })
    controlled_seed_rows: list[dict[str, str]] = []
    if not args.without_controlled_seed:
        controlled_seed_rows = read_controlled_seed(args.controlled_seed.resolve())
        for seed_row in controlled_seed_rows:
            combined = {field: "" for field in source_headers}
            combined.update({
                "dataset_id": f"codex-controlled-{seed_row['seed_id']}",
                "seed_id": seed_row["seed_id"],
                "source_kind": seed_row["source_kind"],
                "text": seed_row["text"],
                "label_source": seed_row["label_source"],
                "label_authority": seed_row["label_authority"],
                "annotation_status": seed_row["annotation_status"],
                "annotation_confidence": seed_row["annotation_confidence"],
                "annotation_note": seed_row["annotation_note"],
                **approval,
                "sarcasm_ground_truth": "TRUE" if as_bool(seed_row["sarcasm_ground_truth"]) else "FALSE",
                "mixed_sentiment_ground_truth": "TRUE" if as_bool(seed_row["mixed_sentiment_ground_truth"]) else "FALSE",
                "training_status": "CODEX_AUTHORED_CONTROLLED_AUGMENTATION",
            })
            annotated.append(combined)
    assign_stratified_splits(annotated, args.seed)
    args.dataset.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.dataset, output_fields(source_headers), annotated)
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "label_source": "codex_model_annotation",
        "label_authority": "CODEX_DIRECT_CONTEXTUAL_ANNOTATION",
        "project_owner_approval": {
            "manifest": str(args.project_owner_approval.resolve()),
            "status": approval["human_review_status"],
            "reviewer_role": approval["human_reviewer_role"],
            "reviewed_at": approval["human_reviewed_at"],
            "scope": approval["human_review_scope"],
            "note": approval["human_review_note"],
            "important_limitation": (
                "Approval do một chủ đồ án xác nhận; không thay thế benchmark đa người gán độc lập. "
                "Nguồn nhãn Codex vẫn được lưu theo từng dòng."
            ),
        },
        "source_csv": str(source),
        "source_sha256": source_sha256(source),
        "controlled_seed": {
            "included": not args.without_controlled_seed,
            "path": str(args.controlled_seed.resolve()) if not args.without_controlled_seed else None,
            "sha256": source_sha256(args.controlled_seed.resolve()) if not args.without_controlled_seed else None,
            "rows": len(controlled_seed_rows),
            "warning": (
                "Controlled seed do Codex soạn nhằm phủ mẫu ngữ cảnh hiếm; "
                "không được trình bày như nhãn người hoặc YouTube tự nhiên."
            ) if controlled_seed_rows else None,
        },
        "rows": len(annotated),
        "sarcasm_distribution": dict(sorted(Counter(row["sarcasm_ground_truth"] for row in annotated).items())),
        "mixed_distribution": dict(sorted(Counter(row["mixed_sentiment_ground_truth"] for row in annotated).items())),
        "joint_distribution": dict(sorted(Counter(
            f"sarcasm={row['sarcasm_ground_truth']}|mixed={row['mixed_sentiment_ground_truth']}"
            for row in annotated
        ).items())),
        "split_distribution": dict(sorted(Counter(row["training_split"] for row in annotated).items())),
        "source_kind_distribution": dict(sorted(Counter(
            str(row.get("source_kind") or "unknown") for row in annotated
        ).items())),
        "split_by_source_kind": {
            source_kind: dict(sorted(Counter(
                row["training_split"] for row in annotated
                if str(row.get("source_kind") or "unknown") == source_kind
            ).items()))
            for source_kind in sorted({str(row.get("source_kind") or "unknown") for row in annotated})
        },
        "dataset": str(args.dataset.resolve()),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
