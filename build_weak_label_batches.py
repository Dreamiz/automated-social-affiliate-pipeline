"""Build auditable weak-label and context-audit batches from pipeline output.

This script does not retrain a model.  It selects:

* a balanced POS/NEG/NEU batch from rows explicitly approved by
  ``weak_label_policy.py``; and
* separate high-signal sarcasm/mixed candidates for rule-audit only.

The second batch is intentionally excluded from automatic training because the
sentiment adapters were not trained with sarcasm or mixed-sentiment labels.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Iterable

from weak_label_policy import LABELS, WEAK_LABEL_POLICY_VERSION, adjudicate_weak_label


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_SOURCE = PROJECT_DIR / "outputs" / "sentiment_results.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "weak_label_batches"


def parse_generated_label(value: object) -> str:
    """Parse the compact label generations saved by the older pipeline schema."""
    raw = str(value or "").strip().upper()
    for label in ("NEG", "POS", "NEU"):
        if raw.startswith(label):
            return label
    for label in ("NEG", "POS", "NEU"):
        if label in raw:
            return label
    return ""


def load_csv(path: Path, *, allow_legacy_output: bool = False) -> tuple[list[dict[str, str]], bool]:
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy output pipeline: {path}")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Output pipeline rỗng: {path}")
    required = {
        "weak_label",
        "weak_label_status",
        "weak_label_eligible_for_training",
        "weak_label_selection_score",
    }
    missing = sorted(required.difference(rows[0]))
    if missing and not allow_legacy_output:
        raise RuntimeError(
            "CSV chưa có schema weak_label mới. Hãy chạy run_test_pipeline.py một lần "
            f"sau khi cập nhật code, hoặc chủ động dùng --allow-legacy-output. Thiếu: {', '.join(missing)}"
        )
    if not missing:
        return rows, False

    # Legacy enrichment is explicit because it has no record of the newly
    # selected rule profile. It preserves the original CSV and only constructs
    # an in-memory weak-label view from its already saved model outputs/rules.
    for row in rows:
        row["qwen1_7b_label"] = parse_generated_label(row.get("qwen1_7b_raw_output"))
        row["qwen4b_label"] = parse_generated_label(row.get("qwen4b_raw_output"))
        row.update(adjudicate_weak_label(row).to_dict())
    return rows, True


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in {"1", "true", "yes", "y", "có", "co"}


def as_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return -1.0


def row_key(row: dict[str, str]) -> str:
    comment_id = (row.get("comment_id") or "").strip()
    return comment_id or f"text:{(row.get('text') or '').strip()}"


def row_priority(row: dict[str, str], score_field: str) -> tuple[float, float, str]:
    return (
        as_float(row.get(score_field)),
        as_float(row.get("phobert_score")),
        row_key(row),
    )


def select_with_channel_cap(
    rows: Iterable[dict[str, str]],
    *,
    wanted: int,
    max_per_channel: int,
    score_field: str,
    excluded_keys: set[str] | None = None,
) -> list[dict[str, str]]:
    """Keep the best rows without silently relaxing the diversity cap."""
    excluded = excluded_keys or set()
    channel_counts: Counter[str] = Counter()
    selected: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in sorted(rows, key=lambda item: row_priority(item, score_field), reverse=True):
        key = row_key(row)
        if key in excluded or key in seen:
            continue
        channel_id = (row.get("channel_id") or "unknown").strip() or "unknown"
        if channel_counts[channel_id] >= max_per_channel:
            continue
        selected.append(row)
        seen.add(key)
        channel_counts[channel_id] += 1
        if len(selected) == wanted:
            break
    return selected


def eligible_sentiment_rows(rows: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    result: list[dict[str, str]] = []
    for row in rows:
        label = (row.get("weak_label") or "").strip().upper()
        if (
            label in LABELS
            and (row.get("weak_label_status") or "").strip().upper() == "ELIGIBLE"
            and as_bool(row.get("weak_label_eligible_for_training"))
        ):
            result.append(row)
    return result


def select_balanced_sentiment(
    rows: list[dict[str, str]],
    *,
    per_label: int,
    max_per_channel: int,
) -> tuple[list[dict[str, str]], dict[str, int], dict[str, int]]:
    selected: list[dict[str, str]] = []
    counts: dict[str, int] = {}
    shortfall: dict[str, int] = {}
    for label in ("POS", "NEG", "NEU"):
        group = [row for row in rows if (row.get("weak_label") or "").upper() == label]
        chosen = select_with_channel_cap(
            group,
            wanted=per_label,
            max_per_channel=max_per_channel,
            score_field="weak_label_selection_score",
        )
        selected.extend(chosen)
        counts[label] = len(chosen)
        shortfall[label] = max(0, per_label - len(chosen))
    return selected, counts, shortfall


def select_context_candidates(
    rows: list[dict[str, str]],
    *,
    per_context_type: int,
    max_per_channel: int,
) -> tuple[list[tuple[str, dict[str, str]]], dict[str, int], dict[str, int], dict[str, int]]:
    """Select top rule signals, never turning them into train labels.

    ``TRUE`` signals rank ahead of ``UNCERTAIN`` because their score band is
    higher.  An uncertain signal is included only when needed to complete an
    audit batch; its original label remains visible in the CSV.  The diversity
    cap can be relaxed for audit-only rows, but never by lowering the signal
    score order or silently turning them into training labels.
    """
    selected: list[tuple[str, dict[str, str]]] = []
    used_keys: set[str] = set()
    counts: dict[str, int] = {}
    shortfall: dict[str, int] = {}
    cap_relaxed: dict[str, int] = {}
    for candidate_type, label_field, score_field in (
        ("SARCASM_RULE_AUDIT", "rule_sarcasm_label", "rule_sarcasm_score"),
        ("MIXED_SENTIMENT_RULE_AUDIT", "rule_mixed_label", "rule_mixed_score"),
    ):
        group = [
            row for row in rows
            if (row.get(label_field) or "").strip().upper() in {"TRUE", "UNCERTAIN"}
        ]
        chosen = select_with_channel_cap(
            group,
            wanted=per_context_type,
            max_per_channel=max_per_channel,
            score_field=score_field,
            excluded_keys=used_keys,
        )
        # Context audit benefits from channel diversity, but it must not shrink
        # a fixed audit sample solely because a high-signal topic is concentrated
        # in a handful of channels.  This fallback is explicitly recorded.
        fallback_count = 0
        if len(chosen) < per_context_type:
            fallback = select_with_channel_cap(
                group,
                wanted=per_context_type - len(chosen),
                max_per_channel=max(1, len(group)),
                score_field=score_field,
                excluded_keys=used_keys.union(row_key(row) for row in chosen),
            )
            chosen.extend(fallback)
            fallback_count = len(fallback)
        selected.extend((candidate_type, row) for row in chosen)
        used_keys.update(row_key(row) for row in chosen)
        counts[candidate_type] = len(chosen)
        shortfall[candidate_type] = max(0, per_context_type - len(chosen))
        cap_relaxed[candidate_type] = fallback_count
    return selected, counts, shortfall, cap_relaxed


def write_csv(path: Path, fields: list[str], rows: Iterable[dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    # Windows terminals may still default to cp1252.  Keep the generated CSV
    # unchanged while allowing the Vietnamese metadata summary to print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        description="Tạo batch weak-label và batch audit sarcasm/mixed từ output pipeline mới nhất."
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--per-label", type=int, default=40)
    parser.add_argument("--per-context-type", type=int, default=120)
    parser.add_argument("--max-per-channel", type=int, default=5)
    parser.add_argument(
        "--allow-legacy-output",
        action="store_true",
        help=(
            "Cho phép tạo weak label từ CSV cũ chưa có cột weak_label bằng cách parse "
            "raw output đã lưu. Không ghi đè CSV nguồn và được đánh dấu trong metadata."
        ),
    )
    args = parser.parse_args()

    if min(args.per_label, args.per_context_type, args.max_per_channel) <= 0:
        raise ValueError("--per-label, --per-context-type và --max-per-channel phải lớn hơn 0.")

    source_rows, legacy_enriched = load_csv(
        args.source,
        allow_legacy_output=args.allow_legacy_output,
    )
    eligible_rows = eligible_sentiment_rows(source_rows)
    sentiment_selected, sentiment_counts, sentiment_shortfall = select_balanced_sentiment(
        eligible_rows,
        per_label=args.per_label,
        max_per_channel=args.max_per_channel,
    )
    context_selected, context_counts, context_shortfall, context_cap_relaxed = select_context_candidates(
        source_rows,
        per_context_type=args.per_context_type,
        max_per_channel=args.max_per_channel,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    sentiment_path = args.output_dir / "weak_label_sentiment_120.csv"
    context_path = args.output_dir / "context_rule_audit_240.csv"
    metadata_path = args.output_dir / "weak_label_batch_metadata.json"

    common_fields = [
        "comment_id", "channel_id", "channel_name", "source_type", "text",
        "phobert_label", "phobert_score", "qwen1_7b_label", "qwen4b_label",
        "final_sentiment", "analysis_source", "status",
    ]
    weak_fields = [
        "batch_id", "batch_kind", *common_fields,
        "weak_label", "weak_label_status", "weak_label_source",
        "weak_label_policy_version", "weak_label_reason",
        "weak_label_selection_score", "weak_label_eligible_for_training",
        "training_status",
    ]
    weak_rows: list[dict[str, object]] = []
    for index, row in enumerate(sentiment_selected, start=1):
        payload: dict[str, object] = {field: row.get(field, "") for field in weak_fields}
        payload.update({
            "batch_id": index,
            "batch_kind": "WEAK_LABEL_SENTIMENT",
            "training_status": "CANDIDATE_ONLY_EXPLICIT_TRAIN_OPT_IN_REQUIRED",
        })
        weak_rows.append(payload)
    write_csv(sentiment_path, weak_fields, weak_rows)

    context_fields = [
        "batch_id", "batch_kind", "candidate_type", *common_fields,
        "rule_sarcasm_score", "rule_sarcasm_label", "rule_sarcasm_evidence",
        "rule_mixed_score", "rule_mixed_label", "rule_mixed_evidence",
        "qwen4_review_reasons", "weak_label_status", "weak_label_reason",
        "training_status",
    ]
    context_rows: list[dict[str, object]] = []
    for index, (candidate_type, row) in enumerate(context_selected, start=1):
        payload = {field: row.get(field, "") for field in context_fields}
        payload.update({
            "batch_id": index,
            "batch_kind": "CONTEXT_RULE_AUDIT",
            "candidate_type": candidate_type,
            "training_status": "RULE_AUDIT_ONLY_NOT_A_SENTIMENT_TRAIN_LABEL",
        })
        context_rows.append(payload)
    write_csv(context_path, context_fields, context_rows)

    metadata = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "weak_label_policy_version": WEAK_LABEL_POLICY_VERSION,
        "source": str(args.source),
        "legacy_output_enriched_in_memory": legacy_enriched,
        "source_rows": len(source_rows),
        "eligible_weak_label_rows": len(eligible_rows),
        "weak_label_sentiment": {
            "path": str(sentiment_path),
            "requested_per_label": args.per_label,
            "counts": sentiment_counts,
            "shortfall": sentiment_shortfall,
            "training_note": "Weak labels only; explicit training opt-in is still required.",
        },
        "context_rule_audit": {
            "path": str(context_path),
            "requested_per_type": args.per_context_type,
            "counts": context_counts,
            "shortfall": context_shortfall,
            "channel_cap_relaxed_rows": context_cap_relaxed,
            "training_note": "Sarcasm/mixed rows remain audit candidates, not POS/NEG/NEU weak labels.",
        },
        "max_per_channel": args.max_per_channel,
    }
    if legacy_enriched:
        metadata["warning"] = (
            "Nguồn CSV dùng schema cũ; qwen1/qwen4 labels được parse từ raw output và "
            "rule đã lưu được giữ nguyên. Hãy ưu tiên batch từ một full run theo schema mới."
        )
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
