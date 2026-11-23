"""Apply the deep sarcasm/mixed rules to a CSV batch.

Designed as a future Airflow/dbt-compatible batch task: input files are never
modified, and the output contains both automated validation and optional human
evaluation columns.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from sentiment_review_rules import analyse_review_rules, human_evaluation_fields


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = PROJECT_DIR / "outputs" / "youtube_seed_120" / "youtube_120_high_confidence_candidates.csv"
DEFAULT_SOURCE = PROJECT_DIR / "outputs" / "youtube_sentiment_dataset" / "youtube_comments_10000_pseudo_labeled.csv"
DEFAULT_QWEN = PROJECT_DIR / "outputs" / "qwen3-4b_uit_qlora" / "youtube_120_pretrain_review.csv"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "sentiment_rule_review" / "youtube_120_rule_review.csv"


def read_csv(path: Path) -> list[dict[str, str]]:
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    first_line = raw.splitlines()[0] if raw else ""
    delimiter = "\t" if first_line.count("\t") > first_line.count(",") else ","
    return list(csv.DictReader(raw.splitlines(), delimiter=delimiter))


def rows_by_id(path: Path | None) -> dict[str, dict[str, str]]:
    if path is None or not path.exists():
        return {}
    return {row.get("comment_id", ""): row for row in read_csv(path) if row.get("comment_id")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Rule validation cho sarcasm và mixed sentiment.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="Nguồn UTF-8 để khôi phục text gốc.")
    parser.add_argument("--qwen-review", type=Path, default=DEFAULT_QWEN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Không tìm thấy input: {args.input}")
    rows = read_csv(args.input)
    source = rows_by_id(args.source)
    qwen = rows_by_id(args.qwen_review)
    output_rows: list[dict[str, str]] = []

    for row in rows:
        comment_id = row.get("comment_id", "")
        source_row = source.get(comment_id, {})
        qwen_row = qwen.get(comment_id, {})
        text = source_row.get("text") or row.get("text", "")
        phobert_label = (
            row.get("suggested_sentiment")
            or row.get("phobert_label")
            or source_row.get("sentiment")
            or qwen_row.get("phobert_suggested_sentiment")
            or ""
        )
        phobert_score = row.get("phobert_score") or source_row.get("phobert_score") or ""
        qwen_label = qwen_row.get("qwen4b_uit_label") or row.get("qwen4b_uit_label") or ""
        review = analyse_review_rules(
            text,
            phobert_label=phobert_label,
            phobert_score=phobert_score,
            qwen_label=qwen_label,
        )
        evaluation = human_evaluation_fields(
            phobert_label=phobert_label,
            qwen_label=qwen_label,
            human_sentiment=row.get("human_sentiment", ""),
            human_sarcasm=row.get("human_sarcasm"),
            human_mixed=row.get("human_mixed_sentiment"),
            rule_review=review,
        )
        output_rows.append({
            **row,
            "text": text,
            "resolved_phobert_label": phobert_label.upper(),
            "resolved_phobert_score": phobert_score,
            "qwen4b_label": qwen_label.upper(),
            **review.to_csv_dict(),
            **evaluation,
        })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = list(output_rows[0]) if output_rows else []
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output_rows)

    statuses = Counter(row["validation_status"] for row in output_rows)
    report = {
        "input": str(args.input),
        "output": str(args.output),
        "rows": len(output_rows),
        "qwen_review_loaded": len(qwen),
        "human_reference_rows": sum(row["has_human_reference"] == "True" for row in output_rows),
        "manual_review_required": sum(row["manual_review_required"] == "True" for row in output_rows),
        "rule_sarcasm_true": sum(row["sarcasm_label"] == "TRUE" for row in output_rows),
        "rule_mixed_true": sum(row["mixed_label"] == "TRUE" for row in output_rows),
        "validation_status_counts": dict(statuses),
        "note": "Rule output is automated triage, not human ground truth.",
    }
    report_path = args.output.with_suffix(".json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
