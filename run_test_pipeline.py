
import csv
import hashlib
import json
import os
import time
import uuid

from collections import Counter
from datetime import datetime
from pathlib import Path
from sarcasm import (
    analyze_first_stage,
    load_comments_from_postgres,
    release_phobert_resources,
)

from test_qwen_api import analyze_with_qwen
from language_identification import (
    LanguageIdentifierUnavailable,
    classify_for_vietnamese_nlp,
    configured_model_path,
)
from qwen_lora_inference import QwenLoRAAnalyzer
from qwen4b_qlora_inference import Qwen4BQLoRAAnalyzer
from sentiment_review_rules import (
    RULE_PROFILE_BASELINE,
    RULE_PROFILE_CANDIDATE,
    analyse_review_rules,
)
from weak_label_policy import adjudicate_weak_label
from db_handler import persist_sentiment_analysis_run


# ============================================================
# CONFIGURATION
# ============================================================

QWEN_MAX_WORKERS = int(os.getenv("QWEN_WORKERS", "2"))
QWEN_1_7B_ENABLED = os.getenv("QWEN_1_7B_ENABLED", "1").lower() not in {"0", "false", "no"}
QWEN_REVIEW_ENABLED = os.getenv("QWEN_REVIEW", "1").lower() not in {"0", "false", "no"}
# qlora = project adapter trained on UIT-VSFC; ollama = legacy base-model fallback.
QWEN4B_BACKEND = os.getenv("QWEN4B_BACKEND", "qlora").strip().lower()
# ``auto`` preserves the historical contextual review prompt.  The no-save
# preview can deliberately use ``label_only`` to match the UIT-VSFC QLoRA
# training prompt and assess the effect before changing production behaviour.
QWEN4B_PROMPT_MODE = os.getenv("QWEN4B_PROMPT_MODE", "auto").strip().lower()
# The audited candidate profile is now the normal pipeline behaviour. Set
# NLP_RULE_PROFILE=baseline explicitly when comparing with historical runs.
RULE_PROFILE = os.getenv("NLP_RULE_PROFILE", RULE_PROFILE_CANDIDATE).strip()
REQUIRED_CHANNEL_COUNTRY = (
    os.getenv("NLP_REQUIRED_CHANNEL_COUNTRY", "").strip().upper() or None
)
DRY_RUN = os.getenv("NLP_DRY_RUN", "0").lower() in {"1", "true", "yes"}
PREVIEW_SHOW_CASES = max(0, int(os.getenv("NLP_PREVIEW_SHOW_CASES", "20")))
PERSIST_RESULTS_TO_POSTGRES = os.getenv("NLP_PERSIST_TO_POSTGRES", "1").lower() not in {
    "0", "false", "no"
}
PIPELINE_VERSION = os.getenv("NLP_PIPELINE_VERSION", "sentiment-cascade-2026.11")

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
PROJECT_DIR = Path(__file__).resolve().parent

CSV_OUTPUT = OUTPUT_DIR / "sentiment_results.csv"
JSON_OUTPUT = OUTPUT_DIR / "sentiment_results.json"
RUN_REPORT_OUTPUT = OUTPUT_DIR / "sentiment_run_report.json"


def _code_fingerprint() -> str:
    """Return a compact version identifier for the decision logic in this run."""
    digest = hashlib.sha256()
    for filename in (
        "run_test_pipeline.py",
        "sentiment_review_rules.py",
        "qwen17_context_rules.py",
        "weak_label_policy.py",
        "language_identification.py",
    ):
        path = PROJECT_DIR / filename
        digest.update(filename.encode("utf-8"))
        if path.exists():
            digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def _adapter_identity(env_name: str, default_relative_path: str) -> dict:
    """Record adapter provenance without hashing multi-gigabyte model weights."""
    adapter_path = Path(os.getenv(env_name, str(PROJECT_DIR / default_relative_path)))
    config_path = adapter_path / "adapter_config.json"
    identity = {
        "path": str(adapter_path),
        "exists": adapter_path.exists(),
    }
    if config_path.exists():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            identity["base_model"] = config.get("base_model_name_or_path")
            identity["peft_type"] = config.get("peft_type")
            identity["task_type"] = config.get("task_type")
        except (OSError, json.JSONDecodeError):
            identity["adapter_config"] = "unreadable"
    return identity


def build_model_manifest() -> dict:
    """Describe the exact cascade configuration saved with a completed run."""
    phobert_default = PROJECT_DIR / "outputs" / "phobert_uit_vsfc_finetuned"
    return {
        "pipeline_version": PIPELINE_VERSION,
        "decision_code_fingerprint": _code_fingerprint(),
        "phobert_model": os.getenv("PHOBERT_MODEL", str(phobert_default)),
        "qwen1_7b": {
            "enabled": QWEN_1_7B_ENABLED,
            "base_model": os.getenv("QWEN_LORA_BASE_MODEL", "Qwen/Qwen3-1.7B"),
            "adapter": _adapter_identity(
                "QWEN_LORA_ADAPTER", "outputs/qwen3-1.7b_lora_sentiment"
            ),
        },
        "qwen4b": {
            "enabled": QWEN_REVIEW_ENABLED,
            "backend": QWEN4B_BACKEND,
            "prompt_mode": QWEN4B_PROMPT_MODE,
            "base_model_override": os.getenv("QWEN4B_BASE_MODEL", ""),
            "adapter": _adapter_identity(
                "QWEN4B_QLORA_ADAPTER", "outputs/qwen3-4b_uit_qlora"
            ),
        },
        "rules": {"profile": RULE_PROFILE},
        "language_identification": {
            "enabled": os.getenv("LANGUAGE_ID_ENABLED", "1"),
            "model_path": str(configured_model_path()),
            "minimum_confidence": os.getenv("LANGUAGE_ID_MIN_CONFIDENCE", "0.70"),
        },
    }


# ============================================================
# RESULT STORAGE
# ============================================================

def save_results(rows: list[dict]):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # CSV: UTF-8 BOM để Excel Windows đọc tiếng Việt thuận tiện.
    csv_fields = [
        "index",
        "comment_id",
        "video_id",
        "channel_id",
        "channel_name",
        "source_type",
        "text",
        "phobert_label",
        "phobert_score",
        "send_to_qwen",
        "route_reason",
        "final_sentiment",
        "mixed_sentiment",
        "sarcasm",
        "aspect_sentiments",
        "reason",
        "analysis_source",
        "status",
        "qwen1_7b_label",
        "qwen1_7b_raw_output",
        "qwen17_complexity_score",
        "qwen17_sarcasm_label",
        "qwen17_mixed_label",
        "qwen17_information_request_label",
        "qwen17_rule_reasons",
        "qwen17_sarcasm_evidence",
        "qwen17_mixed_evidence",
        "qwen17_information_request_evidence",
        "qwen4_review_reasons",
        "qwen4b_label",
        "qwen4b_prompt_mode",
        "qwen4b_raw_output",
        "rule_sarcasm_score",
        "rule_sarcasm_label",
        "rule_mixed_score",
        "rule_mixed_label",
        "rule_information_request_score",
        "rule_information_request_label",
        "rule_information_request_override_eligible",
        "rule_information_request_evidence",
        "pre_neu_rule_sentiment",
        "rule_neu_override",
        "rule_neu_override_reason",
        "rule_positive_evidence",
        "rule_negative_evidence",
        "rule_sarcasm_evidence",
        "rule_mixed_evidence",
        "rule_aspects",
        "rule_data_quality_flags",
        "model_agreement",
        "validation_status",
        "evaluation_bucket",
        "manual_review_required",
        "validation_reason",
        "weak_label",
        "weak_label_status",
        "weak_label_source",
        "weak_label_policy_version",
        "weak_label_reason",
        "weak_label_selection_score",
        "weak_label_eligible_for_training",
        "language_label",
        "language_confidence",
        "language_source",
        "language_reason",
    ]

    with open(
        CSV_OUTPUT,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=csv_fields,
            extrasaction="ignore"
        )

        writer.writeheader()
        for row in rows:
            csv_row = row.copy()

            csv_row["aspect_sentiments"] = json.dumps(
                row.get("aspect_sentiments", []),
                ensure_ascii=False
            )
            for field in (
                "rule_positive_evidence", "rule_negative_evidence",
                "rule_sarcasm_evidence", "rule_mixed_evidence",
                "rule_information_request_evidence",
                "rule_aspects", "rule_data_quality_flags",
                "qwen17_rule_reasons", "qwen17_sarcasm_evidence",
                "qwen17_mixed_evidence", "qwen17_information_request_evidence",
                "qwen4_review_reasons",
            ):
                csv_row[field] = json.dumps(row.get(field, []), ensure_ascii=False)

            writer.writerow(csv_row)

    with open(
        JSON_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            rows,
            file,
            ensure_ascii=False,
            indent=2
        )


def save_language_id_audit(rows: list[dict], run_id: str) -> Path:
    """Persist every pre-NLP language decision, including rejected comments."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"language_id_audit_{run_id}.csv"
    fields = [
        "comment_id", "video_id", "channel_id", "source_type", "channel_name", "text",
        "language_label", "language_confidence", "accepted_for_vietnamese_nlp",
        "language_source", "language_reason",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def save_run_report(report: dict):
    """Lưu số lượng, thời gian và throughput của một lần chạy production."""

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RUN_REPORT_OUTPUT, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)


def log_stage_progress(
    stage: str,
    completed: int,
    total: int,
    started: float,
    index: int,
    *,
    every: int = 10,
):
    """Show rate and ETA without slowing a long GPU run with thousands of prints."""
    if completed != 1 and completed != total and completed % every != 0:
        return
    elapsed = time.perf_counter() - started
    rate = completed / elapsed if elapsed > 0 else 0.0
    eta_seconds = (total - completed) / rate if rate > 0 else 0.0
    print(
        f"{stage}: {completed}/{total} | Case {index} | "
        f"{rate:.3f} case/s | ETA: {eta_seconds / 60:.1f} min"
    )


def print_dry_run_preview(rows: list[dict]) -> None:
    """Print a compact, non-persistent audit of a preview batch."""
    print("\n" + "=" * 70)
    print("DRY-RUN REVIEW — NO CSV/JSON/REPORT WAS WRITTEN")
    print("=" * 70)
    final_counts = Counter(str(row.get("final_sentiment") or "UNKNOWN") for row in rows)
    print(f"Final labels: {dict(sorted(final_counts.items()))}")
    print(
        "Rule flags: "
        f"sarcasm={sum(row.get('rule_sarcasm_label') == 'TRUE' for row in rows)}, "
        f"mixed={sum(row.get('rule_mixed_label') == 'TRUE' for row in rows)}, "
        f"NEU-protected={sum(bool(row.get('rule_neu_override')) for row in rows)}"
    )
    weak_eligible = [row for row in rows if row.get("weak_label_eligible_for_training")]
    weak_sources = Counter(str(row.get("weak_label_source") or "NOT_ELIGIBLE") for row in rows)
    print(
        f"Weak-label eligible={len(weak_eligible)} | "
        f"sources={dict(sorted(weak_sources.items()))}"
    )

    if RULE_PROFILE != RULE_PROFILE_BASELINE:
        url_slash_s_fixed = 0
        social_negation_fixed = 0
        changed_rows: list[tuple[dict, object]] = []
        for row in rows:
            qwen_label = (
                row["final_sentiment"]
                if row["analysis_source"].startswith("Qwen3-4B")
                else ""
            )
            baseline = analyse_review_rules(
                row["text"],
                phobert_label=row["phobert_label"],
                phobert_score=row["phobert_score"],
                qwen_label=qwen_label,
                rule_profile=RULE_PROFILE_BASELINE,
            )
            candidate = analyse_review_rules(
                row["text"],
                phobert_label=row["phobert_label"],
                phobert_score=row["phobert_score"],
                qwen_label=qwen_label,
                rule_profile=RULE_PROFILE,
            )
            lowered = row["text"].lower()
            if (
                ("http://" in lowered or "https://" in lowered or "www." in lowered)
                and baseline.sarcasm_label == "TRUE"
                and candidate.sarcasm_label != "TRUE"
            ):
                url_slash_s_fixed += 1
            if (
                baseline.mixed_label != candidate.mixed_label
                and any(token in lowered for token in (" ko ", " kh ", " hok ", " hong ", "không hư hỏng"))
            ):
                social_negation_fixed += 1
            if (
                baseline.sarcasm_label != candidate.sarcasm_label
                or baseline.mixed_label != candidate.mixed_label
                or baseline.information_request_label != candidate.information_request_label
            ):
                changed_rows.append((row, baseline))
        print(
            "Candidate-rule diagnostics: "
            f"URL /s false-positive fixes={url_slash_s_fixed}, "
            f"social-negation rule changes={social_negation_fixed}, "
            f"all rule-profile changes={len(changed_rows)}"
        )

    if not PREVIEW_SHOW_CASES:
        return
    print(f"\nRepresentative cases (up to {PREVIEW_SHOW_CASES}; no result file):")
    priority_rows = sorted(
        rows,
        key=lambda row: (
            not row["analysis_source"].startswith("Qwen3-4B"),
            not row.get("manual_review_required", False),
            row["index"],
        ),
    )
    for row in priority_rows[:PREVIEW_SHOW_CASES]:
        compact_text = " ".join(str(row["text"]).split())
        if len(compact_text) > 170:
            compact_text = compact_text[:167] + "..."
        qwen1 = row.get("qwen1_7b_raw_output") or "-"
        qwen4 = row.get("qwen4b_raw_output") or "-"
        print(
            f"#{row['index']} | final={row['final_sentiment']} | "
            f"PhoBERT={row['phobert_label']}({float(row['phobert_score']):.3f}) | "
            f"Q1.7={qwen1} | Q4={qwen4} | "
            f"sar={row.get('rule_sarcasm_label')} mix={row.get('rule_mixed_label')} "
            f"neu={row.get('rule_information_request_label')} | {compact_text}"
        )


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    pipeline_started = time.perf_counter()
    run_started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    run_id = os.getenv("NLP_RUN_ID", "").strip() or (
        f"sentiment-{datetime.now().strftime('%Y%m%dT%H%M%S')}-"
        f"{uuid.uuid4().hex[:8]}"
    )
    model_manifest = build_model_manifest()
    print(f"Pipeline run id: {run_id}")

    max_comments_env = os.getenv("NLP_MAX_COMMENTS")
    max_comments = int(max_comments_env) if max_comments_env else None
    comment_records = load_comments_from_postgres(
        max_comments=max_comments,
        required_country=REQUIRED_CHANNEL_COUNTRY,
    )
    if REQUIRED_CHANNEL_COUNTRY:
        print(f"Channel-country filter: {REQUIRED_CHANNEL_COUNTRY}")
    if DRY_RUN:
        print(
            "DRY-RUN enabled: results stay in memory; no CSV, JSON or run report "
            "will be written."
        )

    before_language_filter = len(comment_records)
    language_audit_records: list[dict] = []
    accepted_comment_records: list[dict] = []
    try:
        for record in comment_records:
            decision = classify_for_vietnamese_nlp(record["text"])
            enriched_record = {**record, **decision.as_dict()}
            language_audit_records.append(enriched_record)
            if decision.accepted_for_vietnamese_nlp:
                accepted_comment_records.append(enriched_record)
    except LanguageIdentifierUnavailable as error:
        raise RuntimeError(
            "Language identification is enabled but unavailable. "
            "Do not fall back to the old Vietnamese keyword heuristic."
        ) from error

    language_label_counts = Counter(
        str(row["language_label"]) for row in language_audit_records
    )
    language_reason_counts = Counter(
        str(row["language_reason"]) for row in language_audit_records
    )
    language_audit_output = None
    if not DRY_RUN:
        language_audit_output = save_language_id_audit(language_audit_records, run_id)
    comment_records = accepted_comment_records
    print(
        f"fastText language-ID filter: kept {len(comment_records)} / "
        f"{before_language_filter} comments | labels={dict(sorted(language_label_counts.items()))}"
    )

    if not comment_records:
        raise RuntimeError("No Vietnamese comments passed the fastText language-ID gate")

    comment_texts = [record["text"] for record in comment_records]

    print("=" * 70)
    print("VIETNAMESE SENTIMENT ANALYSIS PIPELINE")
    print("=" * 70)

    print(f"Total comments selected: {len(comment_texts)}")

    # --------------------------------------------------------
    # STAGE 1: PHOBERT
    # --------------------------------------------------------

    print("\n[1/3] PhoBERT batch inference...")
    phobert_started = time.perf_counter()

    stage1_results = analyze_first_stage(
        comment_texts
    )

    phobert_elapsed = time.perf_counter() - phobert_started

    candidates = [
        row for row in stage1_results
        if row["send_to_qwen"]
    ]

    print(
        f"PhoBERT completed: {len(stage1_results)} "
        f"| elapsed: {phobert_elapsed:.2f}s"
    )

    print(f"Qwen candidates: {len(candidates)}")

    # Stage 1 is complete. Keeping PhoBERT resident would leave too little
    # headroom for the Qwen models on the project's 4 GB RTX 3050 GPU.
    if candidates and (QWEN_1_7B_ENABLED or QWEN_REVIEW_ENABLED):
        release_phobert_resources()

    # --------------------------------------------------------
    # INITIALIZE RESULTS
    # --------------------------------------------------------

    final_results = {}

    for row in stage1_results:

        source_record = comment_records[row["index"] - 1]

        final_results[row["index"]] = {
            "index": row["index"],
            "comment_id": source_record["comment_id"],
            "video_id": source_record.get("video_id"),
            "channel_id": source_record["channel_id"],
            "channel_name": source_record["channel_name"],
            "source_type": source_record["source_type"],
            "text": row["text"],
            "phobert_label": row["phobert_label"],
            "phobert_score": row["phobert_score"],
            "send_to_qwen": row["send_to_qwen"],
            "route_reason": row["route_reason"],
            "mixed_sentiment": None,
            "aspect_sentiments": [],

            # Mặc định giữ kết quả PhoBERT.
            "final_sentiment": row["phobert_label"],

            # Chưa được Qwen kiểm tra sarcasm.
            "sarcasm": "NOT_CHECKED",

            "reason": "Giữ kết quả PhoBERT.",
            "analysis_source": "PhoBERT",
            "status": "SUCCESS",
            "qwen1_7b_label": "",
            "qwen1_7b_raw_output": "",
            "qwen17_complexity_score": "",
            "qwen17_sarcasm_label": "",
            "qwen17_mixed_label": "",
            "qwen17_information_request_label": "",
            "qwen17_rule_reasons": [],
            "qwen17_sarcasm_evidence": [],
            "qwen17_mixed_evidence": [],
            "qwen17_information_request_evidence": [],
            "qwen4_review_reasons": [],
            "qwen4b_label": "",
            "qwen4b_prompt_mode": "",
            "qwen4b_raw_output": "",
            "pre_neu_rule_sentiment": "",
            "rule_neu_override": False,
            "rule_neu_override_reason": "",
            "weak_label": "",
            "weak_label_status": "NOT_EVALUATED",
            "weak_label_source": "",
            "weak_label_policy_version": "",
            "weak_label_reason": "",
            "weak_label_selection_score": "",
            "weak_label_eligible_for_training": False,
        }

    # --------------------------------------------------------
    # STAGE 2: LOCAL QWEN 1.7B + LORA
    # --------------------------------------------------------

    print("\n[2/4] Qwen3-1.7B + LoRA contextual reasoning...")
    local_started = time.perf_counter()
    review_candidates = []

    if candidates and QWEN_1_7B_ENABLED:
        analyzer = QwenLoRAAnalyzer()
        try:
            for completed, row in enumerate(candidates, start=1):
                index = row["index"]
                try:
                    local_result = analyzer.analyze(
                        row["text"],
                        phobert_label=row["phobert_label"],
                        phobert_score=row["phobert_score"],
                        rule_profile=RULE_PROFILE,
                    )
                    final_results[index].update({
                        "final_sentiment": local_result["sentiment"],
                        "mixed_sentiment": local_result["mixed_sentiment"],
                        "sarcasm": local_result["sarcasm"],
                        "aspect_sentiments": local_result["aspect_sentiments"],
                        "reason": local_result["reason"],
                        "analysis_source": "Qwen3-1.7B+LoRA",
                        "status": "SUCCESS",
                        "qwen1_7b_label": local_result["sentiment"],
                        "qwen1_7b_raw_output": local_result["raw_output"],
                        "qwen17_complexity_score": local_result["qwen17_complexity_score"],
                        "qwen17_sarcasm_label": local_result["qwen17_sarcasm_label"],
                        "qwen17_mixed_label": local_result["qwen17_mixed_label"],
                        "qwen17_information_request_label": local_result[
                            "qwen17_information_request_label"
                        ],
                        "qwen17_rule_reasons": local_result["qwen17_rule_reasons"],
                        "qwen17_sarcasm_evidence": local_result["qwen17_sarcasm_evidence"],
                        "qwen17_mixed_evidence": local_result["qwen17_mixed_evidence"],
                        "qwen17_information_request_evidence": local_result[
                            "qwen17_information_request_evidence"
                        ],
                        "qwen4_review_reasons": local_result["qwen4_review_reasons"],
                    })
                    # Qwen1.7B is only an intermediate signal.  Every case
                    # PhoBERT/rules marked as difficult receives a final Qwen4B
                    # review; Qwen1.7B may never block that path.
                    if QWEN_REVIEW_ENABLED:
                        review_candidates.append((row, local_result))
                except Exception as error:
                    final_results[index].update({
                        "reason": f"Qwen LoRA lỗi, giữ kết quả PhoBERT: {error}",
                        "analysis_source": "PhoBERT",
                        "status": "QWEN_LORA_ERROR",
                    })
                    # A failed small model must never silently block a difficult
                    # comment from the stronger reviewer.
                    if QWEN_REVIEW_ENABLED:
                        review_candidates.append((row, {
                            "sentiment": row["phobert_label"],
                            "mixed_sentiment": False,
                            "sarcasm": False,
                            "qwen17_sarcasm_label": "UNCERTAIN",
                            "qwen17_mixed_label": "UNCERTAIN",
                            "qwen17_information_request_label": "UNCERTAIN",
                            "qwen17_sarcasm_evidence": [],
                            "qwen17_mixed_evidence": [],
                            "qwen17_information_request_evidence": [],
                            "qwen4_review_reasons": ["Qwen3-1.7B inference lỗi; fallback Qwen3-4B"],
                        }))
                log_stage_progress(
                    "Qwen1.7B+LoRA",
                    completed,
                    len(candidates),
                    local_started,
                    index,
                )
        finally:
            # Free the 1.7B model before Ollama loads Qwen4B.
            analyzer.close()
    else:
        if candidates and QWEN_REVIEW_ENABLED:
            # Optional simplified architecture: PhoBERT routes difficult cases
            # straight to the trained Qwen3-4B adapter.
            review_candidates = [
                (row, {
                    "sentiment": row["phobert_label"],
                    "mixed_sentiment": False,
                    "sarcasm": False,
                    "qwen17_sarcasm_label": "UNCERTAIN",
                    "qwen17_mixed_label": "UNCERTAIN",
                    "qwen17_information_request_label": "UNCERTAIN",
                    "qwen17_sarcasm_evidence": [],
                    "qwen17_mixed_evidence": [],
                    "qwen17_information_request_evidence": [],
                    "qwen4_review_reasons": ["Qwen1.7B bị tắt; Qwen3-4B review trực tiếp"],
                })
                for row in candidates
            ]
            print("Qwen3-1.7B disabled; candidates route directly to Qwen3-4B.")
        elif candidates:
            print("Qwen3-1.7B and Qwen3-4B review are disabled; keeping PhoBERT results.")
        else:
            print("No cases require Qwen1.7B.")

    local_elapsed = time.perf_counter() - local_started
    print(f"Qwen1.7B+LoRA elapsed: {local_elapsed:.2f}s")
    print(f"Qwen4B review candidates: {len(review_candidates)}")
    review_candidate_count = len(review_candidates)

    # --------------------------------------------------------
    # STAGE 3: QWEN 4B REVIEW
    # --------------------------------------------------------

    print(f"\n[3/4] Qwen3-4B review ({QWEN4B_BACKEND})...")
    review_started = time.perf_counter()
    review_errors = 0
    qwen4b_analyzer = None
    try:
        if review_candidates and QWEN_REVIEW_ENABLED and QWEN4B_BACKEND == "qlora":
            try:
                qwen4b_analyzer = Qwen4BQLoRAAnalyzer()
            except Exception as error:
                # A 4B model may be unavailable on a low-VRAM machine. Keep
                # earlier results and make the failure visible in the output.
                review_errors = len(review_candidates)
                for row, _ in review_candidates:
                    current = final_results[row["index"]]
                    current["reason"] += f" | Qwen4B QLoRA unavailable: {error}"
                    current["status"] = "QWEN4B_REVIEW_ERROR"
                print(f"Qwen3-4B QLoRA unavailable: {error}")
                review_candidates = []
        elif QWEN4B_BACKEND not in {"qlora", "ollama"}:
            raise ValueError("QWEN4B_BACKEND chỉ nhận qlora hoặc ollama.")

        for completed, (row, local_result) in enumerate(review_candidates, start=1):
            index = row["index"]
            try:
                route_reason = (
                    f"Qwen1.7B+LoRA result: sentiment={local_result['sentiment']}, "
                    f"mixed_sentiment={local_result['mixed_sentiment']}, "
                    f"sarcasm={local_result['sarcasm']}; "
                    f"Qwen4 rule reasons={'; '.join(local_result.get('qwen4_review_reasons', []))}; "
                    f"original route: {row['route_reason']}"
                )
                if QWEN4B_BACKEND == "qlora":
                    if qwen4b_analyzer is None:
                        raise RuntimeError("Qwen3-4B QLoRA chưa được khởi tạo.")
                    review_context = None
                    if QWEN4B_PROMPT_MODE != "label_only":
                        review_context = {
                            # Do not include PhoBERT/Qwen1.7B labels: Qwen4B must
                            # independently decide the final POS/NEG/NEU label.
                            "sarcasm_signal": local_result.get("qwen17_sarcasm_label", "UNCERTAIN"),
                            "mixed_signal": local_result.get("qwen17_mixed_label", "UNCERTAIN"),
                            "information_request_signal": local_result.get(
                                "qwen17_information_request_label", "UNCERTAIN"
                            ),
                            "sarcasm_evidence": local_result.get("qwen17_sarcasm_evidence", []),
                            "mixed_evidence": local_result.get("qwen17_mixed_evidence", []),
                            "information_request_evidence": local_result.get(
                                "qwen17_information_request_evidence", []
                            ),
                        }
                    review_result = qwen4b_analyzer.analyze(
                        row["text"],
                        review_context=review_context,
                        prompt_mode=QWEN4B_PROMPT_MODE,
                    )
                    final_results[index].update({
                        "final_sentiment": review_result["sentiment"],
                        "reason": review_result["reason"],
                        "qwen4b_label": review_result["sentiment"],
                        "qwen4b_raw_output": review_result["raw_output"],
                        "qwen4b_prompt_mode": review_result["prompt_mode"],
                        "analysis_source": "Qwen3-4B-QLoRA-review",
                        "status": "SUCCESS",
                    })
                else:
                    # Compatibility fallback only: Ollama uses the base model,
                    # not the QLoRA adapter just trained in this project.
                    review_result = analyze_with_qwen(
                        text=row["text"],
                        phobert_label=local_result["sentiment"],
                        phobert_score=1.0,
                        route_reason=route_reason,
                    )
                    final_results[index].update({
                        "final_sentiment": review_result["sentiment"],
                        "qwen4b_label": review_result["sentiment"],
                        "mixed_sentiment": review_result["mixed_sentiment"],
                        "sarcasm": review_result["sarcasm"],
                        "aspect_sentiments": review_result["aspect_sentiments"],
                        "reason": review_result["reason"],
                        "analysis_source": "Qwen3-4B-Ollama-review",
                        "status": "SUCCESS",
                    })
            except Exception as error:
                review_errors += 1
                final_results[index]["reason"] += f" | Qwen4B review lỗi: {error}"
                final_results[index]["status"] = "QWEN4B_REVIEW_ERROR"
            log_stage_progress(
                "Qwen4B review",
                completed,
                len(review_candidates),
                review_started,
                index,
            )
    finally:
        if qwen4b_analyzer is not None:
            qwen4b_analyzer.close()

    review_elapsed = time.perf_counter() - review_started
    print(f"Qwen4B review elapsed: {review_elapsed:.2f}s")

    # --------------------------------------------------------
    # STAGE 4: SAVE RESULTS
    # --------------------------------------------------------

    print("\n[4/4] Saving results...")
    save_started = time.perf_counter()

    results = [
        final_results[index]
        for index in sorted(final_results)
    ]

    # Rules run on every output row, not only on rows sent to Qwen. They provide
    # deterministic sarcasm/mixed flags and a small audit queue for deployment.
    for row in results:
        qwen_label = row["final_sentiment"] if row["analysis_source"].startswith("Qwen3-4B") else ""
        rule = analyse_review_rules(
            row["text"],
            phobert_label=row["phobert_label"],
            phobert_score=row["phobert_score"],
            qwen_label=qwen_label,
            rule_profile=RULE_PROFILE,
        )
        row.update({
            "rule_sarcasm_score": rule.sarcasm_score,
            "rule_sarcasm_label": rule.sarcasm_label,
            "rule_mixed_score": rule.mixed_score,
            "rule_mixed_label": rule.mixed_label,
            "rule_information_request_score": rule.information_request_score,
            "rule_information_request_label": rule.information_request_label,
            "rule_information_request_override_eligible": rule.information_request_override_eligible,
            "rule_information_request_evidence": rule.information_request_evidence,
            "rule_positive_evidence": rule.positive_evidence,
            "rule_negative_evidence": rule.negative_evidence,
            "rule_sarcasm_evidence": rule.sarcasm_evidence,
            "rule_mixed_evidence": rule.mixed_evidence,
            "rule_aspects": rule.aspects,
            "rule_data_quality_flags": rule.data_quality_flags,
            "model_agreement": rule.model_agreement,
            "validation_status": rule.validation_status,
            "evaluation_bucket": rule.evaluation_bucket,
            "manual_review_required": rule.manual_review_required,
            "validation_reason": rule.decision_reason,
        })
        if rule.information_request_override_eligible and row["final_sentiment"] != "NEU":
            row["pre_neu_rule_sentiment"] = row["final_sentiment"]
            row["final_sentiment"] = "NEU"
            row["rule_neu_override"] = True
            row["rule_neu_override_reason"] = (
                "NEU_INFORMATION_REQUEST: "
                + "; ".join(rule.information_request_evidence)
            )
            row["reason"] += " | Rule NEU_INFORMATION_REQUEST bảo vệ câu hỏi/xin thông tin thuần túy."
            row["analysis_source"] += "+NEU-information-rule"
        if rule.sarcasm_label == "TRUE":
            row["sarcasm"] = True
        elif row["sarcasm"] == "NOT_CHECKED":
            row["sarcasm"] = False
        if rule.mixed_label == "TRUE":
            row["mixed_sentiment"] = True
        elif row["mixed_sentiment"] is None:
            row["mixed_sentiment"] = False
        # This is intentionally after every final override.  The policy records
        # only an auditable automated candidate; it does not turn an output row
        # into human ground truth or train any model by itself.
        row.update(adjudicate_weak_label(row).to_dict())

    if DRY_RUN:
        print("Preview mode: skipped result serialization.")
    else:
        save_results(results)
    results_save_elapsed = time.perf_counter() - save_started

    # --------------------------------------------------------
    # SUMMARY
    # --------------------------------------------------------

    qwen_success = sum(
        1 for row in results
        if row["analysis_source"].startswith("Qwen3")
    )

    qwen_errors = sum(
        1 for row in results
        if row["status"] in {"QWEN_LORA_ERROR", "QWEN4B_REVIEW_ERROR"}
    )

    # Lưu report riêng để có thể so sánh tốc độ giữa các lần chạy mà không phải
    # đọc lại log terminal. Đây là thống kê vận hành, không phải accuracy vì
    # YouTube comments không có ground truth độc lập.
    final_label_counts = Counter(
        str(row.get("final_sentiment") or "UNKNOWN") for row in results
    )
    analysis_source_counts = Counter(
        str(row.get("analysis_source") or "UNKNOWN") for row in results
    )
    manual_review_count = sum(
        1 for row in results if row["manual_review_required"]
    )
    sarcasm_flag_count = sum(
        1 for row in results if row.get("rule_sarcasm_label") == "TRUE"
    )
    mixed_flag_count = sum(
        1 for row in results if row.get("rule_mixed_label") == "TRUE"
    )
    neu_override_count = sum(
        1 for row in results if row.get("rule_neu_override")
    )
    weak_label_eligible_count = sum(
        1 for row in results if row.get("weak_label_eligible_for_training")
    )
    weak_label_source_counts = Counter(
        str(row.get("weak_label_source") or "NOT_ELIGIBLE") for row in results
    )
    weak_label_status_counts = Counter(
        str(row.get("weak_label_status") or "NOT_EVALUATED") for row in results
    )

    def per_second(count: int, elapsed: float):
        """Return a meaningful throughput only when that stage processed work."""
        return round(count / elapsed, 4) if count > 0 and elapsed > 0 else None

    total_before_report = time.perf_counter() - pipeline_started
    run_report = {
        "schema_version": 1,
        "run_id": run_id,
        "pipeline_version": PIPELINE_VERSION,
        "model_manifest": model_manifest,
        "run_started_at": run_started_at,
        "configuration": {
            "max_comments": max_comments,
            "required_channel_country": REQUIRED_CHANNEL_COUNTRY,
            "rule_profile": RULE_PROFILE,
            "dry_run": DRY_RUN,
            "qwen_1_7b_enabled": QWEN_1_7B_ENABLED,
            "qwen_review_enabled": QWEN_REVIEW_ENABLED,
            "qwen4b_backend": QWEN4B_BACKEND,
            "qwen4b_prompt_mode": QWEN4B_PROMPT_MODE,
            "persist_results_to_postgres": PERSIST_RESULTS_TO_POSTGRES,
        },
        "counts": {
            "comments_loaded_from_database": before_language_filter,
            "language_id_accepted": len(comment_records),
            "language_id_rejected": before_language_filter - len(comment_records),
            "language_id_labels": dict(sorted(language_label_counts.items())),
            "language_id_reasons": dict(sorted(language_reason_counts.items())),
            "vietnamese_comments_processed": len(results),
            "qwen_candidates": len(candidates),
            "qwen1_7b_lora_success": sum(
                1 for row in results if row["qwen1_7b_raw_output"]
            ),
            "qwen4b_review_attempted": review_candidate_count,
            "qwen4b_review_success": max(0, review_candidate_count - review_errors),
            "qwen_errors": qwen_errors,
            "manual_review_required": manual_review_count,
            "rule_sarcasm_flag": sarcasm_flag_count,
            "rule_mixed_sentiment_flag": mixed_flag_count,
            "neu_information_request_override": neu_override_count,
            "weak_label_eligible": weak_label_eligible_count,
            "weak_label_source": dict(sorted(weak_label_source_counts.items())),
            "weak_label_status": dict(sorted(weak_label_status_counts.items())),
            "final_sentiment": dict(sorted(final_label_counts.items())),
            "analysis_source": dict(sorted(analysis_source_counts.items())),
        },
        "timing_seconds": {
            "phobert": round(phobert_elapsed, 3),
            "qwen1_7b_lora": round(local_elapsed, 3),
            "qwen4b_review": round(review_elapsed, 3),
            "results_serialization": round(results_save_elapsed, 3),
            "total_before_run_report": round(total_before_report, 3),
        },
        "throughput_per_second": {
            "phobert_comments": per_second(len(stage1_results), phobert_elapsed),
            "qwen1_7b_results": per_second(
                sum(1 for row in results if row["qwen1_7b_raw_output"]),
                local_elapsed,
            ),
            "qwen4b_reviews": per_second(
                max(0, review_candidate_count - review_errors),
                review_elapsed,
            ),
            "end_to_end_comments": per_second(len(results), total_before_report),
        },
        "outputs": (
            {
                "csv": str(CSV_OUTPUT),
                "json": str(JSON_OUTPUT),
                "language_id_audit": str(language_audit_output),
            }
            if not DRY_RUN
            else {"note": "dry-run: no output artifacts written"}
        ),
    }
    persistence_started = time.perf_counter()
    if DRY_RUN:
        run_report["persistence"] = {"status": "SKIPPED_DRY_RUN"}
    elif not PERSIST_RESULTS_TO_POSTGRES:
        run_report["persistence"] = {"status": "DISABLED_BY_CONFIGURATION"}
    else:
        # Mark the metadata optimistically inside the same transaction.  If
        # persistence fails the transaction is rolled back and the local run
        # report is overwritten below with the failure state.
        run_report["persistence"] = {
            "status": "COMPLETED",
            "result_rows": len(results),
        }
        persistence_finished_at = datetime.now().astimezone().isoformat(
            timespec="seconds"
        )
        try:
            persisted_count = persist_sentiment_analysis_run(
                run_id=run_id,
                pipeline_version=PIPELINE_VERSION,
                started_at=run_started_at,
                finished_at=persistence_finished_at,
                configuration=run_report["configuration"],
                model_manifest=model_manifest,
                run_report=run_report,
                rows=results,
            )
            run_report["persistence"]["result_rows"] = persisted_count
        except Exception as exc:
            run_report["persistence"] = {
                "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}",
            }
            run_report["timing_seconds"]["postgres_persistence"] = round(
                time.perf_counter() - persistence_started, 3
            )
            run_report["run_finished_at"] = datetime.now().astimezone().isoformat(
                timespec="seconds"
            )
            if not DRY_RUN:
                save_run_report(run_report)
            raise

    persistence_elapsed = time.perf_counter() - persistence_started
    total_elapsed = time.perf_counter() - pipeline_started
    run_report["run_finished_at"] = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )
    run_report["timing_seconds"]["postgres_persistence"] = round(
        persistence_elapsed, 3
    )
    run_report["timing_seconds"]["total"] = round(total_elapsed, 3)
    run_report["throughput_per_second"]["end_to_end_comments"] = per_second(
        len(results), total_elapsed
    )
    if not DRY_RUN:
        report_save_started = time.perf_counter()
        save_run_report(run_report)
        run_report["timing_seconds"]["run_report_write"] = round(
            time.perf_counter() - report_save_started, 3
        )
        save_run_report(run_report)

    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)

    print(f"Total comments       : {len(results)}")
    print(f"PhoBERT only         : {len(results) - len(candidates)}")
    print(f"Qwen candidates      : {len(candidates)}")
    print(f"Qwen1.7B+LoRA success: {sum(1 for row in results if row['qwen1_7b_raw_output'])}")
    print(f"Qwen4B reviews       : {max(0, review_candidate_count - review_errors)}")
    print(f"Qwen success         : {qwen_success}")
    print(f"Qwen errors          : {qwen_errors}")
    print(f"Rule manual audit     : {manual_review_count}")
    print(f"Weak-label eligible   : {weak_label_eligible_count}")

    if DRY_RUN:
        print_dry_run_preview(results)
        print("\nNo CSV/JSON/run report was written for this dry run.")
    else:
        print(f"\nCSV output : {CSV_OUTPUT}")
        print(f"JSON output: {JSON_OUTPUT}")
        print(f"Run report : {RUN_REPORT_OUTPUT}")
    print(f"Save elapsed: {results_save_elapsed:.2f}s")
    print(f"Total elapsed: {total_elapsed:.2f}s ({total_elapsed / 60:.2f} min)")

    print("\nPipeline completed.")


if __name__ == "__main__":
    main()
