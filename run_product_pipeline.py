"""Run the product data path without consuming discovery quota.

The sequence is deliberately fixed:

    stored VN channels -> Video/Short metadata -> comments -> NLP cascade
    -> optional AccessTrade catalog sync -> purchase intent -> Content RAG retrieval
    -> affiliate recommendations

``channel_discovery.py`` is intentionally absent.  Run it manually or through
the separate Airflow DAG when the channel ledger needs to be expanded.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
OUTPUT_PATH = PROJECT_DIR / "outputs" / "product_pipeline_run.json"
STAGE_ORDER = ("metadata", "comments", "nlp", "catalog", "intent")

# The pipeline is often started by Windows Task Scheduler or a redirected
# PowerShell session that defaults to cp1252.  Operational Vietnamese output
# must not make an otherwise harmless --dry-run fail.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass


def _command_for(stage: str) -> list[str]:
    if stage == "metadata":
        return [sys.executable, "video_short_ingestion.py"]
    if stage == "comments":
        return [sys.executable, "run_comments_by_channel.py"]
    if stage == "nlp":
        return [sys.executable, "run_test_pipeline.py"]
    if stage == "catalog":
        command = [sys.executable, "manage.py", "sync_accesstrade_catalog"]
        for option, environment_name in (
            ("--merchant", "ACCESSTRADE_MERCHANT"),
            ("--date-from", "ACCESSTRADE_DATE_FROM"),
            ("--date-to", "ACCESSTRADE_DATE_TO"),
            ("--update-from", "ACCESSTRADE_UPDATE_FROM"),
            ("--update-to", "ACCESSTRADE_UPDATE_TO"),
        ):
            value = os.getenv(environment_name, "").strip()
            if value:
                command.extend((option, value))
        return command
    if stage == "intent":
        return [sys.executable, "manage.py", "process_purchase_intent"]
    raise ValueError(f"Unknown stage: {stage}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Chạy luồng Video/Short -> comment -> NLP -> intent/RAG/affiliate."
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGE_ORDER,
        default=list(STAGE_ORDER),
        help="Các stage cần chạy, theo đúng thứ tự product pipeline.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Chỉ in các lệnh; không cào dữ liệu, không chạy model.",
    )
    parser.add_argument(
        "--sync-accesstrade-catalog",
        action="store_true",
        help="Chạy AccessTrade catalog sync trước intent/RAG; cần ACCESSTRADE_ACCESS_KEY.",
    )
    return parser.parse_args()


def _env_enabled(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}


def main() -> None:
    args = _parse_args()
    selected = [stage for stage in STAGE_ORDER if stage in args.stages]
    if not (args.sync_accesstrade_catalog or _env_enabled("ACCESSTRADE_CATALOG_SYNC_ENABLED")):
        selected = [stage for stage in selected if stage != "catalog"]
    environment = os.environ.copy()
    # Both metadata and comments operate on the VN channel ledger by default.
    environment.setdefault("METADATA_CHANNEL_COUNTRY", environment.get("CHANNEL_COUNTRY", "VN"))
    environment.setdefault("CHANNEL_COUNTRY", "VN")
    # Ensure the NLP stage reads only the same country-scoped comments unless
    # the operator deliberately overrides it.
    environment.setdefault(
        "NLP_REQUIRED_CHANNEL_COUNTRY", environment.get("CHANNEL_COUNTRY", "VN")
    )
    started = time.perf_counter()
    run = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "stages": [],
        "channel_discovery_included": False,
        "country_scope": environment["CHANNEL_COUNTRY"],
        "accesstrade_catalog_sync_included": "catalog" in selected,
        "status": "RUNNING",
    }
    print("=" * 68)
    print("PRODUCT PIPELINE — discovery kênh bị tách riêng, không chạy tại đây.")
    print(f"Country scope: {environment['CHANNEL_COUNTRY']}")
    print("=" * 68)

    try:
        for position, stage in enumerate(selected, start=1):
            command = _command_for(stage)
            stage_started = time.perf_counter()
            print(f"\n[{position}/{len(selected)}] {stage.upper()}: {' '.join(command)}")
            if not args.dry_run:
                stage_environment = environment.copy()
                # Reserve one durable half-budget for metadata and the other
                # for comments even though both are child processes.
                if stage in {"metadata", "comments"}:
                    stage_environment["YOUTUBE_QUOTA_STAGE"] = stage
                subprocess.run(command, cwd=PROJECT_DIR, env=stage_environment, check=True)
            run["stages"].append({
                "name": stage,
                "command": command,
                "elapsed_seconds": round(time.perf_counter() - stage_started, 2),
                "status": "DRY_RUN" if args.dry_run else "COMPLETED",
            })
        run["status"] = "DRY_RUN" if args.dry_run else "COMPLETED"
    except subprocess.CalledProcessError as error:
        run["status"] = "FAILED"
        run["failed_stage"] = stage
        run["exit_code"] = error.returncode
        raise
    finally:
        run["finished_at"] = datetime.now(timezone.utc).isoformat()
        run["elapsed_seconds"] = round(time.perf_counter() - started, 2)
        OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUTPUT_PATH.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nRun status: {run['status']} | report: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
