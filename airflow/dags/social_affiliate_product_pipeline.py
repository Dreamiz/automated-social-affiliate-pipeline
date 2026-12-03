"""Operational data path: optional discovery -> metadata -> comments -> NLP -> catalog -> intent.

Discovery is deliberately disabled unless ``CHANNEL_DISCOVERY_ENABLED=1`` and
its own quota allowance is configured.  This keeps scheduled runs safe while
allowing an end-to-end DAG when operators opt in.
NLP models require a GPU worker. Set ``NLP_PIPELINE_COMMAND`` to an approved
remote/GPU-worker command; the lightweight Airflow container never pretends to
run Qwen on CPU.
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator
from alerting import notify_on_final_failure


PROJECT_ROOT = "/opt/project"
COMMON_ENV = {
    "PROJECT_ROOT": PROJECT_ROOT,
}
DISCOVERY_ENV = {**COMMON_ENV, "YOUTUBE_QUOTA_STAGE": "discovery"}
METADATA_ENV = {**COMMON_ENV, "YOUTUBE_QUOTA_STAGE": "metadata"}
COMMENTS_ENV = {**COMMON_ENV, "YOUTUBE_QUOTA_STAGE": "comments"}

with DAG(
    dag_id="social_affiliate_product_pipeline",
    description="Video/Short -> comments -> GPU NLP -> purchase intent -> affiliate.",
    start_date=pendulum.datetime(2026, 11, 23, tz="Asia/Ho_Chi_Minh"),
    # One quota-aware production run per day at 15:00 Vietnam time.  Airflow
    # prevents overlapping runs; catchup=False avoids replaying missed days.
    schedule="0 15 * * *",
    catchup=False,
    max_active_runs=1,
    default_args={
        "retries": 5,
        "retry_delay": timedelta(minutes=10),
        "on_failure_callback": notify_on_final_failure,
    },
    tags=["youtube", "nlp", "affiliate", "quota-aware"],
) as dag:
    discover_vn_channels = BashOperator(
        task_id="discover_vn_channels_when_enabled",
        bash_command=(
            'if [ "${CHANNEL_DISCOVERY_ENABLED:-0}" != "1" ]; then '
            'echo "Channel discovery disabled; skipping."; exit 0; fi; '
            'test "${YOUTUBE_DISCOVERY_QUOTA_UNITS:-0}" -gt 0 || '
            '{ echo "YOUTUBE_DISCOVERY_QUOTA_UNITS must be positive when discovery is enabled."; exit 2; }; '
            f"cd {PROJECT_ROOT} && python discover_channels.py"
        ),
        env=DISCOVERY_ENV,
        append_env=True,
    )

    ingest_metadata = BashOperator(
        task_id="ingest_videos_and_shorts",
        bash_command=f"cd {PROJECT_ROOT} && python video_short_ingestion.py",
        env=METADATA_ENV,
        append_env=True,
    )

    ingest_comments = BashOperator(
        task_id="ingest_comments_from_vn_channels",
        bash_command=f"cd {PROJECT_ROOT} && python run_comments_by_channel.py",
        env=COMMENTS_ENV,
        append_env=True,
    )

    run_gpu_nlp = BashOperator(
        task_id="run_gpu_nlp_cascade",
        bash_command=(
            'test -n "$NLP_PIPELINE_COMMAND" || '
            '{ echo "NLP_PIPELINE_COMMAND is required: configure a GPU worker command/webhook."; exit 2; }; '
            f"cd {PROJECT_ROOT} && eval \"$NLP_PIPELINE_COMMAND\""
        ),
        env=COMMON_ENV,
        append_env=True,
        execution_timeout=timedelta(hours=12),
    )

    sync_accesstrade_catalog = BashOperator(
        task_id="sync_accesstrade_catalog",
        bash_command=(
            'if [ "${ACCESSTRADE_CATALOG_SYNC_ENABLED:-0}" != "1" ]; then '
            'echo "AccessTrade catalog sync disabled; using current verified catalog."; exit 0; fi; '
            f"cd {PROJECT_ROOT} && python manage.py sync_accesstrade_daily "
            '--target "${ACCESSTRADE_DAILY_TARGET:-500}" '
            '--page-size "${ACCESSTRADE_DAILY_PAGE_SIZE:-50}" '
            '--domains "${ACCESSTRADE_DAILY_DOMAINS:-lazada.vn,shopee.vn,tiki.vn,cellphones.com.vn,thegioididong.com,concung.com}"'
        ),
        env=COMMON_ENV,
        append_env=True,
    )

    build_intent_and_recommendations = BashOperator(
        task_id="build_purchase_intent_and_affiliate_recommendations",
        bash_command=f"cd {PROJECT_ROOT} && python manage.py process_purchase_intent",
        env=COMMON_ENV,
        append_env=True,
    )

    discover_vn_channels >> ingest_metadata >> ingest_comments >> run_gpu_nlp >> sync_accesstrade_catalog >> build_intent_and_recommendations
