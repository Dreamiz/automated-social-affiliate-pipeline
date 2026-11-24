"""Manual quota-aware channel discovery.

This DAG is intentionally unscheduled and is not upstream of the product DAG.
Operators trigger it only when they decide to spend YouTube search quota on
finding additional channels.
"""

from __future__ import annotations

from datetime import timedelta

import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator
from alerting import notify_on_final_failure


with DAG(
    dag_id="channel_discovery_manual",
    description="Manual YouTube channel discovery; deliberately excluded from the product pipeline.",
    start_date=pendulum.datetime(2026, 11, 23, tz="Asia/Ho_Chi_Minh"),
    schedule=None,
    catchup=False,
    default_args={
        "retries": 0,
        "execution_timeout": timedelta(hours=2),
        "on_failure_callback": notify_on_final_failure,
    },
    tags=["youtube", "channel-discovery", "manual", "quota-aware"],
) as dag:
    discover_channels = BashOperator(
        task_id="discover_channels_when_explicitly_triggered",
        bash_command="cd /opt/project && python channel_discovery.py",
        env={"YOUTUBE_QUOTA_STAGE": "discovery"},
        append_env=True,
    )
