"""Small, environment-driven failure notification helper for project DAGs."""

from __future__ import annotations

import html
import logging
import os
from typing import Any


LOGGER = logging.getLogger(__name__)


def _recipients() -> list[str]:
    raw = os.getenv("ALERT_EMAIL", "").strip()
    return [address.strip() for address in raw.split(",") if address.strip()]


def notify_on_final_failure(context: dict[str, Any]) -> None:
    """Email the owner only after Airflow has exhausted configured retries.

    SMTP values come exclusively from environment variables (normally a Gmail
    App Password), never a DAG file or source-controlled configuration.
    """
    recipients = _recipients()
    if not recipients:
        LOGGER.warning("Airflow task failed but ALERT_EMAIL is not configured.")
        return

    task_instance = context.get("task_instance")
    try_number = int(getattr(task_instance, "try_number", 1) or 1)
    max_tries = int(getattr(task_instance, "max_tries", 0) or 0)
    if try_number <= max_tries:
        LOGGER.info(
            "Task %s failed on try %s/%s; waiting for retry before email.",
            getattr(task_instance, "task_id", "unknown"),
            try_number,
            max_tries + 1,
        )
        return

    dag_id = getattr(getattr(task_instance, "dag", None), "dag_id", "unknown_dag")
    task_id = getattr(task_instance, "task_id", "unknown_task")
    run_id = getattr(task_instance, "run_id", "unknown_run")
    log_url = getattr(task_instance, "log_url", "")
    exception = context.get("exception")
    subject = f"[Airflow failed] {dag_id}.{task_id}"
    body = (
        "<h3>Automated Social Affiliate Pipeline failed</h3>"
        f"<p><b>DAG:</b> {html.escape(str(dag_id))}<br>"
        f"<b>Task:</b> {html.escape(str(task_id))}<br>"
        f"<b>Run:</b> {html.escape(str(run_id))}</p>"
        f"<p><b>Error:</b> {html.escape(str(exception or 'See Airflow logs.'))}</p>"
        + (
            f'<p><a href="{html.escape(str(log_url), quote=True)}">Open task log</a></p>'
            if log_url
            else ""
        )
    )

    try:
        from airflow.utils.email import send_email

        send_email(to=recipients, subject=subject, html_content=body)
        LOGGER.info("Sent final-failure alert for %s.%s to %s", dag_id, task_id, recipients)
    except Exception:
        # An email error must not hide the original task failure in Airflow.
        LOGGER.exception("Could not send Airflow failure email for %s.%s", dag_id, task_id)
