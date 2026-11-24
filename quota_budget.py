"""Shared, persistent YouTube Data API quota budget for ingestion stages.

The YouTube API does not expose a reliable real-time remaining-quota endpoint.
This module therefore records *reserved* request units before each API call in
PostgreSQL.  Metadata and comment workers can run in different processes (or
Airflow tasks) without one of them silently consuming the whole daily budget.

The product path deliberately reserves the default daily budget 50/50:

* ``metadata``: Video/Short metadata for channels whose ``snippet.country`` is
  ``VN``;
* ``comments``: comments belonging to those channels.

Channel discovery remains manual and requires its own explicit allowance.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import psycopg2

from db_handler import get_connection_pool_settings


DEFAULT_DAILY_UNITS = 10_000
DEFAULT_METADATA_SHARE = 0.50
DEFAULT_COMMENTS_SHARE = 0.50
DEFAULT_TIMEZONE = "Asia/Ho_Chi_Minh"
KNOWN_STAGES = {"metadata", "comments", "discovery"}

_thread_local = threading.local()
_initialization_lock = threading.Lock()
_ledger_initialized = False


class QuotaBudgetExhausted(RuntimeError):
    """Raised before an API call that would exceed its reserved stage budget."""


@dataclass(frozen=True)
class QuotaSnapshot:
    """One stage's reserved units for the current local quota day."""

    stage: str
    quota_date: str
    used_units: int
    limit_units: int | None

    @property
    def remaining_units(self) -> int | None:
        if self.limit_units is None:
            return None
        return max(0, self.limit_units - self.used_units)


def _env_int(name: str, default: int, *, minimum: int = 0) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from error
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _env_share(name: str, default: float) -> float:
    raw = os.getenv(name, str(default)).strip()
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a decimal share, got {raw!r}") from error
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1, got {value}")
    return value


def tracking_enabled() -> bool:
    """Return whether persistent reservation is enabled for this process."""
    return os.getenv("YOUTUBE_QUOTA_TRACKING", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def current_stage() -> str:
    stage = os.getenv("YOUTUBE_QUOTA_STAGE", "metadata").strip().lower()
    if stage not in KNOWN_STAGES:
        raise ValueError(
            "YOUTUBE_QUOTA_STAGE must be one of "
            f"{', '.join(sorted(KNOWN_STAGES))}; got {stage!r}"
        )
    return stage


def current_quota_date() -> str:
    timezone_name = os.getenv("YOUTUBE_QUOTA_TIMEZONE", DEFAULT_TIMEZONE).strip()
    return datetime.now(ZoneInfo(timezone_name)).date().isoformat()


def daily_budget_units() -> int:
    return _env_int("YOUTUBE_DAILY_QUOTA_UNITS", DEFAULT_DAILY_UNITS, minimum=1)


def stage_limit_units(stage: str | None = None) -> int:
    """Return the hard daily budget assigned to one API stage.

    Discovery is intentionally disabled by default.  It is manually enabled
    via ``YOUTUBE_DISCOVERY_QUOTA_UNITS`` and does not participate in the
    regular metadata/comment 50/50 product budget.
    """
    resolved_stage = (stage or current_stage()).strip().lower()
    if resolved_stage == "metadata":
        return int(daily_budget_units() * _env_share(
            "YOUTUBE_METADATA_QUOTA_SHARE", DEFAULT_METADATA_SHARE
        ))
    if resolved_stage == "comments":
        return int(daily_budget_units() * _env_share(
            "YOUTUBE_COMMENTS_QUOTA_SHARE", DEFAULT_COMMENTS_SHARE
        ))
    if resolved_stage == "discovery":
        return _env_int("YOUTUBE_DISCOVERY_QUOTA_UNITS", 0, minimum=0)
    raise ValueError(f"Unsupported quota stage: {resolved_stage!r}")


def validate_product_budget() -> None:
    """Fail early if the two normal product shares oversubscribe the budget."""
    metadata = _env_share("YOUTUBE_METADATA_QUOTA_SHARE", DEFAULT_METADATA_SHARE)
    comments = _env_share("YOUTUBE_COMMENTS_QUOTA_SHARE", DEFAULT_COMMENTS_SHARE)
    if metadata + comments > 1:
        raise ValueError(
            "YOUTUBE_METADATA_QUOTA_SHARE + YOUTUBE_COMMENTS_QUOTA_SHARE "
            "must not exceed 1.0"
        )


def _connection():
    connection = getattr(_thread_local, "connection", None)
    if connection is None or connection.closed:
        connection = psycopg2.connect(**get_connection_pool_settings())
        _thread_local.connection = connection
    return connection


def close_quota_connection() -> None:
    """Close the current thread's quota connection when a worker exits."""
    connection = getattr(_thread_local, "connection", None)
    if connection is not None and not connection.closed:
        connection.close()
    _thread_local.connection = None


def ensure_quota_ledger() -> None:
    """Create the additive, durable ledger once per process."""
    global _ledger_initialized
    if not tracking_enabled() or _ledger_initialized:
        return

    with _initialization_lock:
        if _ledger_initialized:
            return
        connection = _connection()
        try:
            with connection.cursor() as cursor:
                cursor.execute(
                    """
                    CREATE TABLE IF NOT EXISTS youtube_api_quota_usage (
                        quota_date DATE NOT NULL,
                        stage TEXT NOT NULL CHECK (
                            stage IN ('metadata', 'comments', 'discovery')
                        ),
                        used_units INTEGER NOT NULL DEFAULT 0 CHECK (used_units >= 0),
                        updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        PRIMARY KEY (quota_date, stage)
                    );
                    """
                )
            connection.commit()
            _ledger_initialized = True
        except Exception:
            connection.rollback()
            raise


def quota_snapshot(stage: str | None = None) -> QuotaSnapshot:
    """Read the durable reservation state for the current Ho Chi Minh day."""
    resolved_stage = (stage or current_stage()).strip().lower()
    limit = stage_limit_units(resolved_stage)
    date_value = current_quota_date()
    if not tracking_enabled():
        return QuotaSnapshot(resolved_stage, date_value, 0, None)

    ensure_quota_ledger()
    connection = _connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT used_units
                FROM youtube_api_quota_usage
                WHERE quota_date = %s AND stage = %s
                """,
                (date_value, resolved_stage),
            )
            row = cursor.fetchone()
        return QuotaSnapshot(resolved_stage, date_value, int(row[0]) if row else 0, limit)
    except Exception:
        connection.rollback()
        raise


def reserve_quota_units(units: int = 1, *, stage: str | None = None) -> QuotaSnapshot:
    """Atomically reserve YouTube request units before executing an API call."""
    if units <= 0:
        raise ValueError("units must be positive")

    resolved_stage = (stage or current_stage()).strip().lower()
    limit = stage_limit_units(resolved_stage)
    date_value = current_quota_date()
    if not tracking_enabled():
        return QuotaSnapshot(resolved_stage, date_value, 0, None)
    if limit <= 0:
        raise QuotaBudgetExhausted(
            f"Quota stage '{resolved_stage}' is disabled (limit: {limit} units)."
        )

    ensure_quota_ledger()
    connection = _connection()
    try:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO youtube_api_quota_usage (quota_date, stage, used_units)
                VALUES (%s, %s, 0)
                ON CONFLICT (quota_date, stage) DO NOTHING
                """,
                (date_value, resolved_stage),
            )
            cursor.execute(
                """
                SELECT used_units
                FROM youtube_api_quota_usage
                WHERE quota_date = %s AND stage = %s
                FOR UPDATE
                """,
                (date_value, resolved_stage),
            )
            used_units = int(cursor.fetchone()[0])
            if used_units + units > limit:
                connection.rollback()
                raise QuotaBudgetExhausted(
                    f"Quota budget reached for {resolved_stage}: "
                    f"{used_units}/{limit} units on {date_value}."
                )
            next_used_units = used_units + units
            cursor.execute(
                """
                UPDATE youtube_api_quota_usage
                SET used_units = %s, updated_at = CURRENT_TIMESTAMP
                WHERE quota_date = %s AND stage = %s
                """,
                (next_used_units, date_value, resolved_stage),
            )
        connection.commit()
        return QuotaSnapshot(resolved_stage, date_value, next_used_units, limit)
    except QuotaBudgetExhausted:
        raise
    except Exception:
        connection.rollback()
        raise


def format_quota_snapshot(snapshot: QuotaSnapshot) -> str:
    if snapshot.limit_units is None:
        return f"Quota tracking disabled | stage={snapshot.stage}"
    return (
        f"Quota {snapshot.stage}: {snapshot.used_units}/{snapshot.limit_units} units "
        f"(remaining {snapshot.remaining_units}, date {snapshot.quota_date})"
    )


if __name__ == "__main__":
    validate_product_budget()
    stage = current_stage()
    print(format_quota_snapshot(quota_snapshot(stage)))
