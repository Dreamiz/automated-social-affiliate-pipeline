"""Audit VN channels that have never reached metadata ingestion.

This entry point is intentionally separate from the normal product metadata
run.  It determines whether dashboard-hidden channels are genuinely empty or
simply had not reached their turn before quota stopped; it never displaces
the Video/Short channels already eligible for the dashboard and comments.
"""

from __future__ import annotations

import os

from main import pipeline_run


if __name__ == "__main__":
    os.environ["METADATA_CRAWL_SCOPE"] = "unverified"
    pipeline_run()
