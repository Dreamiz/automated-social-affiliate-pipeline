"""Legacy entry point cho metadata ingestion của các kênh đã lưu.

Discovery kênh chạy riêng qua ``channel_discovery.py`` để không tiêu quota trong
luồng product pipeline.
"""

from master_run import *  # noqa: F401,F403


if __name__ == "__main__":
    from master_run import run_pipeline

    run_pipeline()
