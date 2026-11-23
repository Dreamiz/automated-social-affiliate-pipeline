"""Entry point rõ nghĩa: crawl metadata Video/Short từ các kênh đã được chọn sẵn.

Không discovery kênh ở đây; discovery là luồng quota-aware chạy độc lập.
"""

from main import pipeline_run


if __name__ == "__main__":
    pipeline_run()
