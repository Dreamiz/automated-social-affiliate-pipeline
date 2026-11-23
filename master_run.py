"""Legacy metadata-only runner.

Channel discovery is deliberately *not* chained here: discovery spends YouTube
search quota and must be scheduled/reviewed independently.  The product path
starts from channels already stored in ``youtube_channels``.
"""

from __future__ import annotations

import subprocess
import sys


def run_pipeline() -> None:
    print("🚀 [METADATA]: cào Video & Shorts từ các kênh đã được theo dõi.")
    print("ℹ️ Channel discovery chạy riêng qua channel_discovery.py.")
    subprocess.run([sys.executable, "video_short_ingestion.py"], check=True)
    print("✅ [METADATA HOÀN TẤT]: Video/Shorts đã được lưu vào database.")

if __name__ == "__main__":
    run_pipeline()
    print("🎉 TỔNG KẾT: metadata ingestion đã hoàn tất.")
