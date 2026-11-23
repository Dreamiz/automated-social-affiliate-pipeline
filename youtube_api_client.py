"""Tên module theo chức năng: client cho YouTube Data API v3.

Giữ toàn bộ implementation cũ trong ``api_youtube.py`` để không thay đổi logic.
"""

from api_youtube import *  # noqa: F401,F403


if __name__ == "__main__":
    import runpy

    runpy.run_module("api_youtube", run_name="__main__")
