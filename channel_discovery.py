"""Entry point rõ nghĩa cho việc tìm và lưu channel từ YouTube API."""

from discover_channels import *  # noqa: F401,F403


if __name__ == "__main__":
    from discover_channels import fetch_and_save_discovered_channels

    fetch_and_save_discovered_channels()
