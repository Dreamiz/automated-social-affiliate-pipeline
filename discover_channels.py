import os
import time
from api_youtube import (
    build_youtube_client,
    rate_limited_request,
    search_channels,
    classify_category,
    SEARCH_KEYWORDS,
    API_KEYS
)
from db_handler import save_to_postgres, open_db_connection, close_db_connection
from quota_budget import QuotaBudgetExhausted, format_quota_snapshot, quota_snapshot

def fetch_and_save_discovered_channels():
    started = time.perf_counter()
    # Discovery is intentionally a manual, separately budgeted operation.
    # Its allowance defaults to zero until the owner explicitly assigns one.
    os.environ["YOUTUBE_QUOTA_STAGE"] = "discovery"
    print("🚀 KHỞI ĐỘNG HỆ THỐNG ĐI SĂN KÊNH MỚI...")
    print(format_quota_snapshot(quota_snapshot("discovery")))
    target_country = os.getenv("CHANNEL_COUNTRY", "VN").strip().upper()
    print(f"🌍 Chỉ lưu kênh có snippet.country = {target_country}.")

    keys = [k for k in API_KEYS if k]
    if not keys:
        raise RuntimeError("❌ Không tìm thấy API Key nào trong file .env!")

    key_index = 0
    keys_exhausted = 0  # 🌟 Biến đếm số lượng key đã chết
    yt_client = build_youtube_client(keys[key_index])

    open_db_connection()
    print(f"🔑 Đang sử dụng bộ từ khóa gồm {len(SEARCH_KEYWORDS)} từ để quét...")

    pending_keywords = list(SEARCH_KEYWORDS)

    while pending_keywords:
        if keys_exhausted >= len(keys):
            print("🚨 TOÀN BỘ API KEYS ĐÃ CẠN QUOTA. HỆ THỐNG DỪNG HOẠT ĐỘNG HÔM NAY!")
            break

        keyword = pending_keywords.pop(0)
        print(f"🔍 Đang tìm kiếm với từ khóa: '{keyword}'...")
        try:
            found_ids = list(search_channels(yt_client, keyword, max_results=50))

            if not found_ids:
                continue

            batch_channels_data = []
            skipped_non_target_country = 0

            resp = rate_limited_request(
                yt_client.channels().list(part="snippet,statistics", id=",".join(found_ids))
            )

            for item in resp.get("items", []):
                cid = item.get("id")
                snippet = item.get("snippet", {})
                stats = item.get("statistics", {})

                # Discovery must not pollute the channel ledger with channels
                # outside the requested country.  Search results themselves
                # do not guarantee snippet.country, so filter after channels.list.
                country = str(snippet.get("country") or "").strip().upper()
                if country != target_country:
                    skipped_non_target_country += 1
                    continue

                video_count = int(stats.get("videoCount", 0) or 0)
                if video_count == 0:
                    continue

                v_category = classify_category(
                    snippet.get("title", ""),
                    snippet.get("description", "")
                )

                channel_data = {
                    "channel_id": cid,
                    "name": snippet.get("title"),
                    "description": snippet.get("description"),
                    "thumbnails": snippet.get("thumbnails"),
                    "country": country,
                    "category": v_category,
                    "subscribers": int(stats.get("subscriberCount", 0) or 0),
                    "views": int(stats.get("viewCount", 0) or 0),
                    "videos": video_count,
                    "crawl_status": "NONE"
                }
                batch_channels_data.append(channel_data)

            if batch_channels_data:
                save_to_postgres(batch_channels_data)
                print(
                    f"  ✅ Đã lưu {len(batch_channels_data)} kênh {target_country} "
                    f"từ keyword '{keyword}' "
                    f"(bỏ qua ngoài {target_country}: {skipped_non_target_country})."
                )
                keys_exhausted = 0
            elif skipped_non_target_country:
                print(
                    f"  ℹ️ Không có kênh {target_country} từ keyword '{keyword}' "
                    f"(bỏ qua ngoài {target_country}: {skipped_non_target_country})."
                )

        except QuotaBudgetExhausted as error:
            print(f"🛑 Dừng discovery theo ngân sách đã cấu hình: {error}")
            break
        except Exception as e:
            error_msg = str(e).lower()
            if 'quota' in error_msg or '403' in error_msg:
                print(f"⚠️ Hết quota của key {key_index + 1}.")
                keys_exhausted += 1
                key_index = (key_index + 1) % len(keys)
                yt_client = build_youtube_client(keys[key_index])
                print(f"🔁 Chuyển sang API_KEY_{key_index + 1}...")
                pending_keywords.append(keyword)
                time.sleep(2)
            else:
                print(f"❌ Lỗi mạng hoặc lỗi không xác định với từ khóa '{keyword}': {e}")

    close_db_connection()
    print(format_quota_snapshot(quota_snapshot("discovery")))
    elapsed = time.perf_counter() - started
    print("✨ HOÀN THÀNH QUÁ TRÌNH THU THẬP KÊNH MỚI.")
    print(f"⏱️ Thời gian chạy: {elapsed:.2f}s ({elapsed / 60:.2f} phút)")

if __name__ == "__main__":
    fetch_and_save_discovered_channels()
