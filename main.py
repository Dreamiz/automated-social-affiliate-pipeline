import time
import requests
import re
import os
import concurrent.futures
from datetime import datetime
import socket

try:
    socket.setdefaulttimeout(60)
    print("✅ [HỆ THỐNG] Đã thiết lập Timeout mạng là 60 giây.")
except Exception as e:
    print(f"⚠️ [CẢNH BÁO] Không thể thiết lập socket timeout: {e}")

from api_youtube import (
    get_all_videos_from_channel,
    build_youtube_client,
    API_KEYS,
    rate_limited_request
)

from db_handler import (
    open_db_connection,
    get_channels_to_crawl,
    set_channel_status,
    save_videos_to_postgres,
    save_shorts_to_postgres,
    close_db_connection
)
from quota_budget import (
    QuotaBudgetExhausted,
    close_quota_connection,
    format_quota_snapshot,
    quota_snapshot,
    validate_product_budget,
)

BATCH_SIZE = 10
MAX_WORKERS = 5
CHECK_SHORTS_WORKERS = 25  # 🌟 Tăng tốc độ check Shorts bằng 25 luồng song song trên mỗi kênh

# ==========================================
# CÁC HÀM BỔ TRỢ
# ==========================================
def chunk_list(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i:i + n]

def is_youtube_short(video_id):
    url = f"https://www.youtube.com/shorts/{video_id}"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
    }
    try:
        res = requests.head(url, headers=headers, allow_redirects=False, timeout=4)
        return video_id, (True if res.status_code == 200 else False)
    except Exception:
        return video_id, False

def enrich_video_details(youtube_client, video_ids):
    """Gọi API lấy duration, tự động chia nhỏ mỗi đợt 50 video để tránh lỗi API 400."""
    if not video_ids:
        return {}

    enriched_data = {}

    for i in range(0, len(video_ids), 50):
        chunk = video_ids[i:i + 50]
        ids_string = ",".join(chunk)

        try:
            response = rate_limited_request(
                youtube_client.videos().list(
                    part="contentDetails",
                    id=ids_string
                )
            )
            for item in response.get("items", []):
                vid = item["id"]

                # Sử dụng .get() để truy xuất an toàn. Nếu không có 'duration', gán mặc định là "PT0S" (0 giây)
                content_details = item.get("contentDetails", {})
                duration_str = content_details.get("duration", "PT0S")

                if duration_str == "P0D" or duration_str == "PT0S":
                    enriched_data[vid] = 0
                    continue

                match = re.match(r'PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?', duration_str)
                hours = int(match.group(1)) if match and match.group(1) else 0
                minutes = int(match.group(2)) if match and match.group(2) else 0
                seconds = int(match.group(3)) if match and match.group(3) else 0

                enriched_data[vid] = hours * 3600 + minutes * 60 + seconds

        except QuotaBudgetExhausted:
            raise
        except Exception as e:
            print(f"      ⚠️ Lỗi lấy duration (Batch ID {i//50 + 1}): {e}")

    return enriched_data

# ==========================================
# HÀM THỰC THI CHO TỪNG LUỒNG
# ==========================================
def worker_fetch_channel(channel, api_key):
    cid = channel["channel_id"]
    c_name = channel["name"]

    print(f"   ⏳ [ĐANG CÀO] Kênh: {c_name} ...")

    regular_videos = []
    youtube_shorts = []

    try:
        yt_client = build_youtube_client(api_key)
        c_status = channel.get("crawl_status", "NONE")
        channel_category = channel.get("category") or "Other"

        # 1. Lấy toàn bộ danh sách video cơ bản
        raw_videos = get_all_videos_from_channel(yt_client, cid, c_status, channel_category=channel_category)

        if not raw_videos:
            # A successful uploads-playlist read with no records is a real
            # empty-content finding, distinct from a channel that has never
            # been attempted because quota ended before its turn.
            set_channel_status(cid, 'EMPTY')
            print(f"      ℹ️ [RỖNG] {c_name} không có Video/Short công khai.")
            return cid, c_name, [], []

        video_ids = [v["video_id"] for v in raw_videos]

        # 2. Lấy thông tin duration
        details = enrich_video_details(yt_client, video_ids)

        valid_videos = []
        for v in raw_videos:
            vid = v["video_id"]
            if vid in details:  # Chỉ giữ lại những video thực sự tồn tại công khai
                v["duration"] = details[vid]
                valid_videos.append(v)
            else:
                print(f"      ℹ️ Bỏ qua video {vid} (Có thể đã bị xóa hoặc set Private)")

        # Đổi sang dùng danh sách đã lọc sạch ở các bước sau
        video_ids = [v["video_id"] for v in valid_videos]

        # 3. 🌟 Check Shorts đa luồng song song
        shorts_map = {}
        print(f"      📱 [PHÂN LOẠI] Đang kiểm tra loại hình cho {len(video_ids)} video...")

        with concurrent.futures.ThreadPoolExecutor(max_workers=CHECK_SHORTS_WORKERS) as shorts_executor:
            future_to_short = {shorts_executor.submit(is_youtube_short, vid): vid for vid in video_ids}
            for future in concurrent.futures.as_completed(future_to_short):
                try:
                    vid, is_short = future.result()
                    shorts_map[vid] = is_short
                except Exception:
                    vid = future_to_short[future]
                    shorts_map[vid] = False

        # 4. Phân tách danh sách
        for v in valid_videos:
            vid = v["video_id"]
            if shorts_map.get(vid, False):
                youtube_shorts.append(v)
            else:
                regular_videos.append(v)

        # Mark a completed metadata pass as idle.  It will be refreshed only
        # after the configured interval instead of consuming every run while
        # the comment worker is still catching up.
        set_channel_status(cid, 'IDLE')
        print(f"      ✅ [XONG] {c_name} -> {len(regular_videos)} Video | {len(youtube_shorts)} Shorts.")

        return cid, c_name, regular_videos, youtube_shorts

    except QuotaBudgetExhausted:
        # Do not turn an intentional budget stop into a successful empty
        # channel.  The caller/Airflow must see the stop and alert the owner.
        raise
    except Exception as e:
        print(f"      ❌ [LỖI] Kênh {c_name}: {e}")
        return cid, c_name, [], []

# ==========================================
# LUỒNG CHẠY CHÍNH
# ==========================================
def pipeline_run():
    pipeline_started = time.perf_counter()
    # This direct entry point owns the Video/Short half of the shared daily
    # product budget.  ``run_product_pipeline.py`` sets the same value for its
    # child process, while this keeps direct execution safe too.
    os.environ["YOUTUBE_QUOTA_STAGE"] = "metadata"
    validate_product_budget()
    print("🔌 [DATABASE] Đang thiết lập kết nối...")
    try:
        open_db_connection()
    except Exception as e:
        print(f"❌ [LỖI DB] Không thể kết nối đến Database: {e}")
        return

    try:
        now = datetime.now()
        # Đã fix lỗi cú pháp strftime ở dòng dưới
        print(f"🕒 [BẮT ĐẦU]: Lượt chạy lúc {now.strftime('%H:%M:%S - %d/%m/%Y')}")
        print("----------------------------------------------------------------")

        # Video/Short ingestion starts from channels that were already chosen
        # by the separate discovery job.  Keeping VN as the default prevents
        # the metadata stage from spending quota on channels whose comments
        # will later be excluded by the VN comment crawler.
        metadata_country = os.getenv(
            "METADATA_CHANNEL_COUNTRY",
            os.getenv("CHANNEL_COUNTRY", "VN"),
        ).strip().upper()
        metadata_scope = os.getenv("METADATA_CRAWL_SCOPE", "dashboard").strip().lower()
        metadata_channels_per_run = int(os.getenv("METADATA_CHANNELS_PER_RUN", "10"))
        if metadata_channels_per_run <= 0:
            raise ValueError("METADATA_CHANNELS_PER_RUN must be positive")
        print(format_quota_snapshot(quota_snapshot("metadata")))
        channels_data = get_channels_to_crawl(
            country=metadata_country or None,
            limit=metadata_channels_per_run,
            scope=metadata_scope,
        )

        if not channels_data:
            print("🎉 Không có kênh nào cần cào lúc này. Mọi thứ đã Up-to-date!")
            return

        country_note = metadata_country or "ALL"
        print(
            f"🎯 Tìm thấy {len(channels_data)} kênh cần xử lý "
            f"(country={country_note}, scope={metadata_scope}, "
            f"limit={metadata_channels_per_run})."
        )

        if not API_KEYS:
            print("❌ Không tìm thấy API KEY!")
            return

        channel_batches = list(chunk_list(channels_data, BATCH_SIZE))

        for batch_idx, batch in enumerate(channel_batches):
            current_api_key = API_KEYS[batch_idx % len(API_KEYS)]
            print(f"\n🔥 --- ĐANG CHẠY LÔ {batch_idx + 1}/{len(channel_batches)} (Key Index: {batch_idx % len(API_KEYS)}) ---")

            batch_videos = []
            batch_shorts = []

            with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
                future_to_channel = {executor.submit(worker_fetch_channel, ch, current_api_key): ch for ch in batch}

                for future in concurrent.futures.as_completed(future_to_channel):
                    current_channel = future_to_channel[future]

                    try:
                        cid, c_name, v_list, s_list = future.result(timeout=120)

                        if v_list: batch_videos.extend(v_list)
                        if s_list: batch_shorts.extend(s_list)

                    except concurrent.futures.TimeoutError:
                        print(f"      ⚠️ Kênh {current_channel.get('name', 'Unknown')} bị timeout - Bỏ qua.")
                    except QuotaBudgetExhausted:
                        raise
                    except Exception as exc:
                        print(f"      ❌ Lỗi xử lý kênh {current_channel.get('name', 'Unknown')}: {exc}")

            if batch_videos:
                try:
                    save_videos_to_postgres(batch_videos)
                    print(f"🗄️ Đã lưu lô {len(batch_videos)} VIDEO vào DB.")
                except Exception as db_err:
                    print(f"❌ LỖI DB KHI LƯU VIDEO: {db_err}")

            if batch_shorts:
                try:
                    save_shorts_to_postgres(batch_shorts)
                    print(f"📱 Đã lưu lô {len(batch_shorts)} SHORTS vào DB.")
                except Exception as db_err:
                    print(f"❌ LỖI DB KHI LƯU SHORTS: {db_err}")

            time.sleep(2)

    except Exception as e:
        print(f"❌ [LỖI NGHIÊM TRỌNG TRONG PIPELINE]: {e}")
        raise

    finally:
        print("\n🔌 [DATABASE] Đang đóng kết nối...")
        try:
            close_db_connection()
        except Exception as e:
            print(f"⚠️ [LỖI] Khi đóng kết nối DB: {e}")
        try:
            print(format_quota_snapshot(quota_snapshot("metadata")))
        except Exception as quota_error:
            print(f"⚠️ [QUOTA] Không đọc được sổ quota: {quota_error}")
        finally:
            close_quota_connection()

        elapsed = time.perf_counter() - pipeline_started
        print(f"⏱️ [THỜI GIAN] ETL elapsed: {elapsed:.2f}s ({elapsed / 60:.2f} phút)")

    print("\n🎉 [HOÀN TẤT]: Toàn bộ quy trình đã thực thi!")


if __name__ == "__main__":
    print("🚀 HỆ THỐNG ETL (MULTITHREADING + BATCHING) ĐÃ KÍCH HOẠT")
    pipeline_run()
