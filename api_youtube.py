import re
import os
import json
import psycopg2
import warnings
from time import sleep
from pathlib import Path
from dotenv import load_dotenv
from typing import List, Optional, Dict
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from db_handler import set_channel_status # Import thêm hàm này để cập nhật DB
from quota_budget import QuotaBudgetExhausted, reserve_quota_units

warnings.filterwarnings("ignore")
BASE_DIR = Path(__file__).parent
load_dotenv()

def load_keywords():
    with open(
        BASE_DIR / "keywords.json",
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)

CATEGORY_KEYWORDS = load_keywords()

SEARCH_KEYWORDS = []
for keywords in CATEGORY_KEYWORDS.values():
    SEARCH_KEYWORDS.extend(keywords)

SEARCH_KEYWORDS = list(set(SEARCH_KEYWORDS))

print(f"📂 Loaded categories: {len(CATEGORY_KEYWORDS)}")
print(f"🔑 Loaded keywords: {len(SEARCH_KEYWORDS)}")

API_KEYS = [os.getenv(f"API_KEY_{i}") for i in range(1, 13) if os.getenv(f"API_KEY_{i}")]

# --- Bộ Regex biên dịch sẵn (Compiled) tối ưu hóa CPU ---
COMPILED_CATEGORY_REGEX = {}
for category, keywords in CATEGORY_KEYWORDS.items():
    if keywords:
        escaped_keywords = [re.escape(kw.lower()) for kw in keywords if kw]
        pattern_str = rf"\b({'|'.join(escaped_keywords)})\b"
        COMPILED_CATEGORY_REGEX[category] = re.compile(pattern_str)


def classify_category(title: str, description: str) -> str:
    """
    Phân loại KÊNH: Kết hợp cả tiêu đề và mô tả của kênh để bao quát định hướng rộng.
    Sử dụng bộ Regex biên dịch sẵn giúp tối ưu hiệu năng.
    """
    text = f"{title} {description}".lower()

    for category, regex_pattern in COMPILED_CATEGORY_REGEX.items():
        if regex_pattern.search(text):
            return category

    return "Other"


def classify_video_tags(video_title: str) -> str:
    """
    Phân loại VIDEO: Chỉ quét tiêu đề video để tăng tốc độ xử lý
    và tránh bị nhiễu thông tin (spam links, quảng cáo) từ mô tả video.
    """
    text = video_title.lower()

    for category, regex_pattern in COMPILED_CATEGORY_REGEX.items():
        if regex_pattern.search(text):
            return category

    return "Other"


def search_channels(youtube, keyword, max_results=50):
    response = rate_limited_request(
        youtube.search().list(
            part="snippet",
            q=keyword,
            type="channel",
            maxResults=max_results
        ),
        # YouTube Data API charges 100 units for search.list.  Discovery is
        # deliberately a separate manual stage, so account for its real cost.
        quota_units=100,
    )

    ids = set()
    for item in response.get("items", []):
        ids.add(item["snippet"]["channelId"])
    return ids


def build_youtube_client(api_key: str):
    return build("youtube", "v3", developerKey=api_key)


def rate_limited_request(
    request,
    retries: int = 3,
    delay: float = 1.0,
    *,
    quota_units: int = 1,
):
    """Execute an API request after atomically reserving its quota units.

    Every retry can consume quota too, therefore the reservation lives inside
    the retry loop.  The active stage is selected through
    ``YOUTUBE_QUOTA_STAGE`` by the metadata/comment/discovery entry point.
    """
    last_exc = None
    for attempt in range(retries):
        reserve_quota_units(quota_units)
        try:
            return request.execute()
        except Exception as e:
            last_exc = e
            print(f"⚠️ API error: {e}")
            if 'quota' in str(e).lower() and attempt < retries - 1:
                print("🔁 Quota exceeded, retrying with delay...")
                sleep(delay)
                delay *= 2
                continue
            raise
    raise last_exc


def get_all_videos_from_channel(youtube_client, channel_id, crawl_status="NONE", channel_category: Optional[str] = None):
    uploads_playlist_id = "UU" + channel_id[2:] if channel_id.startswith("UC") else channel_id

    video_list = []
    next_page_token = None

    while True:
        try:
            playlist_response = rate_limited_request(
                youtube_client.playlistItems().list(
                    playlistId=uploads_playlist_id,
                    part="snippet,contentDetails",
                    maxResults=50,
                    pageToken=next_page_token
                )
            )

            batch_ids = []
            for item in playlist_response.get("items", []):
                v_id = item["contentDetails"]["videoId"]
                v_title = item["snippet"]["title"]
                v_pub = item["snippet"]["publishedAt"]

                detected_category = classify_video_tags(v_title)
                final_category = detected_category if detected_category != "Other" else (channel_category or "Other")

                video_list.append({
                    "video_id": v_id,
                    "channel_id": channel_id,
                    "title": v_title,
                    "category": final_category,
                    "published_at": v_pub,
                    "view_count": 0,
                    "like_count": 0,
                    "dislike_count": 0
                })
                batch_ids.append(v_id)

            if batch_ids:
                video_response = rate_limited_request(
                    youtube_client.videos().list(
                        id=",".join(batch_ids),
                        # ``snippet.description`` is retained as a content
                        # document for the downstream RAG retrieval stage.
                        # Adding this part does not create another request.
                        part="snippet,statistics"
                    )
                )

                metadata_map = {v["id"]: v for v in video_response.get("items", [])}
                for v in video_list:
                    metadata = metadata_map.get(v["video_id"])
                    if metadata:
                        stats = metadata.get("statistics", {})
                        snippet = metadata.get("snippet", {})
                        v["view_count"] = int(stats.get("viewCount", 0))
                        v["like_count"] = int(stats.get("likeCount", 0))
                        v["description"] = str(snippet.get("description") or "")

            if crawl_status == 'PENDING':
                break

            next_page_token = playlist_response.get("nextPageToken")
            if not next_page_token:
                break
        except HttpError as e:
            # 🌟 XỬ LÝ KHI KÊNH ĐÃ CHẾT / BỊ XÓA (LỖI 404)
            if e.resp.status == 404:
                print(f"      💀 [KÊNH CHẾT] Playlist của kênh {channel_id} không tồn tại (Lỗi 404).")
                # Đánh dấu thẳng vào DB là kênh này đã ngỏm, không cào lại ở các batch sau!
                set_channel_status(channel_id, 'SUSPENDED')
                return [] # Trả về mảng rỗng để main.py kết thúc luồng êm đẹp
            else:
                # Nếu là lỗi khác (như 403 hết Quota, 500 lỗi server...)
                print(f"      ⚠️ Lỗi API khi lấy video của kênh {channel_id}: {e}")
                break # Thoát vòng lặp nhưng không đánh dấu chết kênh
        except QuotaBudgetExhausted:
            raise
        except Exception as e:
            print(f"      ❌ Lỗi không xác định: {e}")
            break

    return video_list


def fetch_channel_infos(api_key: Optional[str] = None, channel_ids: Optional[List[str]] = None) -> List[Dict]:
    keys = [k for k in API_KEYS if k]
    key = api_key or (keys[0] if keys else None)
    if not key:
        raise RuntimeError("No YouTube API key configured.")

    key_index = 0
    yt = build_youtube_client(keys[key_index])

    all_data = []
    all_channel_ids = set()

    for keyword in SEARCH_KEYWORDS:
        print(f"🔍 Searching videos: {keyword}")
        try:
            found_ids = search_channels(yt, keyword)
            all_channel_ids.update(found_ids)
        except Exception as e:
            print(f"❌ Search failed: {e}")
            key_index = (key_index + 1) % len(keys)
            yt = build_youtube_client(keys[key_index])
            continue

    ids = list(all_channel_ids)
    print(f"📺 Total unique channels found: {len(ids)}")

    for i in range(0, len(ids), 50):
        batch = ids[i:i + 50]
        try:
            resp = rate_limited_request(
                yt.channels().list(part="snippet,statistics,contentDetails", id=",".join(batch))
            )
        except Exception as e:
            print(f"❌ Lỗi với batch {i//50 + 1}: {e}")
            key_index = (key_index + 1) % len(keys)
            yt = build_youtube_client(keys[key_index])
            continue

        for item in resp.get("items", []):
            cid = item.get("id")
            snippet = item.get("snippet", {})
            stats = item.get("statistics", {})
            details = item.get("contentDetails", {})

            data = {
                "category": classify_category(
                    snippet.get("title", ""),
                    snippet.get("description", "")
                ),
                "channel_id": cid,
                "name": snippet.get("title"),
                "customUrl": snippet.get("customUrl"),
                "description": snippet.get("description"),
                "country": snippet.get("country") or "N/A",
                "publishedAt": snippet.get("publishedAt"),
                "thumbnails": snippet.get("thumbnails"),
                "subscribers": int(stats.get("subscriberCount", 0) or 0),
                "views": int(stats.get("viewCount", 0) or 0),
                "videos": int(stats.get("videoCount", 0) or 0),
                "likes": int(stats.get("likeCount", 0)) if "likeCount" in stats else None,
                "comments": int(stats.get("commentCount", 0)) if "commentCount" in stats else None,
                "relatedPlaylists": details.get("relatedPlaylists", {}),
            }

            print(
                f"🆔 ID: {data['channel_id']:<25} | 📊 {data['name']:<40} | 👥 Subs: {data['subscribers']:<10} | 👀 Views: {data['views']:<10} | 🎞 Videos: {data['videos']:<10} | 🗺️ Country: {data['country']:<10}"
            )
            all_data.append(data)

    return all_data


if __name__ == "__main__":
    data = fetch_channel_infos()
    print("✅ Fetched data:")
    print(f"→ Tổng số kênh: {len(data)}")

    simple_data = [
        {
            "name": ch["name"],
            "customUrl": ch.get("customUrl", ""),
            "description": ch.get("description", ""),
            "thumbnails": ch.get("thumbnails", ""),
        }
        for ch in data
    ]

    output_path = "channels_info.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(simple_data, f, ensure_ascii=False, indent=2)

    print(f"✅ Đã lưu danh sách kênh (name, description, thumbnail) vào {output_path}")
