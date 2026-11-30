import os
import json
import sys
import psycopg2
from psycopg2 import pool
from psycopg2.extras import Json, execute_batch, RealDictCursor
from dotenv import load_dotenv
from typing import List, Dict

# A database connection can be opened by a Windows Task Scheduler job or a
# redirected PowerShell command whose legacy console encoding is cp1252.  The
# project logs Vietnamese and status symbols, so make those operational logs
# safe instead of allowing a successful DB initialization to fail at print().
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except (AttributeError, OSError):
    pass

# Tải các biến môi trường từ file .env
load_dotenv()

db_pool = None


def get_connection_pool_settings():
    """Return PostgreSQL settings for local fields or one managed-service DSN."""
    database_url = os.getenv("DATABASE_URL", "").strip()
    if database_url:
        return {"dsn": database_url, "connect_timeout": 10}
    return {
        "host": os.getenv("DB_HOST", "localhost"),
        "database": os.getenv("DB_NAME", "postgres"),
        "user": os.getenv("DB_USER", "postgres"),
        "password": os.getenv("DB_PASSWORD", "123456"),
        "port": os.getenv("DB_PORT", "5432"),
        "connect_timeout": 10,
    }


def _ensure_comments_table():
    """Create the NLP comment table when the database connection starts."""
    if not db_pool:
        return

    conn = db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS youtube_comments (
                comment_id TEXT PRIMARY KEY,
                video_id TEXT NOT NULL,
                channel_id TEXT,
                source_type TEXT NOT NULL
                    CHECK (source_type IN ('video', 'short', 'channel')),
                parent_comment_id TEXT,
                author_channel_id TEXT,
                text TEXT NOT NULL,
                like_count INTEGER NOT NULL DEFAULT 0,
                published_at TIMESTAMPTZ,
                updated_at TIMESTAMPTZ,
                is_reply BOOLEAN NOT NULL DEFAULT FALSE,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_youtube_comments_video_id
                ON youtube_comments (video_id);

            CREATE INDEX IF NOT EXISTS idx_youtube_comments_channel_id
                ON youtube_comments (channel_id);

            CREATE INDEX IF NOT EXISTS idx_youtube_comments_source_type
                ON youtube_comments (source_type);

            -- Persistent reservation ledger shared by the Video/Short and
            -- comment ingestion processes.  It tracks planned API units; it
            -- never stores an API key or other secret.
            CREATE TABLE IF NOT EXISTS youtube_api_quota_usage (
                quota_date DATE NOT NULL,
                stage TEXT NOT NULL CHECK (
                    stage IN ('metadata', 'comments', 'discovery')
                ),
                used_units INTEGER NOT NULL DEFAULT 0 CHECK (used_units >= 0),
                updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (quota_date, stage)
            );

            CREATE TABLE IF NOT EXISTS youtube_comment_crawl_state (
                video_id TEXT PRIMARY KEY,
                channel_id TEXT,
                source_type TEXT NOT NULL,
                next_page_token TEXT,
                backfill_completed BOOLEAN NOT NULL DEFAULT FALSE,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE INDEX IF NOT EXISTS idx_comment_crawl_state_channel_id
                ON youtube_comment_crawl_state (channel_id);
            CREATE INDEX IF NOT EXISTS idx_comment_crawl_state_updated_at
                ON youtube_comment_crawl_state (updated_at);

            -- One immutable record for every finished NLP batch.  Keeping a
            -- run id makes dashboard rows traceable to the exact model and
            -- rule configuration that produced them.
            CREATE TABLE IF NOT EXISTS sentiment_analysis_runs (
                run_id TEXT PRIMARY KEY,
                pipeline_version TEXT NOT NULL,
                started_at TIMESTAMPTZ NOT NULL,
                finished_at TIMESTAMPTZ,
                status TEXT NOT NULL
                    CHECK (status IN ('RUNNING', 'COMPLETED', 'FAILED')),
                configuration JSONB NOT NULL DEFAULT '{}'::jsonb,
                model_manifest JSONB NOT NULL DEFAULT '{}'::jsonb,
                run_report JSONB,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS sentiment_comment_results (
                run_id TEXT NOT NULL
                    REFERENCES sentiment_analysis_runs(run_id)
                    ON DELETE CASCADE,
                comment_id TEXT NOT NULL
                    REFERENCES youtube_comments(comment_id)
                    ON DELETE CASCADE,
                video_id TEXT,
                channel_id TEXT,
                final_sentiment TEXT NOT NULL
                    CHECK (final_sentiment IN ('POS', 'NEG', 'NEU')),
                phobert_label TEXT,
                phobert_score DOUBLE PRECISION,
                qwen1_7b_label TEXT,
                qwen4b_label TEXT,
                analysis_source TEXT,
                status TEXT,
                sarcasm BOOLEAN,
                mixed_sentiment BOOLEAN,
                manual_review_required BOOLEAN NOT NULL DEFAULT FALSE,
                result_payload JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (run_id, comment_id)
            );

            CREATE INDEX IF NOT EXISTS idx_sentiment_results_run_label
                ON sentiment_comment_results (run_id, final_sentiment);
            CREATE INDEX IF NOT EXISTS idx_sentiment_results_comment_id
                ON sentiment_comment_results (comment_id);
            CREATE INDEX IF NOT EXISTS idx_sentiment_results_manual_review
                ON sentiment_comment_results (run_id, manual_review_required)
                WHERE manual_review_required = TRUE;
        """)
        conn.commit()
    except Exception:
        if conn is not None and not conn.closed:
            conn.rollback()
        raise
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)


def _ensure_channel_country_column():
    """Add the optional channel country field without changing existing rows."""
    if not db_pool:
        return

    conn = db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("""
            ALTER TABLE youtube_channels
            ADD COLUMN IF NOT EXISTS country CHAR(2);
        """)
        conn.commit()
    except Exception:
        if conn is not None and not conn.closed:
            conn.rollback()
        raise
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)


def _ensure_content_document_columns():
    """Add RAG input fields to existing Video/Short tables without data loss."""
    if not db_pool:
        return

    conn = db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("""
            ALTER TABLE videos
                ADD COLUMN IF NOT EXISTS description TEXT NOT NULL DEFAULT '';
            ALTER TABLE videos
                ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP;
            ALTER TABLE youtube_shorts
                ADD COLUMN IF NOT EXISTS description TEXT NOT NULL DEFAULT '';
            ALTER TABLE youtube_shorts
                ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP;
        """)
        conn.commit()
    except Exception:
        if conn is not None and not conn.closed:
            conn.rollback()
        raise
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)

def open_db_connection():

    global db_pool
    # Thay thông tin kết nối đúng của bạn ở đây
    # Ví dụ: "dbname=youtube_db user=postgres password=mysecretpassword host=localhost port=5432"

    try:
        # Render and other managed PostgreSQL providers expose one DSN. Keeping
        # this branch lets the native ingestion/NLP worker write directly to
        # the same database as the deployed dashboard.
        db_pool = pool.ThreadedConnectionPool(1, 20, **get_connection_pool_settings())
        if db_pool:
            print("✅ [DB] Threaded Connection Pool đã được khởi tạo thành công.")
            _ensure_comments_table()
            _ensure_channel_country_column()
            _ensure_content_document_columns()
            print("✅ [DB] Bảng youtube_comments đã được kiểm tra/tạo.")
            print("✅ [DB] Bảng sentiment_analysis_runs/result đã được kiểm tra/tạo.")
            print("✅ [DB] Cột youtube_channels.country đã được kiểm tra/tạo.")
            print("✅ [DB] Content document cho Video/Short đã được kiểm tra/tạo.")
    except Exception as e:
        print(f"❌ Lỗi khởi tạo DB Pool: {e}")
        raise


def _json_dumps(value):
    """Serialize pipeline metadata without losing Vietnamese evidence text."""
    return json.dumps(value, ensure_ascii=False, default=str)


def _optional_float(value):
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_bool(value):
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def persist_sentiment_analysis_run(
    *,
    run_id: str,
    pipeline_version: str,
    started_at: str,
    finished_at: str,
    configuration: Dict,
    model_manifest: Dict,
    run_report: Dict,
    rows: List[Dict],
) -> int:
    """Persist one completed NLP batch and all of its comment-level evidence.

    The CSV/JSON files remain useful export artifacts, but dashboards and the
    future intent/recommendation modules need a queryable, versioned source of
    truth.  A retry with the same ``run_id`` is safe because each result is
    upserted by ``(run_id, comment_id)``.
    """
    if not run_id:
        raise ValueError("run_id is required when persisting sentiment results.")
    if not db_pool:
        open_db_connection()

    conn = db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO sentiment_analysis_runs (
                run_id, pipeline_version, started_at, finished_at, status,
                configuration, model_manifest, run_report
            ) VALUES (%s, %s, %s, %s, 'COMPLETED', %s, %s, %s)
            ON CONFLICT (run_id) DO UPDATE SET
                pipeline_version = EXCLUDED.pipeline_version,
                started_at = EXCLUDED.started_at,
                finished_at = EXCLUDED.finished_at,
                status = EXCLUDED.status,
                configuration = EXCLUDED.configuration,
                model_manifest = EXCLUDED.model_manifest,
                run_report = EXCLUDED.run_report;
            """,
            (
                run_id,
                pipeline_version,
                started_at,
                finished_at,
                Json(configuration, dumps=_json_dumps),
                Json(model_manifest, dumps=_json_dumps),
                Json(run_report, dumps=_json_dumps),
            ),
        )

        prepared_rows = []
        for row in rows:
            comment_id = str(row.get("comment_id") or "").strip()
            final_sentiment = str(row.get("final_sentiment") or "").strip().upper()
            if not comment_id or final_sentiment not in {"POS", "NEG", "NEU"}:
                raise ValueError(
                    "Every persisted result needs comment_id and final_sentiment "
                    "in POS/NEG/NEU."
                )
            prepared_rows.append({
                "run_id": run_id,
                "comment_id": comment_id,
                "video_id": row.get("video_id") or None,
                "channel_id": row.get("channel_id") or None,
                "final_sentiment": final_sentiment,
                "phobert_label": str(row.get("phobert_label") or "").upper() or None,
                "phobert_score": _optional_float(row.get("phobert_score")),
                "qwen1_7b_label": str(row.get("qwen1_7b_label") or "").upper() or None,
                "qwen4b_label": str(row.get("qwen4b_label") or "").upper() or None,
                "analysis_source": row.get("analysis_source") or None,
                "status": row.get("status") or None,
                "sarcasm": _optional_bool(row.get("sarcasm")),
                "mixed_sentiment": _optional_bool(row.get("mixed_sentiment")),
                # CSV exports may represent this as the string "False".
                # Calling bool("False") would silently turn it into True and
                # inflate the review queue in PostgreSQL.
                "manual_review_required": bool(
                    _optional_bool(row.get("manual_review_required"))
                ),
                "result_payload": Json(row, dumps=_json_dumps),
            })

        execute_batch(
            cursor,
            """
            INSERT INTO sentiment_comment_results (
                run_id, comment_id, video_id, channel_id, final_sentiment,
                phobert_label, phobert_score, qwen1_7b_label, qwen4b_label,
                analysis_source, status, sarcasm, mixed_sentiment,
                manual_review_required, result_payload
            ) VALUES (
                %(run_id)s, %(comment_id)s, %(video_id)s, %(channel_id)s,
                %(final_sentiment)s, %(phobert_label)s, %(phobert_score)s,
                %(qwen1_7b_label)s, %(qwen4b_label)s, %(analysis_source)s,
                %(status)s, %(sarcasm)s, %(mixed_sentiment)s,
                %(manual_review_required)s, %(result_payload)s
            )
            ON CONFLICT (run_id, comment_id) DO UPDATE SET
                video_id = EXCLUDED.video_id,
                channel_id = EXCLUDED.channel_id,
                final_sentiment = EXCLUDED.final_sentiment,
                phobert_label = EXCLUDED.phobert_label,
                phobert_score = EXCLUDED.phobert_score,
                qwen1_7b_label = EXCLUDED.qwen1_7b_label,
                qwen4b_label = EXCLUDED.qwen4b_label,
                analysis_source = EXCLUDED.analysis_source,
                status = EXCLUDED.status,
                sarcasm = EXCLUDED.sarcasm,
                mixed_sentiment = EXCLUDED.mixed_sentiment,
                manual_review_required = EXCLUDED.manual_review_required,
                result_payload = EXCLUDED.result_payload;
            """,
            prepared_rows,
            page_size=200,
        )
        conn.commit()
        return len(prepared_rows)
    except Exception:
        if conn is not None and not conn.closed:
            conn.rollback()
        raise
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)

# ==========================================
# CÁC HÀM QUẢN LÝ TRẠNG THÁI SỔ CÁI (KÊNH)
# ==========================================
def get_channels_to_crawl(country=None, limit=None, scope="dashboard"):
    """Lấy các kênh đã được theo dõi cần lấy metadata Video/Shorts.

    Discovery kênh là tác vụ độc lập và tốn quota. Luồng ingestion chính chỉ
    dùng những kênh đã có trong sổ cái; khi ``country`` được đặt, chỉ lấy đúng
    các kênh có ``snippet.country`` tương ứng để không tải metadata vô ích.
    ``scope='dashboard'`` (mặc định) chỉ làm mới các kênh đã có ít nhất một
    Video/Short. Điều này giữ quota metadata cho tập đang được dashboard và
    comment worker phục vụ. ``scope='unverified'`` là lượt audit tách riêng
    cho các kênh chưa từng được kiểm tra nội dung (``crawl_status = NONE``),
    tránh gắn nhãn "không có nội dung" chỉ vì quota chưa chạy tới.
    ``limit`` tạo một work unit hữu hạn cho metadata để phần comments vẫn có
    quota trong cùng lượt chạy product pipeline.
    """
    if not db_pool:
        open_db_connection()

    if limit is not None:
        try:
            limit = int(limit)
        except (TypeError, ValueError) as error:
            raise ValueError("limit must be an integer or None") from error
        if limit <= 0:
            raise ValueError("limit must be positive when set")

    resolved_scope = str(scope or "dashboard").strip().lower()
    if resolved_scope not in {"dashboard", "unverified"}:
        raise ValueError("scope must be 'dashboard' or 'unverified'")

    # 🌟 Mượn 1 connection từ Pool
    conn = db_pool.getconn()
    cursor = None

    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)

        country_predicate = ""
        params = []
        if country:
            country_predicate = "AND UPPER(COALESCE(c.country, '')) = UPPER(%s)"
            params.append(country)

        if resolved_scope == "dashboard":
            query = f"""
                SELECT c.channel_id, c.name, c.crawl_status
                FROM youtube_channels c
                WHERE (
                    EXISTS (SELECT 1 FROM videos v WHERE v.channel_id = c.channel_id)
                    OR EXISTS (
                        SELECT 1 FROM youtube_shorts s
                        WHERE s.channel_id = c.channel_id
                    )
                )
                  {country_predicate}
                  AND (
                      c.crawl_status = 'PENDING'
                      OR (c.crawl_status = 'IDLE' AND c.updated_at < NOW() - INTERVAL '30 days')
                      OR (c.crawl_status = 'SUSPENDED' AND c.updated_at < NOW() - INTERVAL '90 days')
                  )
                ORDER BY c.crawl_status = 'PENDING' DESC, c.updated_at ASC, c.channel_id;
            """
        else:
            query = f"""
                SELECT c.channel_id, c.name, c.crawl_status
                FROM youtube_channels c
                WHERE c.crawl_status = 'NONE'
                  {country_predicate}
                  AND NOT EXISTS (SELECT 1 FROM videos v WHERE v.channel_id = c.channel_id)
                  AND NOT EXISTS (
                      SELECT 1 FROM youtube_shorts s
                      WHERE s.channel_id = c.channel_id
                  )
                ORDER BY c.updated_at ASC, c.channel_id;
            """
        if limit is not None:
            query = query.rstrip().rstrip(";") + " LIMIT %s;"
            params.append(limit)
        cursor.execute(query, params)
        channels = cursor.fetchall()
        return channels
    except Exception as e:
        print(f"❌ Lỗi khi lấy danh sách kênh: {e}")
        return []
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)

def set_channel_status(channel_id, status='PENDING'):

    """Cập nhật trạng thái sổ cái cho kênh."""
    if not db_pool:
        open_db_connection()

    conn = db_pool.getconn()

    cursor = None

    try:
        cursor = conn.cursor()
        query = query = "UPDATE youtube_channels SET crawl_status = %s, updated_at = CURRENT_TIMESTAMP WHERE channel_id = %s"
        cursor.execute(query, (status, channel_id))
        conn.commit()
    except Exception as e:
        print(f"❌ Lỗi khi cập nhật trạng thái kênh {channel_id}: {e}")
        if conn is not None and not conn.closed:
            conn.rollback()
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)


# ==========================================
# CÁC HÀM LƯU DỮ LIỆU ETL
# ==========================================
def save_to_postgres(channels_data: List[Dict]):

    """UPSERT dữ liệu cho bảng youtube_channels."""
    if not db_pool:
        open_db_connection()

    conn = db_pool.getconn()

    if not channels_data:
        return

    cursor = None

    try:
        cursor = conn.cursor()

        upsert_query = """
        INSERT INTO youtube_channels (
            channel_id, category, name, country, subscribers, views, videos, metadata, crawl_status, updated_at
        ) VALUES (
            %(channel_id)s, %(category)s, %(name)s, %(country)s, %(subscribers)s, %(views)s, %(videos)s, %(metadata)s, 'NONE', CURRENT_TIMESTAMP
        )
        ON CONFLICT (channel_id)
        DO UPDATE SET
            subscribers = EXCLUDED.subscribers,
            views = EXCLUDED.views,
            videos = EXCLUDED.videos,
            category = EXCLUDED.category,
            name = EXCLUDED.name,
            country = COALESCE(EXCLUDED.country, youtube_channels.country),
            metadata = EXCLUDED.metadata,
            updated_at = CURRENT_TIMESTAMP;
        """
        # Lưu ý: Khi insert kênh mới, mặc định gán crawl_status là 'NONE'

        prepared_data = []
        for ch in channels_data:
            snippet = ch.get("snippet", {}) if isinstance(ch.get("snippet"), dict) else ch

            metadata_dict = {
                "custom_url": snippet.get("customUrl") or ch.get("customUrl"),
                "description": snippet.get("description") or ch.get("description"),
                "thumbnails": snippet.get("thumbnails") or ch.get("thumbnails"),
                "country": snippet.get("country") or ch.get("country")
            }

            prepared_data.append({
                "channel_id": ch.get("channel_id") or ch.get("id"),
                "category": ch.get("category"),
                "name": snippet.get("title") or ch.get("name"),
                "country": (
                    snippet.get("country")
                    or ch.get("country")
                    if (snippet.get("country") or ch.get("country")) not in (None, "", "N/A")
                    else None
                ),
                "subscribers": ch.get("subscribers", 0) or 0,
                "views": ch.get("views", 0) or 0,
                "videos": ch.get("videos", 0) or 0,
                "metadata": json.dumps(metadata_dict, ensure_ascii=False)
            })

        execute_batch(cursor, upsert_query, prepared_data)
        conn.commit()
        print(f"💾 Đã đồng bộ {len(prepared_data)} Kênh vào PostgreSQL thành công!")

    except Exception as e:
        if conn is not None and not conn.closed: conn.rollback()
        print(f"❌ Lỗi khi tương tác với bảng Kênh: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)


def update_channel_countries(country_rows: List[Dict]):
    """Backfill only country values returned by the official API."""
    if not country_rows:
        return
    if not db_pool:
        open_db_connection()

    conn = db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        execute_batch(cursor, """
            UPDATE youtube_channels
            SET country = %(country)s,
                updated_at = CURRENT_TIMESTAMP
            WHERE channel_id = %(channel_id)s;
        """, country_rows, page_size=50)
        conn.commit()
    except Exception:
        if conn is not None and not conn.closed:
            conn.rollback()
        raise
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)


def update_channel_thumbnails(thumbnail_rows: List[Dict]):
    """Merge official YouTube channel thumbnails without replacing channel metrics.

    This deliberately patches only ``metadata.thumbnails``.  A profile-image
    refresh must not reset historical views, subscribers, category, or the
    separate crawl state collected by the ingestion pipeline.
    """
    if not thumbnail_rows:
        return
    if not db_pool:
        open_db_connection()

    prepared_rows = [
        {
            "channel_id": row["channel_id"],
            "thumbnails": json.dumps(row["thumbnails"], ensure_ascii=False),
        }
        for row in thumbnail_rows
        if row.get("channel_id") and isinstance(row.get("thumbnails"), dict)
    ]
    if not prepared_rows:
        return

    conn = db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        execute_batch(cursor, """
            UPDATE youtube_channels
            SET metadata = jsonb_set(
                    COALESCE(metadata, '{}'::jsonb),
                    '{thumbnails}',
                    %(thumbnails)s::jsonb,
                    true
                ),
                updated_at = CURRENT_TIMESTAMP
            WHERE channel_id = %(channel_id)s;
        """, prepared_rows, page_size=50)
        conn.commit()
    except Exception:
        if conn is not None and not conn.closed:
            conn.rollback()
        raise
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)


def save_videos_to_postgres(videos_data: List[Dict]):

    """UPSERT dữ liệu cho bảng videos (Video dài)."""
    if not db_pool:
        open_db_connection()

    conn = db_pool.getconn() # Mượn kết nối

    if not videos_data:
        return

    cursor = None

    try:
        cursor = conn.cursor()

        upsert_video_query = """
        INSERT INTO videos (
            video_id, channel_id, title, description, category, duration, view_count, like_count, published_at, created_at, updated_at
        ) VALUES (
            %(video_id)s, %(channel_id)s, %(title)s, %(description)s, %(category)s, %(duration)s, %(view_count)s, %(like_count)s, %(published_at)s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
        )
        ON CONFLICT (video_id)
        DO UPDATE SET
            title = EXCLUDED.title,
            description = EXCLUDED.description,
            category = EXCLUDED.category,
            duration = EXCLUDED.duration,
            view_count = EXCLUDED.view_count,
            like_count = EXCLUDED.like_count,
            published_at = EXCLUDED.published_at,
            updated_at = CURRENT_TIMESTAMP;
        """

        prepared_videos = []
        for vid in videos_data:
            prepared_videos.append({
                "video_id": vid.get("video_id"),
                "channel_id": vid.get("channel_id"),
                "title": vid.get("title") or "Untitled Video",
                "description": vid.get("description") or "",
                "category": vid.get("category") or "uncategorized",
                "duration": vid.get("duration", 0) or 0,
                "view_count": vid.get("view_count", 0) or 0,
                "like_count": vid.get("like_count", 0) or 0,
                "published_at": vid.get("published_at")
            })

        execute_batch(cursor, upsert_video_query, prepared_videos)
        conn.commit()

    except Exception as e:
        if conn is not None and not conn.closed: conn.rollback()
        print(f"❌ Lỗi khi lưu vào bảng Videos: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)


def save_shorts_to_postgres(shorts_data: List[Dict]):

    """UPSERT dữ liệu cho bảng youtube_shorts (Video ngắn)."""
    if not db_pool:
        open_db_connection()

    conn = db_pool.getconn()
    if not shorts_data:
        return

    cursor = None

    try:
        cursor = conn.cursor()

        upsert_short_query = """
        INSERT INTO youtube_shorts (
            video_id, channel_id, title, description, category, duration, view_count, like_count, published_at, created_at, updated_at
        ) VALUES (
            %(video_id)s, %(channel_id)s, %(title)s, %(description)s, %(category)s, %(duration)s, %(view_count)s, %(like_count)s, %(published_at)s, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP
        )
        ON CONFLICT (video_id)
        DO UPDATE SET
            title = EXCLUDED.title,
            description = EXCLUDED.description,
            category = EXCLUDED.category,
            duration = EXCLUDED.duration,
            view_count = EXCLUDED.view_count,
            like_count = EXCLUDED.like_count,
            published_at = EXCLUDED.published_at,
            updated_at = CURRENT_TIMESTAMP;
        """

        prepared_shorts = []
        for vid in shorts_data:
            prepared_shorts.append({
                "video_id": vid.get("video_id"),
                "channel_id": vid.get("channel_id"),
                "title": vid.get("title") or "Untitled Short",
                "description": vid.get("description") or "",
                "category": vid.get("category") or "uncategorized",
                "duration": vid.get("duration", 0) or 0,
                "view_count": vid.get("view_count", 0) or 0,
                "like_count": vid.get("like_count", 0) or 0,
                "published_at": vid.get("published_at")
            })

        execute_batch(cursor, upsert_short_query, prepared_shorts)
        conn.commit()

    except Exception as e:
        if conn is not None and not conn.closed: conn.rollback()
        print(f"❌ Lỗi khi lưu vào bảng Shorts: {e}")
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)


def save_comments_to_postgres(comments_data: List[Dict]):
    """UPSERT comment batches for the NLP pipeline."""
    if not comments_data:
        return
    if not db_pool:
        open_db_connection()

    conn = db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        query = """
        INSERT INTO youtube_comments (
            comment_id, video_id, channel_id, source_type, parent_comment_id,
            author_channel_id, text, like_count, published_at, updated_at, is_reply
        ) VALUES (
            %(comment_id)s, %(video_id)s, %(channel_id)s, %(source_type)s,
            %(parent_comment_id)s, %(author_channel_id)s, %(text)s,
            %(like_count)s, %(published_at)s, %(updated_at)s, %(is_reply)s
        )
        ON CONFLICT (comment_id) DO UPDATE SET
            text = EXCLUDED.text,
            like_count = EXCLUDED.like_count,
            updated_at = EXCLUDED.updated_at;
        """
        execute_batch(cursor, query, comments_data, page_size=100)
        conn.commit()
    except Exception:
        if conn is not None and not conn.closed:
            conn.rollback()
        raise
    finally:
        if cursor:
            cursor.close()
        if conn:
            db_pool.putconn(conn)


def get_comment_crawl_state(video_id: str) -> Dict:
    """Read the durable pagination cursor for one video."""
    if not db_pool:
        open_db_connection()

    conn = db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor(cursor_factory=RealDictCursor)
        cursor.execute("""
            SELECT video_id, channel_id, source_type, next_page_token,
                   backfill_completed, updated_at
            FROM youtube_comment_crawl_state
            WHERE video_id = %s;
        """, (video_id,))
        return dict(cursor.fetchone() or {})
    finally:
        if cursor:
            cursor.close()
        db_pool.putconn(conn)


def save_comment_crawl_state(
    video_id: str,
    channel_id: str,
    source_type: str,
    next_page_token: str | None,
    backfill_completed: bool,
):
    """Persist the next API page so future runs continue instead of restarting."""
    if not db_pool:
        open_db_connection()

    conn = db_pool.getconn()
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO youtube_comment_crawl_state (
                video_id, channel_id, source_type, next_page_token,
                backfill_completed, updated_at
            ) VALUES (%s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
            ON CONFLICT (video_id) DO UPDATE SET
                channel_id = EXCLUDED.channel_id,
                source_type = EXCLUDED.source_type,
                next_page_token = EXCLUDED.next_page_token,
                backfill_completed = EXCLUDED.backfill_completed,
                updated_at = CURRENT_TIMESTAMP;
        """, (
            video_id,
            channel_id,
            source_type,
            next_page_token,
            backfill_completed,
        ))
        conn.commit()
    except Exception:
        if conn is not None and not conn.closed:
            conn.rollback()
        raise
    finally:
        if cursor:
            cursor.close()
        db_pool.putconn(conn)


def close_db_connection():
    global db_pool
    if db_pool:
        db_pool.closeall()
        print("✅ [DB] Toàn bộ kết nối trong Pool đã được đóng.")

if __name__ == "__main__":
    pass
