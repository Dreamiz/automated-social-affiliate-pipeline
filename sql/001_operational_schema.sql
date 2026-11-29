-- Idempotent operational schema for a fresh local Docker or Render PostgreSQL database.
-- Existing project databases keep their data because every statement is additive.

CREATE TABLE IF NOT EXISTS youtube_channels (
    channel_id TEXT PRIMARY KEY,
    category TEXT,
    name TEXT NOT NULL,
    country CHAR(2),
    subscribers BIGINT NOT NULL DEFAULT 0,
    views BIGINT NOT NULL DEFAULT 0,
    videos INTEGER NOT NULL DEFAULT 0,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    crawl_status TEXT NOT NULL DEFAULT 'NONE',
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    channel_id TEXT REFERENCES youtube_channels(channel_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    category TEXT,
    duration INTEGER NOT NULL DEFAULT 0,
    view_count BIGINT NOT NULL DEFAULT 0,
    like_count BIGINT NOT NULL DEFAULT 0,
    published_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS youtube_shorts (
    video_id TEXT PRIMARY KEY,
    channel_id TEXT REFERENCES youtube_channels(channel_id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    category TEXT,
    duration INTEGER NOT NULL DEFAULT 0,
    view_count BIGINT NOT NULL DEFAULT 0,
    like_count BIGINT NOT NULL DEFAULT 0,
    published_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Existing operational databases predate the content-description field.  Keep
-- bootstrap idempotent so RAG can safely read a refreshed content document.
ALTER TABLE videos
    ADD COLUMN IF NOT EXISTS description TEXT NOT NULL DEFAULT '';
ALTER TABLE videos
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP;
ALTER TABLE youtube_shorts
    ADD COLUMN IF NOT EXISTS description TEXT NOT NULL DEFAULT '';
ALTER TABLE youtube_shorts
    ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP;

CREATE TABLE IF NOT EXISTS youtube_comments (
    comment_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    channel_id TEXT,
    source_type TEXT NOT NULL CHECK (source_type IN ('video', 'short', 'channel')),
    parent_comment_id TEXT,
    author_channel_id TEXT,
    text TEXT NOT NULL,
    like_count INTEGER NOT NULL DEFAULT 0,
    published_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ,
    is_reply BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Shared quota ledger.  Metadata and comment tasks reserve different portions
-- of the same daily product budget before making YouTube API calls.
CREATE TABLE IF NOT EXISTS youtube_api_quota_usage (
    quota_date DATE NOT NULL,
    stage TEXT NOT NULL CHECK (stage IN ('metadata', 'comments', 'discovery')),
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

CREATE TABLE IF NOT EXISTS sentiment_analysis_runs (
    run_id TEXT PRIMARY KEY,
    pipeline_version TEXT NOT NULL,
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    status TEXT NOT NULL CHECK (status IN ('RUNNING', 'COMPLETED', 'FAILED')),
    configuration JSONB NOT NULL DEFAULT '{}'::jsonb,
    model_manifest JSONB NOT NULL DEFAULT '{}'::jsonb,
    run_report JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sentiment_comment_results (
    run_id TEXT NOT NULL REFERENCES sentiment_analysis_runs(run_id) ON DELETE CASCADE,
    comment_id TEXT NOT NULL REFERENCES youtube_comments(comment_id) ON DELETE CASCADE,
    video_id TEXT,
    channel_id TEXT,
    final_sentiment TEXT NOT NULL CHECK (final_sentiment IN ('POS', 'NEG', 'NEU')),
    phobert_label TEXT,
    phobert_score DOUBLE PRECISION,
    qwen1_7b_label TEXT,
    qwen4b_label TEXT,
    analysis_source TEXT,
    status TEXT,
    sarcasm BOOLEAN,
    mixed_sentiment BOOLEAN,
    manual_review_required BOOLEAN NOT NULL DEFAULT FALSE,
    result_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (run_id, comment_id)
);

CREATE INDEX IF NOT EXISTS idx_youtube_channels_country ON youtube_channels(country);
CREATE INDEX IF NOT EXISTS idx_videos_channel_id ON videos(channel_id);
CREATE INDEX IF NOT EXISTS idx_youtube_shorts_channel_id ON youtube_shorts(channel_id);
CREATE INDEX IF NOT EXISTS idx_youtube_comments_channel_id ON youtube_comments(channel_id);
CREATE INDEX IF NOT EXISTS idx_youtube_comments_video_id ON youtube_comments(video_id);
CREATE INDEX IF NOT EXISTS idx_comment_crawl_state_channel_id ON youtube_comment_crawl_state(channel_id);
CREATE INDEX IF NOT EXISTS idx_sentiment_results_run_label ON sentiment_comment_results(run_id, final_sentiment);
CREATE INDEX IF NOT EXISTS idx_sentiment_results_manual_review ON sentiment_comment_results(run_id, manual_review_required) WHERE manual_review_required = TRUE;
