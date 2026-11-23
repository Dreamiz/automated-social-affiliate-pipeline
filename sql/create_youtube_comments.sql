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

CREATE INDEX IF NOT EXISTS idx_youtube_comments_video_id
    ON youtube_comments (video_id);

CREATE INDEX IF NOT EXISTS idx_youtube_comments_channel_id
    ON youtube_comments (channel_id);

CREATE INDEX IF NOT EXISTS idx_youtube_comments_source_type
    ON youtube_comments (source_type);

-- Persisted, versioned NLP output for dashboards, purchase-intent scoring and
-- later recommendation.  CSV remains an export; these tables are the source
-- of truth for a completed pipeline run.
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
