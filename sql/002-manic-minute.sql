-- =====================================================
-- MANIC MINUTE Feature Schema
-- =====================================================
-- This schema supports the "Dungarmatic MANIC MINUTE" feature,
-- which tracks trigger words and generates bot rants when they're mentioned.

-- =====================================================
-- Table: trigger_word_candidates
-- =====================================================
-- Tracks all words seen in messages with frequency statistics
-- Used to identify potential trigger words based on usage patterns
CREATE TABLE IF NOT EXISTS trigger_word_candidates (
    word VARCHAR(256) PRIMARY KEY,

    -- Frequency tracking
    word_count INTEGER DEFAULT 0,
    messages_containing_word INTEGER DEFAULT 0, -- How many distinct messages contain this word
    total_messages_analyzed INTEGER DEFAULT 0, -- Total messages in analysis window

    -- Timestamps
    first_seen TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    last_seen TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    last_frequency_check TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,

    -- Sentiment classification (cached from LLM)
    is_negative BOOLEAN DEFAULT NULL, -- NULL means not yet classified
    sentiment_score FLOAT DEFAULT NULL, -- 0.0 (neutral) to 1.0 (very negative/triggering)
    last_classified_at TIMESTAMP WITH TIME ZONE DEFAULT NULL,

    -- Metadata
    excluded BOOLEAN DEFAULT FALSE -- Manually excluded from corpus (e.g., common words, false positives)
);

-- Index for fast word lookups during trigger detection
CREATE INDEX idx_trigger_word_candidates_word ON trigger_word_candidates(word);

-- Index for finding candidates needing classification
CREATE INDEX idx_trigger_word_candidates_classification
    ON trigger_word_candidates(is_negative, last_classified_at)
    WHERE is_negative IS NULL;

-- Index for corpus refresh queries (find infrequent negative words)
CREATE INDEX idx_trigger_word_candidates_corpus_selection
    ON trigger_word_candidates(is_negative, word_count, sentiment_score)
    WHERE is_negative = TRUE AND excluded = FALSE;

-- =====================================================
-- Table: trigger_corpus
-- =====================================================
-- The active set of trigger words that can trigger a MANIC MINUTE
-- This is a curated subset of trigger_word_candidates
CREATE TABLE IF NOT EXISTS trigger_corpus (
    word VARCHAR(256) PRIMARY KEY,

    -- When this word was added to the active corpus
    added_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,

    -- Usage statistics
    triggered_count INTEGER DEFAULT 0,
    last_triggered_at TIMESTAMP WITH TIME ZONE DEFAULT NULL,

    -- Cached from trigger_word_candidates for fast access
    sentiment_score FLOAT NOT NULL,
    word_frequency_pct FLOAT, -- What percentage of messages contain this word

    -- Metadata
    manually_added BOOLEAN DEFAULT FALSE, -- True if added via admin command

    -- Foreign key to candidates table
    FOREIGN KEY (word) REFERENCES trigger_word_candidates(word) ON DELETE CASCADE
);

-- Index for fast trigger word detection
CREATE INDEX idx_trigger_corpus_word ON trigger_corpus(word);

-- Index for finding words available to trigger (not on cooldown)
CREATE INDEX idx_trigger_corpus_available
    ON trigger_corpus(last_triggered_at);

-- Index for corpus statistics (most triggered words)
CREATE INDEX idx_trigger_corpus_triggered_count
    ON trigger_corpus(triggered_count DESC);

-- =====================================================
-- Table: manic_minute_events
-- =====================================================
-- History of all MANIC MINUTE events
-- Used for cooldown management and statistics
CREATE TABLE IF NOT EXISTS manic_minute_events (
    event_id SERIAL PRIMARY KEY,

    -- What triggered this event
    trigger_word VARCHAR(256) NOT NULL,

    -- Who and where
    triggered_by_user_id BIGINT NOT NULL, -- Discord user ID who said the trigger word
    triggered_by_username VARCHAR(256) NOT NULL,
    channel_id BIGINT NOT NULL, -- Discord channel ID
    channel_name VARCHAR(256),
    guild_id BIGINT NOT NULL, -- Discord server ID
    guild_name VARCHAR(256),

    -- Message that triggered it
    trigger_message_id BIGINT, -- The specific message that contained the trigger word

    -- Event details
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    topic_count INTEGER DEFAULT 0, -- How many topics were generated
    completed BOOLEAN DEFAULT FALSE, -- Whether the rant sequence completed

    -- Performance tracking
    generation_time_seconds FLOAT, -- How long it took to generate all topics
    error_message TEXT -- If the event failed, store the error
);

-- Index for cooldown checks (recent events by channel)
CREATE INDEX idx_manic_minute_events_channel_recent
    ON manic_minute_events(channel_id, created_at DESC);

-- Index for cooldown checks (recent events by trigger word)
CREATE INDEX idx_manic_minute_events_word_recent
    ON manic_minute_events(trigger_word, created_at DESC);

-- Index for statistics queries
CREATE INDEX idx_manic_minute_events_created_at
    ON manic_minute_events(created_at DESC);

-- Index for finding events by user
CREATE INDEX idx_manic_minute_events_user
    ON manic_minute_events(triggered_by_user_id);

-- =====================================================
-- Table: manic_minute_topics
-- =====================================================
-- Topics and responses generated for each MANIC MINUTE event
-- Stores the actual content for reference and debugging
CREATE TABLE IF NOT EXISTS manic_minute_topics (
    topic_id SERIAL PRIMARY KEY,
    event_id INTEGER NOT NULL,

    -- Topic and response
    topic_text TEXT NOT NULL, -- The question/prompt generated
    response_text TEXT, -- The bot's opinion/rant response

    -- Ordering
    topic_order INTEGER NOT NULL, -- 1st, 2nd, 3rd topic in the sequence

    -- Timing
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    generation_time_seconds FLOAT, -- How long this specific response took

    -- Status
    posted BOOLEAN DEFAULT FALSE, -- Whether this was successfully posted to Discord
    error_message TEXT, -- If generation/posting failed

    -- Foreign key
    FOREIGN KEY (event_id) REFERENCES manic_minute_events(event_id) ON DELETE CASCADE
);

-- Index for finding topics by event
CREATE INDEX idx_manic_minute_topics_event
    ON manic_minute_topics(event_id, topic_order);

-- =====================================================
-- Utility Views
-- =====================================================

-- View: Top trigger words by frequency
CREATE OR REPLACE VIEW v_top_trigger_words AS
SELECT
    word,
    triggered_count,
    last_triggered_at,
    sentiment_score,
    word_frequency_pct
FROM trigger_corpus
ORDER BY triggered_count DESC
LIMIT 20;

-- View: Recent MANIC MINUTE events
CREATE OR REPLACE VIEW v_recent_manic_minutes AS
SELECT
    e.event_id,
    e.trigger_word,
    e.triggered_by_username,
    e.channel_name,
    e.created_at,
    e.topic_count,
    e.completed,
    COUNT(t.topic_id) as topics_generated
FROM manic_minute_events e
LEFT JOIN manic_minute_topics t ON e.event_id = t.event_id
GROUP BY e.event_id
ORDER BY e.created_at DESC
LIMIT 50;

-- View: Words needing sentiment classification
CREATE OR REPLACE VIEW v_words_needing_classification AS
SELECT
    word,
    word_count,
    messages_containing_word,
    total_messages_analyzed,
    CASE
        WHEN total_messages_analyzed > 0
        THEN (messages_containing_word::FLOAT / total_messages_analyzed::FLOAT * 100)
        ELSE 0
    END as frequency_percentage,
    last_seen
FROM trigger_word_candidates
WHERE is_negative IS NULL
    AND excluded = FALSE
    AND word_count >= 5  -- Only classify words that appear at least 5 times
    AND total_messages_analyzed > 0
ORDER BY word_count DESC
LIMIT 100;

-- =====================================================
-- Functions
-- =====================================================

-- Function to update word frequency stats
CREATE OR REPLACE FUNCTION update_word_frequency_stats(
    p_word VARCHAR(256),
    p_messages_containing INTEGER,
    p_total_messages INTEGER
) RETURNS VOID AS $$
BEGIN
    UPDATE trigger_word_candidates
    SET
        word_count = word_count + p_messages_containing,
        messages_containing_word = p_messages_containing,
        total_messages_analyzed = p_total_messages,
        last_seen = CURRENT_TIMESTAMP,
        last_frequency_check = CURRENT_TIMESTAMP
    WHERE word = p_word;

    IF NOT FOUND THEN
        INSERT INTO trigger_word_candidates (
            word,
            word_count,
            messages_containing_word,
            total_messages_analyzed,
            first_seen,
            last_seen
        ) VALUES (
            p_word,
            p_messages_containing,
            p_messages_containing,
            p_total_messages,
            CURRENT_TIMESTAMP,
            CURRENT_TIMESTAMP
        );
    END IF;
END;
$$ LANGUAGE plpgsql;

-- Function to check if a word is on cooldown
CREATE OR REPLACE FUNCTION is_word_on_cooldown(
    p_word VARCHAR(256),
    p_cooldown_hours INTEGER DEFAULT 24
) RETURNS BOOLEAN AS $$
DECLARE
    v_last_triggered TIMESTAMP WITH TIME ZONE;
BEGIN
    SELECT last_triggered_at INTO v_last_triggered
    FROM trigger_corpus
    WHERE word = p_word;

    IF v_last_triggered IS NULL THEN
        RETURN FALSE;
    END IF;

    RETURN (CURRENT_TIMESTAMP - v_last_triggered) < (p_cooldown_hours || ' hours')::INTERVAL;
END;
$$ LANGUAGE plpgsql;

-- Function to check if a channel is on cooldown
CREATE OR REPLACE FUNCTION is_channel_on_cooldown(
    p_channel_id BIGINT,
    p_cooldown_hours INTEGER DEFAULT 1
) RETURNS BOOLEAN AS $$
DECLARE
    v_last_event TIMESTAMP WITH TIME ZONE;
BEGIN
    SELECT MAX(created_at) INTO v_last_event
    FROM manic_minute_events
    WHERE channel_id = p_channel_id;

    IF v_last_event IS NULL THEN
        RETURN FALSE;
    END IF;

    RETURN (CURRENT_TIMESTAMP - v_last_event) < (p_cooldown_hours || ' hours')::INTERVAL;
END;
$$ LANGUAGE plpgsql;

-- =====================================================
-- Comments for documentation
-- =====================================================
COMMENT ON TABLE trigger_word_candidates IS 'All words tracked from Discord messages with frequency statistics';
COMMENT ON TABLE trigger_corpus IS 'Active trigger words that can initiate a MANIC MINUTE';
COMMENT ON TABLE manic_minute_events IS 'Historical record of all MANIC MINUTE events';
COMMENT ON TABLE manic_minute_topics IS 'Topics and responses generated for each MANIC MINUTE';

COMMENT ON FUNCTION update_word_frequency_stats IS 'Updates or inserts word frequency statistics';
COMMENT ON FUNCTION is_word_on_cooldown IS 'Checks if a trigger word is currently on cooldown';
COMMENT ON FUNCTION is_channel_on_cooldown IS 'Checks if a channel has recently had a MANIC MINUTE';
