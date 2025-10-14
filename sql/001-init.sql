-- Create the main messages table for Discord server messages
CREATE TABLE IF NOT EXISTS discord_messages (
    -- Primary key
    message_id BIGINT PRIMARY KEY, -- Discord message IDs are snowflakes (64-bit integers)

    -- Core message data
    user_id BIGINT NOT NULL, -- Discord user ID (snowflake)
    username VARCHAR(256) NOT NULL, -- Current username at time of message
    user_discriminator VARCHAR(256), -- Discord discriminator (being phased out, nullable)
    user_display_name VARCHAR(256), -- Server nickname if set

    -- Channel and server information
    guild_id BIGINT NOT NULL, -- Discord server ID (snowflake)
    guild_name VARCHAR(256), -- Server name for reference
    channel_id BIGINT NOT NULL, -- Discord channel ID (snowflake)
    channel_name VARCHAR(256), -- Channel name for reference
    channel_type VARCHAR(256), -- 'text', 'voice', 'thread', etc.

    -- Message content
    content TEXT, -- The actual message text
    content_length INT GENERATED ALWAYS AS (LENGTH(content)) STORED, -- For analytics

    -- Timestamps
    created_at TIMESTAMP WITH TIME ZONE NOT NULL, -- When message was sent
    edited_at TIMESTAMP WITH TIME ZONE, -- Last edit timestamp (NULL if never edited)
    deleted_at TIMESTAMP WITH TIME ZONE, -- Soft delete timestamp
    indexed_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP, -- When we indexed it

    -- Message metadata
    message_type VARCHAR(256) DEFAULT 'default', -- 'default', 'reply', 'thread_starter', etc.
    is_pinned BOOLEAN DEFAULT FALSE,
    is_bot BOOLEAN DEFAULT FALSE, -- Whether the user is a bot
    has_attachments BOOLEAN DEFAULT FALSE,
    attachment_count INT DEFAULT 0,
    has_embeds BOOLEAN DEFAULT FALSE,
    embed_count INT DEFAULT 0,
    has_reactions BOOLEAN DEFAULT FALSE,
    reaction_count INT DEFAULT 0,
    mention_everyone BOOLEAN DEFAULT FALSE,
    mention_count INT DEFAULT 0, -- Number of user mentions

    -- Reply information
    reference_message_id BIGINT, -- If this is a reply, the message it replies to
    reference_user_id BIGINT, -- User ID of the message being replied to

    -- Thread information (if message is in a thread)
    thread_id BIGINT, -- Thread ID if message is in a thread
    thread_name VARCHAR(256),

    -- Additional metadata as JSONB for flexibility
    raw_data JSONB, -- Store the complete raw Discord message object
    attachments JSONB, -- Array of attachment objects
    embeds JSONB, -- Array of embed objects
    reactions JSONB, -- Reaction data
    mentions JSONB -- Mentioned users/roles/channels
);

-- INDEXES FOR OPTIMAL QUERY PERFORMANCE

-- Index for querying all messages from a specific user (most common pattern)
CREATE INDEX idx_discord_messages_user_id_created_at
    ON discord_messages(user_id, created_at DESC);

-- Index for querying messages from a user in a specific time frame
CREATE INDEX idx_discord_messages_user_id_created_at_range
    ON discord_messages(user_id, created_at DESC)
    WHERE deleted_at IS NULL; -- Exclude soft-deleted messages

-- Index for querying all messages in a specific time frame (across all users)
CREATE INDEX idx_discord_messages_created_at
    ON discord_messages(created_at DESC);

-- Additional useful indexes for Discord-specific queries

-- Index for channel-based queries
CREATE INDEX idx_discord_messages_channel_id_created_at
    ON discord_messages(channel_id, created_at DESC);

-- Index for server-based queries
CREATE INDEX idx_discord_messages_guild_id_created_at
    ON discord_messages(guild_id, created_at DESC);

-- Index for finding replies to a specific message
CREATE INDEX idx_discord_messages_reference_message_id
    ON discord_messages(reference_message_id)
    WHERE reference_message_id IS NOT NULL;

-- Index for thread messages
CREATE INDEX idx_discord_messages_thread_id
    ON discord_messages(thread_id)
    WHERE thread_id IS NOT NULL;

-- Index for bot messages (useful for filtering)
CREATE INDEX idx_discord_messages_is_bot
    ON discord_messages(is_bot)
    WHERE is_bot = TRUE;

-- Full-text search index on message content
CREATE INDEX idx_discord_messages_content_fts
    ON discord_messages
    USING gin(to_tsvector('english', content));

-- Partial indexes for common filtering scenarios

-- Index for non-deleted messages only (if you implement soft deletes)
CREATE INDEX idx_discord_messages_active
    ON discord_messages(created_at DESC)
    WHERE deleted_at IS NULL;

-- Index for messages with attachments
CREATE INDEX idx_discord_messages_has_attachments
    ON discord_messages(user_id, created_at DESC)
    WHERE has_attachments = TRUE;

-- JSONB indexes for searching within metadata
CREATE INDEX idx_discord_messages_raw_data
    ON discord_messages
    USING gin(raw_data);

-- Table for storing user information separately (optional but recommended)
CREATE TABLE IF NOT EXISTS discord_users (
    user_id BIGINT PRIMARY KEY,
    username VARCHAR(256) NOT NULL,
    discriminator VARCHAR(256),
    display_name VARCHAR(256),
    avatar_hash VARCHAR(256),
    is_bot BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE,
    first_seen TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    last_seen TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    message_count INT DEFAULT 0,
    user_data JSONB
);

-- Index for user lookups
CREATE INDEX idx_discord_users_username
    ON discord_users(username);

-- Table for storing attachments separately (optional)
CREATE TABLE IF NOT EXISTS discord_attachments (
    attachment_id BIGINT PRIMARY KEY,
    message_id BIGINT NOT NULL REFERENCES discord_messages(message_id) ON DELETE CASCADE,
    filename VARCHAR(256),
    file_size BIGINT,
    url TEXT,
    proxy_url TEXT,
    content_type VARCHAR(256),
    width INT,
    height INT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    attachment_data JSONB
);

-- Index for finding attachments by message
CREATE INDEX idx_discord_attachments_message_id
    ON discord_attachments(message_id);

-- Add foreign key constraints (optional, depending on your needs)
ALTER TABLE discord_messages
    ADD CONSTRAINT fk_discord_messages_user
    FOREIGN KEY (user_id)
    REFERENCES discord_users(user_id)
    ON DELETE CASCADE;

-- Indexing checkpoint table for resumable indexing operations
CREATE TABLE IF NOT EXISTS indexing_checkpoints (
    checkpoint_id SERIAL PRIMARY KEY,
    channel_id BIGINT NOT NULL,
    channel_name VARCHAR(256),
    guild_id BIGINT,
    guild_name VARCHAR(256),

    -- User who started the indexing
    started_by_user_id BIGINT NOT NULL,
    started_by_username VARCHAR(256) NOT NULL,

    -- Indexing parameters
    target_limit INT, -- NULL means no limit (infinite)
    after_datetime TIMESTAMP WITH TIME ZONE, -- Filter: messages after this time
    before_datetime TIMESTAMP WITH TIME ZONE, -- Filter: messages before this time

    -- Progress tracking
    messages_indexed INT DEFAULT 0,
    last_message_id BIGINT, -- Last message ID that was successfully indexed
    last_message_timestamp TIMESTAMP WITH TIME ZONE, -- Timestamp of last indexed message

    -- Status tracking
    status VARCHAR(50) NOT NULL DEFAULT 'in_progress', -- 'in_progress', 'completed', 'failed', 'paused'
    error_message TEXT, -- If failed, store the error

    -- Timing
    started_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    completed_at TIMESTAMP WITH TIME ZONE,

    -- Performance metrics
    avg_rate_msg_per_sec FLOAT, -- Average indexing rate
    total_db_time_seconds FLOAT, -- Total time spent on DB operations
    rate_limited_count INT DEFAULT 0 -- How many times we hit rate limits
);

-- Index for finding active checkpoints by channel
CREATE INDEX idx_indexing_checkpoints_channel_status
    ON indexing_checkpoints(channel_id, status);

-- Index for finding checkpoints by user
CREATE INDEX idx_indexing_checkpoints_user
    ON indexing_checkpoints(started_by_user_id);

-- Index for cleanup of old completed checkpoints
CREATE INDEX idx_indexing_checkpoints_completed_at
    ON indexing_checkpoints(completed_at);
