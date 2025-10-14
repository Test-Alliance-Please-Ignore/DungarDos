# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Dungardos** is a Discord bot that indexes messages to PostgreSQL and uses LLM-powered personality analysis to emulate users. The bot captures message history from Discord servers (particularly EVE Online gaming communities) and provides AI-driven features for personality analysis, user simulation, and opinion generation.

## Architecture

### Core Components

1. **MessageIndexer** (`dungardos/indexer.py`) - Discord message capture and PostgreSQL storage
   - Handles real-time message indexing with buffered batch processing
   - Implements historical backfill via `!index_history` command with checkpoint/resume capability
   - Manages user data insertion separately to avoid database deadlocks
   - Sorts messages by user_id before batch insertion for consistent lock ordering

2. **UserEmulator** (`dungardos/emulator.py`) - LLM-powered user personality emulation
   - `!psychoanalyze @user` - Analyzes personality traits, communication style, and interests
   - `!ask @user <question>` - Generates responses as the user would say them
   - `!simulate @user` - Creates spontaneous messages in the user's style
   - `!opinion <topic>` - Generates bot opinions based on server message history

3. **PersonalityLLM** (`dungardos/llm.py`) - LLM abstraction layer
   - Supports both OpenAI and Anthropic providers (configurable)
   - Builds personality prompts from message history analysis
   - Handles token counting with tiktoken
   - Injects random "mood" variations for response variety

4. **DatabasePool** (`dungardos/database.py`) - PostgreSQL connection management
   - Manages asyncpg connection pooling (min=10, max=20)
   - Provides query methods: `get_messages_by_user_id()`, `get_messages_by_username()`, `analyze_user_message_statistics()`
   - Supports stratified sampling for representative message selection across time periods

5. **DiscordIndexerBot** (`dungardos/bot.py`) - Main bot class extending discord.ext.commands.Bot
   - Registers MessageIndexer and UserEmulator as cogs during setup_hook

### Database Schema

PostgreSQL schema defined in `sql/001-init.sql`:
- **discord_messages** - Core message table with full-text search indexes, JSONB metadata fields
- **discord_users** - User profile table with message counts and last_seen tracking
- **discord_attachments** - Separate table for file attachments with foreign keys
- **indexing_checkpoints** - Tracks historical indexing progress for resume capability

Key indexes optimized for user-based queries: `idx_discord_messages_user_id_created_at`, full-text search via GIN index on `to_tsvector('english', content)`.

### Configuration

Environment configuration in `dungardos/config.py`:
- `POSTGRES_URI` - PostgreSQL connection string (Neon serverless)
- `BOT_TOKEN` - Discord bot authentication token
- `ANTHROPIC_API_KEY` - For Claude API access
- `ALLOWED_CHANNELS` - Tuple of channel names to index (e.g., "general", "sudoers")
- `QUIET_MODE` - Boolean flag to disable bot responses

**WARNING**: `config.py` contains hardcoded secrets. These should be migrated to environment variables.

## Common Development Commands

**IMPORTANT**: This project uses `uv` as the package manager and task runner. ALL Python commands must be run through `uv run`, NOT directly with `python`. Never use `python` or `python3` directly.

### Running the Bot
```bash
# Run the main bot (using uv)
uv run python main.py

# Or any Python script
uv run python scripts/some_script.py
```

### Database Operations
The bot automatically creates tables on first run if using the schema from `sql/001-init.sql`. To manually initialize:
```bash
psql $POSTGRES_URI < sql/001-init.sql
```

### Discord Commands (Administrator Only)
- `!index_history <limit> [after] [before]` - Index historical messages from current channel
  - Example: `!index_history -1` (index all messages)
  - Example: `!index_history 1000 2024-01-01 2024-12-31` (date range)
  - Supports checkpoint/resume for interrupted indexing operations
- `!index_server <limit_per_channel>` - Index entire server (10 min cooldown)
- `!checkpoints [status]` - List indexing checkpoints (all/in_progress/completed/failed)
- `!pause_checkpoint <id>` - Pause an in-progress checkpoint
- `!cleanup_checkpoints <days>` - Delete old completed checkpoints

### User Emulation Commands
- `!psychoanalyze @user <message_count>` - Full personality analysis (default: 100 messages with stratified sampling)
- `!ask @user <question>` - Get response in user's style (2 min cooldown)
- `!simulate @user` - Generate spontaneous message (1 min cooldown)
- `!opinion <topic>` - Bot's opinion based on server messages (5 min cooldown)

## Key Implementation Details

### Batch Processing & Concurrency
- Messages buffered in-memory, flushed every 10 seconds or when batch_size (20) is reached
- **Critical**: Messages sorted by user_id before insertion to prevent PostgreSQL deadlocks
- Two-pass insertion: first insert all unique users, then insert messages
- Uses asyncpg transactions with explicit `async with conn.transaction()`

### Stratified Sampling Strategy
Used in `!psychoanalyze` to get representative messages across user's entire history rather than just recent messages. Implemented via SQL window functions (ROW_NUMBER, COUNT) to select evenly-spaced messages.

### LLM Provider Selection
PersonalityLLM supports both providers:
- **OpenAI**: Uses gpt-4-turbo-preview, tiktoken for token counting
- **Anthropic**: Uses claude-3-5-haiku-20241022, cl100k_base encoding as approximation
- Configurable via `LLM_PROVIDER` env var or constructor argument

### Message Filtering
- Skips messages from the bot itself (checks `message.author.id == bot.user.id`)
- Only indexes messages from ALLOWED_CHANNELS tuple
- Skips messages starting with "!" (bot commands)
- Implements soft deletes via `deleted_at` timestamp

## Python Environment

- **Python Version**: 3.14+ (specified in pyproject.toml)
- **Package Manager**: uv (see uv.lock)
- **Key Dependencies**:
  - discord.py (2.3.2+) for Discord API
  - asyncpg (0.30.0+) for PostgreSQL async operations
  - anthropic (0.69.0+) for Claude API
  - openai (2.3.0+) for OpenAI API
  - tiktoken (0.12.0+) for token counting
  - numpy (2.3.3+) for message statistics

## Development Notes

### Avoiding Deadlocks
The indexer previously experienced PostgreSQL deadlocks when multiple messages from different users were inserted concurrently. Solution: sort messages by user_id before processing to ensure consistent lock acquisition order (see dungardos/indexer.py:307, 593, 677, 811).

### Checkpoint System
Historical indexing can be interrupted and resumed. The `indexing_checkpoints` table tracks:
- Progress (messages_indexed, last_message_id, last_message_timestamp)
- Status (in_progress/completed/failed/paused)
- Performance metrics (avg_rate_msg_per_sec, total_db_time_seconds, rate_limited_count)

When resuming, the bot prompts user with ✅/❌ reactions to choose resume or fresh start.

### Personality Analysis Quality
- Minimum 20 messages required for meaningful personality modeling
- Uses stratified sampling to avoid recency bias
- Random "mood" injection adds variety to responses (see dungardos/llm.py:93-104)
- Temperature ranges: 0.7-0.8 for personality analysis, 0.9-0.95 for creative generation
