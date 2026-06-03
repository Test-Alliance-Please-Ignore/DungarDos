# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Dungardos** is a Discord bot that uses LLM-powered personality analysis to emulate users. The bot captures message history from Discord servers (particularly EVE Online gaming communities) and provides AI-driven features for personality analysis, user simulation, opinion generation, and spontaneous "manic minute" rants.

**Storage model**: The project originally stored all user messages in a PostgreSQL database. It has since been refactored so that the **primary storage layer is Cloudflare Vectorize** — a vector database — using **per-user and per-server indexes**. This design serves both retrieval quality (semantic RAG instead of recency-biased SQL sampling) and **user privacy** (each user's data is physically isolated in its own index and can be deleted wholesale). PostgreSQL is now optional and used for durable structured storage, analytics, and the Manic Minute trigger system.

## Architecture

### Storage Layers

The bot writes to up to two storage layers, controlled by config flags:

1. **Cloudflare Vectorize (primary)** — semantic vector storage for RAG retrieval.
   - **Per-user indexes**: `discord-messages-{user_id}` — one isolated index per user.
   - **Per-server indexes**: `discord-messages-server-{guild_id}` — one index per guild for server-wide queries (e.g. `!opinion`, Manic Minute). Can be disabled with `ENABLE_SERVER_VECTORIZE=false`.
2. **PostgreSQL (optional/secondary)** — durable structured storage, message statistics, and Manic Minute tables. Writes can be disabled entirely with `WRITE_TO_POSTGRES=false` to run in Vectorize-only mode.

### Core Components

1. **VectorizeClient** (`dungardos/vectorize.py`) — Cloudflare Vectorize abstraction (primary storage)
   - Manages per-user (`discord-messages-{user_id}`) and per-server (`discord-messages-server-{guild_id}`) indexes
   - `create_index_if_not_exists()` / `create_server_index_if_not_exists()` — lazy index creation with an in-memory existence cache; `warm_cache()` preloads existing indexes from the Cloudflare API on startup
   - Embeddings (768-dim): **local** via `sentence-transformers` (BAAI/bge-base-en-v1.5) by default, or **Cloudflare Workers AI** when `USE_LOCAL_EMBEDDINGS=false`. Batch generation uses a dedicated `ThreadPoolExecutor` (4 workers) for CPU-bound local embeddings; API calls are bounded by a 50-permit semaphore. Embeddings are validated for NaN/Inf/None.
   - `insert_messages()` / `insert_messages_to_server_index()` — group by user/guild, embed in batch, POST NDJSON to the Cloudflare V2 `/insert` endpoint
   - `query_relevant_messages()` / `query_server_messages()` — embed the query and POST to `/query` (topK, `returnMetadata="all"`); 404s return an empty list
   - `delete_user_index()` — deletes a user's entire Vectorize index (privacy / right-to-erasure)
   - Explicit memory management (`gc.collect()`, freeing large numpy arrays) after large batches

2. **MessageIndexer** (`dungardos/indexer.py`) — Discord message capture and storage
   - Real-time indexing with an in-memory buffer flushed every 10 seconds or when batch_size (20) is reached
   - Writes to Vectorize (per-user, and per-server when enabled) and optionally to PostgreSQL
   - Historical backfill via `!index_history` with checkpoint/resume capability
   - Sorts messages by user_id before any PostgreSQL batch insertion for consistent lock ordering (deadlock avoidance)

3. **UserEmulator** (`dungardos/emulator.py`) — LLM-powered user personality emulation
   - `!psychoanalyze @user [count]` — personality traits, communication style, and interests
   - `!ask @user <question>` — responds as the user would
   - `!simulate @user` — spontaneous message in the user's style
   - `!opinion <topic>` — bot opinion based on server-wide message history
   - Also listens for negative mentions of the bot (VADER sentiment) and occasionally fires back a dismissive comeback

4. **ManicMinute** (`dungardos/manic_minute.py`) — trigger-word rant system
   - Watches messages for words in an active, database-backed trigger "corpus"
   - On a trigger (with channel/word cooldowns and random probability), generates several related topics and rants on each using server-wide message context
   - Records events and per-topic responses in PostgreSQL (`manic_minute_events`, `manic_minute_topics`)
   - Helper modules: `corpus_manager.py`, `word_analyzer.py`

5. **PersonalityLLM** (`dungardos/llm.py`) — LLM abstraction layer
   - Supports **Cloudflare AI**, **OpenAI**, and **Anthropic** providers (configurable)
   - Optional RAG mode: queries Vectorize for the most relevant messages instead of dumping full history
   - Builds personality prompts from message-style analysis; injects random "mood" variations for variety
   - Token counting with tiktoken

6. **DatabasePool** (`dungardos/database.py`) — PostgreSQL connection management
   - asyncpg connection pool (min=10, max=20)
   - Query methods: `get_messages_by_user_id()`, `get_messages_by_username()`, `analyze_user_message_statistics()`
   - Stratified sampling for representative message selection across time periods

7. **DiscordIndexerBot** (`dungardos/bot.py`) — main bot class extending `discord.ext.commands.Bot`
   - Registers MessageIndexer, UserEmulator, and ManicMinute as cogs in `setup_hook`

## User Privacy

Privacy is the main driver behind the move to Vectorize. The mechanisms:

- **Per-user data isolation**: Each user's messages live in a dedicated Vectorize index (`discord-messages-{user_id}`). Because the index is private to one user, per-user queries need **no metadata filtering** — there is no shared table from which one user's data could leak into another's results.
- **Right to erasure**: `VectorizeClient.delete_user_index(user_id)` deletes a user's entire index in a single Cloudflare API call, cleanly removing all of their indexed content (404s are handled idempotently).
- **Minimal metadata**: Per-user indexes store only `content` and `created_at`. Per-server indexes add `user_id`, `username`, and `message_id` for attribution in server-wide responses — no broader profile data is embedded.
- **Per-server separation**: Server-wide content is kept in its own per-guild index, separate from personal indexes, and server indexing can be turned off entirely (`ENABLE_SERVER_VECTORIZE=false`).
- **Optional PostgreSQL**: The legacy central message store can be disabled with `WRITE_TO_POSTGRES=false`, so the bot can run with Vectorize as the only persistent store. When PostgreSQL is enabled, deletions are soft (`deleted_at`) and all reads filter `deleted_at IS NULL` by default.
- **Channel allow-list**: Only messages from `ALLOWED_CHANNELS` are captured; the bot's own messages and `!`-prefixed commands are skipped.

## Configuration

Environment configuration in `dungardos/config.py` (loaded via `.env`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `BOT_TOKEN` | — | Discord bot authentication token |
| `POSTGRES_URI` | — | PostgreSQL connection string (Neon serverless) |
| `ANTHROPIC_API_KEY` | — | Claude API access |
| `CLOUDFLARE_API_TOKEN` | — | Cloudflare API token (Vectorize + Workers AI) |
| `CLOUDFLARE_ACCOUNT_ID` | — | Cloudflare account ID |
| `USE_LOCAL_EMBEDDINGS` | `true` | Use local BAAI/bge model instead of Cloudflare Workers AI |
| `ENABLE_SERVER_VECTORIZE` | `true` | Maintain per-server indexes for server-wide queries |
| `WRITE_TO_POSTGRES` | `true` | Mirror messages into PostgreSQL (set `false` for Vectorize-only) |
| `QUIET_MODE` | `false` | Suppress bot responses |
| `ALLOWED_CHANNELS` | `("general", "sudoers")` | Channels to index |
| `TOKENIZERS_PARALLELISM` | `false` | Avoid HuggingFace fork warnings |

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
PostgreSQL is optional. To initialize the (legacy/secondary) schema and Manic Minute tables:
```bash
psql $POSTGRES_URI < sql/001-init.sql
psql $POSTGRES_URI < sql/002-manic-minute.sql
```

### Indexing Commands (Administrator Only)
- `!index_history <limit> [after] [before]` — index historical messages from the current channel
  - `!index_history -1` (all messages); `!index_history 1000 2024-01-01 2024-12-31` (date range)
  - Supports checkpoint/resume for interrupted runs
- `!index_server <limit_per_channel>` — index the entire server (cooldown)
- `!index_to_vectorize` / `!index_server_to_vectorize` — batch-index messages directly into Vectorize
- `!vectorize_info` — stats about Vectorize indexes
- `!debug_vectorize` — debug Vectorize operations
- `!clear_vectorize_cache` — clear the in-memory index-existence cache
- `!checkpoints [status]` — list indexing checkpoints (all/in_progress/completed/failed)
- `!pause_checkpoint <id>` / `!delete_checkpoint <id>` — manage a checkpoint
- `!cleanup_checkpoints <days>` — delete old completed checkpoints

### User Emulation Commands
- `!psychoanalyze @user [message_count]` — personality analysis (default 100 messages; uses semantic sampling via Vectorize). Min 10 messages.
- `!ask @user <question>` — respond in the user's style (2 min cooldown). Min 20 messages.
- `!simulate @user` — spontaneous message in the user's style (1 min cooldown). Min 20 messages.
- `!opinion <topic>` — bot opinion from server-wide history (5 min cooldown).

### Manic Minute Commands
- `!manic_corpus` / `!manic_stats` — inspect the active trigger corpus
- `!manic_add <word>` / `!manic_remove <word>` / `!manic_refresh` — manage the corpus
- `!manic_test <word>` / `!manic_classify <text>` — test triggering / sentiment classification
- `!manic_cooldowns` / `!manic_events` — inspect trigger cooldowns and recent events

## Key Implementation Details

### Retrieval (RAG vs. sampling)
- When a Vectorize client is available, emulation commands retrieve the most semantically relevant messages for the prompt/topic (per-user index for `!ask`/`!simulate`/`!psychoanalyze`, per-server index for `!opinion`).
- Without Vectorize, the bot falls back to PostgreSQL: stratified sampling for users and full-text (`tsvector`) search for topics. Responses note whether RAG or database sampling was used.

### Embeddings
- 768-dimension vectors. Local mode uses `sentence-transformers` (BAAI/bge-base-en-v1.5) on CPU via a `ThreadPoolExecutor`; remote mode uses Cloudflare Workers AI.
- Batch embedding is strongly preferred over per-message calls. Outputs are validated (NaN/Inf/None) before insertion.

### Batch Processing & Concurrency
- Messages buffered in-memory, flushed every 10 seconds or when batch_size (20) is reached.
- Vectorize inserts are grouped by user/guild and embedded in batches; concurrent Cloudflare calls are bounded by a semaphore.
- **PostgreSQL path only**: messages are sorted by user_id before insertion to prevent deadlocks (two-pass: insert unique users, then messages, inside explicit `async with conn.transaction()` blocks).

### LLM Provider Selection
PersonalityLLM supports three providers, selectable via constructor/config:
- **Cloudflare AI**: `meta/llama-3.1-8b-instruct-fast` via an `AsyncOpenAI` client pointed at the Cloudflare base URL
- **OpenAI**: `gpt-4-turbo-preview`, tiktoken for token counting
- **Anthropic**: `claude-3-5-haiku-20241022`, cl100k_base encoding as a token-count approximation
- Generation uses temperatures ~0.8 for emulation and ~0.9 for creative output, with presence/frequency penalties on the OpenAI-compatible providers.

### Message Filtering
- Skips the bot's own messages and `!`-prefixed commands
- Only indexes messages from the `ALLOWED_CHANNELS` tuple
- Soft deletes via `deleted_at` (PostgreSQL path)

### Checkpoint System
Historical indexing can be interrupted and resumed. The `indexing_checkpoints` table tracks progress (messages_indexed, last_message_id/timestamp), status (in_progress/completed/failed/paused), and performance metrics (avg rate, db time, rate-limit count). On resume, the bot prompts with ✅/❌ reactions to resume or start fresh.

### Personality Analysis Quality
- Min ~10–20 messages depending on command for meaningful modeling
- Vectorize semantic sampling (or stratified SQL sampling as fallback) avoids recency bias
- Random "mood" injection adds variety to responses
- Temperatures: ~0.7–0.8 for analysis, ~0.9 for creative generation

## Database Schema (secondary)

> PostgreSQL is no longer the primary store; it became secondary when Vectorize was introduced. Retained for durable structured storage, analytics, and Manic Minute.

PostgreSQL schema in `sql/001-init.sql`:
- **discord_messages** — core message table with full-text search indexes and JSONB metadata
- **discord_users** — user profiles with message counts and last_seen tracking
- **discord_attachments** — file attachments with foreign keys
- **indexing_checkpoints** — historical indexing progress for resume capability

Manic Minute tables in `sql/002-manic-minute.sql`:
- **manic_minute_events** — recorded trigger events (trigger_word, user, channel, duration)
- **manic_minute_topics** — per-topic generated responses and generation times

Key indexes: `idx_discord_messages_user_id_created_at`, full-text GIN index on `to_tsvector('english', content)`.

## Python Environment

- **Python Version**: 3.14+ (see `pyproject.toml`)
- **Package Manager**: uv (see `uv.lock`)
- **Key Dependencies**:
  - `discord` (2.3.2+) — Discord API
  - `cloudflare` (3.0.0+) — Vectorize + Workers AI
  - `sentence-transformers` (3.0.0+) + `torch` (2.0.0+) — local embeddings
  - `asyncpg` (0.30.0+) — PostgreSQL async operations
  - `anthropic` (0.69.0+), `openai` (2.3.0+) — LLM providers
  - `tiktoken` (0.12.0+) — token counting
  - `vadersentiment` (3.3.2+) — sentiment analysis (negative-mention handling)
  - `numpy` (2.3.3+) — embedding/array handling
  - `dotenv` — environment loading
