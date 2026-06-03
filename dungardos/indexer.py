"""
Discord message indexing cog for capturing and storing messages
"""

import asyncio
import json
import logging
from datetime import datetime, timedelta, timezone

import asyncpg
import discord
from discord.ext import commands, tasks

from dungardos.config import (
    ALLOWED_CHANNELS,
    CLOUDFLARE_API_TOKEN,
    CLOUDFLARE_ACCOUNT_ID,
    USE_LOCAL_EMBEDDINGS,
    ENABLE_SERVER_VECTORIZE,
    WRITE_TO_POSTGRES,
)
from dungardos.database import DatabasePool

logger = logging.getLogger(__name__)

# Optionally import Vectorize if credentials are set
VECTORIZE_ENABLED = bool(CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID)
if VECTORIZE_ENABLED:
    try:
        from dungardos.vectorize import VectorizeClient

        logger.info("Vectorize integration enabled")
    except ImportError as e:
        logger.warning(f"Vectorize integration disabled due to import error: {e}")
        VECTORIZE_ENABLED = False
else:
    logger.info("Vectorize integration disabled (credentials not set)")


class MessageIndexer(commands.Cog):
    """Cog for indexing Discord messages to PostgreSQL"""

    def __init__(self, bot: commands.Bot, db_pool: DatabasePool):
        self.bot = bot
        self.db_pool = db_pool
        self.message_buffer: list[discord.Message] = []
        self.buffer_lock = asyncio.Lock()
        self.batch_size = 20  # Insert messages in batches (reduced from 100 to minimize lock contention)
        self.flush_interval = 10  # Flush buffer every 10 seconds

        # Initialize Vectorize client if enabled
        self.vectorize_client = None
        if VECTORIZE_ENABLED:
            try:
                self.vectorize_client = VectorizeClient()
                logger.info("Vectorize client initialized for real-time indexing")
            except Exception as e:
                logger.error(f"Failed to initialize Vectorize client: {e}")
                self.vectorize_client = None

        # Start the batch processor
        self.batch_processor.start()

    async def cog_unload(self):
        """Clean up when cog is unloaded"""
        self.batch_processor.cancel()
        if self.vectorize_client:
            await self.vectorize_client.close()

    @tasks.loop(seconds=10)
    async def batch_processor(self):
        """Periodically flush the message buffer to the database"""
        await self.flush_message_buffer()

    @batch_processor.before_loop
    async def before_batch_processor(self):
        """Wait for the bot to be ready before starting the batch processor"""
        await self.bot.wait_until_ready()

        # Warm the Vectorize cache on startup
        if self.vectorize_client:
            logger.info("Warming Vectorize index cache...")
            await self.vectorize_client.warm_cache()

    async def insert_user_if_not_exists(
        self, user: discord.User, conn: asyncpg.Connection
    ):
        """Insert or update user information (without incrementing message_count to avoid deadlocks)"""
        try:
            await conn.execute(
                """
                INSERT INTO discord_users (
                    user_id, username, discriminator, display_name,
                    avatar_hash, is_bot, created_at, first_seen, last_seen
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                ON CONFLICT (user_id) DO UPDATE SET
                    username = EXCLUDED.username,
                    discriminator = EXCLUDED.discriminator,
                    display_name = EXCLUDED.display_name,
                    avatar_hash = EXCLUDED.avatar_hash,
                    last_seen = EXCLUDED.last_seen
            """,
                user.id,
                user.name,
                user.discriminator if user.discriminator != "0" else None,
                user.display_name if hasattr(user, "display_name") else user.name,
                str(user.avatar) if user.avatar else None,
                user.bot,
                user.created_at.replace(tzinfo=timezone.utc),
                datetime.now(timezone.utc),
                datetime.now(timezone.utc),
            )
        except Exception as e:
            logger.error(f"Failed to insert/update user {user.id}: {e}")

    async def _insert_message_only(
        self, message: discord.Message, conn: asyncpg.Connection
    ):
        """Insert a message without handling user insertion (assumes user already exists)"""
        try:
            if self.bot.user and message.author.id == self.bot.user.id:
                return

            if (
                isinstance(message.channel, discord.TextChannel)
                and message.channel.name not in ALLOWED_CHANNELS
            ):
                return

            if message.content.startswith("!"):
                return

            # Prepare message data
            guild = message.guild
            channel = message.channel

            # Handle different channel types
            channel_type = str(channel.type) if hasattr(channel, "type") else "unknown"
            channel_name = channel.name if hasattr(channel, "name") else None

            # Thread information
            thread_id = None
            thread_name = None
            if isinstance(channel, discord.Thread):
                thread_id = channel.id
                thread_name = channel.name

            # Reply information
            reference_message_id = None
            reference_user_id = None
            if message.reference:
                reference_message_id = message.reference.message_id
                if message.reference.resolved and hasattr(
                    message.reference.resolved, "author"
                ):
                    reference_user_id = message.reference.resolved.author.id

            # Prepare attachments data
            attachments_data = None
            if message.attachments:
                attachments_data = json.dumps(
                    [
                        {
                            "id": att.id,
                            "filename": att.filename,
                            "size": att.size,
                            "url": att.url,
                            "proxy_url": att.proxy_url,
                            "content_type": att.content_type,
                            "width": att.width,
                            "height": att.height,
                        }
                        for att in message.attachments
                    ]
                )

            # Prepare embeds data
            embeds_data = None
            if message.embeds:
                embeds_data = json.dumps([embed.to_dict() for embed in message.embeds])

            # Prepare mentions data
            mentions_data = None
            if message.mentions or message.role_mentions or message.channel_mentions:
                mentions_data = json.dumps(
                    {
                        "users": [u.id for u in message.mentions],
                        "roles": [r.id for r in message.role_mentions],
                        "channels": [c.id for c in message.channel_mentions],
                    }
                )

            # Prepare raw data (excluding content for privacy/size)
            raw_data = json.dumps(
                {
                    "id": message.id,
                    "channel_id": channel.id,
                    "guild_id": guild.id if guild else None,
                    "author_id": message.author.id,
                    "created_at": message.created_at.isoformat(),
                    "edited_at": (
                        message.edited_at.isoformat() if message.edited_at else None
                    ),
                    "tts": message.tts,
                    "mention_everyone": message.mention_everyone,
                    "pinned": message.pinned,
                    "type": str(message.type),
                    "flags": message.flags.value if message.flags else 0,
                    "message_reference": (
                        {
                            "message_id": message.reference.message_id,
                            "channel_id": message.reference.channel_id,
                            "guild_id": message.reference.guild_id,
                        }
                        if message.reference
                        else None
                    ),
                }
            )

            # Insert the message
            await conn.execute(
                """
                INSERT INTO discord_messages (
                    message_id, user_id, username, user_discriminator, user_display_name,
                    guild_id, guild_name, channel_id, channel_name, channel_type,
                    content, created_at, edited_at, deleted_at, indexed_at,
                    message_type, is_pinned, is_bot, has_attachments, attachment_count,
                    has_embeds, embed_count, has_reactions, reaction_count,
                    mention_everyone, mention_count, reference_message_id, reference_user_id,
                    thread_id, thread_name, raw_data, attachments, embeds, reactions, mentions
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10,
                    $11, $12, $13, $14, $15, $16, $17, $18, $19, $20,
                    $21, $22, $23, $24, $25, $26, $27, $28, $29, $30,
                    $31, $32, $33, $34, $35
                )
                ON CONFLICT (message_id) DO UPDATE SET
                    content = EXCLUDED.content,
                    edited_at = EXCLUDED.edited_at,
                    is_pinned = EXCLUDED.is_pinned,
                    has_reactions = EXCLUDED.has_reactions,
                    reaction_count = EXCLUDED.reaction_count,
                    raw_data = EXCLUDED.raw_data,
                    reactions = EXCLUDED.reactions
            """,
                message.id,  # $1
                message.author.id,  # $2
                message.author.name,  # $3
                (
                    message.author.discriminator
                    if message.author.discriminator != "0"
                    else None
                ),  # $4
                (
                    message.author.display_name
                    if hasattr(message.author, "display_name")
                    else message.author.name
                ),  # $5
                guild.id if guild else None,  # $6
                guild.name if guild else None,  # $7
                channel.id,  # $8
                channel_name,  # $9
                channel_type,  # $10
                message.content,  # $11
                message.created_at.replace(tzinfo=timezone.utc),  # $12
                (
                    message.edited_at.replace(tzinfo=timezone.utc)
                    if message.edited_at
                    else None
                ),  # $13
                None,  # deleted_at $14
                datetime.now(timezone.utc),  # indexed_at $15
                str(message.type),  # $16
                message.pinned,  # $17
                message.author.bot,  # $18
                len(message.attachments) > 0,  # $19
                len(message.attachments),  # $20
                len(message.embeds) > 0,  # $21
                len(message.embeds),  # $22
                len(message.reactions) > 0,  # $23
                len(message.reactions),  # $24
                message.mention_everyone,  # $25
                len(message.mentions),  # $26
                reference_message_id,  # $27
                reference_user_id,  # $28
                thread_id,  # $29
                thread_name,  # $30
                raw_data,  # $31
                attachments_data,  # $32
                embeds_data,  # $33
                None,  # reactions (will be updated separately) $34
                mentions_data,  # $35
            )

            # Insert attachments into separate table
            if message.attachments:
                for attachment in message.attachments:
                    await conn.execute(
                        """
                        INSERT INTO discord_attachments (
                            attachment_id, message_id, filename, file_size,
                            url, proxy_url, content_type, width, height
                        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                        ON CONFLICT (attachment_id) DO NOTHING
                    """,
                        attachment.id,
                        message.id,
                        attachment.filename,
                        attachment.size,
                        attachment.url,
                        attachment.proxy_url,
                        attachment.content_type,
                        attachment.width,
                        attachment.height,
                    )

            logger.debug(f"Indexed message {message.id} from {message.author.name}")

        except Exception as e:
            logger.error(f"Failed to process message {message.id}: {e}")
            raise

    async def process_message(self, message: discord.Message, conn: asyncpg.Connection):
        """Process a single message for insertion (includes user insertion)"""
        # First, ensure the user exists
        await self.insert_user_if_not_exists(message.author, conn)
        # Then insert the message
        await self._insert_message_only(message, conn)

    async def _index_messages_to_vectorize(self, messages: list[discord.Message]):
        """
        Asynchronously index messages to Vectorize (non-blocking)
        This runs in the background and doesn't block database operations

        Indexes to BOTH:
        - Per-user indexes (for personality modeling)
        - Per-server indexes (for opinion/manic minute features)
        """
        if not self.vectorize_client:
            return

        try:
            # Convert Discord messages to format expected by Vectorize
            user_index_messages = []
            server_index_messages = []

            for msg in messages:
                # Skip bot messages and commands
                if msg.author.bot or msg.content.startswith("!"):
                    continue

                # Skip empty messages
                if not msg.content or len(msg.content.strip()) < 3:
                    continue

                # Skip messages without guild (DMs)
                if not msg.guild:
                    continue

                # Format for per-user index
                user_index_messages.append(
                    {
                        "id": msg.id,
                        "user_id": msg.author.id,
                        "content": msg.content,
                        "created_at": msg.created_at,
                    }
                )

                # Format for per-server index (includes guild_id and username)
                server_index_messages.append(
                    {
                        "id": msg.id,
                        "user_id": msg.author.id,
                        "guild_id": msg.guild.id,
                        "username": msg.author.name,
                        "content": msg.content,
                        "created_at": msg.created_at,
                    }
                )

            # Index to both per-user and per-server indexes in parallel
            if user_index_messages or server_index_messages:
                tasks = []

                # Always index to per-user indexes
                if user_index_messages:
                    tasks.append(self.vectorize_client.insert_messages(user_index_messages))

                # Conditionally index to per-server indexes based on config
                if server_index_messages and ENABLE_SERVER_VECTORIZE:
                    tasks.append(self.vectorize_client.insert_messages_to_server_index(server_index_messages))

                # Run both indexing operations in parallel
                await asyncio.gather(*tasks, return_exceptions=True)

                if ENABLE_SERVER_VECTORIZE:
                    logger.debug(
                        f"Indexed {len(user_index_messages)} messages to per-user indexes "
                        f"and {len(server_index_messages)} messages to per-server indexes"
                    )
                else:
                    logger.debug(
                        f"Indexed {len(user_index_messages)} messages to per-user indexes "
                        f"(server indexing disabled)"
                    )

        except Exception as e:
            # Don't let Vectorize errors break message indexing
            logger.error(f"Failed to index messages to Vectorize: {e}")

    async def flush_message_buffer(self):
        """Flush the message buffer to the database"""
        async with self.buffer_lock:
            if not self.message_buffer:
                return

            messages_to_process = self.message_buffer.copy()
            self.message_buffer.clear()

        if not messages_to_process:
            return

        # Sort messages by user_id to ensure consistent lock ordering and reduce deadlocks
        messages_to_process.sort(key=lambda m: m.author.id)

        logger.info(f"Flushing {len(messages_to_process)} messages")

        try:
            # Write to PostgreSQL only if enabled
            if WRITE_TO_POSTGRES:
                async with self.db_pool.acquire() as conn:
                    async with conn.transaction():
                        for message in messages_to_process:
                            await self.process_message(message, conn)
                logger.info(f"Successfully flushed {len(messages_to_process)} messages to PostgreSQL")
            else:
                logger.info(f"Skipping PostgreSQL write (WRITE_TO_POSTGRES=False)")

            # Index to Vectorize asynchronously (don't block on this)
            if self.vectorize_client:
                asyncio.create_task(
                    self._index_messages_to_vectorize(messages_to_process)
                )

        except Exception as e:
            logger.error(f"Failed to flush message buffer: {e}")
            # Re-add messages to buffer for retry (only if PostgreSQL writes are enabled)
            if WRITE_TO_POSTGRES:
                async with self.buffer_lock:
                    self.message_buffer.extend(messages_to_process)

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        """Handle new messages"""
        # Skip messages from DMs if configured
        if not message.guild:
            return

        async with self.buffer_lock:
            self.message_buffer.append(message)

            # Flush if buffer is full
            if len(self.message_buffer) >= self.batch_size:
                asyncio.create_task(self.flush_message_buffer())

    @commands.Cog.listener()
    async def on_message_edit(self, before: discord.Message, after: discord.Message):
        """Handle message edits with explicit transaction"""
        if not after.guild:
            return

        try:
            async with self.db_pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        """
                        UPDATE discord_messages
                        SET content = $2,
                            edited_at = $3,
                            raw_data = jsonb_set(raw_data, '{edited_at}', $4::jsonb)
                        WHERE message_id = $1
                    """,
                        after.id,
                        after.content,
                        (
                            after.edited_at.replace(tzinfo=timezone.utc)
                            if after.edited_at
                            else datetime.now(timezone.utc)
                        ),
                        json.dumps(
                            after.edited_at.isoformat()
                            if after.edited_at
                            else datetime.now(timezone.utc).isoformat()
                        ),
                    )
                    logger.debug(f"Updated edited message {after.id}")
        except Exception as e:
            logger.error(f"Failed to update edited message {after.id}: {e}")

    @commands.Cog.listener()
    async def on_message_delete(self, message: discord.Message):
        """Handle message deletions (soft delete) with explicit transaction"""
        if not message.guild:
            return

        try:
            async with self.db_pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(
                        """
                        UPDATE discord_messages
                        SET deleted_at = $2
                        WHERE message_id = $1
                    """,
                        message.id,
                        datetime.now(timezone.utc),
                    )
                    logger.debug(f"Soft deleted message {message.id}")
        except Exception as e:
            logger.error(f"Failed to soft delete message {message.id}: {e}")

    # Reaction logging disabled - not needed for current functionality
    # @commands.Cog.listener()
    # async def on_raw_reaction_add(self, payload: discord.RawReactionActionEvent):
    #     """Handle reaction additions using atomic JSONB operations to avoid deadlocks"""
    #     pass

    @commands.command(name="index_history")
    @commands.has_role("admin")
    async def index_history(
        self,
        ctx: commands.Context,
        limit: int = 1000,
        after: str | None = None,
        before: str | None = None,
    ):
        """
        Index historical messages from the current channel with optional time filtering

        Args:
            limit: Maximum number of messages to index (use -1 for infinite)
            after: ISO date string (YYYY-MM-DD) - only index messages after this date
            before: ISO date string (YYYY-MM-DD) - only index messages before this date

        Examples:
            !index_history 1000                      # Index last 1000 messages
            !index_history -1                        # Index all messages (infinite)
            !index_history 1000 2024-01-01           # All messages after date (infinite)
            !index_history 1000 2024-01-01 2024-12-31  # All messages in date range (infinite)
        """
        channel = ctx.channel

        # Parse date strings
        after_datetime = None
        before_datetime = None

        try:
            if after:
                after_datetime = datetime.fromisoformat(after).replace(
                    tzinfo=timezone.utc
                )
            if before:
                before_datetime = datetime.fromisoformat(before).replace(
                    tzinfo=timezone.utc
                )
        except ValueError as e:
            await ctx.send(
                f"❌ Invalid date format. Please use YYYY-MM-DD format. Error: {e}"
            )
            return

        # Handle limit: -1 means infinite, or if date range is specified
        if limit == -1 or after_datetime or before_datetime:
            limit = None

        # Build status message
        time_filter_msg = ""
        limit_msg = f"up to {limit} messages" if limit else "all messages"

        if after_datetime and before_datetime:
            time_filter_msg = f" between {after} and {before}"
        elif after_datetime:
            time_filter_msg = f" after {after}"
        elif before_datetime:
            time_filter_msg = f" before {before}"

        # Check for existing in-progress checkpoint for this channel
        checkpoint_id = None
        resume_from_message_id = None
        resume_count = 0

        async with self.db_pool.acquire() as conn:
            existing_checkpoint = await conn.fetchrow(
                """
                SELECT checkpoint_id, messages_indexed, last_message_id, last_message_timestamp
                FROM indexing_checkpoints
                WHERE channel_id = $1 AND status = 'in_progress'
                ORDER BY started_at DESC
                LIMIT 1
                """,
                channel.id,
            )

            if existing_checkpoint:
                # Ask user if they want to resume
                resume_msg = await ctx.send(
                    f"⚠️ Found existing in-progress indexing checkpoint with **{existing_checkpoint['messages_indexed']:,}** messages indexed.\n"
                    f"React with ✅ to resume or ❌ to start fresh (will mark old checkpoint as paused)."
                )
                await resume_msg.add_reaction("✅")
                await resume_msg.add_reaction("❌")

                def check(reaction, user):
                    return (
                        user == ctx.author
                        and str(reaction.emoji) in ["✅", "❌"]
                        and reaction.message.id == resume_msg.id
                    )

                try:
                    reaction, user = await self.bot.wait_for(
                        "reaction_add", timeout=30.0, check=check
                    )

                    if str(reaction.emoji) == "✅":
                        # Resume from checkpoint
                        checkpoint_id = existing_checkpoint["checkpoint_id"]
                        resume_from_message_id = existing_checkpoint["last_message_id"]
                        resume_count = existing_checkpoint["messages_indexed"]
                        await resume_msg.edit(
                            content=f"✅ Resuming from checkpoint at **{resume_count:,}** messages..."
                        )
                    else:
                        # Mark old checkpoint as paused and start fresh
                        await conn.execute(
                            """
                            UPDATE indexing_checkpoints
                            SET status = 'paused', updated_at = $1
                            WHERE checkpoint_id = $2
                            """,
                            datetime.now(timezone.utc),
                            existing_checkpoint["checkpoint_id"],
                        )
                        await resume_msg.edit(content="🔄 Starting fresh indexing...")
                except asyncio.TimeoutError:
                    await resume_msg.edit(
                        content="⏱️ Timeout - starting fresh indexing..."
                    )
                    await conn.execute(
                        """
                        UPDATE indexing_checkpoints
                        SET status = 'paused', updated_at = $1
                        WHERE checkpoint_id = $2
                        """,
                        datetime.now(timezone.utc),
                        existing_checkpoint["checkpoint_id"],
                    )

            # Create new checkpoint if not resuming
            if checkpoint_id is None:
                checkpoint_id = await conn.fetchval(
                    """
                    INSERT INTO indexing_checkpoints (
                        channel_id, channel_name, guild_id, guild_name,
                        started_by_user_id, started_by_username,
                        target_limit, after_datetime, before_datetime,
                        status
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, 'in_progress')
                    RETURNING checkpoint_id
                    """,
                    channel.id,
                    channel.name,
                    channel.guild.id if channel.guild else None,
                    channel.guild.name if channel.guild else None,
                    ctx.author.id,
                    ctx.author.name,
                    limit,
                    after_datetime,
                    before_datetime,
                )

        progress_msg = await ctx.send(
            f"Starting to index {limit_msg} from {channel.mention}{time_filter_msg}... (Checkpoint ID: {checkpoint_id})"
        )

        count = resume_count
        messages = []
        last_update = 0
        update_interval = 100  # Update progress every 100 messages
        fetch_start = datetime.now(timezone.utc)
        total_fetch_time = 0
        total_db_time = 0
        rate_limited_count = 0
        last_indexed_message_id = resume_from_message_id
        last_indexed_timestamp = None

        try:
            # Use Discord API's time filtering
            async for message in channel.history(
                limit=limit,
                after=after_datetime,
                before=before_datetime,
                oldest_first=False,
            ):
                # Skip messages we've already processed (when resuming)
                if resume_from_message_id and message.id >= resume_from_message_id:
                    continue

                if message.content.startswith("!"):
                    continue

                messages.append(message)
                count += 1
                last_indexed_message_id = message.id
                last_indexed_timestamp = message.created_at

                # Process in batches
                if len(messages) >= self.batch_size:
                    # Sort by user_id for consistent lock ordering
                    messages.sort(key=lambda m: m.author.id)

                    # Time database operations
                    db_start = datetime.now(timezone.utc)

                    # Process messages in the batch
                    async with self.db_pool.acquire() as conn:
                        # Group messages by user to minimize user inserts
                        users_seen = set()
                        async with conn.transaction():
                            # First pass: insert all unique users
                            for msg in messages:
                                if msg.author.id not in users_seen:
                                    await self.insert_user_if_not_exists(
                                        msg.author, conn
                                    )
                                    users_seen.add(msg.author.id)

                            # Second pass: insert all messages (without user inserts)
                            for msg in messages:
                                await self._insert_message_only(msg, conn)

                    db_time = (datetime.now(timezone.utc) - db_start).total_seconds()
                    total_db_time += db_time

                    # Update checkpoint after each batch
                    async with self.db_pool.acquire() as conn:
                        await conn.execute(
                            """
                            UPDATE indexing_checkpoints
                            SET messages_indexed = $1,
                                last_message_id = $2,
                                last_message_timestamp = $3,
                                updated_at = $4,
                                total_db_time_seconds = $5,
                                rate_limited_count = $6
                            WHERE checkpoint_id = $7
                            """,
                            count,
                            last_indexed_message_id,
                            last_indexed_timestamp,
                            datetime.now(timezone.utc),
                            total_db_time,
                            rate_limited_count,
                            checkpoint_id,
                        )

                    logger.info(
                        f"Indexed batch of {len(messages)} messages from {channel.name} (DB time: {db_time:.2f}s)"
                    )
                    messages.clear()

                    # Update progress message periodically
                    if count - last_update >= update_interval:
                        try:
                            elapsed = (
                                datetime.now(timezone.utc) - fetch_start
                            ).total_seconds()
                            rate = count / elapsed if elapsed > 0 else 0

                            if limit:
                                progress_pct = (count / limit) * 100
                                await progress_msg.edit(
                                    content=f"📊 Indexing progress: **{count:,}** / **{limit:,}** messages ({progress_pct:.1f}%) - {rate:.1f} msg/s"
                                )
                            else:
                                await progress_msg.edit(
                                    content=f"📊 Indexing progress: **{count:,}** messages indexed... ({rate:.1f} msg/s)"
                                )
                            last_update = count
                        except discord.errors.NotFound:
                            # Message was deleted, continue without updates
                            pass
                        except discord.errors.HTTPException as e:
                            if e.status == 429:
                                rate_limited_count += 1
                                logger.warning(
                                    f"Rate limited while updating progress message (count: {rate_limited_count})"
                                )
                            pass

            # Process remaining messages
            if messages:
                # Sort by user_id for consistent lock ordering
                messages.sort(key=lambda m: m.author.id)

                db_start = datetime.now(timezone.utc)
                async with self.db_pool.acquire() as conn:
                    # Group messages by user to minimize user inserts
                    users_seen = set()
                    async with conn.transaction():
                        # First pass: insert all unique users
                        for msg in messages:
                            if msg.author.id not in users_seen:
                                await self.insert_user_if_not_exists(msg.author, conn)
                                users_seen.add(msg.author.id)

                        # Second pass: insert all messages (without user inserts)
                        for msg in messages:
                            await self._insert_message_only(msg, conn)
                db_time = (datetime.now(timezone.utc) - db_start).total_seconds()
                total_db_time += db_time

            # Calculate final stats
            total_time = (datetime.now(timezone.utc) - fetch_start).total_seconds()
            avg_rate = count / total_time if total_time > 0 else 0

            logger.info(
                f"Indexing complete: {count} messages in {total_time:.1f}s "
                f"(avg {avg_rate:.1f} msg/s, DB time: {total_db_time:.1f}s, "
                f"rate limited: {rate_limited_count} times)"
            )

            # Mark checkpoint as completed
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE indexing_checkpoints
                    SET status = 'completed',
                        messages_indexed = $1,
                        last_message_id = $2,
                        last_message_timestamp = $3,
                        completed_at = $4,
                        updated_at = $4,
                        avg_rate_msg_per_sec = $5,
                        total_db_time_seconds = $6,
                        rate_limited_count = $7
                    WHERE checkpoint_id = $8
                    """,
                    count,
                    last_indexed_message_id,
                    last_indexed_timestamp,
                    datetime.now(timezone.utc),
                    avg_rate,
                    total_db_time,
                    rate_limited_count,
                    checkpoint_id,
                )

            await progress_msg.edit(
                content=f"✅ Successfully indexed **{count:,}** messages from {channel.mention}{time_filter_msg} ({avg_rate:.1f} msg/s)"
            )

        except Exception as e:
            logger.error(f"Failed to index history: {e}", exc_info=True)

            # Mark checkpoint as failed
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE indexing_checkpoints
                    SET status = 'failed',
                        error_message = $1,
                        updated_at = $2,
                        messages_indexed = $3,
                        last_message_id = $4,
                        last_message_timestamp = $5
                    WHERE checkpoint_id = $6
                    """,
                    str(e),
                    datetime.now(timezone.utc),
                    count,
                    last_indexed_message_id,
                    last_indexed_timestamp,
                    checkpoint_id,
                )

            await ctx.send(
                f"❌ Error indexing messages: {e}\nCheckpoint ID {checkpoint_id} saved for potential resume."
            )

    @index_history.error
    async def index_history_error(self, ctx: commands.Context, error):
        """Handle errors for index_history command"""
        if isinstance(error, commands.CommandOnCooldown):
            minutes = int(error.retry_after // 60)
            seconds = int(error.retry_after % 60)

            if minutes > 0:
                time_str = f"{minutes}m {seconds}s"
            else:
                time_str = f"{seconds}s"

            embed = discord.Embed(
                title="⏱️ Cooldown Active",
                description=f"You can use `!index_history` again in **{time_str}**",
                color=discord.Color.orange(),
            )
            await ctx.message.reply(embed=embed, delete_after=10)

    @commands.command(name="index_server")
    @commands.has_role("admin")
    @commands.cooldown(
        1, 600, commands.BucketType.guild
    )  # 1 use per 10 minutes per server
    async def index_server(self, ctx: commands.Context, limit_per_channel: int = 1000):
        """Index all messages from the entire server"""
        await ctx.send(
            f"Starting to index entire server (up to {limit_per_channel} messages per channel)..."
        )

        total_count = 0

        for channel in ctx.guild.text_channels:
            try:
                # Check if bot can read the channel
                if not channel.permissions_for(ctx.guild.me).read_messages:
                    continue

                count = 0
                messages = []

                async for message in channel.history(limit=limit_per_channel):
                    messages.append(message)
                    count += 1

                    if len(messages) >= self.batch_size:
                        # Sort by user_id for consistent lock ordering
                        messages.sort(key=lambda m: m.author.id)

                        if WRITE_TO_POSTGRES:
                            async with self.db_pool.acquire() as conn:
                                async with conn.transaction():
                                    for msg in messages:
                                        await self.process_message(msg, conn)

                        # Index to Vectorize
                        if self.vectorize_client:
                            await self._index_messages_to_vectorize(messages)

                        messages.clear()

                # Process remaining messages
                if messages:
                    # Sort by user_id for consistent lock ordering
                    messages.sort(key=lambda m: m.author.id)

                    if WRITE_TO_POSTGRES:
                        async with self.db_pool.acquire() as conn:
                            async with conn.transaction():
                                for msg in messages:
                                    await self.process_message(msg, conn)

                    # Index to Vectorize
                    if self.vectorize_client:
                        await self._index_messages_to_vectorize(messages)

                total_count += count
                logger.info(f"Indexed {count} messages from #{channel.name}")

            except Exception as e:
                logger.error(f"Failed to index channel {channel.name}: {e}")

        await ctx.send(
            f"Successfully indexed {total_count} messages from the entire server"
        )

    @index_server.error
    async def index_server_error(self, ctx: commands.Context, error):
        """Handle errors for index_server command"""
        if isinstance(error, commands.CommandOnCooldown):
            minutes = int(error.retry_after // 60)
            seconds = int(error.retry_after % 60)

            if minutes > 0:
                time_str = f"{minutes}m {seconds}s"
            else:
                time_str = f"{seconds}s"

            embed = discord.Embed(
                title="⏱️ Cooldown Active",
                description=f"The entire server can use `!index_server` again in **{time_str}**",
                color=discord.Color.orange(),
            )
            await ctx.message.reply(embed=embed, delete_after=10)

    @commands.command(name="checkpoints")
    @commands.has_role("admin")
    async def list_checkpoints(self, ctx: commands.Context, status: str = "all"):
        """
        List indexing checkpoints

        Args:
            status: Filter by status - 'all', 'in_progress', 'completed', 'failed', 'paused'

        Usage:
            !checkpoints                # List all checkpoints
            !checkpoints in_progress    # List only in-progress checkpoints
            !checkpoints failed         # List failed checkpoints
        """
        async with self.db_pool.acquire() as conn:
            if status == "all":
                checkpoints = await conn.fetch(
                    """
                    SELECT checkpoint_id, channel_id, channel_name, status,
                           messages_indexed, started_by_username, started_at,
                           completed_at, avg_rate_msg_per_sec, error_message
                    FROM indexing_checkpoints
                    ORDER BY started_at DESC
                    LIMIT 20
                    """
                )
            else:
                checkpoints = await conn.fetch(
                    """
                    SELECT checkpoint_id, channel_id, channel_name, status,
                           messages_indexed, started_by_username, started_at,
                           completed_at, avg_rate_msg_per_sec, error_message
                    FROM indexing_checkpoints
                    WHERE status = $1
                    ORDER BY started_at DESC
                    LIMIT 20
                    """,
                    status,
                )

        if not checkpoints:
            await ctx.send(
                f"No checkpoints found{' with status: ' + status if status != 'all' else ''}."
            )
            return

        embed = discord.Embed(
            title=f"📋 Indexing Checkpoints{' - ' + status if status != 'all' else ''}",
            color=discord.Color.blue(),
        )

        for cp in checkpoints[:10]:  # Show max 10 in embed
            status_emoji = {
                "in_progress": "🔄",
                "completed": "✅",
                "failed": "❌",
                "paused": "⏸️",
            }.get(cp["status"], "❓")

            duration = ""
            if cp["completed_at"]:
                duration = (
                    f"\nCompleted: {cp['completed_at'].strftime('%Y-%m-%d %H:%M')}"
                )

            rate_info = ""
            if cp["avg_rate_msg_per_sec"]:
                rate_info = f"\nRate: {cp['avg_rate_msg_per_sec']:.1f} msg/s"

            error_info = ""
            if cp["error_message"]:
                error_info = f"\nError: {cp['error_message'][:100]}"

            embed.add_field(
                name=f"{status_emoji} Checkpoint #{cp['checkpoint_id']} - {cp['channel_name']}",
                value=(
                    f"Status: **{cp['status']}**\n"
                    f"Messages: **{cp['messages_indexed']:,}**\n"
                    f"Started by: {cp['started_by_username']}\n"
                    f"Started: {cp['started_at'].strftime('%Y-%m-%d %H:%M')}"
                    f"{duration}{rate_info}{error_info}"
                ),
                inline=False,
            )

        await ctx.send(embed=embed)

    @commands.command(name="pause_checkpoint")
    @commands.has_role("admin")
    async def pause_checkpoint(self, ctx: commands.Context, checkpoint_id: int):
        """
        Pause an in-progress checkpoint

        Usage:
            !pause_checkpoint 42
        """
        async with self.db_pool.acquire() as conn:
            result = await conn.execute(
                """
                UPDATE indexing_checkpoints
                SET status = 'paused', updated_at = $1
                WHERE checkpoint_id = $2 AND status = 'in_progress'
                """,
                datetime.now(timezone.utc),
                checkpoint_id,
            )

        if result == "UPDATE 0":
            await ctx.send(
                f"❌ Checkpoint #{checkpoint_id} not found or not in progress."
            )
        else:
            await ctx.send(f"⏸️ Checkpoint #{checkpoint_id} has been paused.")

    @commands.command(name="delete_checkpoint")
    @commands.has_role("admin")
    async def delete_checkpoint(self, ctx: commands.Context, checkpoint_id: int):
        """
        Delete a checkpoint

        Usage:
            !delete_checkpoint 42
        """
        async with self.db_pool.acquire() as conn:
            result = await conn.execute(
                """
                DELETE FROM indexing_checkpoints
                WHERE checkpoint_id = $1
                """,
                checkpoint_id,
            )

        if result == "DELETE 0":
            await ctx.send(f"❌ Checkpoint #{checkpoint_id} not found.")
        else:
            await ctx.send(f"🗑️ Checkpoint #{checkpoint_id} has been deleted.")

    @commands.command(name="cleanup_checkpoints")
    @commands.has_role("admin")
    async def cleanup_checkpoints(self, ctx: commands.Context, days: int = 30):
        """
        Clean up completed checkpoints older than specified days

        Usage:
            !cleanup_checkpoints 30    # Delete completed checkpoints older than 30 days
        """
        cutoff_date = datetime.now(timezone.utc) - timedelta(days=days)

        async with self.db_pool.acquire() as conn:
            result = await conn.fetch(
                """
                DELETE FROM indexing_checkpoints
                WHERE status = 'completed' AND completed_at < $1
                RETURNING checkpoint_id
                """,
                cutoff_date,
            )

        count = len(result)
        if count == 0:
            await ctx.send(f"No completed checkpoints older than {days} days found.")
        else:
            await ctx.send(
                f"🗑️ Deleted {count} completed checkpoint(s) older than {days} days."
            )

    @commands.command(name="index_to_vectorize")
    @commands.has_role("admin")
    async def index_to_vectorize(
        self,
        ctx: commands.Context,
        limit: int = 10000,
        user_id: int | None = None,
    ):
        """
        Batch-index historical messages from PostgreSQL to Vectorize for RAG functionality.
        This backfills Vectorize with existing messages already in the database.

        Args:
            limit: Maximum number of messages to index (default: 10000)
            user_id: Optional Discord user ID to filter messages by specific user

        Examples:
            !index_to_vectorize 10000               # Index last 10k messages
            !index_to_vectorize 50000 123456789     # Index 50k messages from specific user
            !index_to_vectorize -1                  # Index ALL messages (no limit)
        """
        if not self.vectorize_client:
            await ctx.send(
                "❌ Vectorize integration is not enabled. Please set CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID environment variables."
            )
            return

        # Handle -1 as unlimited
        if limit == -1:
            limit = None

        # Build query
        query = """
            SELECT message_id, user_id, content, created_at
            FROM discord_messages
            WHERE deleted_at IS NULL
                AND is_bot = FALSE
                AND LENGTH(content) >= 3
                AND NOT content LIKE '!%'
        """
        params = []

        if user_id:
            query += " AND user_id = $1"
            params.append(user_id)

        query += " ORDER BY created_at DESC"

        if limit:
            query += f" LIMIT ${len(params) + 1}"
            params.append(limit)

        embedding_method = "local embeddings" if USE_LOCAL_EMBEDDINGS else "Cloudflare AI API"
        start_msg = await ctx.send(
            f"🔄 Starting Vectorize batch indexing of {'all' if not limit else f'up to {limit:,}'} messages"
            + (f" for user {user_id}" if user_id else "")
            + f" using **{embedding_method}**..."
        )

        try:
            # Note: Per-user indexes will be created automatically during insert
            # No need to pre-create a single index

            # Fetch messages from PostgreSQL
            fetch_start = datetime.now(timezone.utc)
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch(query, *params)

            fetch_time = (datetime.now(timezone.utc) - fetch_start).total_seconds()
            total_messages = len(rows)

            if total_messages == 0:
                await start_msg.edit(
                    content="ℹ️ No messages found matching the criteria."
                )
                return

            # Group messages by user_id for optimal batching
            # This is critical because each user has their own index
            messages_by_user = {}
            for row in rows:
                uid = row["user_id"]
                if uid not in messages_by_user:
                    messages_by_user[uid] = []
                messages_by_user[uid].append({
                    "id": row["message_id"],
                    "user_id": row["user_id"],
                    "content": row["content"],
                    "created_at": row["created_at"],
                })

            total_users = len(messages_by_user)

            await start_msg.edit(
                content=f"📊 Fetched {total_messages:,} messages from {total_users} users in {fetch_time:.1f}s.\n"
                        f"🔄 Starting optimized Vectorize indexing (grouped by user)..."
            )

            # Process each user's messages in large batches
            # This is MUCH more efficient than mixed-user batches because:
            # 1. Index creation check happens once per user
            # 2. Embeddings are batched optimally per user
            # 3. Fewer HTTP requests to Cloudflare
            batch_size = 500  # Larger batches per user (was 50 for mixed batches)
            indexed_count = 0
            failed_count = 0
            index_start = datetime.now(timezone.utc)
            current_user_num = 0

            for user_id, user_messages in messages_by_user.items():
                current_user_num += 1
                user_msg_count = len(user_messages)
                logger.info(f"Processing user {user_id} ({current_user_num}/{total_users}): {user_msg_count} messages")

                # Process this user's messages in batches
                for i in range(0, user_msg_count, batch_size):
                    batch = user_messages[i : i + batch_size]
                    batch_start = datetime.now(timezone.utc)

                    try:
                        mutation_id = await self.vectorize_client.insert_messages(batch)
                        batch_time = (datetime.now(timezone.utc) - batch_start).total_seconds()
                        indexed_count += len(batch)

                        # Update progress
                        elapsed = (datetime.now(timezone.utc) - index_start).total_seconds()
                        rate = indexed_count / elapsed if elapsed > 0 else 0
                        progress_pct = (indexed_count / total_messages) * 100

                        # Calculate ETA
                        if rate > 0:
                            remaining_messages = total_messages - indexed_count
                            eta_seconds = remaining_messages / rate
                            eta_minutes = int(eta_seconds // 60)
                            eta_secs = int(eta_seconds % 60)
                            eta_str = f"{eta_minutes}m {eta_secs}s" if eta_minutes > 0 else f"{eta_secs}s"
                        else:
                            eta_str = "calculating..."

                        try:
                            await start_msg.edit(
                                content=f"🔄 **User {current_user_num}/{total_users}** | "
                                f"**{indexed_count:,}** / **{total_messages:,}** ({progress_pct:.1f}%)\n"
                                f"⚡ Rate: **{rate:.1f} msg/s** | "
                                f"⏱️ Batch: **{batch_time:.2f}s** ({len(batch)} msgs) | "
                                f"🕒 ETA: **{eta_str}**"
                            )
                        except discord.errors.HTTPException:
                            pass  # Ignore rate limits on progress updates

                    except Exception as e:
                        logger.error(f"Failed to index batch for user {user_id}: {e}")
                        failed_count += len(batch)

            total_time = (datetime.now(timezone.utc) - index_start).total_seconds()
            avg_rate = indexed_count / total_time if total_time > 0 else 0

            # Final status
            status_emoji = "✅" if failed_count == 0 else "⚠️"
            embedding_method = "local" if USE_LOCAL_EMBEDDINGS else "API"
            await start_msg.edit(
                content=f"{status_emoji} Vectorize indexing complete ({embedding_method} embeddings)!\n"
                f"**Indexed:** {indexed_count:,} messages\n"
                f"**Failed:** {failed_count:,} messages\n"
                f"**Time:** {total_time:.1f}s ({avg_rate:.1f} msg/s)"
            )

        except Exception as e:
            logger.error(f"Failed to index messages to Vectorize: {e}", exc_info=True)
            await ctx.send(f"❌ Error during Vectorize indexing: {e}")

    @index_to_vectorize.error
    async def index_to_vectorize_error(self, ctx: commands.Context, error):
        """Handle errors for index_to_vectorize command"""
        if isinstance(error, commands.CommandOnCooldown):
            seconds = int(error.retry_after)
            await ctx.send(
                f"⏱️ Cooldown active. Please wait **{seconds}s** before running this command again."
            )

    @commands.command(name="vectorize_info")
    @commands.has_role("admin")
    async def vectorize_info(self, ctx: commands.Context, user: discord.Member):
        """
        Show Vectorize index configuration for a specific user.

        Usage:
            !vectorize_info @user
        """
        if not self.vectorize_client:
            await ctx.send(
                "❌ Vectorize integration is not enabled. Please set CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID environment variables."
            )
            return

        try:
            index_name = self.vectorize_client._get_user_index_name(user.id)
            url = f"https://api.cloudflare.com/client/v4/accounts/{self.vectorize_client.account_id}/vectorize/v2/indexes/{index_name}"
            headers = {
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"
            }

            resp = await self.vectorize_client.http_client.get(url, headers=headers)

            if resp.status_code == 404:
                await ctx.send(f"❌ No index found for {user.mention}. Run `!index_to_vectorize 10000 {user.id}` to create it.")
                return

            resp.raise_for_status()
            data = resp.json()
            result = data.get("result", {})
            config = result.get("config", {})

            embed = discord.Embed(
                title=f"📊 Vectorize Index: {user.name}",
                color=discord.Color.blue(),
            )

            embed.add_field(
                name="Index Name",
                value=f"`{index_name}`",
                inline=False,
            )

            embed.add_field(
                name="Configuration",
                value=f"**Dimensions:** {config.get('dimensions')}\n"
                      f"**Metric:** {config.get('metric')}",
                inline=False,
            )

            embed.add_field(
                name="Created",
                value=result.get('created_on', 'Unknown'),
                inline=True,
            )

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Failed to get index info: {e}", exc_info=True)
            await ctx.send(f"❌ Error getting index info: {e}")

    @commands.command(name="debug_vectorize")
    @commands.has_role("admin")
    async def debug_vectorize(
        self,
        ctx: commands.Context,
        user: discord.Member,
        *,
        query: str = "hello",
    ):
        """
        Debug command to test Vectorize queries with and without filters.

        Usage:
            !debug_vectorize @user
            !debug_vectorize @user what do you think about EVE Online?
        """
        if not self.vectorize_client:
            await ctx.send(
                "❌ Vectorize integration is not enabled. Please set CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID environment variables."
            )
            return

        await ctx.send(f"🔍 Testing Vectorize query for user {user.name} (ID: {user.id})...")

        try:
            # Query the user's personal index
            index_name = self.vectorize_client._get_user_index_name(user.id)
            results = await self.vectorize_client.query_relevant_messages(
                query_text=query,
                user_id=str(user.id),
                top_k=20,
            )

            embed = discord.Embed(
                title=f"🔍 Vectorize Debug Results",
                color=discord.Color.blue(),
            )

            embed.add_field(
                name="User Index",
                value=f"`{index_name}`",
                inline=False,
            )

            embed.add_field(
                name="Query",
                value=f"```{query[:100]}```",
                inline=False,
            )

            embed.add_field(
                name=f"Results (top 20)",
                value=f"**Found:** {len(results)} messages\n"
                + (
                    "\n".join([
                        f"• {r['content'][:60]}... (score: {r['score']:.3f})"
                        for r in results[:10]
                    ]) if results else "*No results - user index may not exist yet*"
                ),
                inline=False,
            )

            if not results:
                embed.add_field(
                    name="⚠️ Diagnosis",
                    value=f"No messages found in index `{index_name}`.\n"
                          f"Run `!index_to_vectorize 10000 {user.id}` to index messages for this user.",
                    inline=False,
                )

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Debug vectorize error: {e}", exc_info=True)
            await ctx.send(f"❌ Error during debug: {e}")

    @commands.command(name="clear_vectorize_cache")
    @commands.has_role("admin")
    async def clear_vectorize_cache(self, ctx: commands.Context):
        """
        Clear the in-memory cache of which user indexes exist.
        Useful if the cache gets out of sync with reality.

        Usage:
            !clear_vectorize_cache
        """
        if not self.vectorize_client:
            await ctx.send(
                "❌ Vectorize integration is not enabled."
            )
            return

        cache_size = len(self.vectorize_client._index_exists_cache)
        self.vectorize_client.clear_cache()
        await ctx.send(f"✅ Cleared Vectorize index cache ({cache_size} entries removed)")

    @commands.command(name="index_server_to_vectorize")
    @commands.has_role("admin")
    async def index_server_to_vectorize(
        self,
        ctx: commands.Context,
        limit: int = 10000,
        guild_id: int | None = None,
    ):
        """
        Batch-index historical messages from PostgreSQL to per-server Vectorize indexes.
        This backfills the server-wide index used for opinion and manic minute features.

        Args:
            limit: Maximum number of messages to index (default: 10000)
            guild_id: Optional Discord guild/server ID (defaults to current server)

        Examples:
            !index_server_to_vectorize 10000        # Index last 10k messages from current server
            !index_server_to_vectorize -1           # Index ALL messages from current server
            !index_server_to_vectorize 50000 123    # Index 50k messages from specific server
        """
        if not self.vectorize_client:
            await ctx.send(
                "❌ Vectorize integration is not enabled. Please set CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID environment variables."
            )
            return

        # Default to current server
        if guild_id is None:
            if not ctx.guild:
                await ctx.send("❌ This command must be run in a server channel or specify a guild_id.")
                return
            guild_id = ctx.guild.id

        # Handle -1 as unlimited
        if limit == -1:
            limit = None

        # Build query
        query = """
            SELECT message_id, user_id, username, guild_id, content, created_at
            FROM discord_messages
            WHERE deleted_at IS NULL
                AND is_bot = FALSE
                AND LENGTH(content) >= 3
                AND NOT content LIKE '!%'
                AND guild_id = $1
            ORDER BY created_at DESC
        """
        params = [guild_id]

        if limit:
            query += f" LIMIT ${len(params) + 1}"
            params.append(limit)

        embedding_method = "local embeddings" if USE_LOCAL_EMBEDDINGS else "Cloudflare AI API"
        start_msg = await ctx.send(
            f"🔄 Starting per-server Vectorize indexing of {'all' if not limit else f'up to {limit:,}'} messages "
            f"from server ID {guild_id} using **{embedding_method}**..."
        )

        try:
            # Fetch messages from PostgreSQL
            fetch_start = datetime.now(timezone.utc)
            async with self.db_pool.acquire() as conn:
                rows = await conn.fetch(query, *params)

            fetch_time = (datetime.now(timezone.utc) - fetch_start).total_seconds()
            total_messages = len(rows)

            if total_messages == 0:
                await start_msg.edit(
                    content=f"ℹ️ No messages found for server ID {guild_id}."
                )
                return

            # Format messages for server index (includes guild_id)
            server_messages = []
            for row in rows:
                server_messages.append({
                    "id": row["message_id"],
                    "user_id": row["user_id"],
                    "guild_id": row["guild_id"],
                    "username": row["username"],
                    "content": row["content"],
                    "created_at": row["created_at"],
                })

            await start_msg.edit(
                content=f"📊 Fetched {total_messages:,} messages from server ID {guild_id} in {fetch_time:.1f}s.\n"
                        f"🔄 Starting server-wide Vectorize indexing..."
            )

            # Process in batches
            batch_size = 500
            indexed_count = 0
            failed_count = 0
            index_start = datetime.now(timezone.utc)

            for i in range(0, total_messages, batch_size):
                batch = server_messages[i : i + batch_size]
                batch_start = datetime.now(timezone.utc)

                try:
                    mutation_ids = await self.vectorize_client.insert_messages_to_server_index(batch)
                    batch_time = (datetime.now(timezone.utc) - batch_start).total_seconds()
                    indexed_count += len(batch)

                    # Update progress
                    elapsed = (datetime.now(timezone.utc) - index_start).total_seconds()
                    rate = indexed_count / elapsed if elapsed > 0 else 0
                    progress_pct = (indexed_count / total_messages) * 100

                    # Calculate ETA
                    if rate > 0:
                        remaining_messages = total_messages - indexed_count
                        eta_seconds = remaining_messages / rate
                        eta_minutes = int(eta_seconds // 60)
                        eta_secs = int(eta_seconds % 60)
                        eta_str = f"{eta_minutes}m {eta_secs}s" if eta_minutes > 0 else f"{eta_secs}s"
                    else:
                        eta_str = "calculating..."

                    try:
                        await start_msg.edit(
                            content=f"🔄 **{indexed_count:,}** / **{total_messages:,}** ({progress_pct:.1f}%)\n"
                            f"⚡ Rate: **{rate:.1f} msg/s** | "
                            f"⏱️ Batch: **{batch_time:.2f}s** ({len(batch)} msgs) | "
                            f"🕒 ETA: **{eta_str}**"
                        )
                    except discord.errors.HTTPException:
                        pass  # Ignore rate limits on progress updates

                except Exception as e:
                    logger.error(f"Failed to index batch to server index: {e}")
                    failed_count += len(batch)

            total_time = (datetime.now(timezone.utc) - index_start).total_seconds()
            avg_rate = indexed_count / total_time if total_time > 0 else 0

            # Final status
            status_emoji = "✅" if failed_count == 0 else "⚠️"
            embedding_method = "local" if USE_LOCAL_EMBEDDINGS else "API"
            await start_msg.edit(
                content=f"{status_emoji} Server-wide Vectorize indexing complete ({embedding_method} embeddings)!\n"
                f"**Server ID:** {guild_id}\n"
                f"**Indexed:** {indexed_count:,} messages\n"
                f"**Failed:** {failed_count:,} messages\n"
                f"**Time:** {total_time:.1f}s ({avg_rate:.1f} msg/s)"
            )

        except Exception as e:
            logger.error(f"Failed to index messages to server Vectorize: {e}", exc_info=True)
            await ctx.send(f"❌ Error during server Vectorize indexing: {e}")

    @index_server_to_vectorize.error
    async def index_server_to_vectorize_error(self, ctx: commands.Context, error):
        """Handle errors for index_server_to_vectorize command"""
        if isinstance(error, commands.CommandOnCooldown):
            seconds = int(error.retry_after)
            await ctx.send(
                f"⏱️ Cooldown active. Please wait **{seconds}s** before running this command again."
            )
