"""
Discord message indexing cog for capturing and storing messages
"""

import asyncio
import json
import logging
from datetime import datetime, timezone

import asyncpg
import discord
from discord.ext import commands, tasks

from dungardos.config import ALLOWED_CHANNELS
from dungardos.database import DatabasePool

logger = logging.getLogger(__name__)


class MessageIndexer(commands.Cog):
    """Cog for indexing Discord messages to PostgreSQL"""

    def __init__(self, bot: commands.Bot, db_pool: DatabasePool):
        self.bot = bot
        self.db_pool = db_pool
        self.message_buffer: list[discord.Message] = []
        self.buffer_lock = asyncio.Lock()
        self.batch_size = 20  # Insert messages in batches (reduced from 100 to minimize lock contention)
        self.flush_interval = 10  # Flush buffer every 10 seconds

        # Start the batch processor
        self.batch_processor.start()

    async def cog_unload(self):
        """Clean up when cog is unloaded"""
        self.batch_processor.cancel()

    @tasks.loop(seconds=10)
    async def batch_processor(self):
        """Periodically flush the message buffer to the database"""
        await self.flush_message_buffer()

    @batch_processor.before_loop
    async def before_batch_processor(self):
        """Wait for the bot to be ready before starting the batch processor"""
        await self.bot.wait_until_ready()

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

    async def process_message(self, message: discord.Message, conn: asyncpg.Connection):
        """Process a single message for insertion"""
        try:

            if self.bot.user and message.author.id == self.bot.user.id:
                return

            if (
                isinstance(message.channel, discord.TextChannel)
                and message.channel.name not in ALLOWED_CHANNELS
            ):
                logger.info(
                    f"Ignoring message from ignored channel {message.channel.name}"
                )
                return

            if message.content.startswith("!"):
                return

            # First, ensure the user exists
            await self.insert_user_if_not_exists(message.author, conn)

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

        logger.info(f"Flushing {len(messages_to_process)} messages to database")

        try:
            async with self.db_pool.acquire() as conn:
                async with conn.transaction():
                    for message in messages_to_process:
                        await self.process_message(message, conn)

            logger.info(f"Successfully flushed {len(messages_to_process)} messages")

        except Exception as e:
            logger.error(f"Failed to flush message buffer: {e}")
            # Re-add messages to buffer for retry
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
    @commands.has_permissions(administrator=True)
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

        progress_msg = await ctx.send(
            f"Starting to index {limit_msg} from {channel.mention}{time_filter_msg}..."
        )

        count = 0
        messages = []
        last_update = 0
        update_interval = 100  # Update progress every 100 messages

        try:
            # Use Discord API's time filtering
            async for message in channel.history(
                limit=limit,
                after=after_datetime,
                before=before_datetime,
                oldest_first=False,
            ):
                if message.content.startswith("!"):
                    continue

                messages.append(message)
                count += 1

                # Process in batches
                if len(messages) >= self.batch_size:
                    # Sort by user_id for consistent lock ordering
                    messages.sort(key=lambda m: m.author.id)

                    async with self.db_pool.acquire() as conn:
                        async with conn.transaction():
                            for msg in messages:
                                await self.process_message(msg, conn)

                    logger.info(
                        f"Indexed batch of {len(messages)} messages from {channel.name}"
                    )
                    messages.clear()

                    # Update progress message periodically
                    if count - last_update >= update_interval:
                        try:
                            if limit:
                                progress_pct = (count / limit) * 100
                                await progress_msg.edit(
                                    content=f"📊 Indexing progress: **{count:,}** / **{limit:,}** messages ({progress_pct:.1f}%)"
                                )
                            else:
                                await progress_msg.edit(
                                    content=f"📊 Indexing progress: **{count:,}** messages indexed..."
                                )
                            last_update = count
                        except discord.errors.NotFound:
                            # Message was deleted, continue without updates
                            pass

            # Process remaining messages
            if messages:
                # Sort by user_id for consistent lock ordering
                messages.sort(key=lambda m: m.author.id)

                async with self.db_pool.acquire() as conn:
                    async with conn.transaction():
                        for msg in messages:
                            await self.process_message(msg, conn)

            await progress_msg.edit(
                content=f"✅ Successfully indexed **{count:,}** messages from {channel.mention}{time_filter_msg}"
            )

        except Exception as e:
            logger.error(f"Failed to index history: {e}")
            await ctx.send(f"❌ Error indexing messages: {e}")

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
    @commands.has_permissions(administrator=True)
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

                        async with self.db_pool.acquire() as conn:
                            async with conn.transaction():
                                for msg in messages:
                                    await self.process_message(msg, conn)
                        messages.clear()

                # Process remaining messages
                if messages:
                    # Sort by user_id for consistent lock ordering
                    messages.sort(key=lambda m: m.author.id)

                    async with self.db_pool.acquire() as conn:
                        async with conn.transaction():
                            for msg in messages:
                                await self.process_message(msg, conn)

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
