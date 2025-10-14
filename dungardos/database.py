"""
Database connection pool management for PostgreSQL
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime

import asyncpg

logger = logging.getLogger(__name__)


class DatabasePool:
    """Manages the PostgreSQL connection pool"""

    def __init__(self):
        self.pool: asyncpg.Pool | None = None
        self.batch_lock = asyncio.Lock()

    async def init_pool(self, dsn: str, min_size: int = 10, max_size: int = 20):
        """Initialize the connection pool"""
        try:
            self.pool = await asyncpg.create_pool(
                dsn,
                min_size=min_size,
                max_size=max_size,
                command_timeout=60,
                server_settings={"application_name": "discord_indexer"},
            )
            logger.info(
                f"Database pool created with min_size={min_size}, max_size={max_size}"
            )

        except Exception as e:
            logger.error(f"Failed to initialize database pool: {e}")
            raise

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[asyncpg.Connection]:
        """Acquire a connection from the pool"""
        async with self.pool.acquire() as conn:
            yield conn

    async def close(self):
        """Close the connection pool"""
        if self.pool:
            await self.pool.close()
            logger.info("Database pool closed")

    async def get_messages_by_user_id(
        self,
        user_id: int,
        limit: int = 100,
        offset: int = 0,
        include_deleted: bool = False,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
    ) -> list[dict]:
        """
        Query messages by user ID

        Args:
            user_id: Discord user ID (snowflake)
            limit: Maximum number of messages to return
            offset: Number of messages to skip (for pagination)
            include_deleted: Whether to include soft-deleted messages
            start_date: Filter messages after this date (inclusive)
            end_date: Filter messages before this date (inclusive)

        Returns:
            List of message dictionaries
        """
        query = """
            SELECT
                message_id, user_id, username, user_discriminator, user_display_name,
                guild_id, guild_name, channel_id, channel_name, channel_type,
                content, content_length, created_at, edited_at, deleted_at, indexed_at,
                message_type, is_pinned, is_bot, has_attachments, attachment_count,
                has_embeds, embed_count, has_reactions, reaction_count,
                mention_everyone, mention_count, reference_message_id, reference_user_id,
                thread_id, thread_name, raw_data, attachments, embeds, reactions, mentions
            FROM discord_messages
            WHERE user_id = $1
        """

        params = [user_id]
        param_count = 1

        # Add deleted filter
        if not include_deleted:
            query += " AND deleted_at IS NULL"

        # Add date filters
        if start_date:
            param_count += 1
            query += f" AND created_at >= ${param_count}"
            params.append(start_date)

        if end_date:
            param_count += 1
            query += f" AND created_at <= ${param_count}"
            params.append(end_date)

        # Add ordering and pagination
        query += " ORDER BY created_at DESC"

        param_count += 1
        query += f" LIMIT ${param_count}"
        params.append(limit)

        param_count += 1
        query += f" OFFSET ${param_count}"
        params.append(offset)

        try:
            async with self.acquire() as conn:
                results = await conn.fetch(query, *params)
                logger.debug(f"Retrieved {len(results)} messages for user_id {user_id}")
                return [dict(row) for row in results]
        except Exception as e:
            logger.error(f"Failed to query messages by user_id {user_id}: {e}")
            raise

    async def get_message_count(self) -> int:
        async with self.acquire() as conn:
            results = await conn.fetch("SELECT COUNT(*) from discord_messages")
            return [x for x in results][0]

    async def get_messages_by_username(
        self,
        username: str,
        limit: int = 100,
        offset: int = 0,
        include_deleted: bool = False,
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        stratified_sample: bool = False,
    ) -> list[dict]:
        """
        Query messages by username

        Args:
            username: Discord username to search for
            limit: Maximum number of messages to return
            offset: Number of messages to skip (for pagination)
            include_deleted: Whether to include soft-deleted messages
            start_date: Filter messages after this date (inclusive)
            end_date: Filter messages before this date (inclusive)
            stratified_sample: If True, sample messages evenly across time periods instead of most recent

        Returns:
            List of message dictionaries
        """
        if stratified_sample:
            # Use stratified sampling to get messages spread across the user's history
            query = """
                WITH user_messages AS (
                    SELECT
                        message_id, user_id, username, user_discriminator, user_display_name,
                        guild_id, guild_name, channel_id, channel_name, channel_type,
                        content, content_length, created_at, edited_at, deleted_at, indexed_at,
                        message_type, is_pinned, is_bot, has_attachments, attachment_count,
                        has_embeds, embed_count, has_reactions, reaction_count,
                        mention_everyone, mention_count, reference_message_id, reference_user_id,
                        thread_id, thread_name, raw_data, attachments, embeds, reactions, mentions,
                        ROW_NUMBER() OVER (ORDER BY created_at) as row_num,
                        COUNT(*) OVER () as total_count
                    FROM discord_messages
                    WHERE username = $1
            """

            params = [username]
            param_count = 1

            # Add deleted filter
            if not include_deleted:
                query += " AND deleted_at IS NULL"

            # Add date filters
            if start_date:
                param_count += 1
                query += f" AND created_at >= ${param_count}"
                params.append(start_date)

            if end_date:
                param_count += 1
                query += f" AND created_at <= ${param_count}"
                params.append(end_date)

            # Close the CTE and select evenly spaced messages
            param_count += 1
            query += f"""
                )
                SELECT *
                FROM user_messages
                WHERE row_num % GREATEST(1, total_count / ${param_count}) = 0
                   OR row_num = total_count  -- Always include the most recent message
                ORDER BY created_at
                LIMIT ${param_count}
            """
            params.append(limit)

        else:
            # Original behavior: most recent messages
            query = """
                SELECT
                    message_id, user_id, username, user_discriminator, user_display_name,
                    guild_id, guild_name, channel_id, channel_name, channel_type,
                    content, content_length, created_at, edited_at, deleted_at, indexed_at,
                    message_type, is_pinned, is_bot, has_attachments, attachment_count,
                    has_embeds, embed_count, has_reactions, reaction_count,
                    mention_everyone, mention_count, reference_message_id, reference_user_id,
                    thread_id, thread_name, raw_data, attachments, embeds, reactions, mentions
                FROM discord_messages
                WHERE username = $1
            """

            params = [username]
            param_count = 1

            # Add deleted filter
            if not include_deleted:
                query += " AND deleted_at IS NULL"

            # Add date filters
            if start_date:
                param_count += 1
                query += f" AND created_at >= ${param_count}"
                params.append(start_date)

            if end_date:
                param_count += 1
                query += f" AND created_at <= ${param_count}"
                params.append(end_date)

            # Add ordering and pagination
            query += " ORDER BY created_at DESC"

            param_count += 1
            query += f" LIMIT ${param_count}"
            params.append(limit)

            param_count += 1
            query += f" OFFSET ${param_count}"
            params.append(offset)

        try:
            async with self.acquire() as conn:
                results = await conn.fetch(query, *params)
                logger.debug(
                    f"Retrieved {len(results)} messages for username '{username}'"
                )
                return [dict(row) for row in results]
        except Exception as e:
            logger.error(f"Failed to query messages by username '{username}': {e}")
            raise

    async def get_user_by_id(self, user_id: int) -> dict | None:
        """
        Get user information by user ID

        Args:
            user_id: Discord user ID (snowflake)

        Returns:
            User dictionary or None if not found
        """
        query = """
            SELECT
                user_id, username, discriminator, display_name,
                avatar_hash, is_bot, created_at, first_seen, last_seen,
                message_count, user_data
            FROM discord_users
            WHERE user_id = $1
        """

        try:
            async with self.acquire() as conn:
                result = await conn.fetchrow(query, user_id)
                if result:
                    logger.debug(f"Retrieved user info for user_id {user_id}")
                    return dict(result)
                else:
                    logger.debug(f"No user found for user_id {user_id}")
                    return None
        except Exception as e:
            logger.error(f"Failed to query user by user_id {user_id}: {e}")
            raise

    async def get_user_by_username(self, username: str) -> list[dict]:
        """
        Get user information by username (may return multiple users)

        Args:
            username: Discord username to search for

        Returns:
            List of user dictionaries (multiple users may have same username)
        """
        query = """
            SELECT
                user_id, username, discriminator, display_name,
                avatar_hash, is_bot, created_at, first_seen, last_seen,
                message_count, user_data
            FROM discord_users
            WHERE username = $1
            ORDER BY last_seen DESC
        """

        try:
            async with self.acquire() as conn:
                results = await conn.fetch(query, username)
                logger.debug(
                    f"Retrieved {len(results)} users with username '{username}'"
                )
                return [dict(row) for row in results]
        except Exception as e:
            logger.error(f"Failed to query user by username '{username}': {e}")
            raise

    async def get_user_message_count(
        self, user_id: int, include_deleted: bool = False
    ) -> int:
        """
        Get the total message count for a user

        Args:
            user_id: Discord user ID (snowflake)
            include_deleted: Whether to include soft-deleted messages

        Returns:
            Total message count
        """
        query = """
            SELECT COUNT(*)
            FROM discord_messages
            WHERE user_id = $1
        """

        if not include_deleted:
            query += " AND deleted_at IS NULL"

        try:
            async with self.acquire() as conn:
                count = await conn.fetchval(query, user_id)
                logger.debug(f"User {user_id} has {count} messages")
                return count
        except Exception as e:
            logger.error(f"Failed to get message count for user_id {user_id}: {e}")
            raise

    async def analyze_user_message_statistics(
        self,
        user_id: int,
        include_deleted: bool = False,
        top_words_limit: int = 50,
    ) -> dict:
        """
        Analyze a user's message statistics including counts, averages, and most used words

        Args:
            user_id: Discord user ID (snowflake)
            include_deleted: Whether to include soft-deleted messages
            top_words_limit: Number of top words to return (default: 50)

        Returns:
            Dictionary containing:
                - message_count: Total number of messages
                - avg_message_length: Average message length in characters
                - first_message_time: Timestamp of first message
                - last_message_time: Timestamp of last message
                - total_characters: Total characters across all messages
                - messages_with_attachments: Count of messages with attachments
                - messages_with_reactions: Count of messages with reactions
                - top_words: List of (word, count) tuples for most used words
        """
        # Query for basic statistics
        stats_query = """
            SELECT
                COUNT(*) as message_count,
                AVG(content_length) as avg_message_length,
                MIN(created_at) as first_message_time,
                MAX(created_at) as last_message_time,
                SUM(content_length) as total_characters,
                COUNT(*) FILTER (WHERE has_attachments = TRUE) as messages_with_attachments,
                COUNT(*) FILTER (WHERE has_reactions = TRUE) as messages_with_reactions
            FROM discord_messages
            WHERE user_id = $1
        """

        if not include_deleted:
            stats_query += " AND deleted_at IS NULL"

        # Query for most used words using PostgreSQL's text search capabilities
        # This excludes common English stop words automatically
        words_query = """
            WITH words AS (
                SELECT unnest(
                    tsvector_to_array(
                        to_tsvector('english', COALESCE(content, ''))
                    )
                ) as word
                FROM discord_messages
                WHERE user_id = $1
        """

        if not include_deleted:
            words_query += " AND deleted_at IS NULL"

        words_query += """
                AND content IS NOT NULL
                AND content != ''
            )
            SELECT word, COUNT(*) as count
            FROM words
            WHERE length(word) > 2
            GROUP BY word
            ORDER BY count DESC, word ASC
            LIMIT $2
        """

        try:
            async with self.acquire() as conn:
                # Get basic statistics
                stats_result = await conn.fetchrow(stats_query, user_id)

                # Get top words
                words_results = await conn.fetch(words_query, user_id, top_words_limit)

                # Build result dictionary
                result = {
                    "user_id": user_id,
                    "message_count": stats_result["message_count"] or 0,
                    "avg_message_length": (
                        float(stats_result["avg_message_length"])
                        if stats_result["avg_message_length"]
                        else 0.0
                    ),
                    "first_message_time": stats_result["first_message_time"],
                    "last_message_time": stats_result["last_message_time"],
                    "total_characters": stats_result["total_characters"] or 0,
                    "messages_with_attachments": (
                        stats_result["messages_with_attachments"] or 0
                    ),
                    "messages_with_reactions": (
                        stats_result["messages_with_reactions"] or 0
                    ),
                    "top_words": [
                        {"word": row["word"], "count": row["count"]}
                        for row in words_results
                    ],
                }

                logger.info(
                    f"Analyzed statistics for user {user_id}: "
                    f"{result['message_count']} messages, "
                    f"{len(result['top_words'])} unique words"
                )

                return result

        except Exception as e:
            logger.error(
                f"Failed to analyze message statistics for user_id {user_id}: {e}"
            )
            raise
