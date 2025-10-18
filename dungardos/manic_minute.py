"""
MANIC MINUTE Feature
Detects trigger words and generates bot rants
"""

import asyncio
import logging
import random
from datetime import datetime, time, timezone

import discord
from discord.ext import commands, tasks

from dungardos.config import ALLOWED_CHANNELS, QUIET_MODE
from dungardos.corpus_manager import CorpusManager
from dungardos.database import DatabasePool
from dungardos.llm import PersonalityLLM
from dungardos.word_analyzer import WordAnalyzer

logger = logging.getLogger(__name__)


class ManicMinute(commands.Cog):
    """
    Cog for MANIC MINUTE feature - detects trigger words and generates rants
    """

    def __init__(self, bot: commands.Bot, db_pool: DatabasePool):
        self.bot = bot
        self.db_pool = db_pool
        self.corpus_manager = CorpusManager(db_pool)
        self.word_analyzer = WordAnalyzer(db_pool)
        self.llm = PersonalityLLM()

        # Try to get Vectorize client for server-wide semantic search
        self.vectorize_client = None
        try:
            from dungardos.config import CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID
            if CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID:
                from dungardos.vectorize import VectorizeClient
                self.vectorize_client = VectorizeClient()
                logger.info("Vectorize client initialized for ManicMinute (server-wide search)")
        except Exception as e:
            logger.warning(f"Vectorize not available for ManicMinute: {e}")

        # Cooldown settings (in hours)
        self.channel_cooldown_hours = 12  # 12 hours per channel (max 2x per day)
        self.word_cooldown_hours = 24  # 24 hours per word

        # Corpus refresh parameters (used by !manic_refresh and daily task)
        self.corpus_target_size = 75
        self.corpus_min_frequency_pct = 0.0  # Include even rare words
        self.corpus_max_frequency_pct = 10.0
        self.corpus_min_sentiment_score = 0.5  # Only moderately negative or higher
        self.corpus_min_infrequency_score = 0.0  # Don't filter by infrequency

        # Rate limiting
        self._currently_ranting = False  # Prevent concurrent rants

        # Start background tasks
        self.daily_corpus_refresh.start()
        self.hourly_frequency_update.start()

    async def cog_unload(self):
        """Clean up when cog is unloaded"""
        self.daily_corpus_refresh.cancel()
        self.hourly_frequency_update.cancel()

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message):
        """
        Listen for messages and detect trigger words
        """
        # Skip if quiet mode
        if QUIET_MODE:
            return

        # Skip messages from bots (including ourselves)
        if message.author.bot:
            return

        # Skip messages without a guild (DMs)
        if not message.guild:
            return

        # Skip messages not in allowed channels
        if isinstance(message.channel, discord.TextChannel):
            if message.channel.name not in ALLOWED_CHANNELS:
                return

        # Skip command messages
        if message.content.startswith("!"):
            return

        # Skip if we're already ranting
        if self._currently_ranting:
            return

        # Extract words from message
        words = self.word_analyzer.extract_words(message.content)
        if not words:
            return

        # Get active trigger corpus
        corpus = await self.corpus_manager.get_active_corpus()
        if not corpus:
            logger.debug("Corpus is empty, skipping trigger check")
            return

        # Check if any words match the corpus
        triggered_words = words.intersection(corpus)
        if not triggered_words:
            return

        # We found a trigger word! Now check cooldowns
        logger.info(f"Potential trigger words detected: {triggered_words}")

        for word in triggered_words:
            # Check channel cooldown
            if await self._is_channel_on_cooldown(message.channel.id):
                logger.debug(
                    f"Channel {message.channel.name} is on cooldown, skipping"
                )
                continue

            # Check word-specific cooldown
            if await self._is_word_on_cooldown(word):
                logger.debug(f"Word '{word}' is on cooldown, skipping")
                continue

            # Roll for random chance (25% probability)
            if random.random() > 0.25:
                logger.debug(f"Random check failed for '{word}', skipping (rolled > 0.25)")
                continue

            # ALL CHECKS PASSED - TRIGGER MANIC MINUTE!
            logger.info(
                f"🔥 MANIC MINUTE TRIGGERED by {message.author.name} "
                f"with word '{word}' in #{message.channel.name}"
            )

            # Start the manic minute (don't await - run in background)
            asyncio.create_task(
                self._execute_manic_minute(
                    channel=message.channel,
                    trigger_word=word,
                    triggered_by=message.author,
                    trigger_message_id=message.id
                )
            )

            # Only trigger once per message
            break

    async def _is_channel_on_cooldown(self, channel_id: int) -> bool:
        """Check if a channel is on cooldown"""
        try:
            # Add fuzziness: ±1 hour (11-13 hours for 12 hour cooldown)
            fuzzy_cooldown = self.channel_cooldown_hours + random.uniform(-1.0, 1.0)

            async with self.db_pool.acquire() as conn:
                result = await conn.fetchval(
                    """
                    SELECT is_channel_on_cooldown($1, $2)
                    """,
                    channel_id,
                    fuzzy_cooldown
                )
                logger.debug(f"Channel cooldown check: fuzzy_hours={fuzzy_cooldown:.2f}, on_cooldown={result}")
                return result
        except Exception as e:
            logger.error(f"Error checking channel cooldown: {e}")
            # Fail open - allow trigger if check fails
            return False

    async def _is_word_on_cooldown(self, word: str) -> bool:
        """Check if a word is on cooldown"""
        try:
            async with self.db_pool.acquire() as conn:
                result = await conn.fetchval(
                    """
                    SELECT is_word_on_cooldown($1, $2)
                    """,
                    word,
                    self.word_cooldown_hours
                )
                return result
        except Exception as e:
            logger.error(f"Error checking word cooldown: {e}")
            # Fail open - allow trigger if check fails
            return False

    async def _execute_manic_minute(
        self,
        channel: discord.TextChannel,
        trigger_word: str,
        triggered_by: discord.Member,
        trigger_message_id: int
    ):
        """
        Execute a MANIC MINUTE event

        This is the main orchestrator that:
        1. Announces the trigger
        2. Generates topics
        3. Generates opinions for each topic
        4. Posts them sequentially
        5. Records everything in the database
        """
        # Set flag to prevent concurrent rants
        self._currently_ranting = True
        start_time = datetime.now(timezone.utc)
        event_id = None

        try:
            # Create event record in database
            async with self.db_pool.acquire() as conn:
                event_id = await conn.fetchval(
                    """
                    INSERT INTO manic_minute_events (
                        trigger_word,
                        triggered_by_user_id,
                        triggered_by_username,
                        channel_id,
                        channel_name,
                        guild_id,
                        guild_name,
                        trigger_message_id,
                        created_at
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                    RETURNING event_id
                    """,
                    trigger_word,
                    triggered_by.id,
                    triggered_by.name,
                    channel.id,
                    channel.name,
                    channel.guild.id,
                    channel.guild.name,
                    trigger_message_id,
                    start_time
                )

            logger.info(f"Created MANIC MINUTE event #{event_id}")

            # Announce the trigger
            announcement = (
                f"{triggered_by.mention} said the word **{trigger_word}** "
                f"and has triggered a Dungarmatic MANIC MINUTE."
            )
            await channel.send(announcement)

            # Mark word as triggered in corpus
            await self.corpus_manager.mark_word_triggered(trigger_word)

            # Generate topics
            logger.info(f"Generating topics for '{trigger_word}'...")
            topics = await self._generate_topics(trigger_word)

            if not topics:
                logger.error("Failed to generate topics!")
                await channel.send(
                    "*The bot's brain short-circuited trying to think about that word.*"
                )
                return

            logger.info(f"Generated {len(topics)} topics")

            # Generate and post opinions for each topic
            topic_count = 0
            for i, topic in enumerate(topics, 1):
                try:
                    topic_start = datetime.now(timezone.utc)

                    # Generate opinion
                    logger.info(f"Generating opinion {i}/{len(topics)}: {topic[:50]}...")
                    response = await self._generate_opinion_rant(trigger_word, topic, channel.guild.id)

                    if not response:
                        logger.warning(f"Failed to generate opinion for topic: {topic}")
                        continue

                    # Post to channel
                    await channel.send(response)

                    topic_duration = (
                        datetime.now(timezone.utc) - topic_start
                    ).total_seconds()

                    # Record topic in database
                    async with self.db_pool.acquire() as conn:
                        await conn.execute(
                            """
                            INSERT INTO manic_minute_topics (
                                event_id,
                                topic_text,
                                response_text,
                                topic_order,
                                generation_time_seconds,
                                posted
                            ) VALUES ($1, $2, $3, $4, $5, TRUE)
                            """,
                            event_id,
                            topic,
                            response,
                            i,
                            topic_duration
                        )

                    topic_count += 1

                    # Add delay between responses (2-4 seconds)
                    if i < len(topics):
                        delay = random.uniform(2.0, 4.0)
                        await asyncio.sleep(delay)

                except Exception as e:
                    logger.error(f"Error generating/posting topic {i}: {e}", exc_info=True)
                    # Record failed topic
                    async with self.db_pool.acquire() as conn:
                        await conn.execute(
                            """
                            INSERT INTO manic_minute_topics (
                                event_id,
                                topic_text,
                                topic_order,
                                posted,
                                error_message
                            ) VALUES ($1, $2, $3, FALSE, $4)
                            """,
                            event_id,
                            topic,
                            i,
                            str(e)
                        )
                    continue

            # Calculate total duration
            total_duration = (datetime.now(timezone.utc) - start_time).total_seconds()

            # Update event as completed
            async with self.db_pool.acquire() as conn:
                await conn.execute(
                    """
                    UPDATE manic_minute_events
                    SET completed = TRUE,
                        topic_count = $2,
                        generation_time_seconds = $3
                    WHERE event_id = $1
                    """,
                    event_id,
                    topic_count,
                    total_duration
                )

            logger.info(
                f"✅ MANIC MINUTE #{event_id} complete: "
                f"{topic_count} topics in {total_duration:.1f}s"
            )

        except Exception as e:
            logger.error(f"Error in MANIC MINUTE execution: {e}", exc_info=True)

            # Mark event as failed
            if event_id:
                async with self.db_pool.acquire() as conn:
                    await conn.execute(
                        """
                        UPDATE manic_minute_events
                        SET error_message = $2
                        WHERE event_id = $1
                        """,
                        event_id,
                        str(e)
                    )

            try:
                await channel.send(
                    "*The bot's MANIC MINUTE malfunctioned. It will return... eventually.*"
                )
            except:
                pass

        finally:
            # Always clear the ranting flag
            self._currently_ranting = False

    async def _generate_topics(self, trigger_word: str) -> list[str]:
        """
        Generate 5-10 topic suggestions related to the trigger word

        Args:
            trigger_word: The word that triggered the MANIC MINUTE

        Returns:
            List of topic strings
        """
        # Randomly decide how many topics (5-10)
        num_topics = random.randint(5, 10)

        prompt = f"""Generate {num_topics} controversial, bold declarative statements or hot takes related to the word "{trigger_word}".

These statements will be used as jumping-off points for unhinged rants and opinions for a Discord bot personality.

Requirements:
- Make them DECLARATIVE STATEMENTS, not questions (e.g., "X is fundamentally broken" not "What's wrong with X?")
- Make them opinionated and likely to generate strong reactions
- Mix serious and absurd takes
- Keep them concise (one sentence each)
- Make them specific and concrete, not vague
- Range from mildly spicy to completely unhinged
- Each statement should invite expansion, elaboration, or defense

Format your response as a numbered list, one statement per line:
1. [statement]
2. [statement]
...

Generate exactly {num_topics} statements."""

        try:
            if self.llm.provider in ("openai", "cloudflare"):
                response = await self.llm.client.chat.completions.create(
                    model=self.llm.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a creative topic generator for a cynical Discord bot."
                        },
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.9,
                    max_tokens=500
                )
                content = response.choices[0].message.content

            elif self.llm.provider == "anthropic":
                response = await self.llm.client.messages.create(
                    model=self.llm.model_name,
                    system="You are a creative topic generator for a cynical Discord bot.",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.9,
                    max_tokens=500
                )
                content = response.content[0].text

            # Parse numbered list
            topics = []
            for line in content.split('\n'):
                line = line.strip()
                # Match lines starting with number and period/parenthesis
                if line and (line[0].isdigit() or line.startswith('-')):
                    # Remove number prefix and clean up
                    topic = line.split('.', 1)[-1].split(')', 1)[-1].strip()
                    if len(topic) > 10:  # Ignore very short lines
                        topics.append(topic)

            # Ensure we have at least some topics
            if not topics:
                # Fallback topics (statements, not questions)
                topics = [
                    f"{trigger_word} is fundamentally overrated and everyone knows it",
                    f"Everyone has the wrong opinion about {trigger_word}",
                    f"{trigger_word} has problems that nobody wants to talk about",
                ]

            logger.debug(f"Generated {len(topics)} topics: {topics}")
            return topics[:num_topics]  # Limit to requested count

        except Exception as e:
            logger.error(f"Error generating topics: {e}", exc_info=True)
            # Return fallback topics (statements, not questions)
            return [
                f"{trigger_word} is fundamentally broken",
                f"{trigger_word} is completely overrated",
                f"The truth about {trigger_word} is being suppressed",
            ]

    async def _generate_opinion_rant(self, trigger_word: str, topic: str, guild_id: int) -> str:
        """
        Generate an opinion/rant for a specific topic

        This reuses the opinion command logic from UserEmulator

        Args:
            trigger_word: The trigger word (for context)
            topic: The specific topic to rant about
            guild_id: Discord guild/server ID for semantic search

        Returns:
            Opinion text
        """
        try:
            # Try server-wide semantic search first (if available)
            messages = []
            if self.vectorize_client:
                try:
                    logger.info(f"Trying server semantic search for trigger word: {trigger_word}")
                    results = await self.vectorize_client.query_server_messages(
                        query_text=trigger_word,
                        guild_id=guild_id,
                        top_k=50
                    )
                    if results:
                        messages = [{"content": r["content"], "username": r["username"]} for r in results]
                        logger.info(f"Server semantic search returned {len(messages)} messages for manic minute")
                except Exception as e:
                    logger.warning(f"Server semantic search failed for manic minute, falling back to PostgreSQL: {e}")

            # Fall back to PostgreSQL full-text search if semantic search unavailable or failed
            if not messages:
                async with self.db_pool.acquire() as conn:
                    search_results = await conn.fetch(
                        """
                        SELECT content, username, created_at
                        FROM discord_messages
                        WHERE deleted_at IS NULL
                            AND content IS NOT NULL
                            AND content != ''
                            AND to_tsvector('english', content) @@ plainto_tsquery('english', $1)
                        ORDER BY created_at DESC
                        LIMIT 50
                        """,
                        trigger_word
                    )

                messages = [dict(row) for row in search_results]
                logger.info(f"PostgreSQL search returned {len(messages)} messages for manic minute")

            # Pick a random extreme stance
            stance_roll = random.random()
            if stance_roll < 0.25:
                stance_instruction = "You're EXTREMELY enthusiastic but with heavy sarcasm and cynicism. You 'love' it but clearly don't."
            elif stance_roll < 0.5:
                stance_instruction = "You absolutely DESPISE this with burning passion. Be extremely negative and dismissive."
            elif stance_roll < 0.75:
                stance_instruction = "You think it's completely overrated and don't understand the hype. Be sarcastically dismissive."
            else:
                stance_instruction = "You're utterly indifferent because nothing matters. Be nihilistically apathetic and deadpan."

            # Build prompt (similar to opinion command)
            has_context = len(messages) > 5

            if has_context:
                prompt_text = f"""Based on the context from these Discord messages, react to and expand on this statement: "{topic}"

STANCE: {stance_instruction}

IMPORTANT:
- Respond with 1-2 SENTENCES MAXIMUM
- Expand on, defend, or rant about the statement above
- Match the overall sentiment and tone reflected in the messages about "{trigger_word}"
- Be confident and take a clear stance following the stance instruction above
- Do NOT say "opinions are divided" or "people think" - this is YOUR take
- Do NOT write essays or long explanations - keep it snappy
- Make it conversational and natural, like you're ranting in a Discord chat
- You're in a MANIC state - be unhinged, intense, and over-the-top

Now react to: "{topic}" """
            else:
                prompt_text = f"""React to and expand on this statement: "{topic}"

STANCE: {stance_instruction}

IMPORTANT:
- Respond with 1-2 SENTENCES MAXIMUM
- Expand on, defend, or rant about the statement above
- Be confident and take a clear stance following the stance instruction above
- Do NOT say "opinions are divided" or "people think" - this is YOUR take
- Do NOT write essays or long explanations - keep it snappy
- Make it conversational and natural, like you're ranting in a Discord chat
- You're in a MANIC state - be unhinged, intense, and over-the-top

Now react to: "{topic}" """

            # Sample messages for context
            if has_context:
                sampled = random.sample(messages, min(30, len(messages)))
                message_context = "\n\n".join(
                    [f"[{msg['username']}]: {msg['content'][:200]}" for msg in sampled]
                )
                full_prompt = f"{prompt_text}\n\nContext messages:\n{message_context}"
            else:
                full_prompt = prompt_text

            # Generate response
            response, _ = await self.llm.generate_response(
                username="Dungarmatic",
                messages=messages if has_context else [],
                prompt=full_prompt,
                temperature=0.95,  # High temperature for unhinged rants
            )

            return response

        except Exception as e:
            logger.error(f"Error generating opinion rant: {e}", exc_info=True)
            # Return fallback
            return f"*confused robot noises about {topic}*"

    # =================================================================
    # ADMIN COMMANDS
    # =================================================================

    @commands.command(name="manic_corpus")
    @commands.has_role("admin")
    async def view_corpus(self, ctx: commands.Context, page: int = 1):
        """
        View the current trigger word corpus (paginated)

        Usage:
            !manic_corpus        # View page 1
            !manic_corpus 2      # View page 2
        """
        try:
            # Get all corpus words
            async with self.db_pool.acquire() as conn:
                words = await conn.fetch(
                    """
                    SELECT
                        word,
                        sentiment_score,
                        word_frequency_pct,
                        triggered_count,
                        last_triggered_at,
                        manually_added
                    FROM trigger_corpus
                    ORDER BY triggered_count DESC, word ASC
                    """
                )

            if not words:
                await ctx.send("📋 Trigger corpus is empty. Use `!manic_refresh` to populate it.")
                return

            # Pagination
            per_page = 20
            total_pages = (len(words) + per_page - 1) // per_page
            page = max(1, min(page, total_pages))

            start_idx = (page - 1) * per_page
            end_idx = start_idx + per_page
            page_words = words[start_idx:end_idx]

            # Build embed
            embed = discord.Embed(
                title=f"🎯 Trigger Word Corpus (Page {page}/{total_pages})",
                description=f"Total words: **{len(words)}**",
                color=discord.Color.red()
            )

            # Group words into chunks for fields
            for i in range(0, len(page_words), 10):
                chunk = page_words[i:i+10]
                field_lines = []

                for word_data in chunk:
                    flag = "✋" if word_data['manually_added'] else ""
                    triggers = word_data['triggered_count']
                    freq = word_data['word_frequency_pct'] or 0.0
                    sentiment = word_data['sentiment_score']

                    field_lines.append(
                        f"`{word_data['word']:<15}` {flag} "
                        f"💀{triggers} 📊{freq:.1f}% 😡{sentiment:.1f}"
                    )

                embed.add_field(
                    name=f"Words {start_idx + i + 1}-{start_idx + i + len(chunk)}",
                    value="\n".join(field_lines),
                    inline=False
                )

            embed.set_footer(text="💀=triggers 📊=frequency 😡=sentiment ✋=manual")

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Error in manic_corpus command: {e}", exc_info=True)
            await ctx.send(f"❌ Error: {e}")

    @commands.command(name="manic_stats")
    @commands.has_role("admin")
    async def view_stats(self, ctx: commands.Context):
        """
        View MANIC MINUTE statistics

        Usage:
            !manic_stats
        """
        try:
            # Get corpus stats
            corpus_stats = await self.corpus_manager.get_corpus_stats()

            # Get event stats
            async with self.db_pool.acquire() as conn:
                event_stats = await conn.fetchrow(
                    """
                    SELECT
                        COUNT(*) as total_events,
                        COUNT(*) FILTER (WHERE completed = TRUE) as completed_events,
                        SUM(topic_count) as total_topics,
                        AVG(generation_time_seconds) as avg_generation_time
                    FROM manic_minute_events
                    """
                )

                # Recent events
                recent_events = await conn.fetch(
                    """
                    SELECT
                        trigger_word,
                        triggered_by_username,
                        channel_name,
                        created_at,
                        topic_count
                    FROM manic_minute_events
                    WHERE completed = TRUE
                    ORDER BY created_at DESC
                    LIMIT 5
                    """
                )

            # Build embed
            embed = discord.Embed(
                title="📊 MANIC MINUTE Statistics",
                color=discord.Color.blue()
            )

            # Corpus stats
            embed.add_field(
                name="🎯 Trigger Corpus",
                value=(
                    f"**Total words:** {corpus_stats['total_words']}\n"
                    f"**Manual words:** {corpus_stats['manual_words']}\n"
                    f"**Avg sentiment:** {corpus_stats['avg_sentiment']:.2f}\n"
                    f"**Avg frequency:** {corpus_stats['avg_frequency_pct']:.2f}%\n"
                    f"**Never triggered:** {corpus_stats['never_triggered']}"
                ),
                inline=True
            )

            # Event stats
            embed.add_field(
                name="🔥 Events",
                value=(
                    f"**Total events:** {event_stats['total_events']}\n"
                    f"**Completed:** {event_stats['completed_events']}\n"
                    f"**Total topics:** {event_stats['total_topics'] or 0}\n"
                    f"**Avg time:** {event_stats['avg_generation_time'] or 0:.1f}s"
                ),
                inline=True
            )

            # Top triggered words
            if corpus_stats['top_triggered']:
                top_lines = []
                for word_data in corpus_stats['top_triggered'][:5]:
                    top_lines.append(
                        f"**{word_data['word']}**: {word_data['count']} times"
                    )

                embed.add_field(
                    name="🔥 Most Triggered Words",
                    value="\n".join(top_lines),
                    inline=False
                )

            # Recent events
            if recent_events:
                recent_lines = []
                for event in recent_events:
                    recent_lines.append(
                        f"**{event['trigger_word']}** by {event['triggered_by_username']} "
                        f"in #{event['channel_name']} ({event['topic_count']} topics)"
                    )

                embed.add_field(
                    name="📜 Recent Events",
                    value="\n".join(recent_lines),
                    inline=False
                )

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Error in manic_stats command: {e}", exc_info=True)
            await ctx.send(f"❌ Error: {e}")

    @commands.command(name="manic_test")
    @commands.has_role("admin")
    async def test_manic_minute(self, ctx: commands.Context, *, word: str):
        """
        Manually trigger a MANIC MINUTE (bypasses cooldowns)

        Usage:
            !manic_test shit
        """
        word = word.lower().strip()

        # Check if word is in corpus
        corpus = await self.corpus_manager.get_active_corpus()

        if word not in corpus:
            await ctx.send(
                f"⚠️ Word '{word}' is not in the trigger corpus. "
                f"Use `!manic_add {word}` first, or `!manic_refresh` to rebuild corpus."
            )
            return

        await ctx.send(f"🧪 Testing MANIC MINUTE with trigger word: **{word}**")

        # Trigger manually (bypass cooldowns)
        asyncio.create_task(
            self._execute_manic_minute(
                channel=ctx.channel,
                trigger_word=word,
                triggered_by=ctx.author,
                trigger_message_id=ctx.message.id
            )
        )

    @commands.command(name="manic_add")
    @commands.has_role("admin")
    async def add_word(self, ctx: commands.Context, word: str, sentiment: float = 0.7):
        """
        Manually add a word to the trigger corpus

        Usage:
            !manic_add politics
            !manic_add controversial 0.8
        """
        word = word.lower().strip()

        if len(word) < 3:
            await ctx.send("❌ Word must be at least 3 characters long.")
            return

        if sentiment < 0.0 or sentiment > 1.0:
            await ctx.send("❌ Sentiment score must be between 0.0 and 1.0")
            return

        try:
            added = await self.corpus_manager.add_word_to_corpus(word, sentiment, manually=True)

            if added:
                await ctx.send(
                    f"✅ Added **{word}** to trigger corpus (sentiment: {sentiment:.2f})"
                )
            else:
                await ctx.send(f"ℹ️ Word **{word}** is already in the corpus.")

        except Exception as e:
            logger.error(f"Error adding word: {e}", exc_info=True)
            await ctx.send(f"❌ Error: {e}")

    @commands.command(name="manic_remove")
    @commands.has_role("admin")
    async def remove_word(self, ctx: commands.Context, word: str):
        """
        Remove a word from the trigger corpus

        Usage:
            !manic_remove politics
        """
        word = word.lower().strip()

        try:
            removed = await self.corpus_manager.remove_word_from_corpus(word)

            if removed:
                await ctx.send(f"✅ Removed **{word}** from trigger corpus")
            else:
                await ctx.send(f"❌ Word **{word}** not found in corpus")

        except Exception as e:
            logger.error(f"Error removing word: {e}", exc_info=True)
            await ctx.send(f"❌ Error: {e}")

    @commands.command(name="manic_refresh")
    @commands.has_role("admin")
    async def refresh_corpus(self, ctx: commands.Context, target_size: int | None = None):
        """
        Force refresh of the trigger corpus from candidates

        Usage:
            !manic_refresh       # Use default target size (75)
            !manic_refresh 50    # Custom size
        """
        # Use class default if not specified
        if target_size is None:
            target_size = self.corpus_target_size

        await ctx.send(f"🔄 Refreshing trigger corpus (target: {target_size} words)...")

        try:
            stats = await self.corpus_manager.refresh_corpus(
                target_size=target_size,
                min_frequency_pct=self.corpus_min_frequency_pct,
                max_frequency_pct=self.corpus_max_frequency_pct,
                min_sentiment_score=self.corpus_min_sentiment_score,
                min_infrequency_score=self.corpus_min_infrequency_score
            )

            embed = discord.Embed(
                title="✅ Corpus Refresh Complete",
                color=discord.Color.green()
            )

            embed.add_field(name="Added", value=str(stats['added']), inline=True)
            embed.add_field(name="Removed", value=str(stats['removed']), inline=True)
            embed.add_field(name="Total", value=str(stats['total']), inline=True)
            embed.add_field(
                name="Candidates Evaluated",
                value=str(stats['candidates_evaluated']),
                inline=True
            )
            embed.add_field(
                name="Duration",
                value=f"{stats['duration_seconds']:.2f}s",
                inline=True
            )

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Error refreshing corpus: {e}", exc_info=True)
            await ctx.send(f"❌ Error: {e}")

    @commands.command(name="manic_cooldowns")
    @commands.has_role("admin")
    async def view_cooldowns(self, ctx: commands.Context):
        """
        View current cooldown status

        Usage:
            !manic_cooldowns
        """
        try:
            embed = discord.Embed(
                title="⏱️ MANIC MINUTE Cooldowns",
                color=discord.Color.orange()
            )

            # Global settings
            embed.add_field(
                name="⚙️ Settings",
                value=(
                    f"**Channel cooldown:** {self.channel_cooldown_hours} hour(s)\n"
                    f"**Word cooldown:** {self.word_cooldown_hours} hour(s)"
                ),
                inline=False
            )

            # Check current channel cooldown
            channel_on_cooldown = await self._is_channel_on_cooldown(ctx.channel.id)

            # Get recent event in this channel
            async with self.db_pool.acquire() as conn:
                last_event = await conn.fetchrow(
                    """
                    SELECT created_at, trigger_word
                    FROM manic_minute_events
                    WHERE channel_id = $1
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    ctx.channel.id
                )

            if last_event:
                time_since = datetime.now(timezone.utc) - last_event['created_at']
                minutes_ago = int(time_since.total_seconds() / 60)

                status = "🔴 ON COOLDOWN" if channel_on_cooldown else "🟢 READY"

                embed.add_field(
                    name=f"📍 #{ctx.channel.name}",
                    value=(
                        f"**Status:** {status}\n"
                        f"**Last trigger:** {minutes_ago} minutes ago\n"
                        f"**Word:** {last_event['trigger_word']}"
                    ),
                    inline=False
                )
            else:
                embed.add_field(
                    name=f"📍 #{ctx.channel.name}",
                    value="**Status:** 🟢 READY (never triggered)",
                    inline=False
                )

            # Words recently triggered
            async with self.db_pool.acquire() as conn:
                recent_words = await conn.fetch(
                    """
                    SELECT word, last_triggered_at
                    FROM trigger_corpus
                    WHERE last_triggered_at IS NOT NULL
                    ORDER BY last_triggered_at DESC
                    LIMIT 10
                    """
                )

            if recent_words:
                word_lines = []
                for word_data in recent_words[:5]:
                    time_since = datetime.now(timezone.utc) - word_data['last_triggered_at']
                    hours_ago = time_since.total_seconds() / 3600

                    on_cooldown = await self._is_word_on_cooldown(word_data['word'])
                    status = "🔴" if on_cooldown else "🟢"

                    word_lines.append(
                        f"{status} **{word_data['word']}** - {hours_ago:.1f}h ago"
                    )

                embed.add_field(
                    name="🔤 Recently Triggered Words",
                    value="\n".join(word_lines),
                    inline=False
                )

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Error in cooldowns command: {e}", exc_info=True)
            await ctx.send(f"❌ Error: {e}")

    @commands.command(name="manic_classify")
    @commands.has_role("admin")
    async def classify_word(self, ctx: commands.Context, *, word: str):
        """
        Test LLM classification of a word

        Usage:
            !manic_classify politics
        """
        word = word.lower().strip()

        await ctx.send(f"🤖 Classifying word: **{word}**...")

        try:
            # Get sample messages
            sample_messages = await self.word_analyzer.get_sample_messages_for_word(word, limit=5)

            # Classify
            is_negative, sentiment_score = await self.word_analyzer.classify_word_sentiment(
                word, sample_messages
            )

            embed = discord.Embed(
                title=f"🤖 Classification: {word}",
                color=discord.Color.red() if is_negative else discord.Color.green()
            )

            embed.add_field(
                name="Result",
                value=f"**Negative:** {'Yes' if is_negative else 'No'}\n**Score:** {sentiment_score:.2f}",
                inline=False
            )

            if sample_messages:
                embed.add_field(
                    name="Sample Messages",
                    value="\n".join([f"• {msg[:80]}..." for msg in sample_messages[:3]]),
                    inline=False
                )

            # Check if in corpus
            corpus = await self.corpus_manager.get_active_corpus()
            in_corpus = word in corpus

            embed.add_field(
                name="Corpus Status",
                value=f"{'✅ In corpus' if in_corpus else '❌ Not in corpus'}",
                inline=False
            )

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Error classifying word: {e}", exc_info=True)
            await ctx.send(f"❌ Error: {e}")

    @commands.command(name="manic_events")
    @commands.has_role("admin")
    async def view_events(self, ctx: commands.Context, limit: int = 10):
        """
        View recent MANIC MINUTE events

        Usage:
            !manic_events        # Last 10 events
            !manic_events 20     # Last 20 events
        """
        try:
            async with self.db_pool.acquire() as conn:
                events = await conn.fetch(
                    """
                    SELECT
                        event_id,
                        trigger_word,
                        triggered_by_username,
                        channel_name,
                        created_at,
                        topic_count,
                        completed,
                        generation_time_seconds
                    FROM manic_minute_events
                    ORDER BY created_at DESC
                    LIMIT $1
                    """,
                    limit
                )

            if not events:
                await ctx.send("📋 No MANIC MINUTE events found.")
                return

            embed = discord.Embed(
                title=f"📜 Recent MANIC MINUTE Events (Last {len(events)})",
                color=discord.Color.purple()
            )

            for event in events:
                status = "✅" if event['completed'] else "❌"
                time_str = event['created_at'].strftime("%Y-%m-%d %H:%M")
                gen_time = event['generation_time_seconds'] or 0

                embed.add_field(
                    name=f"{status} Event #{event['event_id']} - {event['trigger_word']}",
                    value=(
                        f"**By:** {event['triggered_by_username']}\n"
                        f"**Channel:** #{event['channel_name']}\n"
                        f"**Topics:** {event['topic_count']}\n"
                        f"**Time:** {gen_time:.1f}s\n"
                        f"**When:** {time_str}"
                    ),
                    inline=False
                )

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Error viewing events: {e}", exc_info=True)
            await ctx.send(f"❌ Error: {e}")

    # =================================================================
    # BACKGROUND TASKS
    # =================================================================

    @tasks.loop(time=time(hour=0, minute=0))  # Run daily at midnight UTC
    async def daily_corpus_refresh(self):
        """
        Daily background task to refresh the trigger corpus

        Runs at midnight UTC to rebuild the corpus from the latest word candidates
        """
        logger.info("🔄 Starting daily corpus refresh...")

        try:
            stats = await self.corpus_manager.refresh_corpus(
                target_size=self.corpus_target_size,
                min_frequency_pct=self.corpus_min_frequency_pct,
                max_frequency_pct=self.corpus_max_frequency_pct,
                min_sentiment_score=self.corpus_min_sentiment_score,
                min_infrequency_score=self.corpus_min_infrequency_score
            )

            logger.info(
                f"✅ Daily corpus refresh complete: "
                f"added {stats['added']}, removed {stats['removed']}, "
                f"total {stats['total']} words"
            )

        except Exception as e:
            logger.error(f"Error in daily corpus refresh: {e}", exc_info=True)

    @daily_corpus_refresh.before_loop
    async def before_daily_corpus_refresh(self):
        """Wait for the bot to be ready before starting the daily task"""
        await self.bot.wait_until_ready()
        logger.info("Daily corpus refresh task initialized")

    @tasks.loop(hours=1)  # Run every hour
    async def hourly_frequency_update(self):
        """
        Hourly background task to update word frequencies

        Analyzes recent messages and updates word frequency statistics
        """
        logger.info("📊 Starting hourly word frequency update...")

        try:
            count = await self.word_analyzer.update_word_frequencies(
                analysis_window_size=10000,
                min_word_count=5
            )

            logger.info(f"✅ Hourly frequency update complete: updated {count} words")

            # Also classify some pending words (batch of 10)
            classified = await self.word_analyzer.classify_pending_words(batch_size=10)

            if classified > 0:
                logger.info(f"✅ Classified {classified} pending words")

        except Exception as e:
            logger.error(f"Error in hourly frequency update: {e}", exc_info=True)

    @hourly_frequency_update.before_loop
    async def before_hourly_frequency_update(self):
        """Wait for the bot to be ready before starting the hourly task"""
        await self.bot.wait_until_ready()
        logger.info("Hourly frequency update task initialized")
