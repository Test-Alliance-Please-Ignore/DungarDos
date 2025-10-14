"""
Discord message cog for emulating users
"""

import asyncio
import json
import logging
from datetime import datetime, timezone

import asyncpg
import discord
from discord.ext import commands, tasks
from discord.ext.commands.bot import Bot

from dungardos.config import ALLOWED_CHANNELS, QUIET_MODE
from dungardos.database import DatabasePool
from dungardos.llm import PersonalityLLM

logger = logging.getLogger(__name__)


class UserEmulator(commands.Cog):
    """Cog for indexing Discord messages to PostgreSQL"""

    def __init__(self, bot: commands.Bot, db_pool: DatabasePool):
        self.bot = bot
        self.db_pool = db_pool
        self.llm: PersonalityLLM = PersonalityLLM()

    @commands.command(name="psychoanalyze")
    async def psychoanalyze(
        self, ctx: commands.Context[Bot], user: discord.Member, message_count: int = 100
    ):
        if QUIET_MODE:
            return

        # Allow users to psychoanalyze themselves, or ozzeh to analyze anyone
        if ctx.author.name != "ozzeh" and user.id != ctx.author.id:
            await ctx.message.reply("You can only psychoanalyze yourself!")
            return

        if not user:
            await ctx.message.reply("What user?")
            return

        # Use stratified sampling to get messages spread across user's entire history
        messages = await self.db_pool.get_messages_by_username(
            user.name,
            limit=message_count,
            include_deleted=False,
            stratified_sample=True,
        )
        stats = await self.db_pool.analyze_user_message_statistics(user_id=user.id)

        analysis = await self.llm.analyze_personality(
            username=user.name, messages=messages, stats=stats
        )

        embed = discord.Embed(
            title=f"🧠 Personality Analysis: {user.name}",
            color=user.color if hasattr(user, "color") else discord.Color.green(),
        )

        # Calculate time span
        time_span = "Unknown"
        if stats["first_message_time"] and stats["last_message_time"]:
            delta = stats["last_message_time"] - stats["first_message_time"]
            days = delta.days
            if days > 365:
                time_span = f"{days // 365} years"
            elif days > 30:
                time_span = f"{days // 30} months"
            else:
                time_span = f"{days} days"

        # Calculate percentages safely
        if stats["message_count"] > 0:
            attachment_pct = (
                stats["messages_with_attachments"] / stats["message_count"] * 100
            )
            reaction_pct = (
                stats["messages_with_reactions"] / stats["message_count"] * 100
            )
        else:
            attachment_pct = 0.0
            reaction_pct = 0.0

        embed.add_field(
            name="📊 Message Statistics",
            value=f"**Total Messages:** {stats['message_count']:,}\n"
            f"**Avg Length:** {stats['avg_message_length']:.0f} chars\n"
            f"**Total Characters:** {stats['total_characters']:,}\n"
            f"**Active Period:** {time_span}\n"
            f"**With Attachments:** {stats['messages_with_attachments']} ({attachment_pct:.1f}%)\n"
            f"**With Reactions:** {stats['messages_with_reactions']} ({reaction_pct:.1f}%)",
            inline=False,
        )

        for field_name, field_value in analysis.items():
            if field_value:  # Only add non-empty fields
                embed.add_field(name=field_name, value=field_value, inline=False)

        embed.set_thumbnail(url=user.display_avatar.url)
        embed.set_footer(text=f"Analysis based on {len(messages)} messages")

        await ctx.send(embed=embed)

    @psychoanalyze.error
    async def psychoanalyze_error(self, ctx: commands.Context[Bot], error):
        """Handle errors for psychoanalyze command"""
        if isinstance(error, commands.CommandOnCooldown):
            minutes = int(error.retry_after // 60)
            seconds = int(error.retry_after % 60)

            if minutes > 0:
                time_str = f"{minutes}m {seconds}s"
            else:
                time_str = f"{seconds}s"

            embed = discord.Embed(
                title="⏱️ Cooldown Active",
                description=f"You can use `!psychoanalyze` again in **{time_str}**",
                color=discord.Color.orange(),
            )
            await ctx.message.reply(embed=embed, delete_after=10)

    @commands.command(name="ask")
    @commands.cooldown(1, 120, commands.BucketType.user)  # 1 use per 2 minutes per user
    async def ask_as_user(
        self,
        ctx: commands.Context[Bot],
        user: discord.Member,
        *,
        question: str,
    ):
        """
        Generate a response in the style of the specified user
        Usage: !ask @user What's your favorite programming language?
        """
        if QUIET_MODE:
            return

        await ctx.defer()

        try:
            import random

            # Get a larger sample to mix old and new messages
            all_messages = await self.db_pool.get_messages_by_user_id(
                user.id, limit=500
            )

            if len(all_messages) < 20:
                embed = discord.Embed(
                    description=f"⚠️ {user.mention} needs at least 20 messages for accurate personality modeling.\nCurrent count: {len(all_messages)}",
                    color=discord.Color.orange(),
                )
                await ctx.send(embed=embed)

                return

            # Mix old and new messages to avoid recency bias
            # Take 50% from recent messages, 50% from older messages
            total_to_sample = min(200, len(all_messages))
            recent_count = total_to_sample // 2
            old_count = total_to_sample - recent_count

            # Split messages into recent and old halves
            midpoint = len(all_messages) // 2
            recent_messages = all_messages[:midpoint]
            old_messages = all_messages[midpoint:]

            # Sample from each half
            messages = []
            if len(recent_messages) > 0:
                messages.extend(
                    random.sample(
                        recent_messages, min(recent_count, len(recent_messages))
                    )
                )
            if len(old_messages) > 0:
                messages.extend(
                    random.sample(old_messages, min(old_count, len(old_messages)))
                )

            # Shuffle the combined list
            random.shuffle(messages)

            response, _ = await self.llm.generate_response(
                username=user.name, messages=messages, prompt=question, user_id=user.id
            )

            embed = discord.Embed(
                color=user.color if hasattr(user, "color") else discord.Color.blue()
            )

            embed.add_field(name="💭 Question", value=question, inline=False)

            embed.add_field(
                name=f"💬 {user.name} would say:", value=response, inline=False
            )

            embed.set_author(name=f"{user.name}", icon_url=user.display_avatar.url)

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Error in ask_as_user: {e}", exc_info=True)
            embed = discord.Embed(
                description=f"❌ Error: {str(e)}", color=discord.Color.red()
            )
            await ctx.send(embed=embed)

    @ask_as_user.error
    async def ask_as_user_error(self, ctx: commands.Context[Bot], error):
        """Handle errors for ask command"""
        if isinstance(error, commands.CommandOnCooldown):
            minutes = int(error.retry_after // 60)
            seconds = int(error.retry_after % 60)

            if minutes > 0:
                time_str = f"{minutes}m {seconds}s"
            else:
                time_str = f"{seconds}s"

            embed = discord.Embed(
                title="⏱️ Cooldown Active",
                description=f"You can use `!ask` again in **{time_str}**",
                color=discord.Color.orange(),
            )
            await ctx.message.reply(embed=embed, delete_after=10)

    @commands.command(name="simulate")
    @commands.cooldown(1, 60, commands.BucketType.user)  # 1 use per 1 minute per user
    async def simulate_user(
        self,
        ctx: commands.Context[Bot],
        user: discord.Member,
    ):
        """
        Generate a random phrase the user might say based on their message history
        Usage: !simulate @user
        """
        if QUIET_MODE:
            return

        await ctx.defer()

        try:
            # Get a larger sample and randomly select from it
            import random

            all_messages = await self.db_pool.get_messages_by_user_id(
                user.id, limit=500
            )

            if len(all_messages) < 20:
                embed = discord.Embed(
                    description=f"⚠️ {user.mention} needs at least 20 messages for accurate personality modeling.\nCurrent count: {len(all_messages)}",
                    color=discord.Color.orange(),
                )
                await ctx.send(embed=embed)
                return

            # Mix old and new messages to avoid recency bias
            # Use random sample size for more variation (50-150 messages)
            sample_size = random.randint(50, 150)
            total_to_sample = min(sample_size, len(all_messages))
            recent_count = total_to_sample // 2
            old_count = total_to_sample - recent_count

            # Split messages into recent and old halves
            midpoint = len(all_messages) // 2
            recent_messages = all_messages[:midpoint]
            old_messages = all_messages[midpoint:]

            # Sample from each half
            messages = []
            if len(recent_messages) > 0:
                messages.extend(
                    random.sample(
                        recent_messages, min(recent_count, len(recent_messages))
                    )
                )
            if len(old_messages) > 0:
                messages.extend(
                    random.sample(old_messages, min(old_count, len(old_messages)))
                )

            # Shuffle the combined list
            random.shuffle(messages)

            # Generate a spontaneous message
            prompt = """Generate a NEW, ORIGINAL message that this user might say, matching their style and personality.

IMPORTANT:
- DO NOT copy or repeat any of their actual messages
- Create something NEW that sounds like them but isn't something they've already said
- Match their tone, vocabulary, and typical topics
- Keep it short and natural (1-3 sentences)
- Make it feel spontaneous, like a random Discord message

Generate only the message itself, no quotes, no meta-commentary, no explanations."""

            response, used_rag = await self.llm.generate_response(
                username=user.display_name,
                messages=messages,
                prompt=prompt,
                temperature=0.9,
                user_id=user.id,
            )

            # Send as a simulated message
            embed = discord.Embed(
                description=response,
                color=user.color if hasattr(user, "color") else discord.Color.blue(),
            )

            embed.set_author(
                name=f"{user.display_name} (simulated)",
                icon_url=user.display_avatar.url,
            )

            # Update footer to show if RAG was used
            footer_text = "🤖 AI-generated simulation"
            if used_rag:
                footer_text += " • 🔍 RAG enabled"
            else:
                footer_text += " • 📚 Database sampling"
            embed.set_footer(text=footer_text)

            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Error in simulate_user: {e}", exc_info=True)
            embed = discord.Embed(
                description=f"❌ Error: {str(e)}", color=discord.Color.red()
            )
            await ctx.send(embed=embed)

    @simulate_user.error
    async def simulate_user_error(self, ctx: commands.Context[Bot], error):
        """Handle errors for simulate command"""
        if isinstance(error, commands.CommandOnCooldown):
            minutes = int(error.retry_after // 60)
            seconds = int(error.retry_after % 60)

            if minutes > 0:
                time_str = f"{minutes}m {seconds}s"
            else:
                time_str = f"{seconds}s"

            embed = discord.Embed(
                title="⏱️ Cooldown Active",
                description=f"You can use `!simulate` again in **{time_str}**",
                color=discord.Color.orange(),
            )
            await ctx.message.reply(embed=embed, delete_after=10)

    def _build_opinion_prompt(
        self, topic: str, stance_instruction: str, has_context: bool = False
    ) -> str:
        """
        Build the opinion generation prompt with consistent formatting
        """
        if has_context:
            return f"""Based on the context from these Discord messages, generate YOUR OWN definitive opinion about: "{topic}"

STANCE: {stance_instruction}

IMPORTANT:
- Respond with 1-2 SENTENCES MAXIMUM stating your opinion
- Match the overall sentiment and tone reflected in the messages
- Be confident and take a clear stance following the stance instruction above
- Do NOT say "opinions are divided" or "people think" - this is YOUR opinion
- Do NOT write essays or long explanations - keep it snappy
- Make it conversational and natural, like you're giving your take in a Discord chat

Now give YOUR opinion about: "{topic}" """
        else:
            return f"""Generate YOUR OWN definitive opinion about: "{topic}"

STANCE: {stance_instruction}

IMPORTANT:
- Respond with 1-2 SENTENCES MAXIMUM stating your opinion
- Be confident and take a clear stance following the stance instruction above
- Do NOT say "opinions are divided" or "people think" - this is YOUR opinion
- Do NOT write essays or long explanations - keep it snappy
- Make it conversational and natural, like you're giving your take in a Discord chat

Now give YOUR opinion about: "{topic}" """

    @commands.command(name="opinion")
    @commands.cooldown(1, 300, commands.BucketType.user)  # 1 use per 2 minutes per user
    async def opinion(
        self,
        ctx: commands.Context[Bot],
        *,
        topic: str,
    ):
        """
        Ask the bot what it thinks about a topic based on server messages
        Usage: !opinion pineapple on pizza
        """
        if QUIET_MODE:
            return

        await ctx.defer()

        try:
            import random

            # Check if the topic is a mention or looks like a username
            if ctx.message.mentions:
                embed = discord.Embed(
                    description="❌ The `!opinion` command is for topics, not users. Try `!simulate @user` instead.",
                    color=discord.Color.red(),
                )
                await ctx.message.reply(embed=embed)
                return

            # Search for messages containing the topic (case insensitive)
            # Using PostgreSQL full-text search
            async with self.db_pool.acquire() as conn:
                search_results = await conn.fetch(
                    """
                    SELECT content, username, user_display_name, created_at
                    FROM discord_messages
                    WHERE deleted_at IS NULL
                      AND content IS NOT NULL
                      AND content != ''
                      AND to_tsvector('english', content) @@ plainto_tsquery('english', $1)
                    ORDER BY created_at DESC
                    LIMIT 200
                    """,
                    topic,
                )

            # Convert to list of dicts
            all_messages = [dict(row) for row in search_results]

            # If not enough data, generate opinion with random sentiment anyway
            if len(search_results) < 5:
                # Pick a random strong stance since we have no data
                stance_roll = random.random()
                if stance_roll < 0.25:
                    stance_instruction = "You LOVE it passionately and think it's amazing. Be extremely enthusiastic but with a cynical edge."
                elif stance_roll < 0.5:
                    stance_instruction = "You absolutely DESPISE it with burning hatred. Be extremely negative and dismissive."
                elif stance_roll < 0.75:
                    stance_instruction = "You think it's completely overrated and don't understand the hype. Be sarcastically dismissive."
                else:
                    stance_instruction = "You're utterly indifferent because nothing matters. Be nihilistically apathetic."

                # Generate opinion without context
                prompt = self._build_opinion_prompt(
                    topic, stance_instruction, has_context=False
                )

                response, _ = await self.llm.generate_response(
                    username="Server Bot",
                    messages=[],
                    prompt=prompt,
                    temperature=0.95,
                )

                embed = discord.Embed(
                    title=f"💭 My Opinion: {topic}",
                    description=response,
                    color=discord.Color.blue(),
                )

                await ctx.send(embed=embed)
                return

            # Mix old and new messages
            sample_size = min(50, len(all_messages))
            if len(all_messages) > sample_size:
                # Take a mix from different time periods
                midpoint = len(all_messages) // 2
                recent = all_messages[:midpoint]
                old = all_messages[midpoint:]

                recent_count = sample_size // 2
                old_count = sample_size - recent_count

                sampled = []
                if len(recent) > 0:
                    sampled.extend(
                        random.sample(recent, min(recent_count, len(recent)))
                    )
                if len(old) > 0:
                    sampled.extend(random.sample(old, min(old_count, len(old))))
                random.shuffle(sampled)
            else:
                sampled = all_messages

            # Randomly decide on a stance to add more variety
            stance_roll = random.random()
            if stance_roll < 0.4:
                stance_instruction = "You genuinely like it but express it with a slightly sarcastic edge. Be positive with a hint of cynicism."
            elif stance_roll < 0.7:
                stance_instruction = "You don't like it and think it's overrated. Be negative but not over-the-top hateful."
            else:
                stance_instruction = "You're cynically indifferent or mildly amused. Give a dry, detached take."

            # Generate opinion using LLM
            prompt = self._build_opinion_prompt(
                topic, stance_instruction, has_context=True
            )

            # Format messages for context
            message_context = "\n\n".join(
                [f"[{msg['username']}]: {msg['content'][:200]}" for msg in sampled]
            )

            full_prompt = f"{prompt}\n\nContext messages:\n{message_context}"

            response, _ = await self.llm.generate_response(
                username="Server Bot",
                messages=sampled,
                prompt=full_prompt,
                temperature=0.9,
            )

            # Send response
            embed = discord.Embed(
                title=f"💭 My Opinion: {topic}",
                description=response,
                color=discord.Color.blue(),
            )
            await ctx.send(embed=embed)

        except Exception as e:
            logger.error(f"Error in bot_opinion: {e}", exc_info=True)
            embed = discord.Embed(
                description=f"❌ Error: {str(e)}", color=discord.Color.red()
            )
            await ctx.send(embed=embed)

    @opinion.error
    async def opinion_error(self, ctx: commands.Context[Bot], error):
        """Handle errors for opinion command"""
        if isinstance(error, commands.CommandOnCooldown):
            minutes = int(error.retry_after // 60)
            seconds = int(error.retry_after % 60)

            if minutes > 0:
                time_str = f"{minutes}m {seconds}s"
            else:
                time_str = f"{seconds}s"

            embed = discord.Embed(
                title="⏱️ Cooldown Active",
                description=f"You can use `!opinion` again in **{time_str}**",
                color=discord.Color.orange(),
            )
            await ctx.message.reply(embed=embed, delete_after=10)
