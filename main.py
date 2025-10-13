"""
Discord Bot for Message Indexing to PostgreSQL
Uses discord.py and asyncpg for efficient async operations
"""

import asyncio
import logging

import discord

from dungardos import DiscordIndexerBot, DatabasePool
from dungardos.config import BOT_TOKEN as TOKEN
from dungardos.config import POSTGRES_URI as DATABASE_URL

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("discord_indexer")


async def main():
    """Main function to run the bot"""
    # Load configuration from environment variables
    if not TOKEN:
        logger.error(
            "No bot token provided. Set DISCORD_BOT_TOKEN environment variable"
        )
        return

    # Set up intents
    intents = discord.Intents.default()
    intents.message_content = True  # Required for reading message content
    intents.messages = True
    intents.guilds = True
    intents.reactions = True

    # Initialize database pool
    db_pool = DatabasePool()
    await db_pool.init_pool(DATABASE_URL)

    # Create and run bot
    bot = DiscordIndexerBot(db_pool=db_pool, command_prefix="!", intents=intents)

    try:
        await bot.start(TOKEN)
    except KeyboardInterrupt:
        logger.info("Bot shutting down...")
    finally:
        await db_pool.close()
        await bot.close()


if __name__ == "__main__":
    asyncio.run(main())
