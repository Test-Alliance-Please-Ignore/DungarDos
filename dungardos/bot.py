"""
Main Discord bot class
"""

import logging

from discord.ext import commands

from dungardos.database import DatabasePool
from dungardos.indexer import MessageIndexer
from dungardos.emulator import UserEmulator
from dungardos.manic_minute import ManicMinute

logger = logging.getLogger(__name__)


class DiscordIndexerBot(commands.Bot):
    """Main bot class"""

    def __init__(self, db_pool: DatabasePool, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.db_pool = db_pool

    async def setup_hook(self):
        """Set up the bot"""
        await self.add_cog(MessageIndexer(self, self.db_pool))
        await self.add_cog(UserEmulator(self, self.db_pool))
        await self.add_cog(ManicMinute(self, self.db_pool))
        logger.info("Bot setup complete")

    async def on_ready(self):
        """Bot is ready"""
        logger.info(f"Logged in as {self.user} (ID: {self.user.id})")
        logger.info(f"Connected to {len(self.guilds)} guilds")
