#!/usr/bin/env python3
"""
Batch classify pending words to build corpus faster
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dungardos.config import POSTGRES_URI
from dungardos.database import DatabasePool
from dungardos.word_analyzer import WordAnalyzer


async def main():
    """Classify a large batch of words"""
    batch_size = int(sys.argv[1]) if len(sys.argv) > 1 else 50

    print(f"🤖 Starting batch classification of {batch_size} words...")

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=2, max_size=5)

    # Use local VADER sentiment (fast!) instead of LLM API calls
    analyzer = WordAnalyzer(db_pool, use_local_sentiment=True)

    try:
        classified = await analyzer.classify_pending_words(
            batch_size=batch_size,
            min_frequency_pct=0.0,  # No minimum - classify all words with count >= 10
            max_frequency_pct=10.0
        )

        print(f"\n✅ Classified {classified} words!")

        # Show stats after
        async with db_pool.acquire() as conn:
            negative = await conn.fetchval(
                "SELECT COUNT(*) FROM trigger_word_candidates WHERE is_negative = TRUE"
            )
            pending = await conn.fetchval(
                "SELECT COUNT(*) FROM trigger_word_candidates WHERE is_negative IS NULL"
            )

        print(f"\n📊 Updated Status:")
        print(f"  Negative words (usable): {negative}")
        print(f"  Pending classification: {pending}")

    finally:
        await db_pool.close()


if __name__ == "__main__":
    asyncio.run(main())
