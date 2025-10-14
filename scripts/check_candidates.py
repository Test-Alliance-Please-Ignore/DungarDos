#!/usr/bin/env python3
"""
Check candidate word status
"""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dungardos.config import POSTGRES_URI
from dungardos.database import DatabasePool


async def main():
    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    try:
        async with db_pool.acquire() as conn:
            # Total candidates
            total = await conn.fetchval(
                "SELECT COUNT(*) FROM trigger_word_candidates"
            )

            # Classified
            classified = await conn.fetchval(
                "SELECT COUNT(*) FROM trigger_word_candidates WHERE is_negative IS NOT NULL"
            )

            # Negative
            negative = await conn.fetchval(
                "SELECT COUNT(*) FROM trigger_word_candidates WHERE is_negative = TRUE"
            )

            # Pending classification
            pending = await conn.fetchval(
                "SELECT COUNT(*) FROM trigger_word_candidates WHERE is_negative IS NULL"
            )

            print(f"\n📊 Candidate Status:")
            print(f"  Total words tracked: {total}")
            print(f"  Classified: {classified}")
            print(f"    ├─ Negative (usable): {negative}")
            print(f"    └─ Neutral/Positive: {classified - negative}")
            print(f"  Pending classification: {pending}")

            # Sample pending words
            pending_words = await conn.fetch(
                """
                SELECT word, word_count, messages_containing_word, total_messages_analyzed
                FROM trigger_word_candidates
                WHERE is_negative IS NULL
                ORDER BY word_count DESC
                LIMIT 20
                """
            )

            if pending_words:
                print(f"\n🔍 Top pending words (by usage):")
                for w in pending_words[:10]:
                    freq_pct = (w['messages_containing_word'] / w['total_messages_analyzed'] * 100) if w['total_messages_analyzed'] > 0 else 0
                    print(f"  - {w['word']:<20} count={w['word_count']:<4} freq={freq_pct:.1f}%")

    finally:
        await db_pool.close()


if __name__ == "__main__":
    asyncio.run(main())
