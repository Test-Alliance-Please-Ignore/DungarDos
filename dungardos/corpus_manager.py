"""
Corpus Management System for MANIC MINUTE
Manages the rotating set of trigger words that can initiate a MANIC MINUTE
"""

import logging
from datetime import datetime, timezone

import asyncpg

from dungardos.database import DatabasePool

logger = logging.getLogger(__name__)


class CorpusManager:
    """
    Manages the trigger word corpus - the active set of words that can trigger a MANIC MINUTE
    """

    def __init__(self, db_pool: DatabasePool):
        self.db_pool = db_pool
        self._corpus_cache: set[str] | None = None
        self._last_refresh: datetime | None = None

    async def get_active_corpus(self, use_cache: bool = True) -> set[str]:
        """
        Get the current active trigger word corpus

        Args:
            use_cache: If True, use cached corpus if available

        Returns:
            Set of trigger words currently active
        """
        # Return cache if available and requested
        if use_cache and self._corpus_cache is not None:
            return self._corpus_cache

        try:
            async with self.db_pool.acquire() as conn:
                words = await conn.fetch(
                    """
                    SELECT word
                    FROM trigger_corpus
                    ORDER BY word
                    """
                )

                self._corpus_cache = {row['word'] for row in words}
                self._last_refresh = datetime.now(timezone.utc)

                logger.debug(f"Loaded {len(self._corpus_cache)} words from trigger corpus")
                return self._corpus_cache

        except Exception as e:
            logger.error(f"Error loading active corpus: {e}", exc_info=True)
            return set()

    async def clear_cache(self):
        """Clear the cached corpus (forces reload on next access)"""
        self._corpus_cache = None
        self._last_refresh = None
        logger.debug("Corpus cache cleared")

    async def refresh_corpus(
        self,
        target_size: int = 75,
        min_frequency_pct: float = 1.0,
        max_frequency_pct: float = 10.0,
        min_sentiment_score: float = 0.5,
        min_infrequency_score: float = 0.3,
    ) -> dict:
        """
        Rebuild the trigger corpus from candidates

        This selects the best trigger word candidates based on:
        1. Frequency (infrequent but not too rare)
        2. Sentiment (negative/triggering)
        3. Not excluded manually

        Args:
            target_size: Target number of words in corpus (default: 75)
            min_frequency_pct: Minimum message frequency percentage (default: 1.0%)
            max_frequency_pct: Maximum message frequency percentage (default: 10.0%)
            min_sentiment_score: Minimum sentiment score to consider (default: 0.5)
            min_infrequency_score: Minimum infrequency score (default: 0.3)

        Returns:
            Dictionary with statistics about the refresh
        """
        logger.info(
            f"Starting corpus refresh (target size: {target_size}, "
            f"sentiment >= {min_sentiment_score}, infrequency >= {min_infrequency_score})"
        )

        start_time = datetime.now(timezone.utc)

        try:
            async with self.db_pool.acquire() as conn:
                async with conn.transaction():
                    # Get candidate words that meet criteria
                    candidates = await conn.fetch(
                        """
                        SELECT
                            word,
                            word_count,
                            messages_containing_word,
                            total_messages_analyzed,
                            sentiment_score,
                            (messages_containing_word::FLOAT / NULLIF(total_messages_analyzed, 0) * 100) as frequency_pct,
                            -- Calculate infrequency score inline
                            CASE
                                WHEN total_messages_analyzed = 0 THEN 0.0
                                WHEN (messages_containing_word::FLOAT / total_messages_analyzed * 100) < $2 THEN 0.0
                                WHEN (messages_containing_word::FLOAT / total_messages_analyzed * 100) > $3 THEN 0.0
                                WHEN word_count < 10 OR word_count > 100 THEN 0.0
                                ELSE GREATEST(0.0, 1.0 - (ABS((messages_containing_word::FLOAT / total_messages_analyzed * 100) - 4.0) / 10.0))
                            END as infrequency_score
                        FROM trigger_word_candidates
                        WHERE is_negative = TRUE
                            AND excluded = FALSE
                            AND sentiment_score >= $1
                            AND total_messages_analyzed > 0
                            AND word_count >= 10
                        ORDER BY
                            sentiment_score DESC,
                            infrequency_score DESC,
                            word_count DESC
                        LIMIT $4
                        """,
                        min_sentiment_score,
                        min_frequency_pct,
                        max_frequency_pct,
                        target_size * 2  # Get extra candidates to filter
                    )

                    # Filter by infrequency score and take top N
                    filtered_candidates = [
                        c for c in candidates
                        if c['infrequency_score'] >= min_infrequency_score
                    ][:target_size]

                    if not filtered_candidates:
                        logger.warning("No candidates found meeting criteria!")
                        elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
                        return {
                            'added': 0,
                            'removed': 0,
                            'total': 0,
                            'duration_seconds': elapsed,
                            'candidates_evaluated': len(candidates),
                            'candidates_filtered': 0
                        }

                    # Get current corpus words
                    current_corpus = await conn.fetch(
                        "SELECT word FROM trigger_corpus"
                    )
                    current_words = {row['word'] for row in current_corpus}

                    # Determine what to add and remove
                    new_words = {c['word'] for c in filtered_candidates}
                    words_to_add = new_words - current_words
                    words_to_remove = current_words - new_words

                    # Remove old words
                    if words_to_remove:
                        await conn.execute(
                            """
                            DELETE FROM trigger_corpus
                            WHERE word = ANY($1::VARCHAR[])
                            """,
                            list(words_to_remove)
                        )
                        logger.info(f"Removed {len(words_to_remove)} words from corpus")

                    # Add new words
                    added_count = 0
                    for candidate in filtered_candidates:
                        if candidate['word'] in words_to_add:
                            await conn.execute(
                                """
                                INSERT INTO trigger_corpus (
                                    word,
                                    sentiment_score,
                                    word_frequency_pct,
                                    manually_added
                                ) VALUES ($1, $2, $3, FALSE)
                                ON CONFLICT (word) DO UPDATE SET
                                    sentiment_score = EXCLUDED.sentiment_score,
                                    word_frequency_pct = EXCLUDED.word_frequency_pct
                                """,
                                candidate['word'],
                                candidate['sentiment_score'],
                                candidate['frequency_pct']
                            )
                            added_count += 1

                    # Get final corpus size
                    final_count = await conn.fetchval(
                        "SELECT COUNT(*) FROM trigger_corpus"
                    )

                    elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()

                    stats = {
                        'added': added_count,
                        'removed': len(words_to_remove),
                        'total': final_count,
                        'duration_seconds': elapsed,
                        'candidates_evaluated': len(candidates),
                        'candidates_filtered': len(filtered_candidates)
                    }

                    logger.info(
                        f"✅ Corpus refresh complete: added {added_count}, "
                        f"removed {len(words_to_remove)}, total {final_count} words "
                        f"in {elapsed:.2f}s"
                    )

                    # Clear cache to force reload
                    await self.clear_cache()

                    return stats

        except Exception as e:
            logger.error(f"Error refreshing corpus: {e}", exc_info=True)
            raise

    async def add_word_to_corpus(
        self,
        word: str,
        sentiment_score: float = 0.7,
        manually: bool = True
    ) -> bool:
        """
        Manually add a word to the trigger corpus

        Args:
            word: The word to add
            sentiment_score: Sentiment score to assign (default: 0.7)
            manually: Whether this is a manual addition (default: True)

        Returns:
            True if word was added, False if already exists
        """
        word = word.lower().strip()

        try:
            async with self.db_pool.acquire() as conn:
                # Check if word exists in candidates
                candidate = await conn.fetchrow(
                    """
                    SELECT word, sentiment_score, messages_containing_word, total_messages_analyzed
                    FROM trigger_word_candidates
                    WHERE word = $1
                    """,
                    word
                )

                # If not in candidates, add it first
                if not candidate:
                    await conn.execute(
                        """
                        INSERT INTO trigger_word_candidates (
                            word,
                            word_count,
                            is_negative,
                            sentiment_score,
                            excluded
                        ) VALUES ($1, 0, TRUE, $2, FALSE)
                        """,
                        word,
                        sentiment_score
                    )
                    logger.info(f"Added '{word}' to candidates (manually)")

                # Calculate frequency if we have data
                frequency_pct = None
                if candidate and candidate['total_messages_analyzed'] > 0:
                    frequency_pct = (
                        candidate['messages_containing_word'] /
                        candidate['total_messages_analyzed'] * 100
                    )

                # Add to corpus
                result = await conn.execute(
                    """
                    INSERT INTO trigger_corpus (
                        word,
                        sentiment_score,
                        word_frequency_pct,
                        manually_added
                    ) VALUES ($1, $2, $3, $4)
                    ON CONFLICT (word) DO NOTHING
                    """,
                    word,
                    sentiment_score,
                    frequency_pct,
                    manually
                )

                # Clear cache
                await self.clear_cache()

                if result == "INSERT 0 1":
                    logger.info(f"✅ Added '{word}' to trigger corpus (manual={manually})")
                    return True
                else:
                    logger.info(f"Word '{word}' already in corpus")
                    return False

        except Exception as e:
            logger.error(f"Error adding word '{word}' to corpus: {e}", exc_info=True)
            raise

    async def remove_word_from_corpus(self, word: str) -> bool:
        """
        Remove a word from the trigger corpus

        Args:
            word: The word to remove

        Returns:
            True if word was removed, False if not found
        """
        word = word.lower().strip()

        try:
            async with self.db_pool.acquire() as conn:
                result = await conn.execute(
                    """
                    DELETE FROM trigger_corpus
                    WHERE word = $1
                    """,
                    word
                )

                # Clear cache
                await self.clear_cache()

                if result == "DELETE 1":
                    logger.info(f"✅ Removed '{word}' from trigger corpus")
                    return True
                else:
                    logger.info(f"Word '{word}' not found in corpus")
                    return False

        except Exception as e:
            logger.error(f"Error removing word '{word}' from corpus: {e}", exc_info=True)
            raise

    async def exclude_word_from_candidates(self, word: str) -> bool:
        """
        Mark a word as excluded so it never appears in the corpus

        Args:
            word: The word to exclude

        Returns:
            True if word was excluded, False if not found
        """
        word = word.lower().strip()

        try:
            async with self.db_pool.acquire() as conn:
                async with conn.transaction():
                    # Remove from corpus if present
                    await conn.execute(
                        """
                        DELETE FROM trigger_corpus
                        WHERE word = $1
                        """,
                        word
                    )

                    # Mark as excluded in candidates
                    result = await conn.execute(
                        """
                        UPDATE trigger_word_candidates
                        SET excluded = TRUE
                        WHERE word = $1
                        """,
                        word
                    )

                    # Clear cache
                    await self.clear_cache()

                    if result.startswith("UPDATE"):
                        logger.info(f"✅ Excluded '{word}' from future corpus selections")
                        return True
                    else:
                        logger.info(f"Word '{word}' not found in candidates")
                        return False

        except Exception as e:
            logger.error(f"Error excluding word '{word}': {e}", exc_info=True)
            raise

    async def get_corpus_stats(self) -> dict:
        """
        Get statistics about the current corpus

        Returns:
            Dictionary with corpus statistics
        """
        try:
            async with self.db_pool.acquire() as conn:
                # Basic stats
                stats = await conn.fetchrow(
                    """
                    SELECT
                        COUNT(*) as total_words,
                        COUNT(*) FILTER (WHERE manually_added = TRUE) as manual_words,
                        AVG(sentiment_score) as avg_sentiment,
                        AVG(word_frequency_pct) as avg_frequency_pct,
                        SUM(triggered_count) as total_triggers
                    FROM trigger_corpus
                    """
                )

                # Top triggered words
                top_triggered = await conn.fetch(
                    """
                    SELECT word, triggered_count, last_triggered_at
                    FROM trigger_corpus
                    WHERE triggered_count > 0
                    ORDER BY triggered_count DESC
                    LIMIT 10
                    """
                )

                # Words never triggered
                never_triggered = await conn.fetchval(
                    """
                    SELECT COUNT(*)
                    FROM trigger_corpus
                    WHERE triggered_count = 0
                    """
                )

                return {
                    'total_words': stats['total_words'],
                    'manual_words': stats['manual_words'],
                    'avg_sentiment': float(stats['avg_sentiment']) if stats['avg_sentiment'] else 0.0,
                    'avg_frequency_pct': float(stats['avg_frequency_pct']) if stats['avg_frequency_pct'] else 0.0,
                    'total_triggers': stats['total_triggers'] or 0,
                    'never_triggered': never_triggered,
                    'top_triggered': [
                        {
                            'word': row['word'],
                            'count': row['triggered_count'],
                            'last_triggered': row['last_triggered_at']
                        }
                        for row in top_triggered
                    ]
                }

        except Exception as e:
            logger.error(f"Error getting corpus stats: {e}", exc_info=True)
            return {}

    async def get_words_by_sentiment(self, min_score: float = 0.7, limit: int = 20) -> list[dict]:
        """
        Get words from corpus by sentiment score

        Args:
            min_score: Minimum sentiment score
            limit: Maximum number of words to return

        Returns:
            List of word dictionaries
        """
        try:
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
                    WHERE sentiment_score >= $1
                    ORDER BY sentiment_score DESC, triggered_count ASC
                    LIMIT $2
                    """,
                    min_score,
                    limit
                )

                return [dict(row) for row in words]

        except Exception as e:
            logger.error(f"Error getting words by sentiment: {e}", exc_info=True)
            return []

    async def mark_word_triggered(self, word: str) -> bool:
        """
        Mark a word as triggered (increment count, update timestamp)

        Args:
            word: The word that was triggered

        Returns:
            True if updated successfully
        """
        try:
            async with self.db_pool.acquire() as conn:
                result = await conn.execute(
                    """
                    UPDATE trigger_corpus
                    SET triggered_count = triggered_count + 1,
                        last_triggered_at = $2
                    WHERE word = $1
                    """,
                    word,
                    datetime.now(timezone.utc)
                )

                if result == "UPDATE 1":
                    logger.debug(f"Marked '{word}' as triggered")
                    return True
                else:
                    logger.warning(f"Failed to mark '{word}' as triggered (not in corpus?)")
                    return False

        except Exception as e:
            logger.error(f"Error marking word '{word}' as triggered: {e}", exc_info=True)
            return False
