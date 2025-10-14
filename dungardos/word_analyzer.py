"""
Word Analysis System for MANIC MINUTE
Extracts words from messages, calculates frequencies, and classifies sentiment
"""

import asyncio
import logging
import re
from datetime import datetime, timezone
from typing import Set

import asyncpg
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from dungardos.database import DatabasePool
from dungardos.llm import PersonalityLLM

logger = logging.getLogger(__name__)

# Common English stopwords to exclude from trigger corpus
# These are too common and not interesting as triggers
STOPWORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "i",
    "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
    "this", "but", "his", "by", "from", "they", "we", "say", "her", "she",
    "or", "an", "will", "my", "one", "all", "would", "there", "their",
    "what", "so", "up", "out", "if", "about", "who", "get", "which", "go",
    "me", "when", "make", "can", "like", "time", "no", "just", "him", "know",
    "take", "people", "into", "year", "your", "good", "some", "could", "them",
    "see", "other", "than", "then", "now", "look", "only", "come", "its", "over",
    "think", "also", "back", "after", "use", "two", "how", "our", "work", "first",
    "well", "way", "even", "new", "want", "because", "any", "these", "give", "day",
    "most", "us", "is", "was", "are", "been", "has", "had", "were", "said", "did",
    "am", "does", "being", "having",
    # Discord/gaming common words that aren't interesting triggers
    "lol", "lmao", "rofl", "haha", "hehe", "yeah", "yep", "nope", "nah",
    "ok", "okay", "btw", "imo", "imho", "tbh", "afk", "brb", "gtg",
    "gonna", "wanna", "gotta", "dunno", "kinda", "sorta",
}


class WordAnalyzer:
    """
    Analyzes words from Discord messages to identify trigger word candidates
    """

    def __init__(self, db_pool: DatabasePool, use_local_sentiment: bool = True):
        self.db_pool = db_pool
        self.llm = PersonalityLLM()
        self.use_local_sentiment = use_local_sentiment

        # Initialize VADER for fast local sentiment analysis
        if use_local_sentiment:
            self.vader = SentimentIntensityAnalyzer()
            logger.info("Using local VADER sentiment analysis (fast, no API calls)")
        else:
            self.vader = None
            logger.info("Using LLM sentiment analysis (slow, requires API calls)")

    def extract_words(self, message_content: str) -> Set[str]:
        """
        Extract and normalize words from message content

        Args:
            message_content: Raw message text

        Returns:
            Set of normalized words (lowercase, alphanumeric only)
        """
        if not message_content:
            return set()

        # Convert to lowercase
        text = message_content.lower()

        # Remove URLs
        text = re.sub(r'https?://\S+', '', text)
        text = re.sub(r'www\.\S+', '', text)

        # Remove mentions (@user, #channel)
        text = re.sub(r'@\w+', '', text)
        text = re.sub(r'#\w+', '', text)

        # Remove Discord emojis (<:emoji:123456>)
        text = re.sub(r'<:\w+:\d+>', '', text)

        # Remove punctuation but keep apostrophes in words
        text = re.sub(r"[^\w\s']", ' ', text)

        # Extract words (must be at least 3 characters, max 30)
        words = set()
        for word in text.split():
            # Remove leading/trailing apostrophes
            word = word.strip("'")

            # Skip if too short, too long, or is a stopword
            if len(word) < 3 or len(word) > 30:
                continue

            if word in STOPWORDS:
                continue

            # Skip if word is all numbers
            if word.isdigit():
                continue

            # Skip words with too many repeated characters (e.g., "looooool")
            if re.search(r'(.)\1{3,}', word):
                continue

            words.add(word)

        return words

    async def update_word_frequencies(
        self,
        analysis_window_size: int = 10000,
        min_word_count: int = 5
    ) -> int:
        """
        Analyze recent messages and update word frequency statistics

        This scans recent messages, extracts words, and updates the
        trigger_word_candidates table with frequency statistics.

        Args:
            analysis_window_size: Number of recent messages to analyze
            min_word_count: Minimum occurrences to track a word

        Returns:
            Number of words updated
        """
        logger.info(f"Starting word frequency analysis on {analysis_window_size} messages...")
        start_time = datetime.now(timezone.utc)

        try:
            async with self.db_pool.acquire() as conn:
                # Get recent messages
                messages = await conn.fetch(
                    """
                    SELECT message_id, content
                    FROM discord_messages
                    WHERE deleted_at IS NULL
                        AND is_bot = FALSE
                        AND content IS NOT NULL
                        AND content != ''
                        AND NOT content LIKE '!%'
                    ORDER BY created_at DESC
                    LIMIT $1
                    """,
                    analysis_window_size
                )

                total_messages = len(messages)
                logger.info(f"Analyzing {total_messages} messages...")

                # Count word occurrences
                word_counts = {}  # word -> count of messages containing word
                word_total_occurrences = {}  # word -> total occurrences

                for msg in messages:
                    words = self.extract_words(msg['content'])

                    for word in words:
                        # Count messages containing this word (once per message)
                        word_counts[word] = word_counts.get(word, 0) + 1

                        # Count total occurrences (could be multiple per message)
                        word_total_occurrences[word] = word_total_occurrences.get(word, 0) + msg['content'].lower().count(word)

                # Filter to words meeting minimum threshold
                filtered_words = {
                    word: count
                    for word, count in word_counts.items()
                    if count >= min_word_count
                }

                logger.info(f"Found {len(filtered_words)} words meeting minimum threshold of {min_word_count}")

                # Update database in batches
                updated_count = 0
                batch_size = 100

                word_items = list(filtered_words.items())
                for i in range(0, len(word_items), batch_size):
                    batch = word_items[i:i + batch_size]

                    async with conn.transaction():
                        for word, messages_containing in batch:
                            await conn.execute(
                                """
                                INSERT INTO trigger_word_candidates (
                                    word,
                                    word_count,
                                    messages_containing_word,
                                    total_messages_analyzed,
                                    first_seen,
                                    last_seen,
                                    last_frequency_check
                                ) VALUES ($1, $2, $3, $4, $5, $6, $7)
                                ON CONFLICT (word) DO UPDATE SET
                                    word_count = trigger_word_candidates.word_count + EXCLUDED.word_count,
                                    messages_containing_word = EXCLUDED.messages_containing_word,
                                    total_messages_analyzed = EXCLUDED.total_messages_analyzed,
                                    last_seen = EXCLUDED.last_seen,
                                    last_frequency_check = EXCLUDED.last_frequency_check
                                """,
                                word,
                                word_total_occurrences[word],
                                messages_containing,
                                total_messages,
                                datetime.now(timezone.utc),
                                datetime.now(timezone.utc),
                                datetime.now(timezone.utc)
                            )
                            updated_count += 1

                    logger.debug(f"Updated batch {i // batch_size + 1}, total words: {updated_count}")

                elapsed = (datetime.now(timezone.utc) - start_time).total_seconds()
                logger.info(
                    f"✅ Word frequency update complete: {updated_count} words updated in {elapsed:.2f}s"
                )

                return updated_count

        except Exception as e:
            logger.error(f"Error updating word frequencies: {e}", exc_info=True)
            raise

    def calculate_infrequency_score(
        self,
        messages_containing: int,
        total_messages: int,
        word_count: int
    ) -> float:
        """
        Calculate how "infrequent but not never used" a word is

        We want words that are:
        - Not too common (< 10% of messages)
        - Not too rare (> 1% of messages, or at least 10 occurrences)
        - Interesting frequency band for triggers

        Args:
            messages_containing: Number of messages containing this word
            total_messages: Total messages analyzed
            word_count: Total occurrences of word

        Returns:
            Score from 0.0 to 1.0, where higher = better trigger candidate
            Returns 0.0 if word doesn't meet criteria
        """
        if total_messages == 0:
            return 0.0

        # Calculate percentage of messages containing this word
        frequency_pct = (messages_containing / total_messages) * 100

        # Ideal range: 1% to 10% of messages
        if frequency_pct < 1.0 or frequency_pct > 10.0:
            return 0.0

        # Also check absolute count (at least 10 occurrences, max 100)
        if word_count < 10 or word_count > 100:
            return 0.0

        # Score based on how close to ideal frequency (around 3-5%)
        ideal_frequency = 4.0
        deviation = abs(frequency_pct - ideal_frequency)

        # Normalize score (closer to ideal = higher score)
        score = max(0.0, 1.0 - (deviation / 10.0))

        return score

    def classify_word_sentiment_local(self, word: str) -> tuple[bool, float]:
        """
        Use VADER (local) to classify word sentiment - FAST, no API calls

        Args:
            word: The word to classify

        Returns:
            Tuple of (is_negative, sentiment_score)
            - is_negative: True if word is negative/triggering
            - sentiment_score: 0.0 (neutral) to 1.0 (very negative)
        """
        if not self.vader:
            raise RuntimeError("VADER not initialized. Set use_local_sentiment=True")

        # Get sentiment scores
        scores = self.vader.polarity_scores(word)

        # VADER returns: neg, neu, pos, compound
        # We want negative/triggering words
        # compound: -1 (very negative) to +1 (very positive)

        compound = scores['compound']
        neg_score = scores['neg']

        # Convert to our scale (0.0 to 1.0, where higher = more negative)
        # If compound is negative and neg_score is high, it's triggering
        if compound < 0:
            # Negative word
            sentiment_score = abs(compound)  # -0.8 becomes 0.8
            is_negative = sentiment_score >= 0.4  # Threshold for "negative enough" (lowered to catch more words)
        else:
            # Neutral or positive
            sentiment_score = max(0.0, neg_score)  # Use raw negative component
            is_negative = False

        logger.debug(
            f"VADER classified '{word}': compound={compound:.2f}, "
            f"neg={neg_score:.2f} -> is_negative={is_negative}, score={sentiment_score:.2f}"
        )

        return is_negative, sentiment_score

    async def classify_word_sentiment(
        self,
        word: str,
        sample_messages: list[str] | None = None
    ) -> tuple[bool, float]:
        """
        Classify whether a word is negative/triggering

        Uses local VADER by default (fast), or LLM if configured (slow but more accurate)

        Args:
            word: The word to classify
            sample_messages: Optional list of message snippets containing the word

        Returns:
            Tuple of (is_negative, sentiment_score)
            - is_negative: True if word is negative/triggering
            - sentiment_score: 0.0 (neutral) to 1.0 (very negative)
        """
        # Use local sentiment if enabled (default)
        if self.use_local_sentiment:
            return self.classify_word_sentiment_local(word)

        # Otherwise use LLM (slow but more nuanced)
        # Build context from sample messages if provided
        context = ""
        if sample_messages:
            context = "\n\nExample usage in messages:\n" + "\n".join([
                f"- {msg[:100]}" for msg in sample_messages[:5]
            ])

        prompt = f"""Analyze the word "{word}" and determine if it could be considered negative, triggering, or controversial in a Discord gaming community context.

Consider:
1. Is it profanity or offensive language?
2. Is it related to controversial topics (politics, religion, sensitive social issues)?
3. Is it associated with negativity, anger, or conflict?
4. Would mentioning it likely spark strong reactions or debates?

{context}

Respond ONLY with a JSON object in this exact format:
{{"is_negative": true/false, "sentiment_score": 0.0-1.0, "reason": "brief explanation"}}

Sentiment score scale:
- 0.0-0.3: Neutral/positive
- 0.4-0.6: Mildly negative or controversial
- 0.7-0.9: Very negative or highly controversial
- 1.0: Extremely offensive or triggering

Be objective and consider gaming community norms."""

        try:
            if self.llm.provider in ("openai", "cloudflare"):
                response = await self.llm.client.chat.completions.create(
                    model=self.llm.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a content moderation analyst. Respond ONLY with valid JSON."
                        },
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,
                    max_tokens=150
                )
                content = response.choices[0].message.content

            elif self.llm.provider == "anthropic":
                response = await self.llm.client.messages.create(
                    model=self.llm.model_name,
                    system="You are a content moderation analyst. Respond ONLY with valid JSON.",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.3,
                    max_tokens=150
                )
                content = response.content[0].text

            # Parse JSON response
            import json
            # Extract JSON from response (handle markdown code blocks)
            json_match = re.search(r'\{.*\}', content, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                is_negative = result.get('is_negative', False)
                sentiment_score = float(result.get('sentiment_score', 0.0))

                logger.debug(
                    f"Classified '{word}': is_negative={is_negative}, "
                    f"score={sentiment_score:.2f}, reason={result.get('reason', 'N/A')}"
                )

                return is_negative, sentiment_score
            else:
                logger.warning(f"Failed to parse JSON from LLM response for word '{word}'")
                return False, 0.0

        except Exception as e:
            logger.error(f"Error classifying word '{word}': {e}", exc_info=True)
            # Default to not negative on error
            return False, 0.0

    async def get_sample_messages_for_word(
        self,
        word: str,
        limit: int = 5
    ) -> list[str]:
        """
        Get sample messages containing a specific word for context

        Args:
            word: The word to search for
            limit: Maximum number of sample messages

        Returns:
            List of message content strings
        """
        try:
            async with self.db_pool.acquire() as conn:
                messages = await conn.fetch(
                    """
                    SELECT content
                    FROM discord_messages
                    WHERE deleted_at IS NULL
                        AND is_bot = FALSE
                        AND LOWER(content) LIKE '%' || $1 || '%'
                    ORDER BY RANDOM()
                    LIMIT $2
                    """,
                    word.lower(),
                    limit
                )

                return [msg['content'] for msg in messages]

        except Exception as e:
            logger.error(f"Error getting sample messages for word '{word}': {e}")
            return []

    async def classify_pending_words(
        self,
        batch_size: int = 20,
        min_frequency_pct: float = 1.0,
        max_frequency_pct: float = 10.0
    ) -> int:
        """
        Classify words that haven't been classified yet

        This is called periodically to classify new words that have been
        added to trigger_word_candidates but don't have sentiment classification.

        Args:
            batch_size: Number of words to classify in one run
            min_frequency_pct: Minimum frequency percentage to consider
            max_frequency_pct: Maximum frequency percentage to consider

        Returns:
            Number of words classified
        """
        logger.info(f"Starting classification of pending words (batch size: {batch_size})...")

        try:
            async with self.db_pool.acquire() as conn:
                # Get words needing classification in the right frequency range
                words = await conn.fetch(
                    """
                    SELECT
                        word,
                        messages_containing_word,
                        total_messages_analyzed,
                        word_count
                    FROM trigger_word_candidates
                    WHERE is_negative IS NULL
                        AND excluded = FALSE
                        AND total_messages_analyzed > 0
                        AND (messages_containing_word::FLOAT / total_messages_analyzed::FLOAT * 100) >= $1
                        AND (messages_containing_word::FLOAT / total_messages_analyzed::FLOAT * 100) <= $2
                        AND word_count >= 10
                    ORDER BY word_count DESC
                    LIMIT $3
                    """,
                    min_frequency_pct,
                    max_frequency_pct,
                    batch_size
                )

                if not words:
                    logger.info("No words pending classification")
                    return 0

                logger.info(f"Classifying {len(words)} words...")

                classified_count = 0
                for word_row in words:
                    word = word_row['word']

                    # Get sample messages for context (only if using LLM)
                    sample_messages = None
                    if not self.use_local_sentiment:
                        sample_messages = await self.get_sample_messages_for_word(word, limit=5)

                    # Classify the word
                    is_negative, sentiment_score = await self.classify_word_sentiment(
                        word, sample_messages
                    )

                    # Update database
                    await conn.execute(
                        """
                        UPDATE trigger_word_candidates
                        SET is_negative = $2,
                            sentiment_score = $3,
                            last_classified_at = $4
                        WHERE word = $1
                        """,
                        word,
                        is_negative,
                        sentiment_score,
                        datetime.now(timezone.utc)
                    )

                    classified_count += 1
                    logger.info(
                        f"Classified '{word}': negative={is_negative}, score={sentiment_score:.2f} "
                        f"({classified_count}/{len(words)})"
                    )

                    # Small delay to avoid rate limiting (only if using LLM)
                    if not self.use_local_sentiment:
                        await asyncio.sleep(1)

                logger.info(f"✅ Classification complete: {classified_count} words classified")
                return classified_count

        except Exception as e:
            logger.error(f"Error classifying pending words: {e}", exc_info=True)
            raise
