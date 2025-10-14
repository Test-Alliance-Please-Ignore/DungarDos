#!/usr/bin/env python3
"""
Test script for Word Analysis System
Tests word extraction, frequency calculation, and sentiment classification
"""
import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dungardos.config import POSTGRES_URI
from dungardos.database import DatabasePool
from dungardos.word_analyzer import WordAnalyzer


async def test_word_extraction():
    """Test word extraction from sample messages"""
    print("\n" + "="*60)
    print("TEST 1: Word Extraction")
    print("="*60)

    analyzer = WordAnalyzer(None)  # Don't need DB for this test

    test_messages = [
        "This is a normal message about EVE Online",
        "What the fuck is going on here?!",
        "I hate this stupid mechanic, it's broken",
        "Check out this cool ship: https://example.com/ship.png",
        "@user did you see #general today?",
        "looooool that's hilarious 😂",
        "The quick brown fox jumps over the lazy dog",
    ]

    for msg in test_messages:
        words = analyzer.extract_words(msg)
        print(f"\nMessage: {msg[:50]}...")
        print(f"Extracted words: {sorted(words)}")


async def test_frequency_calculation():
    """Test frequency calculation from database"""
    print("\n" + "="*60)
    print("TEST 2: Word Frequency Calculation")
    print("="*60)

    if not POSTGRES_URI:
        print("❌ POSTGRES_URI not set, skipping database tests")
        return

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    analyzer = WordAnalyzer(db_pool)

    try:
        # Analyze last 1000 messages
        print("\nAnalyzing last 1000 messages...")
        count = await analyzer.update_word_frequencies(
            analysis_window_size=1000,
            min_word_count=3
        )

        print(f"\n✅ Updated {count} words")

        # Show top words by frequency
        async with db_pool.acquire() as conn:
            top_words = await conn.fetch(
                """
                SELECT
                    word,
                    word_count,
                    messages_containing_word,
                    total_messages_analyzed,
                    CAST((messages_containing_word::FLOAT / total_messages_analyzed::FLOAT * 100) AS NUMERIC(10,2)) as frequency_pct
                FROM trigger_word_candidates
                WHERE total_messages_analyzed > 0
                ORDER BY word_count DESC
                LIMIT 20
                """
            )

            print("\nTop 20 words by occurrence:")
            print(f"{'Word':<20} {'Count':<10} {'Messages':<12} {'Frequency %':<12}")
            print("-" * 60)
            for word in top_words:
                print(
                    f"{word['word']:<20} {word['word_count']:<10} "
                    f"{word['messages_containing_word']:<12} {word['frequency_pct']:<12}"
                )

    finally:
        await db_pool.close()


async def test_sentiment_classification():
    """Test LLM sentiment classification"""
    print("\n" + "="*60)
    print("TEST 3: Sentiment Classification")
    print("="*60)

    if not POSTGRES_URI:
        print("❌ POSTGRES_URI not set, skipping database tests")
        return

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    analyzer = WordAnalyzer(db_pool)

    # Test words with known sentiment
    test_words = [
        "stupid",
        "amazing",
        "broken",
        "fuck",
        "love",
        "hate",
        "politics",
        "ship",  # EVE Online ship (should be neutral)
    ]

    print("\nClassifying test words...")
    for word in test_words:
        is_negative, score = await analyzer.classify_word_sentiment(word)
        sentiment = "NEGATIVE" if is_negative else "NEUTRAL/POSITIVE"
        print(f"  '{word}': {sentiment} (score: {score:.2f})")

    await db_pool.close()


async def test_infrequency_score():
    """Test infrequency score calculation"""
    print("\n" + "="*60)
    print("TEST 4: Infrequency Score Calculation")
    print("="*60)

    analyzer = WordAnalyzer(None)

    test_cases = [
        (50, 1000, 50, "5% frequency - IDEAL"),
        (10, 1000, 10, "1% frequency - minimum"),
        (100, 1000, 100, "10% frequency - maximum"),
        (5, 1000, 5, "0.5% frequency - too rare"),
        (150, 1000, 150, "15% frequency - too common"),
        (40, 1000, 40, "4% frequency - GOOD"),
    ]

    print("\nTesting infrequency score calculation:")
    print(f"{'Messages':<12} {'Total':<10} {'Count':<10} {'Freq %':<10} {'Score':<10} {'Status'}")
    print("-" * 70)

    for messages_containing, total, count, description in test_cases:
        score = analyzer.calculate_infrequency_score(messages_containing, total, count)
        freq_pct = (messages_containing / total) * 100
        print(
            f"{messages_containing:<12} {total:<10} {count:<10} "
            f"{freq_pct:<10.1f} {score:<10.2f} {description}"
        )


async def test_classify_pending_words():
    """Test batch classification of pending words"""
    print("\n" + "="*60)
    print("TEST 5: Batch Classification of Pending Words")
    print("="*60)

    if not POSTGRES_URI:
        print("❌ POSTGRES_URI not set, skipping database tests")
        return

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    analyzer = WordAnalyzer(db_pool)

    try:
        # First, ensure we have some word frequency data
        print("\nEnsuring word frequency data exists...")
        await analyzer.update_word_frequencies(analysis_window_size=1000, min_word_count=3)

        # Classify up to 5 pending words
        print("\nClassifying pending words...")
        count = await analyzer.classify_pending_words(batch_size=5)

        print(f"\n✅ Classified {count} words")

        # Show recently classified words
        async with db_pool.acquire() as conn:
            classified = await conn.fetch(
                """
                SELECT
                    word,
                    is_negative,
                    sentiment_score,
                    last_classified_at
                FROM trigger_word_candidates
                WHERE is_negative IS NOT NULL
                ORDER BY last_classified_at DESC
                LIMIT 10
                """
            )

            if classified:
                print("\nRecently classified words:")
                print(f"{'Word':<20} {'Negative?':<12} {'Score':<10}")
                print("-" * 45)
                for word in classified:
                    print(
                        f"{word['word']:<20} "
                        f"{'Yes' if word['is_negative'] else 'No':<12} "
                        f"{word['sentiment_score']:<10.2f}"
                    )

    finally:
        await db_pool.close()


async def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("WORD ANALYZER TEST SUITE")
    print("="*60)

    try:
        await test_word_extraction()
        await test_infrequency_score()
        await test_frequency_calculation()
        await test_sentiment_classification()
        await test_classify_pending_words()

        print("\n" + "="*60)
        print("✅ ALL TESTS COMPLETED")
        print("="*60)

    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
