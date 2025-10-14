#!/usr/bin/env python3
"""
Test script for Corpus Management System
Tests corpus refresh, manual operations, and statistics
"""
import asyncio
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dungardos.config import POSTGRES_URI
from dungardos.corpus_manager import CorpusManager
from dungardos.database import DatabasePool
from dungardos.word_analyzer import WordAnalyzer


async def test_corpus_refresh():
    """Test corpus refresh from candidates"""
    print("\n" + "="*60)
    print("TEST 1: Corpus Refresh")
    print("="*60)

    if not POSTGRES_URI:
        print("❌ POSTGRES_URI not set")
        return

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    word_analyzer = WordAnalyzer(db_pool)
    corpus_manager = CorpusManager(db_pool)

    try:
        # First ensure we have some word frequency data
        print("\nEnsuring word frequency data exists...")
        word_count = await word_analyzer.update_word_frequencies(
            analysis_window_size=1000,
            min_word_count=3
        )
        print(f"Updated {word_count} words")

        # Classify some words if needed
        print("\nClassifying pending words...")
        classified = await word_analyzer.classify_pending_words(batch_size=10)
        print(f"Classified {classified} words")

        # Now refresh the corpus
        print("\nRefreshing corpus...")
        stats = await corpus_manager.refresh_corpus(
            target_size=20,  # Small corpus for testing
            min_sentiment_score=0.5
        )

        print(f"\n✅ Corpus refresh complete:")
        print(f"  Added: {stats['added']}")
        print(f"  Removed: {stats['removed']}")
        print(f"  Total: {stats['total']}")
        print(f"  Candidates evaluated: {stats['candidates_evaluated']}")
        print(f"  Candidates filtered: {stats['candidates_filtered']}")
        print(f"  Duration: {stats['duration_seconds']:.2f}s")

        # Show the corpus
        corpus = await corpus_manager.get_active_corpus()
        print(f"\nActive corpus ({len(corpus)} words):")
        print(f"  {sorted(list(corpus)[:20])}")

    finally:
        await db_pool.close()


async def test_manual_operations():
    """Test manual add/remove operations"""
    print("\n" + "="*60)
    print("TEST 2: Manual Corpus Operations")
    print("="*60)

    if not POSTGRES_URI:
        print("❌ POSTGRES_URI not set")
        return

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    corpus_manager = CorpusManager(db_pool)

    try:
        # Test adding a word manually
        test_word = "testword123"
        print(f"\nAdding '{test_word}' to corpus...")
        added = await corpus_manager.add_word_to_corpus(test_word, sentiment_score=0.8)
        print(f"  Result: {'Added' if added else 'Already exists'}")

        # Verify it's in the corpus
        corpus = await corpus_manager.get_active_corpus(use_cache=False)
        print(f"  In corpus: {test_word in corpus}")

        # Test removing the word
        print(f"\nRemoving '{test_word}' from corpus...")
        removed = await corpus_manager.remove_word_from_corpus(test_word)
        print(f"  Result: {'Removed' if removed else 'Not found'}")

        # Verify it's gone
        corpus = await corpus_manager.get_active_corpus(use_cache=False)
        print(f"  In corpus: {test_word in corpus}")

        # Test excluding a word
        print(f"\nExcluding '{test_word}' from candidates...")
        excluded = await corpus_manager.exclude_word_from_candidates(test_word)
        print(f"  Result: {'Excluded' if excluded else 'Not found'}")

        print("\n✅ Manual operations test complete")

    finally:
        await db_pool.close()


async def test_corpus_stats():
    """Test corpus statistics"""
    print("\n" + "="*60)
    print("TEST 3: Corpus Statistics")
    print("="*60)

    if not POSTGRES_URI:
        print("❌ POSTGRES_URI not set")
        return

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    corpus_manager = CorpusManager(db_pool)

    try:
        stats = await corpus_manager.get_corpus_stats()

        print(f"\nCorpus Statistics:")
        print(f"  Total words: {stats['total_words']}")
        print(f"  Manual words: {stats['manual_words']}")
        print(f"  Avg sentiment: {stats['avg_sentiment']:.2f}")
        print(f"  Avg frequency: {stats['avg_frequency_pct']:.2f}%")
        print(f"  Total triggers: {stats['total_triggers']}")
        print(f"  Never triggered: {stats['never_triggered']}")

        if stats['top_triggered']:
            print(f"\nTop triggered words:")
            for word_data in stats['top_triggered']:
                print(f"  - {word_data['word']}: {word_data['count']} times")

        print("\n✅ Stats test complete")

    finally:
        await db_pool.close()


async def test_words_by_sentiment():
    """Test getting words by sentiment score"""
    print("\n" + "="*60)
    print("TEST 4: Words by Sentiment")
    print("="*60)

    if not POSTGRES_URI:
        print("❌ POSTGRES_URI not set")
        return

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    corpus_manager = CorpusManager(db_pool)

    try:
        # Get highly negative words
        words = await corpus_manager.get_words_by_sentiment(
            min_score=0.6,
            limit=10
        )

        print(f"\nTop {len(words)} most negative words (score >= 0.6):")
        print(f"{'Word':<20} {'Sentiment':<12} {'Frequency':<12} {'Triggers':<10}")
        print("-" * 60)

        for word in words:
            freq = word['word_frequency_pct'] or 0.0
            print(
                f"{word['word']:<20} {word['sentiment_score']:<12.2f} "
                f"{freq:<12.2f} {word['triggered_count']:<10}"
            )

        print("\n✅ Sentiment filter test complete")

    finally:
        await db_pool.close()


async def test_trigger_marking():
    """Test marking words as triggered"""
    print("\n" + "="*60)
    print("TEST 5: Trigger Marking")
    print("="*60)

    if not POSTGRES_URI:
        print("❌ POSTGRES_URI not set")
        return

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    corpus_manager = CorpusManager(db_pool)

    try:
        # Get a word from the corpus
        corpus = await corpus_manager.get_active_corpus()

        if not corpus:
            print("⚠️ Corpus is empty, skipping test")
            return

        test_word = list(corpus)[0]
        print(f"\nTesting with word: '{test_word}'")

        # Get current stats
        async with db_pool.acquire() as conn:
            before = await conn.fetchrow(
                """
                SELECT triggered_count, last_triggered_at
                FROM trigger_corpus
                WHERE word = $1
                """,
                test_word
            )

        print(f"  Before: {before['triggered_count']} triggers")

        # Mark as triggered
        marked = await corpus_manager.mark_word_triggered(test_word)
        print(f"  Marked: {marked}")

        # Get updated stats
        async with db_pool.acquire() as conn:
            after = await conn.fetchrow(
                """
                SELECT triggered_count, last_triggered_at
                FROM trigger_corpus
                WHERE word = $1
                """,
                test_word
            )

        print(f"  After: {after['triggered_count']} triggers")
        print(f"  Last triggered: {after['last_triggered_at']}")

        print("\n✅ Trigger marking test complete")

    finally:
        await db_pool.close()


async def test_cache():
    """Test corpus caching"""
    print("\n" + "="*60)
    print("TEST 6: Corpus Caching")
    print("="*60)

    if not POSTGRES_URI:
        print("❌ POSTGRES_URI not set")
        return

    db_pool = DatabasePool()
    await db_pool.init_pool(POSTGRES_URI, min_size=1, max_size=2)

    corpus_manager = CorpusManager(db_pool)

    try:
        import time

        # First load (no cache)
        start = time.time()
        corpus1 = await corpus_manager.get_active_corpus(use_cache=False)
        time1 = (time.time() - start) * 1000
        print(f"\nFirst load (no cache): {len(corpus1)} words in {time1:.2f}ms")

        # Second load (with cache)
        start = time.time()
        corpus2 = await corpus_manager.get_active_corpus(use_cache=True)
        time2 = (time.time() - start) * 1000
        print(f"Second load (cached): {len(corpus2)} words in {time2:.2f}ms")

        # Verify same data
        print(f"Data matches: {corpus1 == corpus2}")
        print(f"Speedup: {time1 / time2:.1f}x faster with cache")

        # Clear cache
        await corpus_manager.clear_cache()
        print("Cache cleared")

        # Load again
        start = time.time()
        corpus3 = await corpus_manager.get_active_corpus(use_cache=True)
        time3 = (time.time() - start) * 1000
        print(f"After clear: {len(corpus3)} words in {time3:.2f}ms")

        print("\n✅ Cache test complete")

    finally:
        await db_pool.close()


async def main():
    """Run all tests"""
    print("\n" + "="*60)
    print("CORPUS MANAGER TEST SUITE")
    print("="*60)

    try:
        await test_corpus_refresh()
        await test_manual_operations()
        await test_corpus_stats()
        await test_words_by_sentiment()
        await test_trigger_marking()
        await test_cache()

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
