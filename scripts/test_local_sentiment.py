#!/usr/bin/env python3
"""
Test local VADER sentiment classification
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dungardos.word_analyzer import WordAnalyzer


def main():
    """Test VADER on known words"""
    analyzer = WordAnalyzer(None, use_local_sentiment=True)

    # Test words
    test_words = [
        # Should be negative
        "fuck", "shit", "hate", "stupid", "broken", "terrible", "awful",
        "horrible", "disgusting", "garbage", "worst", "sucks", "idiot",
        # Should be neutral/positive
        "ship", "game", "good", "nice", "great", "amazing", "love",
        "happy", "best", "awesome", "cool", "fine",
        # Edge cases
        "meh", "okay", "whatever", "dunno", "maybe",
    ]

    print("🧪 Testing VADER Local Sentiment Classification\n")
    print(f"{'Word':<15} {'Negative?':<12} {'Score':<8} {'VADER Scores'}")
    print("=" * 70)

    for word in test_words:
        is_negative, score = analyzer.classify_word_sentiment_local(word)

        # Get raw VADER scores for debugging
        vader_scores = analyzer.vader.polarity_scores(word)

        status = "NEGATIVE" if is_negative else "neutral"
        print(
            f"{word:<15} {status:<12} {score:<8.2f} "
            f"compound={vader_scores['compound']:.2f} neg={vader_scores['neg']:.2f}"
        )

    print("\n✅ Local sentiment test complete!")
    print("\n💡 This is INSTANT (no API calls) and can process thousands of words/second!")


if __name__ == "__main__":
    main()
