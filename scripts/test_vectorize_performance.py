#!/usr/bin/env python3
"""
Quick test to verify vectorize performance improvements work correctly.
Tests both batch and parallel embedding generation.
"""

import asyncio
import time
from datetime import datetime

from dungardos.vectorize import VectorizeClient


async def test_batch_performance():
    """Test that batch embedding generation works and is fast"""
    print("🧪 Testing vectorize performance improvements...\n")

    client = VectorizeClient()

    # Test data - 50 sample messages
    sample_texts = [
        f"This is test message number {i} about EVE Online gameplay"
        for i in range(50)
    ]

    print(f"📊 Testing with {len(sample_texts)} messages\n")

    # Test batch method
    print("1️⃣ Testing generate_embeddings_batch() method:")
    start = time.time()
    embeddings_batch = await client.generate_embeddings_batch(sample_texts)
    batch_time = time.time() - start

    print(f"   ✓ Generated {len(embeddings_batch)} embeddings in {batch_time:.2f}s")
    print(f"   • Rate: {len(embeddings_batch)/batch_time:.1f} embeddings/sec")
    print(f"   • Avg per embedding: {batch_time/len(embeddings_batch)*1000:.1f}ms")

    # Verify embeddings are valid
    valid_count = sum(1 for e in embeddings_batch if e is not None and len(e) == 768)
    print(f"   • Valid embeddings: {valid_count}/{len(embeddings_batch)}\n")

    # Test insert_messages with the new batch code
    print("2️⃣ Testing insert_messages() with batch processing:")
    test_messages = [
        {
            "id": 1000000 + i,
            "user_id": 220862429423337472,  # Your test user ID
            "content": text,
            "created_at": datetime.now()
        }
        for i, text in enumerate(sample_texts[:10])  # Just 10 for insert test
    ]

    start = time.time()
    results = await client.insert_messages(test_messages)
    insert_time = time.time() - start

    print(f"   ✓ Inserted {len(test_messages)} messages in {insert_time:.2f}s")
    print(f"   • Rate: {len(test_messages)/insert_time:.1f} messages/sec")
    print(f"   • Results: {results}\n")

    # Summary
    print("✅ Performance test complete!")
    print(f"\n📈 Summary:")
    print(f"   • Batch embedding rate: {len(embeddings_batch)/batch_time:.1f} msg/sec")
    print(f"   • Full insert rate: {len(test_messages)/insert_time:.1f} msg/sec")
    print(f"\n💡 Expected improvement: 10-100x faster than sequential processing")

    await client.close()


def main():
    """Entry point for the test-vectorize-performance script"""
    try:
        asyncio.run(test_batch_performance())
    except KeyboardInterrupt:
        print("\n❌ Test interrupted")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
