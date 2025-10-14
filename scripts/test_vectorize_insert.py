"""
Test script to debug Vectorize insert format
"""
import asyncio
import json
from dungardos.vectorize import VectorizeClient


async def test_insert_format():
    client = VectorizeClient()

    # Create a simple test message
    test_messages = [
        {
            "id": 123456789,
            "user_id": 987654321,
            "content": "This is a test message",
            "created_at": "2025-10-14T11:56:50.000Z"
        }
    ]

    # Generate embedding
    embedding = await client.generate_embedding(test_messages[0]["content"])
    print(f"Embedding length: {len(embedding)}")
    print(f"First 5 values: {embedding[:5]}")

    # Create the vector object
    vector_obj = {
        "id": str(test_messages[0]["id"]),
        "values": embedding,
        "metadata": {
            "user_id": str(test_messages[0]["user_id"]),
            "content": test_messages[0]["content"][:500],
            "created_at": test_messages[0]["created_at"]
        }
    }

    # Convert to JSON
    json_line = json.dumps(vector_obj, separators=(',', ':'), ensure_ascii=True)
    print(f"\nJSON line length: {len(json_line)}")
    print(f"First 200 chars: {json_line[:200]}")
    print(f"Last 200 chars: {json_line[-200:]}")

    # Check for issues
    print(f"\nContains newlines: {chr(10) in json_line}")
    print(f"Contains carriage returns: {chr(13) in json_line}")

    # Save to file for inspection
    with open('/tmp/test_vector.ndjson', 'w') as f:
        f.write(json_line)
    print("\nSaved to /tmp/test_vector.ndjson")

    await client.close()


def main():
    """Entry point for the test-vectorize-insert script"""
    asyncio.run(test_insert_format())


if __name__ == "__main__":
    main()
