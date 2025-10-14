#!/usr/bin/env python3
"""
Test script to verify Cloudflare Vectorize metadata filtering support.
"""

import asyncio
import json

import httpx

from dungardos.config import CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID


async def test_vectorize_api():
    """Test the Vectorize API directly with REST calls"""

    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
        print("❌ Error: CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID must be set")
        return

    account_id = CLOUDFLARE_ACCOUNT_ID
    base_url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/vectorize"
    headers = {
        "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json"
    }

    async with httpx.AsyncClient(timeout=30.0) as client:
        # Test 1: Check current index configuration
        print("1️⃣ Checking current index configuration...")
        resp = await client.get(
            f"{base_url}/indexes/discord-messages",
            headers=headers
        )
        print(f"Status: {resp.status_code}")
        if resp.status_code == 200:
            data = resp.json()
            print(f"Response:\n{json.dumps(data, indent=2)}\n")
        else:
            print(f"Error: {resp.text}\n")

        # Test 2: Try to create a test index with metadata_indexed
        print("2️⃣ Creating test index with metadata_indexed...")
        test_index_name = "test-metadata-filter"

        # Delete test index if it exists
        await client.delete(f"{base_url}/indexes/{test_index_name}", headers=headers)

        create_payload = {
            "name": test_index_name,
            "config": {
                "dimensions": 768,
                "metric": "cosine",
                "metadata_indexed": {
                    "user_id": "string"
                }
            }
        }

        resp = await client.post(
            f"{base_url}/indexes",
            headers=headers,
            json=create_payload
        )
        print(f"Status: {resp.status_code}")
        print(f"Response:\n{json.dumps(resp.json(), indent=2)}\n")

        if resp.status_code == 200:
            # Verify the index was created with metadata_indexed
            print("3️⃣ Verifying metadata_indexed was set...")
            resp = await client.get(
                f"{base_url}/indexes/{test_index_name}",
                headers=headers
            )
            data = resp.json()
            print(f"Index config:\n{json.dumps(data.get('result', {}), indent=2)}\n")

            # Clean up test index
            print("4️⃣ Cleaning up test index...")
            await client.delete(f"{base_url}/indexes/{test_index_name}", headers=headers)
            print("✓ Test index deleted\n")

        print("=" * 60)
        print("CONCLUSION:")
        print("If metadata_indexed appears in the config above, the feature")
        print("is supported. Otherwise, we may need a workaround.")
        print("=" * 60)


def main():
    """Entry point for the test-vectorize-filter script"""
    asyncio.run(test_vectorize_api())


if __name__ == "__main__":
    main()
