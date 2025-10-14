#!/usr/bin/env python3
"""
Script to recreate the Vectorize index with proper v2 API and metadata_indexed configuration.
This fixes the issue where user_id filtering doesn't work.

Usage:
    python recreate_vectorize_index.py
"""

import asyncio
import sys

import httpx

from dungardos.config import CLOUDFLARE_API_TOKEN, CLOUDFLARE_ACCOUNT_ID


async def recreate_index():
    """Delete and recreate the Vectorize index with proper v2 API configuration"""

    if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
        print("❌ Error: CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID must be set")
        print("   Check your .env file or environment variables")
        sys.exit(1)

    account_id = CLOUDFLARE_ACCOUNT_ID
    index_name = "discord-messages"
    base_url = f"https://api.cloudflare.com/client/v4/accounts/{account_id}/vectorize/v2/indexes"

    print(f"🔄 Starting Vectorize index recreation for '{index_name}'...")
    print(f"   Account ID: {account_id}")
    print(f"   Using v2 REST API")
    print()

    headers = {
        "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
        "Content-Type": "application/json"
    }

    async with httpx.AsyncClient(timeout=30.0) as http_client:
        # Step 1: Check if index exists
        print("1️⃣ Checking if index exists...")
        try:
            resp = await http_client.get(f"{base_url}/{index_name}", headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                result = data.get("result", {})
                print(f"   ✓ Found existing index: {result.get('name')}")
                print(f"   • Created: {result.get('created_on')}")
                config = result.get("config", {})
                print(f"   • Dimensions: {config.get('dimensions')}")
                print(f"   • Metric: {config.get('metric')}")
                print(f"   • Metadata indexed: {config.get('metadata_indexed', 'None')}")
                print()

                # Step 2: Delete existing index
                print("2️⃣ Deleting existing index...")
                response = input("   ⚠️  This will DELETE all indexed messages. Continue? (yes/no): ")
                if response.lower() != "yes":
                    print("   ❌ Aborted by user")
                    sys.exit(0)

                resp = await http_client.delete(f"{base_url}/{index_name}", headers=headers)
                resp.raise_for_status()
                print("   ✓ Index deleted successfully")
                print()

                # Wait a moment for deletion to propagate
                print("   ⏱️  Waiting 2 seconds for deletion to propagate...")
                await asyncio.sleep(2)
            else:
                print(f"   ℹ️  Index does not exist (this is OK)")
                print()

        except Exception as e:
            print(f"   ℹ️  Index does not exist (this is OK): {e}")
            print()

        # Step 3: Create new index with v2 API and metadata_indexed
        print("3️⃣ Creating new index with v2 API and metadata_indexed...")
        try:
            payload = {
                "name": index_name,
                "config": {
                    "dimensions": 768,  # BAAI/bge-base-en-v1.5 embedding dimensions
                    "metric": "cosine",
                    "metadata_indexed": {
                        "user_id": "string"  # Enable filtering by user_id
                    }
                }
            }

            resp = await http_client.post(base_url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

            if data.get("success"):
                result = data.get("result", {})
                config = result.get("config", {})
                print(f"   ✓ Index created successfully: {result.get('name')}")
                print(f"   • Dimensions: {config.get('dimensions')}")
                print(f"   • Metric: {config.get('metric')}")
                print(f"   • Metadata indexed: {config.get('metadata_indexed', 'None')}")
                print()

                if not config.get('metadata_indexed'):
                    print("   ⚠️  WARNING: metadata_indexed was not set!")
                    print("   The v2 API may not support this feature yet.")
                    print()

                print("✅ SUCCESS! The Vectorize index has been recreated.")
                print()
                print("Next steps:")
                print("1. Restart your Discord bot")
                print("2. Run: !index_to_vectorize 10000 220862429423337472")
                print("3. Test with: !simulate @Ozzeh or !debug_vectorize @Ozzeh")
                print()
            else:
                print(f"   ❌ Failed to create index: {data}")
                sys.exit(1)

        except Exception as e:
            print(f"   ❌ Failed to create index: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)


def main():
    """Entry point for the recreate-vectorize-index script"""
    try:
        asyncio.run(recreate_index())
    except KeyboardInterrupt:
        print("\n❌ Interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
