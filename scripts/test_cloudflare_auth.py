"""
Quick test script to verify Cloudflare API credentials
"""

import asyncio
from cloudflare import AsyncCloudflare
from dotenv import load_dotenv
import os

load_dotenv()


async def test_auth():
    api_key = os.getenv("CLOUDFLARE_API_TOKEN")
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")

    print(f"API Key (first 10 chars): {api_key[:10] if api_key else 'NOT SET'}...")
    print(f"Account ID: {account_id if account_id else 'NOT SET'}")

    if not api_key or not account_id:
        print("\n❌ Missing credentials in .env file")
        return

    print("\nTesting authentication with Workers AI...")

    client = AsyncCloudflare(api_token=api_key)

    try:
        # Test with a simple embedding
        response = await client.ai.run(
            account_id=account_id, model_name="@cf/baai/bge-base-en-v1.5", text="test"
        )
        print("\n✅ Authentication successful!")
        print(f"Response data type: {type(response)}")
        print(f"Response: {response}")
    except Exception as e:
        print(f"\n❌ Authentication failed: {e}")
        print("\nPossible issues:")
        print("1. API token doesn't have Workers AI permissions")
        print("2. API token is invalid or expired")
        print("3. Account ID is incorrect")
        print("\nTo fix:")
        print(
            "- Create a new API token at: https://dash.cloudflare.com/profile/api-tokens"
        )
        print(
            "- Use 'Workers AI' template or grant 'Workers AI (Beta): Edit' permission"
        )
    finally:
        await client.close()


def main():
    """Entry point for the test-cloudflare-auth script"""
    asyncio.run(test_auth())


if __name__ == "__main__":
    main()
