#!/usr/bin/env python3
"""
Apply the MANIC MINUTE database schema migration
Run this script to create the necessary tables for the MANIC MINUTE feature
"""
import asyncio
import sys
from pathlib import Path

import asyncpg

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent))

from dungardos.config import POSTGRES_URI


async def apply_migration():
    """Apply the 002-manic-minute.sql migration"""
    if not POSTGRES_URI:
        print("ERROR: POSTGRES_URI environment variable not set")
        sys.exit(1)

    print(f"Connecting to database...")

    try:
        # Connect to database
        conn = await asyncpg.connect(POSTGRES_URI)

        print("Connected successfully!")

        # Read the migration file
        migration_file = Path(__file__).parent.parent / "sql" / "002-manic-minute.sql"
        print(f"Reading migration from: {migration_file}")

        with open(migration_file, "r") as f:
            sql = f.read()

        print("Applying migration...")

        # Execute the migration
        await conn.execute(sql)

        print("✅ Migration applied successfully!")

        # Verify tables were created
        tables = await conn.fetch(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = 'public'
                AND table_name IN (
                    'trigger_word_candidates',
                    'trigger_corpus',
                    'manic_minute_events',
                    'manic_minute_topics'
                )
            ORDER BY table_name
            """
        )

        print("\n📊 Created tables:")
        for table in tables:
            print(f"  ✓ {table['table_name']}")

        # Verify views were created
        views = await conn.fetch(
            """
            SELECT table_name
            FROM information_schema.views
            WHERE table_schema = 'public'
                AND table_name LIKE 'v_%'
            ORDER BY table_name
            """
        )

        print("\n📋 Created views:")
        for view in views:
            print(f"  ✓ {view['table_name']}")

        await conn.close()

    except Exception as e:
        print(f"\n❌ Error applying migration: {e}")
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(apply_migration())
