import os

from dotenv import load_dotenv

load_dotenv()

# Disable tokenizers parallelism to avoid fork warnings
# We handle parallelism at a higher level (batch embedding generation)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Configuration loaded from environment variables

POSTGRES_URI = os.getenv("POSTGRES_URI")
BOT_TOKEN = os.getenv("BOT_TOKEN")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

# Cloudflare AI configuration
CLOUDFLARE_API_TOKEN = os.getenv("CLOUDFLARE_API_TOKEN")
CLOUDFLARE_ACCOUNT_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")

# Embedding settings
USE_LOCAL_EMBEDDINGS = os.getenv("USE_LOCAL_EMBEDDINGS", "true").lower() == "true"

# Server-wide vectorize indexing (for opinion/manic minute features)
# Set to false to disable per-server indexing (will only do per-user indexing)
ENABLE_SERVER_VECTORIZE = os.getenv("ENABLE_SERVER_VECTORIZE", "true").lower() == "true"

# PostgreSQL message storage
# Set to false to use Vectorize-only storage (PostgreSQL becomes read-only archive)
WRITE_TO_POSTGRES = os.getenv("WRITE_TO_POSTGRES", "true").lower() == "true"

# Static configuration (can be overridden with environment variables)
ALLOWED_CHANNELS = ("general", "sudoers")
QUIET_MODE = os.getenv("QUIET_MODE", "false").lower() == "true"
