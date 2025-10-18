import asyncio
import gc
import json
import logging
import math
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Any

import httpx
from cloudflare import AsyncCloudflare

from dungardos.config import (
    CLOUDFLARE_API_TOKEN,
    CLOUDFLARE_ACCOUNT_ID,
    USE_LOCAL_EMBEDDINGS,
)

logger = logging.getLogger(__name__)

# Try to import sentence-transformers for local embeddings
_local_embedding_model = None
_embedding_executor = None  # Dedicated thread pool for CPU-bound embedding work

if USE_LOCAL_EMBEDDINGS:
    try:
        from sentence_transformers import SentenceTransformer
        # Use the same model as Cloudflare for compatibility
        _local_embedding_model = SentenceTransformer('BAAI/bge-base-en-v1.5')
        # Create dedicated thread pool with enough workers for parallel batches
        # Using 4 workers since embedding is CPU-bound (more workers = more GIL contention)
        _embedding_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="embedding")
        logger.info("Local embeddings enabled using BAAI/bge-base-en-v1.5 with 4-thread pool")
    except ImportError:
        logger.warning("sentence-transformers not installed, falling back to API embeddings")
        USE_LOCAL_EMBEDDINGS = False
    except Exception as e:
        logger.error(f"Failed to load local embedding model: {e}")
        USE_LOCAL_EMBEDDINGS = False


class VectorizeClient:
    """
    Client for interacting with Cloudflare Vectorize for RAG functionality.
    Uses per-user indexes since metadata filtering is not supported.
    Each user gets their own index: discord-messages-{user_id}
    """

    def __init__(self):
        """Initialize the Vectorize client"""
        if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
            raise ValueError(
                "CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID must be set to use Vectorize"
            )

        self.client = AsyncCloudflare(
            api_token=CLOUDFLARE_API_TOKEN,
        )
        self.account_id = CLOUDFLARE_ACCOUNT_ID
        self.index_prefix = "discord-messages"
        self.server_index_prefix = "discord-messages-server"
        self.embedding_model = "@cf/baai/bge-base-en-v1.5"  # 768 dimensions
        self.embedding_dimensions = 768

        # Persistent HTTP client for connection reuse and better performance
        # Optimized limits to prevent connection pool exhaustion during bulk indexing
        limits = httpx.Limits(
            max_connections=200,        # Increased from default 100
            max_keepalive_connections=100,  # Increased from default 20 (critical for performance!)
            keepalive_expiry=60.0,      # Increased from 5s to reduce reconnection overhead
        )
        self.http_client = httpx.AsyncClient(timeout=60.0, limits=limits)

        # In-memory cache of which user indexes exist
        # Avoids redundant GET requests when we know an index exists
        self._index_exists_cache: set[str] = set()

        # Concurrency limiter for embedding generation
        # Limits parallel API calls to avoid overwhelming Cloudflare Workers AI
        self._embedding_semaphore = asyncio.Semaphore(50)

    def _get_user_index_name(self, user_id: str | int) -> str:
        """Get the index name for a specific user"""
        return f"{self.index_prefix}-{user_id}"

    def _get_server_index_name(self, guild_id: str | int) -> str:
        """Get the index name for a specific server/guild"""
        return f"{self.server_index_prefix}-{guild_id}"

    def _mark_index_exists(self, user_id: str | int) -> None:
        """Mark that a user's index exists in the cache"""
        index_name = self._get_user_index_name(user_id)
        self._index_exists_cache.add(index_name)
        logger.debug(f"Cached index existence for {index_name}")

    def _check_index_cached(self, user_id: str | int) -> bool:
        """Check if we know this user's index exists from cache"""
        index_name = self._get_user_index_name(user_id)
        return index_name in self._index_exists_cache

    def _mark_server_index_exists(self, guild_id: str | int) -> None:
        """Mark that a server's index exists in the cache"""
        index_name = self._get_server_index_name(guild_id)
        self._index_exists_cache.add(index_name)
        logger.debug(f"Cached server index existence for {index_name}")

    def _check_server_index_cached(self, guild_id: str | int) -> bool:
        """Check if we know this server's index exists from cache"""
        index_name = self._get_server_index_name(guild_id)
        return index_name in self._index_exists_cache

    def clear_cache(self) -> None:
        """Clear the index existence cache"""
        self._index_exists_cache.clear()
        logger.info("Cleared index existence cache")

    async def warm_cache(self) -> None:
        """
        Warm the index existence cache by listing all indexes from Cloudflare.
        Should be called on bot startup to avoid redundant GET requests.
        """
        try:
            url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes"
            headers = {
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"
            }

            resp = await self.http_client.get(url, headers=headers)
            resp.raise_for_status()
            result = resp.json()

            if result.get("success") and result.get("result"):
                indexes = result["result"]
                # Filter for our discord-messages and discord-messages-server indexes
                for index in indexes:
                    index_name = index.get("name", "")
                    if index_name.startswith(self.index_prefix) or index_name.startswith(self.server_index_prefix):
                        self._index_exists_cache.add(index_name)

                logger.info(f"Warmed Vectorize cache with {len(self._index_exists_cache)} indexes")
            else:
                logger.warning(f"Failed to list Vectorize indexes: {result}")

        except Exception as e:
            logger.error(f"Failed to warm Vectorize cache: {e}")
            # Don't fail initialization if cache warming fails

    async def create_index_if_not_exists(self, user_id: str | int) -> None:
        """
        Create a per-user Vectorize index if it doesn't already exist.
        Uses in-memory cache to avoid redundant API calls.

        Args:
            user_id: Discord user ID for the index
        """
        # Check cache first - skip API call if we know it exists
        if self._check_index_cached(user_id):
            logger.debug(f"Index for user {user_id} exists (cached)")
            return

        index_name = self._get_user_index_name(user_id)

        try:
            # Check if index exists using v2 API
            url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes/{index_name}"
            headers = {
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"
            }

            resp = await self.http_client.get(url, headers=headers)

            if resp.status_code == 200:
                logger.debug(f"Vectorize index '{index_name}' already exists")
                self._mark_index_exists(user_id)  # Cache it
                return

            # Index doesn't exist, create it
            logger.info(f"Creating Vectorize index '{index_name}' for user {user_id}...")

            create_url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes"
            headers["Content-Type"] = "application/json"

            payload = {
                "name": index_name,
                "config": {
                    "dimensions": self.embedding_dimensions,
                    "metric": "cosine"
                }
            }

            resp = await self.http_client.post(create_url, headers=headers, json=payload)
            resp.raise_for_status()
            result = resp.json()

            if result.get("success"):
                logger.info(f"Successfully created Vectorize index '{index_name}'")
                self._mark_index_exists(user_id)  # Cache it
            else:
                raise Exception(f"Failed to create index: {result}")

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                # Try to create the index
                pass  # Already handled above
            else:
                logger.error(f"Failed to create Vectorize index: {e}")
                raise
        except Exception as e:
            logger.error(f"Failed to create Vectorize index: {e}")
            raise

    async def create_server_index_if_not_exists(self, guild_id: str | int) -> None:
        """
        Create a per-server Vectorize index if it doesn't already exist.
        Uses in-memory cache to avoid redundant API calls.

        Args:
            guild_id: Discord guild/server ID for the index
        """
        # Check cache first - skip API call if we know it exists
        if self._check_server_index_cached(guild_id):
            logger.debug(f"Server index for guild {guild_id} exists (cached)")
            return

        index_name = self._get_server_index_name(guild_id)

        try:
            # Check if index exists using v2 API
            url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes/{index_name}"
            headers = {
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"
            }

            resp = await self.http_client.get(url, headers=headers)

            if resp.status_code == 200:
                logger.debug(f"Vectorize server index '{index_name}' already exists")
                self._mark_server_index_exists(guild_id)  # Cache it
                return

            # Index doesn't exist, create it
            logger.info(f"Creating Vectorize server index '{index_name}' for guild {guild_id}...")

            create_url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes"
            headers["Content-Type"] = "application/json"

            payload = {
                "name": index_name,
                "config": {
                    "dimensions": self.embedding_dimensions,
                    "metric": "cosine"
                }
            }

            resp = await self.http_client.post(create_url, headers=headers, json=payload)
            resp.raise_for_status()
            result = resp.json()

            if result.get("success"):
                logger.info(f"Successfully created Vectorize server index '{index_name}'")
                self._mark_server_index_exists(guild_id)  # Cache it
            else:
                raise Exception(f"Failed to create server index: {result}")

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                # Try to create the index
                pass  # Already handled above
            else:
                logger.error(f"Failed to create Vectorize server index: {e}")
                raise
        except Exception as e:
            logger.error(f"Failed to create Vectorize server index: {e}")
            raise

    async def generate_embeddings_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Generate embedding vectors for multiple texts in batch.
        Much faster than calling generate_embedding() individually.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors (each is 768 dimensions)
        """
        if not texts:
            return []

        try:
            # Use local embeddings if available - much faster for batches
            if USE_LOCAL_EMBEDDINGS and _local_embedding_model:
                loop = asyncio.get_event_loop()
                # Process entire batch at once using dedicated thread pool (massive speedup)
                embedding_array = await loop.run_in_executor(
                    _embedding_executor,  # Use dedicated pool instead of default
                    lambda: _local_embedding_model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
                )
                embeddings = [emb.tolist() for emb in embedding_array]
                # Explicitly delete large numpy array to free memory immediately
                del embedding_array
            else:
                # For API embeddings, generate in parallel with concurrency limiting
                embedding_tasks = [self.generate_embedding(text) for text in texts]
                embeddings = await asyncio.gather(*embedding_tasks, return_exceptions=True)

                # Filter out exceptions
                valid_embeddings = []
                for i, result in enumerate(embeddings):
                    if isinstance(result, Exception):
                        logger.warning(f"Failed to embed text at index {i}: {result}")
                        # Return None for failed embeddings so caller can filter
                        valid_embeddings.append(None)
                    else:
                        valid_embeddings.append(result)
                embeddings = valid_embeddings

            return embeddings

        except Exception as e:
            logger.error(f"Failed to generate batch embeddings: {e}")
            raise

    async def generate_embedding(self, text: str) -> list[float]:
        """
        Generate an embedding vector for the given text.
        Uses local embeddings if enabled, otherwise falls back to Cloudflare Workers AI.

        Args:
            text: The text to embed

        Returns:
            List of floats representing the embedding vector (768 dimensions)
        """
        try:
            # Use local embeddings if available
            if USE_LOCAL_EMBEDDINGS and _local_embedding_model:
                # Run embedding in dedicated thread pool to avoid blocking
                loop = asyncio.get_event_loop()
                embedding = await loop.run_in_executor(
                    _embedding_executor,  # Use dedicated pool
                    lambda: _local_embedding_model.encode(text, convert_to_numpy=True).tolist()
                )
            else:
                # Fall back to Cloudflare Workers AI with concurrency limiting
                async with self._embedding_semaphore:
                    response = await self.client.ai.run(
                        account_id=self.account_id,
                        model_name=self.embedding_model,
                        text=text,
                    )
                    # Cloudflare API returns dict with 'data' key containing nested list
                    # Format: {'data': [[embedding_vector]], 'shape': [1, 768], ...}
                    embedding = response['data'][0]

            # Validate the embedding
            if not embedding or not isinstance(embedding, list):
                raise ValueError(f"Invalid embedding format: {type(embedding)}")

            # Check for invalid float values (NaN, Inf, None)
            for i, val in enumerate(embedding):
                if val is None or math.isnan(val) or math.isinf(val):
                    raise ValueError(f"Invalid value at index {i}: {val}")

            return embedding
        except Exception as e:
            logger.error(f"Failed to generate embedding: {e}")
            raise

    async def insert_messages(self, messages: list[dict[str, Any]]) -> dict[str, str | None]:
        """
        Insert message embeddings into per-user Vectorize indexes.
        Uses parallel/batch embedding generation for massive speedup.

        Args:
            messages: List of message dicts with keys:
                - id: Unique message ID
                - user_id: Discord user ID
                - content: Message text
                - created_at: Message timestamp

        Returns:
            Dict mapping user_id to mutation_id (or None if failed)
        """
        if not messages:
            return {}

        # Group messages by user_id
        messages_by_user = {}
        for msg in messages:
            user_id = str(msg["user_id"])
            if user_id not in messages_by_user:
                messages_by_user[user_id] = []
            messages_by_user[user_id].append(msg)

        results = {}

        # Process each user's messages separately
        for user_id, user_messages in messages_by_user.items():
            embeddings = []
            ndjson_lines = []
            ndjson_body = ""

            try:
                # Create index for this user if needed
                await self.create_index_if_not_exists(user_id)

                index_name = self._get_user_index_name(user_id)

                # Generate embeddings in BATCH (massive performance improvement)
                texts = [msg["content"] for msg in user_messages]
                embedding_vectors = await self.generate_embeddings_batch(texts)

                # Build embedding objects with metadata
                for msg, embedding in zip(user_messages, embedding_vectors):
                    # Skip failed embeddings (None)
                    if embedding is None:
                        logger.warning(f"Skipping message {msg.get('id')} - embedding failed")
                        continue

                    embeddings.append(
                        {
                            "id": str(msg["id"]),
                            "values": embedding,
                            "metadata": {
                                "content": msg["content"][:500],  # Truncate to avoid metadata size limits
                                "created_at": (
                                    msg["created_at"].isoformat()
                                    if hasattr(msg["created_at"], "isoformat")
                                    else str(msg["created_at"])
                                ),
                            },
                        }
                    )

                if not embeddings:
                    logger.warning(f"No embeddings generated for user {user_id}, skipping")
                    results[user_id] = None
                    continue

                # Convert embeddings to NDJSON format
                for embedding in embeddings:
                    try:
                        if not embedding.get('id') or not embedding.get('values'):
                            continue

                        line = json.dumps(embedding, separators=(',', ':'), ensure_ascii=True)
                        if '\n' not in line and '\r' not in line:
                            ndjson_lines.append(line)
                    except Exception as e:
                        logger.warning(f"Failed to serialize embedding {embedding.get('id')}: {e}")
                        continue

                if not ndjson_lines:
                    logger.warning(f"No valid NDJSON lines for user {user_id}, skipping")
                    results[user_id] = None
                    continue

                # Insert to user's index
                ndjson_body = "\n".join(ndjson_lines)
                url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes/{index_name}/insert"
                headers = {
                    "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"
                }

                files = {
                    "vectors": ("vectors.ndjson", BytesIO(ndjson_body.encode('utf-8')), "application/x-ndjson")
                }

                resp = await self.http_client.post(url, headers=headers, files=files)
                resp.raise_for_status()
                result = resp.json()

                mutation_id = result.get("result", {}).get("mutationId") if result.get("success") else None
                results[user_id] = mutation_id

                logger.info(f"Inserted {len(ndjson_lines)} message embeddings for user {user_id}")

            except Exception as e:
                logger.error(f"Failed to insert messages for user {user_id}: {e}")
                results[user_id] = None
            finally:
                # Explicitly free memory after each user to prevent accumulation
                # This is critical for processing many users with large batches
                del embeddings, ndjson_lines, ndjson_body, user_messages
                gc.collect(generation=0)  # Quick GC pass to free recent objects

        return results

    async def query_relevant_messages(
        self,
        query_text: str,
        user_id: str,
        top_k: int = 15,
    ) -> list[dict[str, Any]]:
        """
        Query user's personal Vectorize index to find semantically relevant messages.
        Uses per-user indexes, so no filtering is needed.

        Args:
            query_text: The query text (e.g., the question or topic)
            user_id: Discord user ID (determines which index to query)
            top_k: Number of relevant messages to retrieve (default: 15)

        Returns:
            List of relevant message dicts with content, score, and metadata
        """
        try:
            index_name = self._get_user_index_name(user_id)

            # Generate embedding for the query
            query_embedding = await self.generate_embedding(query_text)

            # Query the user's personal index (no filtering needed)
            url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes/{index_name}/query"
            headers = {
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
                "Content-Type": "application/json"
            }

            payload = {
                "vector": query_embedding,
                "topK": min(top_k, 100),  # Vectorize max is 100
                "returnMetadata": "all"
                # No filter needed - this is a per-user index
            }

            resp = await self.http_client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            result = resp.json()

            # Extract results
            results = []
            if result.get("success") and result.get("result", {}).get("matches"):
                for match in result["result"]["matches"]:
                    results.append(
                        {
                            "id": match["id"],
                            "content": match.get("metadata", {}).get("content", ""),
                            "score": match["score"],
                            "created_at": match.get("metadata", {}).get("created_at"),
                            "user_id": user_id,  # We know the user_id from the index
                        }
                    )

            logger.info(
                f"Retrieved {len(results)} relevant messages for user {user_id} "
                f"from index '{index_name}' (query: '{query_text[:50]}...')"
            )

            # Successful query means index exists - cache it
            self._mark_index_exists(user_id)

            return results

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.warning(f"Index not found for user {user_id} - no messages indexed yet")
                return []
            else:
                logger.error(f"Failed to query Vectorize: {e}", exc_info=True)
                return []
        except Exception as e:
            logger.error(f"Failed to query Vectorize: {e}", exc_info=True)
            return []

    async def delete_user_index(self, user_id: str) -> bool:
        """
        Delete a user's entire Vectorize index and remove from cache.

        Args:
            user_id: Discord user ID

        Returns:
            True if successful, False otherwise
        """
        try:
            index_name = self._get_user_index_name(user_id)
            url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes/{index_name}"
            headers = {
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"
            }

            resp = await self.http_client.delete(url, headers=headers)
            resp.raise_for_status()

            # Remove from cache
            self._index_exists_cache.discard(index_name)
            logger.info(f"Successfully deleted index '{index_name}' for user {user_id}")
            return True

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                # Index doesn't exist - remove from cache anyway
                self._index_exists_cache.discard(self._get_user_index_name(user_id))
                logger.info(f"Index '{self._get_user_index_name(user_id)}' doesn't exist (already deleted)")
                return True
            else:
                logger.error(f"Failed to delete user index: {e}")
                return False
        except Exception as e:
            logger.error(f"Failed to delete user index: {e}")
            return False

    async def insert_messages_to_server_index(self, messages: list[dict[str, Any]]) -> dict[str, str | None]:
        """
        Insert message embeddings into per-server Vectorize indexes.
        Messages are grouped by guild_id and inserted to the appropriate server index.

        Args:
            messages: List of message dicts with keys:
                - id: Unique message ID
                - user_id: Discord user ID (for metadata)
                - guild_id: Discord guild/server ID (determines which index)
                - content: Message text
                - username: Username (for metadata)
                - created_at: Message timestamp

        Returns:
            Dict mapping guild_id to mutation_id (or None if failed)
        """
        if not messages:
            return {}

        # Group messages by guild_id
        messages_by_guild = {}
        for msg in messages:
            guild_id = str(msg["guild_id"])
            if guild_id not in messages_by_guild:
                messages_by_guild[guild_id] = []
            messages_by_guild[guild_id].append(msg)

        results = {}

        # Process each server's messages separately
        for guild_id, guild_messages in messages_by_guild.items():
            embeddings = []
            ndjson_lines = []
            ndjson_body = ""

            try:
                # Create index for this server if needed
                await self.create_server_index_if_not_exists(guild_id)

                index_name = self._get_server_index_name(guild_id)

                # Generate embeddings in BATCH
                texts = [msg["content"] for msg in guild_messages]
                embedding_vectors = await self.generate_embeddings_batch(texts)

                # Build embedding objects with metadata
                for msg, embedding in zip(guild_messages, embedding_vectors):
                    # Skip failed embeddings (None)
                    if embedding is None:
                        logger.warning(f"Skipping message {msg.get('id')} - embedding failed")
                        continue

                    embeddings.append(
                        {
                            "id": str(msg["id"]),
                            "values": embedding,
                            "metadata": {
                                "content": msg["content"][:500],  # Truncate to avoid metadata size limits
                                "user_id": str(msg["user_id"]),
                                "username": msg.get("username", "unknown"),
                                "message_id": str(msg["id"]),
                                "created_at": (
                                    msg["created_at"].isoformat()
                                    if hasattr(msg["created_at"], "isoformat")
                                    else str(msg["created_at"])
                                ),
                            },
                        }
                    )

                if not embeddings:
                    logger.warning(f"No embeddings generated for guild {guild_id}, skipping")
                    results[guild_id] = None
                    continue

                # Convert embeddings to NDJSON format
                for embedding in embeddings:
                    try:
                        if not embedding.get('id') or not embedding.get('values'):
                            continue

                        line = json.dumps(embedding, separators=(',', ':'), ensure_ascii=True)
                        if '\n' not in line and '\r' not in line:
                            ndjson_lines.append(line)
                    except Exception as e:
                        logger.warning(f"Failed to serialize embedding {embedding.get('id')}: {e}")
                        continue

                if not ndjson_lines:
                    logger.warning(f"No valid NDJSON lines for guild {guild_id}, skipping")
                    results[guild_id] = None
                    continue

                # Insert to server's index
                ndjson_body = "\n".join(ndjson_lines)
                url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes/{index_name}/insert"
                headers = {
                    "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}"
                }

                files = {
                    "vectors": ("vectors.ndjson", BytesIO(ndjson_body.encode('utf-8')), "application/x-ndjson")
                }

                resp = await self.http_client.post(url, headers=headers, files=files)
                resp.raise_for_status()
                result = resp.json()

                mutation_id = result.get("result", {}).get("mutationId") if result.get("success") else None
                results[guild_id] = mutation_id

                logger.info(f"Inserted {len(ndjson_lines)} message embeddings to server index for guild {guild_id}")

            except Exception as e:
                logger.error(f"Failed to insert messages for guild {guild_id}: {e}")
                results[guild_id] = None
            finally:
                # Explicitly free memory after each guild
                del embeddings, ndjson_lines, ndjson_body, guild_messages
                gc.collect(generation=0)

        return results

    async def query_server_messages(
        self,
        query_text: str,
        guild_id: str | int,
        top_k: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Query server's Vectorize index to find semantically relevant messages.
        Searches across all users in the specified server.

        Args:
            query_text: The query text (e.g., topic or question)
            guild_id: Discord guild/server ID (determines which index to query)
            top_k: Number of relevant messages to retrieve (default: 50)

        Returns:
            List of relevant message dicts with content, score, user_id, username, and metadata
        """
        try:
            index_name = self._get_server_index_name(guild_id)

            # Generate embedding for the query
            query_embedding = await self.generate_embedding(query_text)

            # Query the server's index
            url = f"https://api.cloudflare.com/client/v4/accounts/{self.account_id}/vectorize/v2/indexes/{index_name}/query"
            headers = {
                "Authorization": f"Bearer {CLOUDFLARE_API_TOKEN}",
                "Content-Type": "application/json"
            }

            payload = {
                "vector": query_embedding,
                "topK": min(top_k, 100),  # Vectorize max is 100
                "returnMetadata": "all"
            }

            resp = await self.http_client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            result = resp.json()

            # Extract results
            results = []
            if result.get("success") and result.get("result", {}).get("matches"):
                for match in result["result"]["matches"]:
                    metadata = match.get("metadata", {})
                    results.append(
                        {
                            "id": match["id"],
                            "content": metadata.get("content", ""),
                            "score": match["score"],
                            "user_id": metadata.get("user_id"),
                            "username": metadata.get("username", "unknown"),
                            "created_at": metadata.get("created_at"),
                        }
                    )

            logger.info(
                f"Retrieved {len(results)} relevant messages from server index for guild {guild_id} "
                f"(query: '{query_text[:50]}...')"
            )

            # Successful query means index exists - cache it
            self._mark_server_index_exists(guild_id)

            return results

        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.warning(f"Server index not found for guild {guild_id} - no messages indexed yet")
                return []
            else:
                logger.error(f"Failed to query server Vectorize: {e}", exc_info=True)
                return []
        except Exception as e:
            logger.error(f"Failed to query server Vectorize: {e}", exc_info=True)
            return []

    async def close(self):
        """Close the Vectorize client connections and cleanup resources"""
        await self.client.close()
        await self.http_client.aclose()
        # Shutdown dedicated thread pool if using local embeddings
        if _embedding_executor:
            _embedding_executor.shutdown(wait=True)
