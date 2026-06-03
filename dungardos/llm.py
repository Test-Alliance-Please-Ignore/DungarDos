import asyncio
import logging
import os
import random
import re
from datetime import datetime

import numpy as np
import tiktoken
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI

from dungardos.config import (
    ANTHROPIC_API_KEY,
    CLOUDFLARE_API_TOKEN,
    CLOUDFLARE_ACCOUNT_ID,
)

logger = logging.getLogger(__name__)

# Optionally import Vectorize for RAG functionality
VECTORIZE_AVAILABLE = bool(CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID)
if VECTORIZE_AVAILABLE:
    try:
        from dungardos.vectorize import VectorizeClient

        logger.info("Vectorize RAG integration available for PersonalityLLM")
    except ImportError:
        VECTORIZE_AVAILABLE = False
        logger.info("Vectorize not available - will use full message history")


class PersonalityLLM:
    def __init__(self, provider: str | None = None, use_rag: bool = True):
        """
        Initialize the LLM handler

        Args:
            provider: 'openai', 'anthropic', or 'cloudflare' (defaults to env var LLM_PROVIDER)
            use_rag: Whether to use RAG (Vectorize) for message retrieval (default: True)
        """
        self.provider = provider or os.getenv("LLM_PROVIDER", "openai")
        self.use_rag = use_rag and VECTORIZE_AVAILABLE

        # Initialize Vectorize client if RAG is enabled
        self.vectorize_client = None
        if self.use_rag:
            try:
                self.vectorize_client = VectorizeClient()
                logger.info("Vectorize RAG enabled for PersonalityLLM")
            except Exception as e:
                logger.warning(f"Failed to initialize Vectorize client: {e}")
                self.use_rag = False

        if self.provider == "openai":
            self.client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))
            self.model_name = os.getenv("OPENAI_MODEL", "gpt-4-turbo-preview")
            self.tokenizer = tiktoken.encoding_for_model(self.model_name)

        elif self.provider == "anthropic":
            self.client = AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
            self.model_name = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
            # Anthropic doesn't provide a tokenizer, so we'll use cl100k_base as approximation
            self.tokenizer = tiktoken.get_encoding("cl100k_base")

        elif self.provider == "cloudflare":
            # Cloudflare AI is OpenAI-compatible, so we use AsyncOpenAI with custom base URL
            if not CLOUDFLARE_API_TOKEN or not CLOUDFLARE_ACCOUNT_ID:
                raise ValueError(
                    "CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID environment variables must be set"
                )
            base_url = f"https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1"
            self.client = AsyncOpenAI(
                api_key=CLOUDFLARE_API_TOKEN,
                base_url=base_url,
            )
            self.model_name = os.getenv(
                "CLOUDFLARE_MODEL", "@cf/meta/llama-3.1-8b-instruct-fast"
            )
            # Use cl100k_base as approximation for token counting
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

        logger.info(f"Initialized {self.provider} LLM with model {self.model_name}")

    def _build_personality_prompt(
        self, username: str, messages: list[dict[str, any]]
    ) -> str:
        """
        Build a system prompt that captures the user's personality

        Args:
            username: The user's name
            messages: List of the user's messages

        Returns:
            System prompt string
        """
        # Sample messages for personality extraction
        sample_size = min(100, len(messages))
        sample_messages = messages[:sample_size]

        # Extract patterns
        message_texts = [m["content"] for m in sample_messages]

        # Analyze message characteristics
        avg_length = np.mean([len(m) for m in message_texts])

        # Check for common patterns
        uses_emojis = any(
            "😀" <= char <= "🙏" or char in "😂🤣😊😍🥺👀💀🔥"
            for m in message_texts
            for char in m
        )

        # Safely calculate ratios, avoiding division by zero
        if len(message_texts) > 0:
            uses_caps = sum(
                1
                for m in message_texts
                if any(word.isupper() and len(word) > 1 for word in m.split())
            ) / len(message_texts)
            uses_punctuation = sum(
                1 for m in message_texts if m.strip().endswith(("!", "?", "..."))
            ) / len(message_texts)
        else:
            uses_caps = 0.0
            uses_punctuation = 0.0

        # Create message samples
        message_samples = "\n".join(
            [f"- {m['content'][:200]}" for m in sample_messages[:20]]
        )

        # Randomly select a personality variation to add variety
        mood_roll = random.random()

        if mood_roll < 0.2:
            mood_instruction = "You're feeling particularly energetic and enthusiastic today. Amp up their natural energy level a bit."
        elif mood_roll < 0.4:
            mood_instruction = "You're in a more laid-back, chill mood. Be a bit more relaxed and casual than usual."
        elif mood_roll < 0.6:
            mood_instruction = "You're feeling slightly grumpy or sarcastic today. Add a bit more edge to your responses."
        elif mood_roll < 0.8:
            mood_instruction = "You're in a helpful, friendly mood. Be a bit more supportive and collaborative."
        else:
            mood_instruction = "You're feeling deadpan and dry today. Keep your humor understated and matter-of-fact."

        prompt = f"""You are roleplaying as {username}, a Discord user. Based on their actual message history, you should mimic their personality, writing style, and typical responses.

MOOD: {mood_instruction}

## Personality Profile for {username}

### Writing Style Analysis:
- Average message length: {avg_length:.0f} characters
- Emoji usage: {'Frequent' if uses_emojis else 'Rare'}
- Capitalization: {'Often uses CAPS for emphasis' if uses_caps > 0.2 else 'Normal capitalization'}
- Punctuation style: {'Exclamatory!' if uses_punctuation > 0.3 else 'Casual/minimal'}

### Sample Messages from {username}:
{message_samples}

### Instructions:
1. Match their tone and energy level (with the mood variation noted above)
2. Use similar vocabulary and phrases
3. Maintain their typical message length
4. Include their characteristic expressions or catchphrases
5. Match their level of formality/informality
6. Respond as {username} would, not as an AI assistant

Remember: You ARE {username}. Don't break character or mention that you're an AI."""

        return prompt

    async def generate_response(
        self,
        username: str,
        messages: list[dict[str, any]],
        prompt: str,
        temperature: float = 0.8,
        user_id: int | None = None,
    ) -> tuple[str, bool]:
        """
        Generate a response in the style of the user

        Args:
            username: The user's name
            messages: User's message history (used if RAG is disabled or unavailable)
            prompt: The question/prompt to respond to
            temperature: LLM temperature (0-1)
            user_id: Discord user ID (required for RAG)

        Returns:
            Tuple of (generated response string, whether RAG was used)
        """
        # Track whether RAG was actually used
        used_rag = False

        # Use RAG to get relevant messages if available
        if self.use_rag and self.vectorize_client and user_id:
            try:
                relevant_messages = await self.vectorize_client.query_relevant_messages(
                    query_text=prompt,
                    user_id=str(user_id),
                    top_k=15,  # Get 15 most relevant messages
                )
                # Convert to expected format
                messages = [{"content": msg["content"]} for msg in relevant_messages]
                used_rag = True
                logger.info(
                    f"Using RAG: Retrieved {len(messages)} relevant messages for {username}"
                )
            except Exception as e:
                logger.warning(
                    f"RAG query failed, falling back to provided messages: {e}"
                )

        system_prompt = self._build_personality_prompt(username, messages)

        try:
            if self.provider in ("openai", "cloudflare"):
                response = await self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=temperature,
                    max_tokens=500,
                    presence_penalty=0.6,
                    frequency_penalty=0.3,
                )
                return response.choices[0].message.content, used_rag

            elif self.provider == "anthropic":
                response = await self.client.messages.create(
                    model=self.model_name,
                    system=system_prompt,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=temperature,
                    max_tokens=500,
                )
                return response.content[0].text, used_rag

        except Exception as e:
            logger.error(f"Error generating response: {e}")
            return f"*{username} is thinking too hard and broke something*", used_rag

    async def analyze_personality(
        self, username: str, messages: list[dict[str, any]], stats: dict[str, any] | None = None
    ) -> dict[str, str]:
        """
        Analyze a user's personality based on their messages

        Args:
            username: The user's name
            messages: User's message history
            stats: Optional user statistics from analyze_user_message_statistics function

        Returns:
            Dictionary with personality analysis
        """
        # Prepare message samples
        message_sample = "\n".join([f"- {m['content'][:150]}" for m in messages[:50]])

        # Build stats section if available
        stats_section = ""
        if stats:
            # Prepare top words
            top_words = ", ".join([w["word"] for w in stats["top_words"][:10]])

            # Calculate time span
            time_span = "Unknown"
            if stats["first_message_time"] and stats["last_message_time"]:
                delta = stats["last_message_time"] - stats["first_message_time"]
                days = delta.days
                if days > 365:
                    time_span = f"{days // 365} years"
                elif days > 30:
                    time_span = f"{days // 30} months"
                else:
                    time_span = f"{days} days"

            stats_section = f"""## Message Statistics:
- Total messages: {stats['message_count']}
- Average message length: {stats['avg_message_length']:.0f} characters
- Active period: {time_span}
- Messages with attachments: {stats['messages_with_attachments']} ({stats['messages_with_attachments']/stats['message_count']*100:.1f}%)
- Most used words: {top_words}

"""

        analysis_prompt = f"""Analyze the personality of Discord user "{username}" from an EVE Online gaming community based on their actual messages.

CONTEXT: This is an EVE Online Discord server, so gaming references are normal. Focus on what makes THIS USER unique.

{stats_section}## Sample Messages (analyze these carefully):
{message_sample}

Provide a personality analysis with these sections:
1. **Personality Traits** - Identify 3-4 SPECIFIC traits based on their actual messages. Look at:
   - Humor style (dry/sarcastic/goofy/clever/dark)
   - Social behavior (helpful/antagonistic/mentor/lurker/shitposter)
   - Emotional expression (enthusiastic/reserved/dramatic/stoic)
   - AVOID generic terms like "sardonic" or "irreverent"

2. **Communication Style** - How do they actually write? Look at:
   - Message length (short quips vs detailed posts)
   - Grammar/punctuation habits
   - Use of emoji, memes, or references
   - Formality level

3. **Interests & Topics** - What do THEY specifically talk about? Look at:
   - Specific game mechanics, ships, or strategies they mention
   - Non-gaming topics they bring up
   - Questions they ask or problems they solve
   - Inside jokes or recurring themes

BE SPECIFIC. Use direct observations from their messages. Each user should sound different."""

        try:
            if self.provider in ("openai", "cloudflare"):
                response = await self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are a personality analyst. Provide concise, insightful analysis.",
                        },
                        {"role": "user", "content": analysis_prompt},
                    ],
                    temperature=0.7,
                    max_tokens=400,
                )
                content = response.choices[0].message.content

            elif self.provider == "anthropic":
                response = await self.client.messages.create(
                    model=self.model_name,
                    system="You are a personality analyst. Provide concise, insightful analysis.",
                    messages=[{"role": "user", "content": analysis_prompt}],
                    temperature=0.7,
                    max_tokens=400,
                )
                content = response.content[0].text

            # Parse the response into sections
            sections = self._parse_analysis_sections(content)
            return sections

        except Exception as e:
            logger.error(f"Error analyzing personality: {e}")
            return {
                "🎭 Personality Traits": "Analysis unavailable",
                "💬 Communication Style": "Analysis unavailable",
                "🔑 Interests & Topics": "Analysis unavailable",
            }

    def _parse_analysis_sections(self, content: str) -> dict[str, str]:
        """
        Parse LLM response into structured sections

        Args:
            content: Raw LLM response

        Returns:
            Dictionary of section titles and content
        """
        sections = {}
        current_section = None
        current_content = []

        for line in content.split("\n"):
            line = line.strip()
            if not line:
                continue

            # Check if this is a section header
            if "**" in line or line.startswith(("1.", "2.", "3.")):
                # Save previous section
                if current_section and current_content:
                    sections[current_section] = " ".join(current_content)

                # Extract section name
                if "**" in line:
                    # Extract text between ** markers
                    match = re.search(r"\*\*(.*?)\*\*", line)
                    if match:
                        section_name = match.group(1)
                        # Add emoji based on section
                        if "trait" in section_name.lower():
                            current_section = f"🎭 {section_name}"
                        elif (
                            "communication" in section_name.lower()
                            or "style" in section_name.lower()
                        ):
                            current_section = f"💬 {section_name}"
                        elif (
                            "interest" in section_name.lower()
                            or "topic" in section_name.lower()
                        ):
                            current_section = f"🔑 {section_name}"
                        else:
                            current_section = section_name

                        # Check if there's content on the same line after the header
                        remaining = line.split("**")[-1].strip(" -:")
                        if remaining:
                            current_content = [remaining]
                        else:
                            current_content = []
                elif line[0].isdigit() and "." in line[:3]:
                    # Numbered section
                    section_text = line[3:].strip()
                    if "trait" in section_text.lower():
                        current_section = "🎭 Personality Traits"
                    elif "style" in section_text.lower():
                        current_section = "💬 Communication Style"
                    elif (
                        "interest" in section_text.lower()
                        or "topic" in section_text.lower()
                    ):
                        current_section = "🔑 Interests & Topics"
                    else:
                        current_section = section_text
                    current_content = []
            else:
                # Add to current section content
                if current_section:
                    current_content.append(line)

        # Save last section
        if current_section and current_content:
            sections[current_section] = " ".join(current_content)

        # Ensure we have the main sections
        if not sections:
            sections = {
                "🎭 Personality Traits": content[:150],
                "💬 Communication Style": "Analysis in progress...",
                "🔑 Interests & Topics": "Analysis in progress...",
            }

        return sections
