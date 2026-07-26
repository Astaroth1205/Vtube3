"""Input layer: chat sources and attention/priority queue."""
import asyncio
import logging
import random
import re
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


class MessageType(Enum):
    CHAT = "chat"
    COMMAND = "command"
    SYSTEM = "system"
    DONATION = "donation"
    SUBSCRIPTION = "subscription"
    RAID = "raid"


@dataclass
class ChatMessage:
    """Normalized chat message from any platform."""
    id: str
    platform: str  # twitch, youtube, discord, terminal
    channel: str
    user_id: str
    username: str
    display_name: str
    text: str
    type: MessageType = MessageType.CHAT
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    # Computed fields
    priority_score: float = 0.0
    is_question: bool = False
    mentions_bot: bool = False
    is_spam: bool = False

    def __post_init__(self):
        self._analyze()

    def _analyze(self):
        """Analyze message for priority scoring."""
        text_lower = self.text.lower()

        # Check if question
        self.is_question = any(
            text_lower.strip().endswith(q)
            for q in ["?", "？", "как", "что", "почему", "зачем", "когда", "где", "кто", "какой"]
        ) or "?" in self.text

        # Check if mentions bot (common names)
        bot_names = ["нейро", "neuro", "бот", "bot", "стример", "streamer"]
        self.mentions_bot = any(name in text_lower for name in bot_names)

        # Simple spam detection
        self.is_spam = (
            len(self.text) > 200 or
            self.text.count("!") > 5 or
            self.text.count("?") > 5 or
            len(set(self.text)) < 5 or  # Low character diversity
            bool(re.search(r"(.)\1{5,}", self.text))  # Repeated chars
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for event payload."""
        return {
            "id": self.id,
            "platform": self.platform,
            "channel": self.channel,
            "user_id": self.user_id,
            "username": self.username,
            "display_name": self.display_name,
            "text": self.text,
            "type": self.type.value,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "priority_score": self.priority_score,
            "is_question": self.is_question,
            "mentions_bot": self.mentions_bot,
            "is_spam": self.is_spam,
        }


class ChatSource(ABC):
    """Abstract chat source."""

    @abstractmethod
    async def connect(self) -> None:
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        pass

    @abstractmethod
    async def listen(self) -> AsyncGenerator[ChatMessage, None]:
        pass

    @property
    @abstractmethod
    def is_connected(self) -> bool:
        pass


class TerminalChatSource(ChatSource):
    """Terminal/stdin chat source for testing."""

    def __init__(self):
        self._connected = False
        self._queue: asyncio.Queue[ChatMessage] = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None

    async def connect(self) -> None:
        self._connected = True
        self._task = asyncio.create_task(self._read_stdin())
        logger.info("Terminal chat source connected")

    async def disconnect(self) -> None:
        self._connected = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Terminal chat source disconnected")

    async def _read_stdin(self) -> None:
        loop = asyncio.get_event_loop()
        while self._connected:
            try:
                line = await loop.run_in_executor(None, input, "")
                if line.strip():
                    msg = ChatMessage(
                        id=f"term_{int(time.time() * 1000)}",
                        platform="terminal",
                        channel="local",
                        user_id="user",
                        username="User",
                        display_name="User",
                        text=line.strip()
                    )
                    await self._queue.put(msg)
            except EOFError:
                break
            except Exception as e:
                logger.error(f"Stdin read error: {e}")

    async def listen(self) -> AsyncGenerator[ChatMessage, None]:
        while self._connected:
            try:
                msg = await asyncio.wait_for(self._queue.get(), timeout=0.5)
                yield msg
            except asyncio.TimeoutError:
                continue

    @property
    def is_connected(self) -> bool:
        return self._connected


class TwitchChatSource(ChatSource):
    """Twitch IRC chat source (placeholder for Phase 5)."""

    def __init__(self, channel: str, oauth_token: str, client_id: str = ""):
        self.channel = channel
        self.oauth_token = oauth_token
        self.client_id = client_id
        self._connected = False
        self._queue: asyncio.Queue[ChatMessage] = asyncio.Queue()

    async def connect(self) -> None:
        # TODO: Implement Twitch IRC connection
        logger.warning("Twitch chat source not yet implemented")
        self._connected = True

    async def disconnect(self) -> None:
        self._connected = False

    async def listen(self) -> AsyncGenerator[ChatMessage, None]:
        while self._connected:
            try:
                msg = await asyncio.wait_for(self._queue.get(), timeout=0.5)
                yield msg
            except asyncio.TimeoutError:
                continue

    @property
    def is_connected(self) -> bool:
        return self._connected


class PriorityQueue:
    """
    Attention/Priority queue for chat messages.
    Scores and filters messages, decides what to respond to.
    """

    def __init__(
        self,
        max_per_minute: int = 10,
        cooldown_seconds: float = 5.0,
        mention_boost: float = 2.0,
        question_boost: float = 1.5,
        spam_penalty: float = -2.0,
        min_score: float = 0.3,
        max_queue_size: int = 100
    ):
        self.max_per_minute = max_per_minute
        self.cooldown_seconds = cooldown_seconds
        self.mention_boost = mention_boost
        self.question_boost = question_boost
        self.spam_penalty = spam_penalty
        self.min_score = min_score
        self.max_queue_size = max_queue_size

        self._queue: deque = deque(maxlen=max_queue_size)
        self._recent_responses: deque = deque(maxlen=max_per_minute)
        self._last_response_time = 0.0
        self._user_cooldowns: Dict[str, float] = {}
        self._message_counts: Dict[str, deque] = {}

    def calculate_score(self, message: ChatMessage) -> float:
        """Calculate priority score for a message."""
        score = 1.0  # Base score

        # Boost for mentions
        if message.mentions_bot:
            score += self.mention_boost

        # Boost for questions
        if message.is_question:
            score += self.question_boost

        # Penalty for spam
        if message.is_spam:
            score += self.spam_penalty

        # Novelty bonus (inverse of recent similar messages)
        user_key = f"{message.platform}:{message.user_id}"
        recent_count = len(self._message_counts.get(user_key, []))
        if recent_count > 3:
            score -= min(recent_count * 0.1, 1.0)

        # Length penalty for very short/long messages
        length = len(message.text)
        if length < 3:
            score -= 0.5
        elif length > 300:
            score -= 0.3

        return max(0.0, score)

    def should_respond(self, message: ChatMessage) -> bool:
        """Determine if we should respond to this message."""
        now = time.time()

        # Global rate limit
        if len(self._recent_responses) >= self.max_per_minute:
            oldest = self._recent_responses[0]
            if now - oldest < 60:
                return False

        # Global cooldown
        if now - self._last_response_time < self.cooldown_seconds:
            return False

        # Per-user cooldown
        user_key = f"{message.platform}:{message.user_id}"
        if user_key in self._user_cooldowns:
            if now - self._user_cooldowns[user_key] < self.cooldown_seconds * 2:
                return False

        # Score threshold
        if message.priority_score < self.min_score:
            return False

        return True

    def record_response(self, message: ChatMessage) -> None:
        """Record that we responded to a message."""
        now = time.time()
        self._recent_responses.append(now)
        self._last_response_time = now

        user_key = f"{message.platform}:{message.user_id}"
        self._user_cooldowns[user_key] = now

        # Track message counts for novelty
        if user_key not in self._message_counts:
            self._message_counts[user_key] = deque(maxlen=20)
        self._message_counts[user_key].append(now)

    def add_message(self, message: ChatMessage) -> None:
        """Add message to queue with computed score."""
        message.priority_score = self.calculate_score(message)
        self._queue.append(message)
        logger.debug(f"Queued message (score={message.priority_score:.2f}): {message.text[:50]}")

    def get_next(self) -> Optional[ChatMessage]:
        """Get highest priority message that should be responded to."""
        # Filter eligible messages
        eligible = [m for m in self._queue if self.should_respond(m)]
        if not eligible:
            return None

        # Sort by score (highest first)
        eligible.sort(key=lambda m: m.priority_score, reverse=True)
        selected = eligible[0]

        # Remove from queue
        self._queue.remove(selected)
        return selected

    def get_queue_status(self) -> Dict[str, Any]:
        """Get queue statistics."""
        return {
            "queue_size": len(self._queue),
            "recent_responses": len(self._recent_responses),
            "time_since_last_response": time.time() - self._last_response_time if self._last_response_time else None,
            "top_scores": [
                {"text": m.text[:30], "score": m.priority_score, "user": m.username}
                for m in sorted(self._queue, key=lambda x: x.priority_score, reverse=True)[:5]
            ]
        }


class InputManager:
    """Manages chat sources and priority queue."""

    def __init__(self, priority_queue: PriorityQueue = None):
        self.sources: List[ChatSource] = []
        self.priority_queue = priority_queue or PriorityQueue()
        self._running = False
        self._tasks: List[asyncio.Task] = []
        self._message_handler: Optional[Callable[[ChatMessage], Any]] = None

    def add_source(self, source: ChatSource) -> None:
        self.sources.append(source)

    def set_message_handler(self, handler: Callable[[ChatMessage], Any]) -> None:
        self._message_handler = handler

    async def start(self) -> None:
        self._running = True
        for source in self.sources:
            await source.connect()
            task = asyncio.create_task(self._listen_source(source))
            self._tasks.append(task)
        logger.info(f"Input manager started with {len(self.sources)} sources")

    async def stop(self) -> None:
        self._running = False
        for task in self._tasks:
            task.cancel()
        for source in self.sources:
            await source.disconnect()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        logger.info("Input manager stopped")

    async def _listen_source(self, source: ChatSource) -> None:
        try:
            async for message in source.listen():
                if not self._running:
                    break
                self.priority_queue.add_message(message)
                if self._message_handler:
                    try:
                        await self._message_handler(message)
                    except Exception as e:
                        logger.error(f"Message handler error: {e}")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Source listener error: {e}")

    def get_next_message(self) -> Optional[ChatMessage]:
        """Get next message to respond to."""
        return self.priority_queue.get_next()


def create_chat_source(platform: str, **kwargs) -> ChatSource:
    """Factory for chat sources."""
    if platform == "terminal":
        return TerminalChatSource()
    elif platform == "twitch":
        return TwitchChatSource(
            channel=kwargs.get("channel", ""),
            oauth_token=kwargs.get("oauth_token", ""),
            client_id=kwargs.get("client_id", "")
        )
    else:
        logger.warning(f"Unknown platform: {platform}, using terminal")
        return TerminalChatSource()