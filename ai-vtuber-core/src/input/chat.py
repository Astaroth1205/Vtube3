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

import aiohttp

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
    """Twitch IRC chat source."""

    def __init__(
        self,
        channel: str,
        oauth_token: str,
        client_id: str = "",
        nickname: str = "neurobot"
    ):
        self.channel = channel.lower().lstrip("#")
        self.oauth_token = oauth_token
        self.client_id = client_id
        self.nickname = nickname.lower()
        self._connected = False
        self._queue: asyncio.Queue[ChatMessage] = asyncio.Queue()
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._listen_task: Optional[asyncio.Task] = None
        self._ping_task: Optional[asyncio.Task] = None
        self._reconnect_attempts = 0
        self._max_reconnect_attempts = 5
        self._reconnect_delay = 5

    async def connect(self) -> None:
        if self._connected:
            return

        try:
            # Connect to Twitch IRC
            self._reader, self._writer = await asyncio.open_connection(
                "irc.chat.twitch.tv", 6667
            )

            # Send authentication
            self._writer.write(f"PASS oauth:{self.oauth_token}\r\n".encode())
            self._writer.write(f"NICK {self.nickname}\r\n".encode())
            self._writer.write(f"CAP REQ :twitch.tv/tags twitch.tv/commands twitch.tv/membership\r\n".encode())
            await self._writer.drain()

            # Wait for welcome message
            await self._wait_for_welcome()

            # Join channel
            self._writer.write(f"JOIN #{self.channel}\r\n".encode())
            await self._writer.drain()

            self._connected = True
            self._reconnect_attempts = 0

            # Start listening and ping tasks
            self._listen_task = asyncio.create_task(self._listen_loop())
            self._ping_task = asyncio.create_task(self._ping_loop())

            logger.info(f"Twitch chat connected to #{self.channel}")

        except Exception as e:
            logger.error(f"Failed to connect to Twitch IRC: {e}")
            await self._cleanup()
            raise

    async def _wait_for_welcome(self) -> None:
        """Wait for Twitch welcome message (001)."""
        while True:
            line = await self._reader.readline()
            if not line:
                raise ConnectionError("Connection closed during welcome")
            line = line.decode("utf-8", errors="ignore").strip()
            logger.debug(f"IRC: {line}")
            if " 001 " in line:
                break

    async def _listen_loop(self) -> None:
        """Main IRC message listening loop."""
        try:
            while self._connected:
                line = await self._reader.readline()
                if not line:
                    logger.warning("Twitch IRC connection closed")
                    break

                line = line.decode("utf-8", errors="ignore").strip()
                if not line:
                    continue

                logger.debug(f"IRC: {line}")
                await self._handle_irc_line(line)

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Twitch IRC listen error: {e}")
        finally:
            if self._connected:
                await self._reconnect()

    async def _handle_irc_line(self, line: str) -> None:
        """Parse and handle incoming IRC line."""
        # Handle PING
        if line.startswith("PING"):
            self._writer.write(f"PONG {line[5:]}\r\n".encode())
            await self._writer.drain()
            return

        # Parse message
        # Format: @tags :user!user@host.tmi.twitch.tv PRIVMSG #channel :message
        if "PRIVMSG" not in line:
            return

        try:
            # Parse tags
            tags = {}
            if line.startswith("@"):
                tag_part, line = line[1:].split(" ", 1)
                for tag in tag_part.split(";"):
                    if "=" in tag:
                        k, v = tag.split("=", 1)
                        tags[k] = v

            # Parse prefix and command
            # :user!user@host.tmi.twitch.tv PRIVMSG #channel :message
            parts = line.split(" ", 3)
            if len(parts) < 4:
                return

            prefix = parts[0][1:]  # Remove leading :
            command = parts[1]
            channel = parts[2]
            message = parts[3][1:] if parts[3].startswith(":") else parts[3]

            # Parse user from prefix
            # user!user@host.tmi.twitch.tv
            user_parts = prefix.split("!", 1)
            username = user_parts[0] if user_parts else "unknown"

            # Extract user_id from tags
            user_id = tags.get("user-id", "unknown")
            display_name = tags.get("display-name", username)

            # Create chat message
            msg = ChatMessage(
                id=tags.get("id", f"twitch_{int(time.time() * 1000)}"),
                platform="twitch",
                channel=self.channel,
                user_id=user_id,
                username=username,
                display_name=display_name,
                text=message,
                metadata={
                    "tags": tags,
                    "channel": channel,
                }
            )

            await self._queue.put(msg)

        except Exception as e:
            logger.error(f"Failed to parse IRC message: {e}")

    async def _ping_loop(self) -> None:
        """Send periodic PING to keep connection alive."""
        try:
            while self._connected:
                await asyncio.sleep(60)
                if self._connected and self._writer:
                    self._writer.write(b"PING :tmi.twitch.tv\r\n")
                    await self._writer.drain()
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Ping loop error: {e}")

    async def _reconnect(self) -> None:
        """Attempt to reconnect to Twitch IRC."""
        if self._reconnect_attempts >= self._max_reconnect_attempts:
            logger.error("Max reconnect attempts reached")
            self._connected = False
            return

        self._reconnect_attempts += 1
        logger.info(f"Reconnecting to Twitch IRC (attempt {self._reconnect_attempts})...")
        await asyncio.sleep(self._reconnect_delay)

        try:
            await self.connect()
        except Exception as e:
            logger.error(f"Reconnection failed: {e}")
            await self._reconnect()

    async def _cleanup(self) -> None:
        """Clean up connection resources."""
        self._connected = False
        for task in [self._listen_task, self._ping_task]:
            if task and not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        if self._writer:
            try:
                self._writer.close()
                await self._writer.wait_closed()
            except Exception:
                pass

    async def disconnect(self) -> None:
        self._connected = False
        await self._cleanup()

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


class YouTubeChatSource(ChatSource):
    """YouTube Live Chat API source."""

    def __init__(
        self,
        channel_id: str,
        api_key: str,
        poll_interval: float = 5.0
    ):
        self.channel_id = channel_id
        self.api_key = api_key
        self.poll_interval = poll_interval
        self._connected = False
        self._queue: asyncio.Queue[ChatMessage] = asyncio.Queue()
        self._session: Optional[aiohttp.ClientSession] = None
        self._poll_task: Optional[asyncio.Task] = None
        self._next_page_token: Optional[str] = None
        self._live_chat_id: Optional[str] = None

    async def connect(self) -> None:
        if self._connected:
            return

        self._session = aiohttp.ClientSession()
        
        # Get live chat ID from channel
        await self._get_live_chat_id()
        
        if not self._live_chat_id:
            raise ValueError("No active live stream found for this channel")

        self._connected = True
        self._poll_task = asyncio.create_task(self._poll_loop())
        logger.info(f"YouTube Live Chat connected for channel {self.channel_id}")

    async def _get_live_chat_id(self) -> None:
        """Get live chat ID from channel's active live stream."""
        url = "https://www.googleapis.com/youtube/v3/search"
        params = {
            "part": "snippet",
            "channelId": self.channel_id,
            "eventType": "live",
            "type": "video",
            "key": self.api_key,
        }
        
        async with self._session.get(url, params=params) as resp:
            data = await resp.json()
            items = data.get("items", [])
            if items:
                video_id = items[0]["id"]["videoId"]
                # Get live chat ID from video
                await self._get_live_chat_id_from_video(video_id)

    async def _get_live_chat_id_from_video(self, video_id: str) -> None:
        """Get live chat ID from video ID."""
        url = "https://www.googleapis.com/youtube/v3/videos"
        params = {
            "part": "liveStreamingDetails",
            "id": video_id,
            "key": self.api_key,
        }
        
        async with self._session.get(url, params=params) as resp:
            data = await resp.json()
            items = data.get("items", [])
            if items:
                details = items[0].get("liveStreamingDetails", {})
                self._live_chat_id = details.get("activeLiveChatId")

    async def _poll_loop(self) -> None:
        """Poll YouTube Live Chat API for new messages."""
        try:
            while self._connected:
                await self._fetch_messages()
                await asyncio.sleep(self.poll_interval)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"YouTube chat poll error: {e}")
            if self._connected:
                await asyncio.sleep(10)
                if self._connected:
                    self._poll_task = asyncio.create_task(self._poll_loop())

    async def _fetch_messages(self) -> None:
        """Fetch new messages from YouTube Live Chat."""
        if not self._live_chat_id:
            return

        url = "https://www.googleapis.com/youtube/v3/liveChat/messages"
        params = {
            "liveChatId": self._live_chat_id,
            "part": "snippet,authorDetails",
            "key": self.api_key,
        }
        
        if self._next_page_token:
            params["pageToken"] = self._next_page_token

        try:
            async with self._session.get(url, params=params) as resp:
                if resp.status == 403:
                    logger.error("YouTube API quota exceeded or invalid API key")
                    return
                elif resp.status != 200:
                    logger.error(f"YouTube API error: {resp.status}")
                    return

                data = await resp.json()
                self._next_page_token = data.get("nextPageToken")

                items = data.get("items", [])
                for item in items:
                    await self._process_message(item)

        except Exception as e:
            logger.error(f"Failed to fetch YouTube messages: {e}")

    async def _process_message(self, item: Dict) -> None:
        """Process a single YouTube chat message."""
        try:
            snippet = item.get("snippet", {})
            author = item.get("authorDetails", {})
            
            msg = ChatMessage(
                id=item.get("id", f"yt_{int(time.time() * 1000)}"),
                platform="youtube",
                channel=self.channel_id,
                user_id=author.get("channelId", "unknown"),
                username=author.get("channelName", "Unknown"),
                display_name=author.get("displayName", author.get("channelName", "Unknown")),
                text=snippet.get("displayMessage", ""),
                metadata={
                    "is_moderator": author.get("isChatModerator", False),
                    "is_owner": author.get("isChatOwner", False),
                    "is_sponsor": author.get("isChatSponsor", False),
                }
            )
            await self._queue.put(msg)
        except Exception as e:
            logger.error(f"Failed to process YouTube message: {e}")

    async def disconnect(self) -> None:
        self._connected = False
        if self._poll_task:
            self._poll_task.cancel()
            try:
                await self._poll_task
            except asyncio.CancelledError:
                pass
        if self._session:
            await self._session.close()
        logger.info("YouTube Live Chat disconnected")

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

        # Platform-specific boosts
        metadata = message.metadata or {}
        
        # Twitch-specific boosts
        if message.platform == "twitch":
            tags = metadata.get("tags", {})
            
            # Subscriber boost
            if tags.get("subscriber") == "1":
                score += 1.5
            
            # VIP boost
            if tags.get("vip") == "1":
                score += 1.0
            
            # Moderator boost
            if tags.get("mod") == "1":
                score += 1.0
            
            # Founder/First subscriber
            if tags.get("founder") == "1":
                score += 1.5
            
            # Bits/cheer boost
            bits = tags.get("bits")
            if bits and int(bits) > 0:
                score += min(int(bits) / 100, 2.0)  # Cap at 2.0
            
            # Reply boost (replying to bot's message)
            if tags.get("reply-parent-msg-id"):
                score += 0.5
        
        # YouTube-specific boosts
        elif message.platform == "youtube":
            metadata = message.metadata or {}
            
            # Moderator boost
            if metadata.get("is_moderator"):
                score += 1.0
            
            # Channel owner
            if metadata.get("is_owner"):
                score += 1.5
            
            # Channel member/sponsor
            if metadata.get("is_sponsor"):
                score += 1.0
            
            # Super Chat boost
            super_chat = metadata.get("superChatDetails")
            if super_chat:
                amount = super_chat.get("amountMicros", 0) / 1_000_000
                score += min(amount / 10, 2.0)  # Cap at 2.0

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

        # Platform-specific boosts
        metadata = message.metadata or {}
        
        # Twitch-specific boosts
        if message.platform == "twitch":
            tags = metadata.get("tags", {})
            
            # Subscriber boost
            if tags.get("subscriber") == "1":
                score += 1.5
            
            # VIP boost
            if tags.get("vip") == "1":
                score += 1.0
            
            # Moderator boost
            if tags.get("mod") == "1":
                score += 1.0
            
            # Founder/First subscriber
            if tags.get("founder") == "1":
                score += 1.5
            
            # Bits/cheer boost
            bits = tags.get("bits")
            if bits and int(bits) > 0:
                score += min(int(bits) / 100, 2.0)  # Cap at 2.0
            
            # Reply boost (replying to bot's message)
            if tags.get("reply-parent-msg-id"):
                score += 0.5
        
        # YouTube-specific boosts
        elif message.platform == "youtube":
            metadata = message.metadata or {}
            
            # Moderator boost
            if metadata.get("is_moderator"):
                score += 1.0
            
            # Channel owner
            if metadata.get("is_owner"):
                score += 1.5
            
            # Channel member/sponsor
            if metadata.get("is_sponsor"):
                score += 1.0
            
            # Super Chat boost
            super_chat = metadata.get("superChatDetails")
            if super_chat:
                amount = super_chat.get("amountMicros", 0) / 1_000_000
                score += min(amount / 10, 2.0)  # Cap at 2.0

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
    elif platform == "youtube":
        return YouTubeChatSource(
            channel_id=kwargs.get("channel_id", ""),
            api_key=kwargs.get("api_key", ""),
            poll_interval=kwargs.get("poll_interval", 5.0)
        )
    else:
        logger.warning(f"Unknown platform: {platform}, using terminal")
        return TerminalChatSource()