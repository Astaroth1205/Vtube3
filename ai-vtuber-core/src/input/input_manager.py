"""Input manager: handles multiple chat sources and priority queue."""
import asyncio
import logging
from typing import AsyncGenerator, Callable, Dict, List, Optional

from .chat import ChatMessage, ChatSource, PriorityQueue, TerminalChatSource, create_chat_source

logger = logging.getLogger(__name__)


class InputManager:
    """Manages chat sources and message routing."""

    def __init__(self):
        self.sources: List[ChatSource] = []
        self.priority_queue = PriorityQueue()
        self._message_handler: Optional[Callable[[ChatMessage], None]] = None
        self._running = False
        self._tasks: List[asyncio.Task] = []

    def add_source(self, source: ChatSource) -> None:
        """Add a chat source."""
        self.sources.append(source)
        logger.info(f"Added chat source: {source.__class__.__name__}")

    def set_message_handler(self, handler: Callable[[ChatMessage], None]) -> None:
        """Set callback for processed messages."""
        self._message_handler = handler

    async def start(self) -> None:
        """Start all sources."""
        self._running = True
        for source in self.sources:
            await source.connect()
            task = asyncio.create_task(self._listen_source(source))
            self._tasks.append(task)
        logger.info("Input manager started")

    async def stop(self) -> None:
        """Stop all sources."""
        self._running = False
        for source in self.sources:
            await source.disconnect()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        logger.info("Input manager stopped")

    async def _listen_source(self, source: ChatSource) -> None:
        """Listen to a single source and process messages."""
        try:
            async for message in source.listen():
                if not self._running:
                    break

                # Score message
                message.priority_score = self.priority_queue.calculate_score(message)

                # Check if should respond
                if self.priority_queue.should_respond(message):
                    if self._message_handler:
                        try:
                            await self._message_handler(message)
                        except Exception as e:
                            logger.error(f"Message handler error: {e}")
                else:
                    logger.debug(f"Message filtered (score: {message.priority_score:.2f}): {message.text[:50]}")

        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Source listener error: {e}")

    def get_next_message(self) -> Optional[ChatMessage]:
        """Get next message from queue (for polling mode)."""
        # In event-driven mode, messages are pushed via handler
        # This is for compatibility with polling main loop
        return None


def create_input_manager(platform: str = "terminal", **kwargs) -> InputManager:
    """Factory for input manager with configured source."""
    manager = InputManager()
    source = create_chat_source(platform, **kwargs)
    manager.add_source(source)
    return manager