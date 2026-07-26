"""Event bus for decoupled component communication."""
import asyncio
import json
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Set
from uuid import uuid4

import logging

logger = logging.getLogger(__name__)


class EventType(str, Enum):
    # Input events
    CHAT_MESSAGE = "chat_message"
    VOICE_INPUT = "voice_input"
    SYSTEM_EVENT = "system_event"

    # Processing events
    PRIORITY_SCORED = "priority_scored"
    SELECTED_FOR_RESPONSE = "selected_for_response"
    LLM_REQUEST = "llm_request"
    LLM_RESPONSE_CHUNK = "llm_response_chunk"
    LLM_RESPONSE_COMPLETE = "llm_response_complete"

    # TTS events
    TTS_REQUEST = "tts_request"
    TTS_CHUNK = "tts_chunk"
    TTS_COMPLETE = "tts_complete"

    # Memory events
    MEMORY_STORE = "memory_store"
    MEMORY_RETRIEVE = "memory_retrieve"
    MEMORY_RETRIEVED = "memory_retrieved"

    # Output events
    SPEECH_START = "speech_start"
    SPEECH_CHUNK = "speech_chunk"
    SPEECH_END = "speech_end"
    EMOTION_CHANGE = "emotion_change"

    # Autonomy events
    IDLE_DETECTED = "idle_detected"
    MONOLOGUE_TRIGGERED = "monologue_triggered"

    # System
    ERROR = "error"
    SHUTDOWN = "shutdown"


@dataclass
class Event:
    type: EventType
    payload: Dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: str(uuid4()))
    source: str = ""
    correlation_id: str = ""  # For tracing request chains

    def to_json(self) -> str:
        return json.dumps({
            "type": self.type.value,
            "payload": self.payload,
            "timestamp": self.timestamp,
            "event_id": self.event_id,
            "source": self.source,
            "correlation_id": self.correlation_id,
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, json_str: str) -> "Event":
        data = json.loads(json_str)
        return cls(
            type=EventType(data["type"]),
            payload=data["payload"],
            timestamp=data["timestamp"],
            event_id=data["event_id"],
            source=data["source"],
            correlation_id=data.get("correlation_id", ""),
        )


EventHandler = Callable[[Event], Any]


class EventBus:
    """Async event bus with typed handlers and correlation tracking."""

    def __init__(self):
        self._handlers: Dict[EventType, List[EventHandler]] = {}
        self._wildcard_handlers: List[EventHandler] = []
        self._running = False
        self._queue: asyncio.Queue[Event] = asyncio.Queue()
        self._task: Optional[asyncio.Task] = None

    def subscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Subscribe to a specific event type."""
        if event_type not in self._handlers:
            self._handlers[event_type] = []
        self._handlers[event_type].append(handler)
        logger.debug(f"Subscribed {handler.__name__} to {event_type.value}")

    def subscribe_all(self, handler: EventHandler) -> None:
        """Subscribe to all events (for logging/debugging)."""
        self._wildcard_handlers.append(handler)

    def unsubscribe(self, event_type: EventType, handler: EventHandler) -> None:
        """Unsubscribe from an event type."""
        if event_type in self._handlers:
            self._handlers[event_type].remove(handler)

    async def publish(self, event: Event) -> None:
        """Publish an event to all subscribers."""
        await self._queue.put(event)

    async def publish_sync(self, event: Event) -> List[Any]:
        """Publish and wait for all handlers to complete. Returns results."""
        results = []
        handlers = self._handlers.get(event.type, []) + self._wildcard_handlers
        for handler in handlers:
            try:
                if asyncio.iscoroutinefunction(handler):
                    result = await handler(event)
                else:
                    result = handler(event)
                results.append(result)
            except Exception as e:
                logger.error(f"Handler {handler.__name__} failed for {event.type}: {e}")
                results.append(e)
        return results

    async def start(self) -> None:
        """Start the event processing loop."""
        self._running = True
        self._task = asyncio.create_task(self._process_loop())
        logger.info("Event bus started")

    async def stop(self) -> None:
        """Stop the event processing loop."""
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Event bus stopped")

    async def _process_loop(self) -> None:
        """Main event processing loop."""
        while self._running:
            try:
                event = await asyncio.wait_for(self._queue.get(), timeout=0.1)
                handlers = self._handlers.get(event.type, []) + self._wildcard_handlers
                for handler in handlers:
                    try:
                        if asyncio.iscoroutinefunction(handler):
                            await handler(event)
                        else:
                            handler(event)
                    except Exception as e:
                        logger.error(f"Handler {handler.__name__} failed: {e}")
            except asyncio.TimeoutError:
                continue
            except Exception as e:
                logger.error(f"Event loop error: {e}")


# Global event bus instance
_event_bus: Optional[EventBus] = None


def get_event_bus() -> EventBus:
    """Get the global event bus instance."""
    global _event_bus
    if _event_bus is None:
        _event_bus = EventBus()
    return _event_bus


def set_event_bus(bus: EventBus) -> None:
    """Set the global event bus instance (for testing)."""
    global _event_bus
    _event_bus = bus