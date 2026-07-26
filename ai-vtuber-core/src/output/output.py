"""Output layer: event bus for VTube Studio integration and audio playback."""
import asyncio
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Set

import numpy as np

logger = logging.getLogger(__name__)


class EventType(str, Enum):
    # Speech events
    SPEECH_START = "speech_start"
    SPEECH_CHUNK = "speech_chunk"
    SPEECH_END = "speech_end"

    # Emotion events
    EMOTION_CHANGE = "emotion_change"

    # State events
    IDLE_MONOLOGUE = "idle_monologue"
    THINKING = "thinking"
    LISTENING = "listening"

    # System events
    ERROR = "error"
    STATUS = "status"


@dataclass
class VTuberEvent:
    """Base event for VTuber system."""
    type: EventType
    timestamp: float = field(default_factory=time.time)
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    data: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps({
            "type": self.type.value,
            "timestamp": self.timestamp,
            "event_id": self.event_id,
            "data": self.data
        }, ensure_ascii=False)

    @classmethod
    def from_json(cls, json_str: str) -> "VTuberEvent":
        data = json.loads(json_str)
        return cls(
            type=EventType(data["type"]),
            timestamp=data["timestamp"],
            event_id=data["event_id"],
            data=data["data"]
        )


@dataclass
class SpeechStartEvent(VTuberEvent):
    """Event emitted when speech generation starts."""
    def __init__(self, text: str, emotion: str, estimated_duration_ms: int):
        super().__init__(
            type=EventType.SPEECH_START,
            data={
                "text": text,
                "emotion": emotion,
                "estimated_duration_ms": estimated_duration_ms
            }
        )


@dataclass
class SpeechChunkEvent(VTuberEvent):
    """Event emitted for each audio chunk with timing."""
    def __init__(
        self,
        audio_chunk: np.ndarray,
        sample_rate: int,
        text_segment: str,
        start_ms: int,
        end_ms: int,
        is_final: bool
    ):
        super().__init__(
            type=EventType.SPEECH_CHUNK,
            data={
                "audio_data": audio_chunk.tobytes().hex() if audio_chunk.size > 0 else "",
                "sample_rate": sample_rate,
                "text_segment": text_segment,
                "start_ms": start_ms,
                "end_ms": end_ms,
                "is_final": is_final
            }
        )


@dataclass
class SpeechEndEvent(VTuberEvent):
    """Event emitted when speech generation completes."""
    def __init__(self, full_text: str, total_duration_ms: int, emotion: str):
        super().__init__(
            type=EventType.SPEECH_END,
            data={
                "full_text": full_text,
                "total_duration_ms": total_duration_ms,
                "emotion": emotion
            }
        )


@dataclass
class EmotionChangeEvent(VTuberEvent):
    """Event emitted when emotion state changes."""
    def __init__(self, emotion: str, intensity: float = 1.0, trigger: str = ""):
        super().__init__(
            type=EventType.EMOTION_CHANGE,
            data={
                "emotion": emotion,
                "intensity": intensity,
                "trigger": trigger
            }
        )


@dataclass
class IdleMonologueEvent(VTuberEvent):
    """Event emitted when agent generates proactive monologue."""
    def __init__(self, text: str, emotion: str, trigger: str):
        super().__init__(
            type=EventType.IDLE_MONOLOGUE,
            data={
                "text": text,
                "emotion": emotion,
                "trigger": trigger
            }
        )


class EventBus:
    """Central event bus for decoupled component communication."""

    def __init__(self):
        self._subscribers: Dict[EventType, List[Callable[[VTuberEvent], Any]]] = {}
        self._wildcard_subscribers: List[Callable[[VTuberEvent], Any]] = []
        self._event_history: List[VTuberEvent] = []
        self._max_history = 1000

    def subscribe(self, event_type: EventType, callback: Callable[[VTuberEvent], Any]) -> None:
        """Subscribe to specific event type."""
        if event_type not in self._subscribers:
            self._subscribers[event_type] = []
        self._subscribers[event_type].append(callback)

    def subscribe_all(self, callback: Callable[[VTuberEvent], Any]) -> None:
        """Subscribe to all events."""
        self._wildcard_subscribers.append(callback)

    def unsubscribe(self, event_type: EventType, callback: Callable[[VTuberEvent], Any]) -> None:
        """Unsubscribe from event type."""
        if event_type in self._subscribers:
            self._subscribers[event_type].remove(callback)

    def emit(self, event: VTuberEvent) -> None:
        """Emit event to all subscribers."""
        # Store in history
        self._event_history.append(event)
        if len(self._event_history) > self._max_history:
            self._event_history = self._event_history[-self._max_history:]

        # Call specific subscribers
        for callback in self._subscribers.get(event.type, []):
            try:
                if asyncio.iscoroutinefunction(callback):
                    asyncio.create_task(callback(event))
                else:
                    callback(event)
            except Exception as e:
                logger.error(f"Event subscriber error: {e}")

        # Call wildcard subscribers
        for callback in self._wildcard_subscribers:
            try:
                if asyncio.iscoroutinefunction(callback):
                    asyncio.create_task(callback(event))
                else:
                    callback(event)
            except Exception as e:
                logger.error(f"Wildcard subscriber error: {e}")

    def get_history(self, event_type: EventType = None, limit: int = 100) -> List[VTuberEvent]:
        """Get recent event history."""
        events = self._event_history
        if event_type:
            events = [e for e in events if e.type == event_type]
        return events[-limit:]


class OutputBackend(ABC):
    """Abstract output backend."""

    @abstractmethod
    async def initialize(self) -> None:
        pass

    @abstractmethod
    async def play_audio(self, audio: np.ndarray, sample_rate: int) -> None:
        pass

    @abstractmethod
    async def shutdown(self) -> None:
        pass


class StdoutOutput(OutputBackend):
    """Stdout output for testing."""

    def __init__(self, event_bus: EventBus):
        self.event_bus = event_bus
        self._initialized = False

    async def initialize(self) -> None:
        self._initialized = True
        # Subscribe to speech events
        self.event_bus.subscribe(EventType.SPEECH_START, self._on_speech_start)
        self.event_bus.subscribe(EventType.SPEECH_CHUNK, self._on_speech_chunk)
        self.event_bus.subscribe(EventType.SPEECH_END, self._on_speech_end)
        self.event_bus.subscribe(EventType.EMOTION_CHANGE, self._on_emotion_change)
        logger.info("Stdout output initialized")

    async def play_audio(self, audio: np.ndarray, sample_rate: int) -> None:
        # In stdout mode, we just log
        duration = len(audio) / sample_rate
        logger.info(f"[AUDIO] Playing {duration:.2f}s of audio ({len(audio)} samples @ {sample_rate}Hz)")

    async def shutdown(self) -> None:
        self._initialized = False

    def _on_speech_start(self, event: SpeechStartEvent) -> None:
        print(f"\n🎤 [SPEECH START] {event.data['emotion']}: {event.data['text'][:80]}...")

    def _on_speech_chunk(self, event: SpeechChunkEvent) -> None:
        if event.data["is_final"]:
            print(f"  └─ Chunk: '{event.data['text_segment']}' ({event.data['start_ms']}-{event.data['end_ms']}ms)")

    def _on_speech_end(self, event: SpeechEndEvent) -> None:
        print(f"🔇 [SPEECH END] Duration: {event.data['total_duration_ms']}ms\n")

    def _on_emotion_change(self, event: EmotionChangeEvent) -> None:
        print(f"😊 [EMOTION] {event.data['emotion']} (intensity: {event.data['intensity']})")


class WebSocketOutput(OutputBackend):
    """WebSocket server for VTube Studio integration."""

    def __init__(self, event_bus: EventBus, host: str = "0.0.0.0", port: int = 8765, path: str = "/vtuber/events"):
        self.event_bus = event_bus
        self.host = host
        self.port = port
        self.path = path
        self._server = None
        self._clients: Set[asyncio.StreamWriter] = set()
        self._initialized = False

    async def initialize(self) -> None:
        import websockets
        self._server = await websockets.serve(
            self._handle_client,
            self.host,
            self.port,
            path=self.path
        )
        # Subscribe to all events
        self.event_bus.subscribe_all(self._broadcast_event)
        self._initialized = True
        logger.info(f"WebSocket output started on ws://{self.host}:{self.port}{self.path}")

    async def _handle_client(self, websocket, path):
        self._clients.add(websocket)
        logger.info(f"Client connected: {websocket.remote_address}")
        try:
            async for message in websocket:
                # Handle incoming messages from VTube Studio if needed
                pass
        except Exception as e:
            logger.error(f"Client error: {e}")
        finally:
            self._clients.discard(websocket)
            logger.info(f"Client disconnected: {websocket.remote_address}")

    async def _broadcast_event(self, event: VTuberEvent) -> None:
        if not self._clients:
            return

        message = event.to_json()
        disconnected = set()
        for client in self._clients:
            try:
                await client.send(message)
            except Exception:
                disconnected.add(client)

        for client in disconnected:
            self._clients.discard(client)

    async def play_audio(self, audio: np.ndarray, sample_rate: int) -> None:
        # Audio is sent via SPEECH_CHUNK events
        pass

    async def shutdown(self) -> None:
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        self._initialized = False


class AudioPlayer:
    """Handles audio playback using sounddevice."""

    def __init__(self, sample_rate: int = 24000):
        self.sample_rate = sample_rate
        self._stream = None
        self._initialized = False

    async def initialize(self) -> None:
        try:
            import sounddevice as sd
            self._sd = sd
            self._initialized = True
            logger.info("Audio player initialized")
        except ImportError:
            logger.warning("sounddevice not installed, audio playback disabled")
            self._initialized = False

    async def play(self, audio: np.ndarray, sample_rate: int = None) -> None:
        if not self._initialized:
            return

        sr = sample_rate or self.sample_rate
        # Resample if needed
        if sr != self.sample_rate:
            import scipy.signal
            audio = scipy.signal.resample(audio, int(len(audio) * self.sample_rate / sr))

        # Ensure int16
        if audio.dtype != np.int16:
            if audio.dtype == np.float32:
                audio = np.clip(audio * 32767, -32768, 32767).astype(np.int16)
            else:
                audio = audio.astype(np.int16)

        # Play blocking
        await asyncio.get_event_loop().run_in_executor(
            None, self._sd.play, audio, self.sample_rate
        )
        await asyncio.get_event_loop().run_in_executor(
            None, self._sd.wait
        )

    async def shutdown(self) -> None:
        if self._stream:
            self._stream.close()
        self._initialized = False


class OutputManager:
    """Manages output backends and event bus."""

    def __init__(self):
        self.event_bus = EventBus()
        self.backends: List[OutputBackend] = []
        self.audio_player = AudioPlayer()
        self._initialized = False

    def add_backend(self, backend: OutputBackend) -> None:
        self.backends.append(backend)

    async def initialize(self) -> None:
        await self.audio_player.initialize()
        for backend in self.backends:
            await backend.initialize()
        self._initialized = True
        logger.info("Output manager initialized")

    async def speak(
        self,
        text: str,
        emotion: str = "neutral",
        tts_chunks: AsyncGenerator = None
    ) -> None:
        """Handle full speech output with events."""
        if not self._initialized:
            await self.initialize()

        # Emit start event
        estimated_duration = len(text) * 50  # Rough estimate
        start_event = SpeechStartEvent(text, emotion, estimated_duration)
        self.event_bus.emit(start_event)

        # Emit emotion change
        emotion_event = EmotionChangeEvent(emotion, 1.0, "speech")
        self.event_bus.emit(emotion_event)

        total_duration = 0
        if tts_chunks:
            async for chunk in tts_chunks:
                # Emit chunk event
                chunk_event = SpeechChunkEvent(
                    audio_chunk=chunk.audio,
                    sample_rate=chunk.sample_rate,
                    text_segment=chunk.text,
                    start_ms=total_duration,
                    end_ms=total_duration + int(len(chunk.audio) / chunk.sample_rate * 1000),
                    is_final=chunk.is_final
                )
                self.event_bus.emit(chunk_event)

                # Play audio
                await self.audio_player.play(chunk.audio, chunk.sample_rate)

                total_duration += int(len(chunk.audio) / chunk.sample_rate * 1000)
        else:
            # Fallback: just log
            logger.info(f"[TTS] {emotion}: {text}")

        # Emit end event
        end_event = SpeechEndEvent(text, total_duration, emotion)
        self.event_bus.emit(end_event)

    async def shutdown(self) -> None:
        await self.audio_player.shutdown()
        for backend in self.backends:
            await backend.shutdown()
        self._initialized = False


def create_output_manager(backends: List[str] = None) -> OutputManager:
    """Factory for output manager."""
    from ..core.config import get_settings
    settings = get_settings()
    backends = backends or [settings.output.backend]

    manager = OutputManager()
    event_bus = manager.event_bus

    if "stdout" in backends:
        manager.add_backend(StdoutOutput(event_bus))

    if "websocket" in backends:
        manager.add_backend(WebSocketOutput(
            event_bus,
            host=settings.output.ws_host,
            port=settings.output.ws_port,
            path=settings.output.ws_path
        ))

    return manager