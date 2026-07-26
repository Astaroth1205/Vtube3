"""Main orchestrator - the 'brain' that coordinates all components."""
import asyncio
import logging
import signal
import sys
import time
from dataclasses import dataclass
from typing import Optional

from .core.config import get_settings, load_settings
from .core.events import EventBus, EventType, get_event_bus
from .llm.llm import create_llm_backend, LLMBackend
from .tts.tts import create_tts_backend, TTSBackend, TTSRequest
from .memory.memory import create_memory_manager, MemoryManager
from .input.chat import create_chat_source, ChatMessage
from .output.output import OutputManager, EventType as OutputEventType

logger = logging.getLogger(__name__)


@dataclass
class VTuberState:
    """Current state of the VTuber."""
    is_speaking: bool = False
    is_thinking: bool = False
    last_interaction_time: float = 0
    current_emotion: str = "neutral"
    message_count: int = 0


class VTuberCore:
    """
    Main orchestrator for AI-VTuber.
    Coordinates: Input -> Attention -> LLM -> TTS -> Output
    """

    def __init__(self, config_path: Optional[str] = None):
        # Load configuration
        if config_path:
            self.settings = load_settings(config_path)
        else:
            self.settings = get_settings()

        # Core components
        self.event_bus = get_event_bus()
        self.output_manager = OutputManager()

        # Backends (initialized in setup)
        self.llm: Optional[LLMBackend] = None
        self.tts: Optional[TTSBackend] = None
        self.memory: Optional[MemoryManager] = None
        self.chat_source = None

        # State
        self.state = VTuberState()
        self._running = False
        self._main_task: Optional[asyncio.Task] = None

        # Setup logging
        self._setup_logging()

    def _setup_logging(self) -> None:
        """Configure logging."""
        level = getattr(logging, self.settings.logging.level.upper(), logging.INFO)
        fmt = self.settings.logging.format

        if fmt == "json":
            import json_logging
            json_logging.init_non_web()
        else:
            logging.basicConfig(
                level=level,
                format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                datefmt="%H:%M:%S"
            )

        # Reduce noise from libraries
        logging.getLogger("asyncio").setLevel(logging.WARNING)
        logging.getLogger("websockets").setLevel(logging.WARNING)

    async def initialize(self) -> None:
        """Initialize all components."""
        logger.info("Initializing AI-VTuber Core...")

        # Initialize output manager first (for event bus)
        await self.output_manager.initialize()

        # Add stdout backend for Phase 1
        from .output.output import StdoutOutput
        self.output_manager.add_backend(StdoutOutput(self.output_manager.event_bus))

        # Initialize LLM backend
        self.llm = create_llm_backend(self.settings.llm.backend)
        await self.llm.initialize()

        # Initialize TTS backend
        self.tts = create_tts_backend(self.settings.tts.backend)
        await self.tts.initialize()

        # Initialize memory
        self.memory = create_memory_manager(self.settings.memory.backend)
        await self.memory.initialize()

        # Initialize chat source
        self.chat_source = create_chat_source(
            self.settings.input.backend,
            channel=self.settings.input.twitch_channel,
            oauth_token=self.settings.input.twitch_oauth,
            client_id=self.settings.input.twitch_client_id
        )
        await self.chat_source.connect()

        # Subscribe to events
        self._subscribe_events()

        logger.info("AI-VTuber Core initialized successfully")

    def _subscribe_events(self) -> None:
        """Subscribe to internal events."""
        self.event_bus.subscribe(EventType.SPEECH_START, self._on_speech_start)
        self.event_bus.subscribe(EventType.SPEECH_END, self._on_speech_end)
        self.event_bus.subscribe(EventType.ERROR, self._on_error)

    async def _on_speech_start(self, event) -> None:
        self.state.is_speaking = True
        self.state.current_emotion = event.data.get("emotion", "neutral")

    async def _on_speech_end(self, event) -> None:
        self.state.is_speaking = False
        self.state.last_interaction_time = time.time()

    async def _on_error(self, event) -> None:
        logger.error(f"System error: {event.data}")

    async def run(self) -> None:
        """Main run loop."""
        self._running = True
        logger.info("Starting AI-VTuber main loop...")

        # Print startup message
        print("\n" + "=" * 60)
        print("🎭 AI-VTuber Core (Phase 1 Prototype) Started")
        print("=" * 60)
        print("Type messages to chat. Commands:")
        print("  /quit  - Exit")
        print("  /mem   - Show memory stats")
        print("  /state - Show current state")
        print("=" * 60 + "\n")

        try:
            # Main event loop
            async for message in self.chat_source.listen():
                if not self._running:
                    break

                await self._process_message(message)

        except KeyboardInterrupt:
            logger.info("Interrupted by user")
        except Exception as e:
            logger.error(f"Main loop error: {e}")
        finally:
            await self.shutdown()

    async def _process_message(self, message: ChatMessage) -> None:
        """Process a single chat message through the pipeline."""
        if message.text.startswith("/"):
            await self._handle_command(message)
            return

        logger.info(f"Processing: {message.username}: {message.text}")

        # Update state
        self.state.last_interaction_time = time.time()
        self.state.message_count += 1

        # Add to short-term memory
        self.memory.short_term.add("user", message.text, {
            "username": message.username,
            "platform": message.platform
        })

        # Retrieve relevant long-term memories
        memories = await self.memory.retrieve_relevant(message.text, limit=3)
        memory_context = ""
        if memories:
            memory_context = "\n[Relevant memories: " + "; ".join(
                f"{m.episode.text[:50]}..." for m in memories
            ) + "]"

        # Build LLM prompt with context
        conversation_context = self.memory.get_conversation_context()
        system_prompt = self.settings.llm.system_prompt

        full_prompt = f"{system_prompt}\n\n{conversation_context}\n{memory_context}\nUser: {message.text}\nAssistant:"

        # Generate LLM response
        self.state.is_thinking = True
        self.output_manager.event_bus.emit(
            OutputEventType.THINKING, {"status": "started"}
        )

        try:
            response_text = ""
            emotion = "neutral"

            async for chunk in self.llm.generate_stream(full_prompt):
                response_text += chunk

                # Check for emotion tag in streaming response
                if "[emotion:" in response_text and not emotion:
                    parts = response_text.split("[emotion:")
                    if len(parts) > 1:
                        emotion = parts[1].split("]")[0].strip()

            # Extract emotion if not found
            if "[emotion:" in response_text:
                parts = response_text.split("[emotion:")
                response_text = parts[0].strip()
                emotion = parts[1].split("]")[0].strip()

            self.state.is_thinking = False
            self.output_manager.event_bus.emit(
                OutputEventType.THINKING, {"status": "completed"}
            )

            # Add to memory
            self.memory.short_term.add("assistant", response_text, {"emotion": emotion})
            await self.memory.add_interaction(
                speaker="assistant",
                text=response_text,
                emotion=emotion,
                type="chat"
            )

            # Generate and play TTS
            await self._speak(response_text, emotion)

        except Exception as e:
            self.state.is_thinking = False
            logger.error(f"LLM generation error: {e}")
            self.event_bus.emit(EventType.ERROR, {"error": str(e)})

    async def _speak(self, text: str, emotion: str) -> None:
        """Generate TTS and play audio."""
        if not text.strip():
            return

        logger.info(f"Speaking ({emotion}): {text[:80]}...")

        # Create TTS request
        request = TTSRequest(
            text=text,
            emotion=emotion,
            exaggeration=self.settings.tts.exaggeration,
            cfg_weight=self.settings.tts.cfg_weight,
            stream=True,
            voice_reference=self.settings.tts.voice_reference
        )

        # Stream TTS and play
        async for chunk in self.tts.synthesize(request):
            # Play audio chunk
            await self.output_manager.audio_player.play(chunk.audio, chunk.sample_rate)

            # Emit speech chunk event
            self.output_manager.event_bus.emit(
                OutputEventType.SPEECH_CHUNK,
                {
                    "text_segment": chunk.text,
                    "start_ms": chunk.timing.get("start_ms", 0) if chunk.timing else 0,
                    "end_ms": chunk.timing.get("end_ms", 0) if chunk.timing else 0,
                    "is_final": chunk.is_final
                }
            )

    async def _handle_command(self, message: ChatMessage) -> None:
        """Handle slash commands."""
        cmd = message.text[1:].lower().split()[0]

        if cmd == "quit":
            print("\n👋 Shutting down...")
            self._running = False
        elif cmd == "mem":
            stats = {
                "short_term_messages": len(self.memory.short_term),
                "long_term_episodes": "N/A (stub)"
            }
            print(f"\n📊 Memory Stats: {stats}")
        elif cmd == "state":
            print(f"\n📋 State: {self.state}")
        elif cmd == "help":
            print("\nCommands: /quit, /mem, /state, /help")
        else:
            print(f"\n❓ Unknown command: {cmd}")

    async def shutdown(self) -> None:
        """Graceful shutdown."""
        logger.info("Shutting down AI-VTuber Core...")
        self._running = False

        if self.chat_source:
            await self.chat_source.disconnect()

        if self.memory:
            await self.memory.shutdown()

        if self.tts:
            await self.tts.shutdown()

        if self.llm:
            await self.llm.close()

        await self.output_manager.audio_player.shutdown()

        logger.info("Shutdown complete")


async def main(config_path: Optional[str] = None) -> None:
    """Entry point."""
    core = VTuberCore(config_path)

    # Handle signals
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, lambda: asyncio.create_task(core.shutdown()))

    await core.initialize()
    await core.run()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="AI-VTuber Core")
    parser.add_argument("-c", "--config", help="Path to config file")
    args = parser.parse_args()

    asyncio.run(main(args.config))