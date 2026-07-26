"""Main orchestrator - the 'brain' of the AI-VTuber."""
import asyncio
import logging
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional

from ..core.config import get_settings
from ..core.events import EventBus, Event, EventType, get_event_bus
from ..llm.llm import LLMBackend, LLMMessage, LLMResponse, create_llm_backend
from ..tts.tts import TTSBackend, TTSRequest, TTSChunk, create_tts_backend
from ..memory.memory import MemoryEpisode, RetrievedMemory, create_memory_manager
from ..input.chat import InputManager, ChatMessage, PriorityQueue, create_chat_source
from ..output.output import OutputManager, SpeechStartEvent, EmotionChangeEvent, create_output_manager

logger = logging.getLogger(__name__)


@dataclass
class VTuberState:
    """Current state of the VTuber."""
    is_speaking: bool = False
    is_thinking: bool = False
    is_listening: bool = True
    current_emotion: str = "neutral"
    last_user_message_time: float = 0
    last_response_time: float = 0
    message_count: int = 0
    session_start: float = field(default_factory=time.time)


class VTuberBrain:
    """
    Main orchestrator for AI-VTuber.
    Coordinates: Input -> Attention -> LLM -> TTS -> Output
    """

    def __init__(self):
        self.settings = get_settings()
        self.state = VTuberState()

        # Core components
        self.event_bus = get_event_bus()
        self.llm: LLMBackend = create_llm_backend()
        self.tts: TTSBackend = create_tts_backend()
        self.memory = create_memory_manager()
        self.input_manager: InputManager = InputManager()
        self.output_manager: OutputManager = create_output_manager()

        # Conversation history (short-term memory)
        self.conversation_history: List[LLMMessage] = []
        self.max_history = self.settings.memory.short_term_max_messages

        # Autonomy
        self._idle_task: Optional[asyncio.Task] = None
        self._running = False
        self._main_loop_task: Optional[asyncio.Task] = None

        # Setup signal handlers
        self._setup_signals()

    def _setup_signals(self) -> None:
        """Setup graceful shutdown handlers."""
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, self._signal_handler)
            except (ValueError, OSError):
                pass  # Not in main thread or Windows

    def _signal_handler(self, signum, frame) -> None:
        logger.info(f"Received signal {signum}, shutting down...")
        asyncio.create_task(self.shutdown())

    async def initialize(self) -> None:
        """Initialize all components."""
        logger.info("Initializing VTuber Brain...")

        # Initialize components (check for initialize method)
        for component in [self.llm, self.tts, self.memory, self.output_manager]:
            if hasattr(component, 'initialize'):
                await component.initialize()

        # Setup input
        chat_source = create_chat_source(self.settings.input.backend)
        self.input_manager.add_source(chat_source)
        self.input_manager.set_message_handler(self._on_chat_message)
        await self.input_manager.start()

        # Subscribe to events
        self.event_bus.subscribe(EventType.CHAT_MESSAGE, self._on_chat_message_event)

        self._running = True
        logger.info("VTuber Brain initialized successfully")

    async def _on_chat_message(self, message: ChatMessage) -> None:
        """Handle incoming chat message."""
        self.state.last_user_message_time = time.time()
        self.state.message_count += 1

        # Emit event for priority queue
        event = Event(
            type=EventType.CHAT_MESSAGE,
            payload={
                "message": message.to_dict(),
                "priority_score": 0  # Will be calculated by priority queue
            },
            source="input_manager"
        )
        await self.event_bus.publish(event)

    async def _on_chat_message_event(self, event: Event) -> None:
        """Process chat message through attention queue."""
        # The priority queue handles scoring and selection
        # This just triggers the main loop to check for responses
        pass

    async def run(self) -> None:
        """Main event loop."""
        logger.info("Starting VTuber main loop...")
        self._main_loop_task = asyncio.create_task(self._main_loop())

        try:
            await self._main_loop_task
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Main loop error: {e}")
            raise

    async def _main_loop(self) -> None:
        """Main processing loop."""
        idle_check_interval = 1.0  # Check for idle every second
        last_idle_check = time.time()

        while self._running:
            try:
                # Check for messages to respond to
                message = self.input_manager.get_next_message()
                if message and self._should_respond(message):
                    await self._process_message(message)

                # Check for idle monologue
                if self.settings.autonomy.enabled:
                    now = time.time()
                    if now - last_idle_check >= idle_check_interval:
                        await self._check_idle_monologue()
                        last_idle_check = now

                # Small sleep to prevent busy loop
                await asyncio.sleep(0.1)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Main loop error: {e}")
                await asyncio.sleep(1)

    def _should_respond(self, message: ChatMessage) -> bool:
        """Determine if we should respond to this message."""
        # Don't respond if already speaking
        if self.state.is_speaking:
            return False

        # Check priority queue score
        if message.priority_score < self.settings.input.priority_min_score:
            return False

        # Check cooldown
        if time.time() - self.state.last_response_time < self.settings.input.rate_limit_cooldown_seconds:
            return False

        return True

    async def _process_message(self, message: ChatMessage) -> None:
        """Process a chat message through the full pipeline."""
        logger.info(f"Processing message from {message.username}: {message.text[:50]}")

        self.state.is_thinking = True
        self.state.is_listening = False
        start_time = time.time()

        try:
            # 1. Retrieve relevant memories
            memories = await self.memory.retrieve_relevant(message.text, limit=5)
            memory_context = self._format_memories(memories)

            # 2. Build LLM messages
            messages = self._build_llm_messages(message, memory_context)

            # 3. Generate LLM response (streaming)
            full_response = ""
            emotion = "neutral"

            async for chunk in self.llm.generate(messages):
                full_response += chunk

                # Check for emotion tag in stream
                if "[emotion:" in full_response and emotion == "neutral":
                    parts = full_response.split("[emotion:")
                    if len(parts) > 1:
                        emotion = parts[1].split("]")[0].strip()

            # Clean response (remove emotion tag from spoken text)
            clean_response = full_response.split("[emotion:")[0].strip()

            if not clean_response:
                logger.warning("Empty response from LLM")
                return

            # 4. Store in short-term memory
            self._add_to_history("user", message.text)
            self._add_to_history("assistant", clean_response)

            # 5. Store in long-term memory
            await self.memory.add_interaction(
                speaker=message.username,
                text=message.text,
                emotion="neutral",
                type="chat",
                metadata={"platform": message.platform, "user_id": message.user_id}
            )

            await self.memory.add_interaction(
                speaker="assistant",
                text=clean_response,
                emotion=emotion,
                type="response",
                metadata={"in_response_to": message.user_id}
            )

            # 6. Generate and play TTS
            self.state.is_speaking = True
            self.state.is_thinking = False
            self.state.current_emotion = emotion
            self.state.last_response_time = time.time()

            tts_request = TTSRequest(
                text=clean_response,
                emotion=emotion,
                exaggeration=self.settings.tts.exaggeration,
                cfg_weight=self.settings.tts.cfg_weight,
                voice_reference=self.settings.tts.voice_reference
            )

            await self.output_manager.speak(clean_response, emotion, self.tts.synthesize(tts_request))

            # 7. Record response for rate limiting
            self.input_manager.priority_queue.record_response(message)

        except Exception as e:
            logger.error(f"Error processing message: {e}")
            await self.event_bus.publish(Event(
                type=EventType.ERROR,
                payload={"error": str(e), "stage": "process_message"},
                source="brain"
            ))
        finally:
            self.state.is_speaking = False
            self.state.is_thinking = False
            self.state.is_listening = True
            self.state.current_emotion = "neutral"

        elapsed = time.time() - start_time
        logger.info(f"Response generated in {elapsed:.2f}s")

    def _build_llm_messages(
        self,
        message: ChatMessage,
        memory_context: str
    ) -> List[LLMMessage]:
        """Build message list for LLM."""
        messages = []

        # System prompt
        system_prompt = self.settings.llm.system_prompt
        if memory_context:
            system_prompt += f"\n\nRelevant memories:\n{memory_context}"
        messages.append(LLMMessage(role="system", content=system_prompt))

        # Conversation history
        for msg in self.conversation_history[-(self.max_history - 2):]:
            messages.append(msg)

        # Current user message
        messages.append(LLMMessage(role="user", content=message.text))

        return messages

    def _format_memories(self, memories: List[RetrievedMemory]) -> str:
        """Format retrieved memories for context."""
        if not memories:
            return ""

        lines = []
        for mem in memories:
            lines.append(f"- {mem.episode.speaker}: {mem.episode.text} (relevance: {mem.score:.2f})")
        return "\n".join(lines)

    def _add_to_history(self, role: str, content: str) -> None:
        """Add message to conversation history."""
        self.conversation_history.append(LLMMessage(role=role, content=content))
        # Trim if needed
        if len(self.conversation_history) > self.max_history:
            self.conversation_history = self.conversation_history[-self.max_history:]

    async def _check_idle_monologue(self) -> None:
        """Check if we should generate a proactive monologue."""
        if self.state.is_speaking or self.state.is_thinking:
            return

        time_since_last_msg = time.time() - self.state.last_user_message_time
        time_since_last_response = time.time() - self.state.last_response_time

        # Trigger if chat has been silent for a while
        if time_since_last_msg > self.settings.autonomy.idle_timeout_seconds:
            import random
            if random.random() < self.settings.autonomy.monologue_probability:
                await self._generate_monologue("chat_silence")

    async def _generate_monologue(self, trigger: str) -> None:
        """Generate a proactive monologue."""
        logger.info(f"Generating monologue (trigger: {trigger})")

        self.state.is_thinking = True

        try:
            # Retrieve memories for context
            memories = await self.memory.retrieve("stream thoughts commentary", limit=3)
            memory_context = self._format_memories(memories)

            # Build prompt for monologue
            messages = [
                LLMMessage(role="system", content=self.settings.llm.system_prompt + "\n\nGenerate a short spontaneous comment or thought. Be natural, like you're thinking out loud."),
                LLMMessage(role="user", content=f"[Context: {memory_context}] Say something spontaneous.")
            ]

            full_response = ""
            emotion = "neutral"

            async for chunk in self.llm.generate(messages):
                full_response += chunk
                if "[emotion:" in full_response and emotion == "neutral":
                    parts = full_response.split("[emotion:")
                    if len(parts) > 1:
                        emotion = parts[1].split("]")[0].strip()

            clean_response = full_response.split("[emotion:")[0].strip()

            if clean_response:
                # Emit monologue event
                await self.event_bus.publish(Event(
                    type=EventType.IDLE_MONOLOGUE,
                    payload={"text": clean_response, "emotion": emotion, "trigger": trigger},
                    source="brain"
                ))

                # Speak it
                tts_request = TTSRequest(
                    text=clean_response,
                    emotion=emotion,
                    exaggeration=self.settings.tts.exaggeration,
                    cfg_weight=self.settings.tts.cfg_weight
                )

                self.state.is_speaking = True
                self.state.current_emotion = emotion
                await self.output_manager.speak(clean_response, emotion, self.tts.synthesize(tts_request))
                self.state.is_speaking = False
                self.state.current_emotion = "neutral"

                # Store in memory
                await self.memory.add_interaction(
                    speaker="assistant",
                    text=clean_response,
                    emotion=emotion,
                    type="monologue",
                    metadata={"trigger": trigger}
                )

        except Exception as e:
            logger.error(f"Monologue generation error: {e}")
        finally:
            self.state.is_thinking = False

    async def shutdown(self) -> None:
        """Graceful shutdown."""
        logger.info("Shutting down VTuber Brain...")
        self._running = False

        if self._main_loop_task:
            self._main_loop_task.cancel()
            try:
                await self._main_loop_task
            except asyncio.CancelledError:
                pass

        await self.input_manager.stop()
        for component in [self.llm, self.tts, self.memory, self.output_manager]:
            if hasattr(component, 'shutdown'):
                await component.shutdown()
            elif hasattr(component, 'close'):
                await component.close()

        logger.info("VTuber Brain shutdown complete")


async def main():
    """Entry point for Phase 1 prototype."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S"
    )

    print("""
╔══════════════════════════════════════════════════════════════╗
║                    AI-VTUBER CORE v0.1                       ║
║              Phase 1: Text E2E Prototype                     ║
╚══════════════════════════════════════════════════════════════╝
    """)

    brain = VTuberBrain()

    try:
        await brain.initialize()
        print("\n✅ Brain initialized. Type messages to chat (Ctrl+C to exit).\n")
        await brain.run()
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...")
    finally:
        await brain.shutdown()


if __name__ == "__main__":
    asyncio.run(main())