#!/usr/bin/env python3
"""Quick test script for Phase 1 prototype."""
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.core.config import load_settings
from src.llm.llm import create_llm_backend, LLMMessage
from src.tts.tts import create_tts_backend, TTSRequest
from src.memory.memory import create_memory_manager
from src.input.chat import TerminalChatSource, ChatMessage
from src.output.output import OutputManager, StdoutOutput


async def test_llm():
    """Test LLM backend."""
    print("\n=== Testing LLM ===")
    settings = load_settings()
    llm = create_llm_backend(settings.llm.backend)
    # Stub doesn't need initialize, but real backends do
    if hasattr(llm, 'initialize'):
        await llm.initialize()

    messages = [
        LLMMessage(role="system", content="Ты — дружелюбный стример. Отвечай кратко с эмоцией в теге [emotion: ...]"),
        LLMMessage(role="user", content="Привет! Как дела?")
    ]

    print("User: Привет! Как дела?")
    print("Assistant: ", end="", flush=True)

    full = ""
    async for chunk in llm.generate(messages):
        print(chunk, end="", flush=True)
        full += chunk

    print()
    if hasattr(llm, 'close'):
        await llm.close()
    print("✅ LLM test passed")


async def test_tts():
    """Test TTS backend."""
    print("\n=== Testing TTS ===")
    settings = load_settings()
    tts = create_tts_backend(settings.tts.backend)
    if hasattr(tts, 'initialize'):
        await tts.initialize()

    request = TTSRequest(
        text="Тест синтеза речи. Привет мир!",
        emotion="радость",
        exaggeration=0.7
    )

    print("Generating audio...")
    chunk_count = 0
    async for chunk in tts.synthesize(request):
        chunk_count += 1
        print(f"  Chunk {chunk_count}: {len(chunk.audio)} samples, final={chunk.is_final}")

    if hasattr(tts, 'shutdown'):
        await tts.shutdown()
    print("✅ TTS test passed")


async def test_memory():
    """Test memory system."""
    print("\n=== Testing Memory ===")
    settings = load_settings()
    memory = create_memory_manager(settings.memory.backend)
    if hasattr(memory, 'initialize'):
        await memory.initialize()

    # Add some interactions
    await memory.add_interaction("user", "Меня зовут Алексей", "neutral", "chat")
    await memory.add_interaction("assistant", "Привет, Алексей!", "радость", "chat")
    await memory.add_interaction("user", "Мне нравится программировать", "спокойствие", "chat")

    # Retrieve
    results = await memory.retrieve_relevant("как меня зовут", limit=3)
    print(f"Found {len(results)} relevant memories:")
    for r in results:
        print(f"  - {r.episode.text} (score: {r.score:.2f})")

    if hasattr(memory, 'shutdown'):
        await memory.shutdown()
    print("✅ Memory test passed")


async def test_pipeline():
    """Test full pipeline: LLM -> TTS -> Output."""
    print("\n=== Testing Full Pipeline ===")
    settings = load_settings()

    # Initialize components
    llm = create_llm_backend(settings.llm.backend)
    if hasattr(llm, 'initialize'):
        await llm.initialize()

    tts = create_tts_backend(settings.tts.backend)
    if hasattr(tts, 'initialize'):
        await tts.initialize()

    output = OutputManager()
    output.add_backend(StdoutOutput(output.event_bus))
    if hasattr(output, 'initialize'):
        await output.initialize()

    # Test message
    messages = [
        LLMMessage(role="system", content=settings.llm.system_prompt or "Ты — стример. Отвечай кратко с эмоцией [emotion: ...]"),
        LLMMessage(role="user", content="Расскажи шутку про программистов")
    ]

    print("User: Расскажи шутку про программистов")
    print("Assistant: ", end="", flush=True)

    full_response = ""
    emotion = "neutral"

    async for chunk in llm.generate(messages):
        print(chunk, end="", flush=True)
        full_response += chunk

        if "[emotion:" in full_response and emotion == "neutral":
            parts = full_response.split("[emotion:")
            if len(parts) > 1:
                emotion = parts[1].split("]")[0].strip()

    # Clean response
    if "[emotion:" in full_response:
        full_response = full_response.split("[emotion:")[0].strip()

    print()

    # Generate and play TTS
    request = TTSRequest(
        text=full_response,
        emotion=emotion,
        exaggeration=settings.tts.exaggeration,
        cfg_weight=settings.tts.cfg_weight
    )

    print(f"\nPlaying TTS (emotion: {emotion})...")
    await output.speak(full_response, emotion, tts.synthesize(request))

    # Cleanup
    if hasattr(llm, 'close'):
        await llm.close()
    if hasattr(tts, 'shutdown'):
        await tts.shutdown()
    if hasattr(output, 'shutdown'):
        await output.shutdown()

    print("✅ Pipeline test passed")


async def main():
    """Run all tests."""
    print("🧪 AI-VTuber Core - Phase 1 Tests")
    print("=" * 40)

    try:
        await test_llm()
        await test_tts()
        await test_memory()
        await test_pipeline()

        print("\n" + "=" * 40)
        print("🎉 All tests passed!")
        print("Run 'python main.py' to start the interactive prototype.")

    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())