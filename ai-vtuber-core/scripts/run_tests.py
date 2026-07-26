#!/usr/bin/env python3
"""
Test runner with proper output handling for CI/non-interactive environments.
Addresses:
- Output redirection to file
- Unbuffered output
- Disabled progress bars
- Test timeouts
- Non-blocking audio in tests
"""
import os
import sys
import asyncio
import subprocess
import time
from pathlib import Path

# Set environment variables BEFORE importing anything
os.environ.update({
    "PYTHONUNBUFFERED": "1",
    "HF_HUB_DISABLE_PROGRESS_BARS": "1",
    "TQDM_DISABLE": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "PYTHONIOENCODING": "utf-8",
})

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

# Import after env vars are set
import asyncio
import sys
from pathlib import Path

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
    return True


async def test_tts():
    """Test TTS backend - skip audio playback in tests."""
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
    return True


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
    return True


async def test_pipeline():
    """Test full pipeline: LLM -> TTS -> Output (skip audio playback)."""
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

    # Generate TTS (but DON'T play audio in tests)
    request = TTSRequest(
        text=full_response,
        emotion=emotion,
        exaggeration=settings.tts.exaggeration,
        cfg_weight=settings.tts.cfg_weight
    )

    print(f"\nGenerating TTS (emotion: {emotion})...")
    chunk_count = 0
    async for chunk in tts.synthesize(request):
        # Just verify chunks are generated, don't play audio
        pass

    # Cleanup
    if hasattr(llm, 'close'):
        await llm.close()
    if hasattr(tts, 'shutdown'):
        await tts.shutdown()
    if hasattr(output, 'shutdown'):
        await output.shutdown()

    print("✅ Pipeline test passed")
    return True


async def run_with_timeout(coro, timeout=60):
    """Run coroutine with timeout."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except asyncio.TimeoutError:
        print(f"❌ Test timed out after {timeout}s")
        return False


async def main():
    """Run all tests with proper error handling."""
    print("🧪 AI-VTuber Core - Phase 1 Tests")
    print("=" * 40)

    tests = [
        ("LLM", test_llm),
        ("TTS", test_tts),
        ("Memory", test_memory),
        ("Pipeline", test_pipeline),
    ]

    results = {}
    for name, test_func in tests:
        print(f"\n🔄 Running {name} test...")
        try:
            result = await run_with_timeout(test_func(), timeout=120)
            results[name] = result
            if result:
                print(f"✅ {name} PASSED")
            else:
                print(f"❌ {name} FAILED")
        except Exception as e:
            print(f"❌ {name} ERROR: {e}")
            import traceback
            traceback.print_exc()
            results[name] = False

    print("\n" + "=" * 40)
    print("📊 Test Results:")
    for name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"  {name}: {status}")

    all_passed = all(results.values())
    if all_passed:
        print("\n🎉 All tests passed!")
        print("Run 'python main.py' to start the interactive prototype.")
        return 0
    else:
        print("\n❌ Some tests failed")
        return 1


if __name__ == "__main__":
    # Run with proper event loop policy for Windows
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    exit_code = asyncio.run(main())
    sys.exit(exit_code)