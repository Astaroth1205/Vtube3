import asyncio
import sys
sys.path.insert(0, 'src')
from src.core.brain import VTuberBrain
from src.core.config import get_settings

async def test():
    # Test config loading
    settings = get_settings()
    print(f'✅ Config loaded: LLM={settings.llm.backend}, TTS={settings.tts.backend}, Memory={settings.memory.backend}')
    
    # Test brain initialization (without starting input manager)
    brain = VTuberBrain()
    
    # Initialize components manually without input manager
    for component in [brain.llm, brain.tts, brain.memory, brain.output_manager]:
        if hasattr(component, 'initialize'):
            await component.initialize()
    
    print('✅ Brain components initialized successfully')
    
    # Test LLM generation
    from src.llm.llm import LLMMessage
    messages = [LLMMessage(role="user", content="Привет")]
    response = ""
    async for chunk in brain.llm.generate(messages):
        response += chunk
    print(f'✅ LLM test: {response[:50]}...')
    
    # Test TTS
    from src.tts.tts import TTSRequest
    request = TTSRequest(text="Тест", emotion="радость")
    chunk_count = 0
    async for chunk in brain.tts.synthesize(request):
        chunk_count += 1
    print(f'✅ TTS test: {chunk_count} chunks generated')
    
    # Test Memory
    await brain.memory.add_interaction("user", "Тест памяти", "neutral", "chat")
    memories = await brain.memory.retrieve_relevant("память", limit=3)
    print(f'✅ Memory test: {len(memories)} memories retrieved')
    
    # Shutdown
    for component in [brain.llm, brain.tts, brain.memory, brain.output_manager]:
        if hasattr(component, 'shutdown'):
            await component.shutdown()
        elif hasattr(component, 'close'):
            await component.close()
    
    print('✅ All tests passed!')

asyncio.run(test())