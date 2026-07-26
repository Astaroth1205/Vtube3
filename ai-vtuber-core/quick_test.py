import sys
sys.path.insert(0, 'src')
from src.core.config import get_settings
s = get_settings()
print('Config OK:', s.llm.backend, s.tts.backend, s.memory.backend)