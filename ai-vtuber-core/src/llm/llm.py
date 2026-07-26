"""LLM abstraction layer with multiple backend support."""
import asyncio
import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncGenerator, Dict, List, Optional, Any

import aiohttp

from ..core.config import get_settings
from ..core.events import Event, EventType, get_event_bus

logger = logging.getLogger(__name__)


@dataclass
class LLMMessage:
    """A message in the conversation."""
    role: str  # system, user, assistant
    content: str
    metadata: Dict[str, Any] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class LLMResponse:
    """Complete LLM response."""
    text: str
    emotion: str = "neutral"
    metadata: Dict[str, Any] = None
    usage: Dict[str, int] = None

    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
        if self.usage is None:
            self.usage = {}


class LLMBackend(ABC):
    """Abstract base class for LLM backends."""

    @abstractmethod
    async def generate(
        self,
        messages: List[LLMMessage],
        stream: bool = True,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        """Generate response, yielding chunks if streaming."""
        pass

    @abstractmethod
    async def generate_complete(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> LLMResponse:
        """Generate complete response (non-streaming)."""
        pass

    @abstractmethod
    async def health_check(self) -> bool:
        """Check if backend is available."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Backend identifier."""
        pass


class StubLLM(LLMBackend):
    """Stub LLM for testing without real model."""

    def __init__(self):
        self._responses = [
            "Привет! Как дела? [emotion: радость]",
            "Интересный вопрос... [emotion: удивление]",
            "Хм, не уверен. [emotion: сомнение]",
            "Окей, понял. [emotion: спокойствие]",
            "Хаха, смешно! [emotion: смех]",
            "Ну вот, опять... [emotion: сарказм]",
            "Согласен полностью. [emotion: радость]",
            "Это меня удивляет. [emotion: удивление]",
        ]
        self._index = 0

    @property
    def name(self) -> str:
        return "stub"

    async def health_check(self) -> bool:
        return True

    async def generate(
        self,
        messages: List[LLMMessage],
        stream: bool = True,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        response = self._responses[self._index % len(self._responses)]
        self._index += 1

        # Simulate streaming
        words = response.split()
        for i, word in enumerate(words):
            chunk = word + (" " if i < len(words) - 1 else "")
            yield chunk
            await asyncio.sleep(0.05)  # Simulate token generation delay

    async def generate_complete(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> LLMResponse:
        response = self._responses[self._index % len(self._responses)]
        self._index += 1

        # Extract emotion tag
        emotion = "neutral"
        text = response
        if "[emotion:" in response:
            parts = response.split("[emotion:")
            text = parts[0].strip()
            emotion = parts[1].split("]")[0].strip()

        return LLMResponse(text=text, emotion=emotion)


class OllamaLLM(LLMBackend):
    """Ollama local LLM backend."""

    def __init__(self, base_url: str = None, model: str = None):
        settings = get_settings()
        self.base_url = base_url or settings.llm.base_url
        self.model = model or settings.llm.model
        self.temperature = settings.llm.temperature
        self.top_p = settings.llm.top_p
        self.max_tokens = settings.llm.max_tokens
        self.system_prompt = settings.llm.system_prompt
        self._session: Optional[aiohttp.ClientSession] = None

    @property
    def name(self) -> str:
        return "ollama"

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    async def health_check(self) -> bool:
        try:
            session = await self._get_session()
            async with session.get(f"{self.base_url}/api/tags", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                return resp.status == 200
        except Exception as e:
            logger.warning(f"Ollama health check failed: {e}")
            return False

    async def generate(
        self,
        messages: List[LLMMessage],
        stream: bool = True,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        session = await self._get_session()

        # Prepare messages for Ollama
        ollama_messages = []
        if self.system_prompt:
            ollama_messages.append({"role": "system", "content": self.system_prompt})
        for msg in messages:
            ollama_messages.append({"role": msg.role, "content": msg.content})

        payload = {
            "model": self.model,
            "messages": ollama_messages,
            "stream": stream,
            "options": {
                "temperature": kwargs.get("temperature", self.temperature),
                "top_p": kwargs.get("top_p", self.top_p),
                "num_predict": kwargs.get("max_tokens", self.max_tokens),
            }
        }

        async with session.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=120)
        ) as resp:
            if resp.status != 200:
                error = await resp.text()
                raise RuntimeError(f"Ollama error: {error}")

            if stream:
                async for line in resp.content:
                    if line:
                        try:
                            data = json.loads(line.decode("utf-8"))
                            if "message" in data and "content" in data["message"]:
                                chunk = data["message"]["content"]
                                if chunk:
                                    yield chunk
                            if data.get("done", False):
                                break
                        except json.JSONDecodeError:
                            continue
            else:
                data = await resp.json()
                if "message" in data and "content" in data["message"]:
                    yield data["message"]["content"]

    async def generate_complete(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> LLMResponse:
        full_text = ""
        async for chunk in self.generate(messages, stream=False, **kwargs):
            full_text += chunk

        # Extract emotion tag
        emotion = "neutral"
        text = full_text
        if "[emotion:" in full_text:
            parts = full_text.split("[emotion:")
            text = parts[0].strip()
            emotion = parts[1].split("]")[0].strip()

        return LLMResponse(text=text, emotion=emotion)

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()


class OpenAICompatibleLLM(LLMBackend):
    """OpenAI-compatible API backend (LM Studio, vLLM, etc.)."""

    def __init__(self, base_url: str = None, model: str = None, api_key: str = None):
        settings = get_settings()
        self.base_url = (base_url or settings.llm.base_url).rstrip("/")
        self.model = model or settings.llm.model
        self.api_key = api_key or settings.llm.api_key
        self.temperature = settings.llm.temperature
        self.top_p = settings.llm.top_p
        self.max_tokens = settings.llm.max_tokens
        self.system_prompt = settings.llm.system_prompt
        self._session: Optional[aiohttp.ClientSession] = None

    @property
    def name(self) -> str:
        return "openai-compatible"

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._session = aiohttp.ClientSession(headers=headers)
        return self._session

    async def health_check(self) -> bool:
        try:
            session = await self._get_session()
            async with session.get(f"{self.base_url}/models", timeout=aiohttp.ClientTimeout(total=5)) as resp:
                return resp.status == 200
        except Exception as e:
            logger.warning(f"OpenAI-compatible health check failed: {e}")
            return False

    async def generate(
        self,
        messages: List[LLMMessage],
        stream: bool = True,
        **kwargs
    ) -> AsyncGenerator[str, None]:
        session = await self._get_session()

        openai_messages = []
        if self.system_prompt:
            openai_messages.append({"role": "system", "content": self.system_prompt})
        for msg in messages:
            openai_messages.append({"role": msg.role, "content": msg.content})

        payload = {
            "model": self.model,
            "messages": openai_messages,
            "stream": stream,
            "temperature": kwargs.get("temperature", self.temperature),
            "top_p": kwargs.get("top_p", self.top_p),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
        }

        async with session.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            timeout=aiohttp.ClientTimeout(total=120)
        ) as resp:
            if resp.status != 200:
                error = await resp.text()
                raise RuntimeError(f"API error: {error}")

            if stream:
                async for line in resp.content:
                    line = line.decode("utf-8").strip()
                    if line.startswith("data: "):
                        data_str = line[6:]
                        if data_str == "[DONE]":
                            break
                        try:
                            data = json.loads(data_str)
                            if data.get("choices"):
                                delta = data["choices"][0].get("delta", {})
                                if "content" in delta and delta["content"]:
                                    yield delta["content"]
                        except json.JSONDecodeError:
                            continue
            else:
                data = await resp.json()
                if data.get("choices"):
                    yield data["choices"][0]["message"]["content"]

    async def generate_complete(
        self,
        messages: List[LLMMessage],
        **kwargs
    ) -> LLMResponse:
        full_text = ""
        async for chunk in self.generate(messages, stream=False, **kwargs):
            full_text += chunk

        emotion = "neutral"
        text = full_text
        if "[emotion:" in full_text:
            parts = full_text.split("[emotion:")
            text = parts[0].strip()
            emotion = parts[1].split("]")[0].strip()

        return LLMResponse(text=text, emotion=emotion)

    async def close(self):
        if self._session and not self._session.closed:
            await self._session.close()


def create_llm_backend(backend: str = None) -> LLMBackend:
    """Factory function to create LLM backend."""
    settings = get_settings()
    backend = backend or settings.llm.backend

    if backend == "stub":
        return StubLLM()
    elif backend == "ollama":
        try:
            return OllamaLLM()
        except ImportError as e:
            logger.warning(f"Ollama client not available ({e}), falling back to stub")
            return StubLLM()
        except Exception as e:
            logger.warning(f"Ollama initialization failed ({e}), falling back to stub")
            return StubLLM()
    elif backend == "openai-compatible":
        try:
            return OpenAICompatibleLLM()
        except ImportError as e:
            logger.warning(f"OpenAI client not available ({e}), falling back to stub")
            return StubLLM()
        except Exception as e:
            logger.warning(f"OpenAI-compatible initialization failed ({e}), falling back to stub")
            return StubLLM()
    else:
        logger.warning(f"Unknown LLM backend: {backend}, falling back to stub")
        return StubLLM()