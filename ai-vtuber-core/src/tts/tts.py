"""TTS (Text-to-Speech) backends for AI-VTuber."""
import asyncio
import logging
import os
import tempfile
import wave
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncGenerator, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class TTSChunk:
    """A chunk of generated audio."""
    audio: np.ndarray  # int16 or float32
    sample_rate: int
    text: str = ""
    is_final: bool = False
    timing: Optional[dict] = None  # {start_ms, end_ms, text_segment}


@dataclass
class TTSRequest:
    """Request for TTS generation."""
    text: str
    emotion: str = "neutral"
    exaggeration: float = 0.5
    cfg_weight: float = 0.5
    stream: bool = True
    voice_reference: Optional[str] = None


class TTSBackend(ABC):
    """Abstract TTS backend."""

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize the TTS model."""
        pass

    @abstractmethod
    async def synthesize(
        self,
        request: TTSRequest
    ) -> AsyncGenerator[TTSChunk, None]:
        """Generate audio from text, streaming chunks."""
        pass

    @abstractmethod
    async def synthesize_complete(
        self,
        request: TTSRequest
    ) -> np.ndarray:
        """Generate complete audio (non-streaming)."""
        pass

    @abstractmethod
    async def shutdown(self) -> None:
        """Clean up resources."""
        pass

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Native sample rate of the TTS model."""
        pass

    @property
    @abstractmethod
    def is_streaming(self) -> bool:
        """Whether this backend supports streaming."""
        pass


class StubTTS(TTSBackend):
    """Stub TTS for testing without GPU/model."""

    def __init__(self, sample_rate: int = 24000):
        self._sample_rate = sample_rate
        self._initialized = False

    async def initialize(self) -> None:
        self._initialized = True
        logger.info("Stub TTS initialized")

    async def synthesize(
        self,
        request: TTSRequest
    ) -> AsyncGenerator[TTSChunk, None]:
        if not self._initialized:
            await self.initialize()

        # Simulate streaming by yielding chunks with delays
        words = request.text.split()
        chunk_size = max(1, len(words) // 3)

        for i in range(0, len(words), chunk_size):
            chunk_text = " ".join(words[i:i + chunk_size])
            # Generate silence as placeholder
            duration_ms = len(chunk_text) * 50  # ~50ms per char
            samples = int(self._sample_rate * duration_ms / 1000)
            audio = np.zeros(samples, dtype=np.int16)

            yield TTSChunk(
                audio=audio,
                sample_rate=self._sample_rate,
                text=chunk_text,
                is_final=(i + chunk_size >= len(words)),
                timing={
                    "start_ms": i * 50,
                    "end_ms": min((i + chunk_size) * 50, len(request.text) * 50),
                    "text_segment": chunk_text
                }
            )
            await asyncio.sleep(0.1)  # Simulate generation time

    async def synthesize_complete(
        self,
        request: TTSRequest
    ) -> np.ndarray:
        chunks = []
        async for chunk in self.synthesize(request):
            chunks.append(chunk.audio)
        return np.concatenate(chunks) if chunks else np.array([], dtype=np.int16)

    async def shutdown(self) -> None:
        self._initialized = False
        logger.info("Stub TTS shutdown")

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def is_streaming(self) -> bool:
        return True


class ChatterboxTTS(TTSBackend):
    """Chatterbox TTS backend (Resemble AI)."""

    def __init__(
        self,
        model_name: str = "chatterbox-turbo",
        device: str = "cuda",
        voice_reference: Optional[str] = None,
        exaggeration: float = 0.5,
        cfg_weight: float = 0.5,
        sample_rate: int = 24000
    ):
        self.model_name = model_name
        self.device = device
        self.voice_reference = voice_reference
        self.exaggeration = exaggeration
        self.cfg_weight = cfg_weight
        self._sample_rate = sample_rate
        self._model = None
        self._initialized = False

    async def initialize(self) -> None:
        if self._initialized:
            return

        try:
            # Import here to avoid dependency if not used
            import torch
            from chatterbox.tts import ChatterboxTTS

            logger.info(f"Loading Chatterbox model: {self.model_name} on {self.device}")
            self._model = ChatterboxTTS.from_pretrained(
                self.model_name,
                device=self.device
            )
            self._initialized = True
            logger.info("Chatterbox TTS initialized successfully")
        except ImportError:
            logger.error("Chatterbox not installed. Install with: pip install chatterbox-tts")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Chatterbox: {e}")
            raise

    async def synthesize(
        self,
        request: TTSRequest
    ) -> AsyncGenerator[TTSChunk, None]:
        if not self._initialized:
            await self.initialize()

        # Prepare generation parameters
        exaggeration = request.exaggeration or self.exaggeration
        cfg_weight = request.cfg_weight or self.cfg_weight
        voice_ref = request.voice_reference or self.voice_reference

        # Chatterbox Turbo supports streaming
        if hasattr(self._model, 'generate_stream'):
            # Streaming generation
            async for chunk in self._generate_stream(request.text, exaggeration, cfg_weight, voice_ref):
                yield chunk
        else:
            # Fallback: generate full and chunk
            audio = await self._generate_full(request.text, exaggeration, cfg_weight, voice_ref)
            # Split into chunks for streaming simulation
            chunk_size = self._sample_rate // 10  # 100ms chunks
            for i in range(0, len(audio), chunk_size):
                chunk_audio = audio[i:i + chunk_size]
                is_final = i + chunk_size >= len(audio)
                yield TTSChunk(
                    audio=chunk_audio,
                    sample_rate=self._sample_rate,
                    text=request.text if is_final else "",
                    is_final=is_final
                )
                await asyncio.sleep(0.01)

    async def _generate_stream(
        self,
        text: str,
        exaggeration: float,
        cfg_weight: float,
        voice_reference: Optional[str]
    ) -> AsyncGenerator[TTSChunk, None]:
        """Stream generation using Chatterbox Turbo's native streaming."""
        # This is a placeholder for actual Chatterbox Turbo streaming API
        # The actual API may differ - check chatterbox-tts documentation
        import torch

        # For now, generate full and yield in chunks
        audio = await self._generate_full(text, exaggeration, cfg_weight, voice_reference)

        # Simulate streaming with timing info
        chunk_duration = 0.1  # 100ms
        chunk_samples = int(self._sample_rate * chunk_duration)
        total_chunks = (len(audio) + chunk_samples - 1) // chunk_samples

        for i in range(total_chunks):
            start = i * chunk_samples
            end = min(start + chunk_samples, len(audio))
            chunk_audio = audio[start:end]

            # Estimate text segment for this chunk
            text_progress = (i + 1) / total_chunks
            text_chars = int(len(text) * text_progress)
            text_segment = text[:text_chars] if i == total_chunks - 1 else ""

            yield TTSChunk(
                audio=chunk_audio,
                sample_rate=self._sample_rate,
                text=text_segment,
                is_final=(i == total_chunks - 1),
                timing={
                    "start_ms": int(start / self._sample_rate * 1000),
                    "end_ms": int(end / self._sample_rate * 1000),
                    "text_segment": text_segment
                }
            )
            await asyncio.sleep(0.001)  # Yield control

    async def _generate_full(
        self,
        text: str,
        exaggeration: float,
        cfg_weight: float,
        voice_reference: Optional[str]
    ) -> np.ndarray:
        """Generate full audio using Chatterbox."""
        import torch

        # Prepare voice reference
        audio_prompt = None
        if voice_reference and os.path.exists(voice_reference):
            audio_prompt = voice_reference

        # Generate
        with torch.inference_mode():
            wav = self._model.generate(
                text,
                audio_prompt_path=audio_prompt,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
                temperature=0.8
            )

        # Convert to numpy int16
        if isinstance(wav, torch.Tensor):
            wav = wav.cpu().numpy()

        # Ensure mono
        if wav.ndim > 1:
            wav = wav.squeeze()

        # Convert float32 [-1, 1] to int16
        if wav.dtype == np.float32:
            wav = np.clip(wav * 32767, -32768, 32767).astype(np.int16)

        return wav

    async def synthesize_complete(
        self,
        request: TTSRequest
    ) -> np.ndarray:
        return await self._generate_full(
            request.text,
            request.exaggeration or self.exaggeration,
            request.cfg_weight or self.cfg_weight,
            request.voice_reference or self.voice_reference
        )

    async def shutdown(self) -> None:
        if self._model:
            del self._model
            self._model = None
        self._initialized = False
        logger.info("Chatterbox TTS shutdown")

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    @property
    def is_streaming(self) -> bool:
        return True


class ChatterboxTurboTTS(ChatterboxTTS):
    """Chatterbox Turbo - optimized for low latency streaming."""

    def __init__(self, **kwargs):
        kwargs.setdefault('model_name', 'chatterbox-turbo')
        super().__init__(**kwargs)


def create_tts_backend(backend: str = None, **kwargs) -> TTSBackend:
    """Factory function to create TTS backend."""
    from ..core.config import get_settings
    settings = get_settings()
    backend = backend or settings.tts.backend

    if backend == "stub":
        return StubTTS(sample_rate=settings.tts.sample_rate)
    elif backend in ("chatterbox", "chatterbox-turbo"):
        try:
            if backend == "chatterbox":
                return ChatterboxTTS(
                    model_name=settings.tts.model,
                    device=settings.tts.device,
                    voice_reference=settings.tts.voice_reference,
                    exaggeration=settings.tts.exaggeration,
                    cfg_weight=settings.tts.cfg_weight,
                    sample_rate=settings.tts.sample_rate
                )
            else:
                return ChatterboxTurboTTS(
                    model_name=settings.tts.model,
                    device=settings.tts.device,
                    voice_reference=settings.tts.voice_reference,
                    exaggeration=settings.tts.exaggeration,
                    cfg_weight=settings.tts.cfg_weight,
                    sample_rate=settings.tts.sample_rate
                )
        except ImportError as e:
            logger.warning(f"Chatterbox not installed ({e}), falling back to stub TTS")
            return StubTTS(sample_rate=settings.tts.sample_rate)
        except Exception as e:
            logger.warning(f"Chatterbox initialization failed ({e}), falling back to stub TTS")
            return StubTTS(sample_rate=settings.tts.sample_rate)
    else:
        logger.warning(f"Unknown TTS backend: {backend}, using stub")
        return StubTTS(sample_rate=settings.tts.sample_rate)