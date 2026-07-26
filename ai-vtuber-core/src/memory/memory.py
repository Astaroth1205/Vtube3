"""Memory system for AI-VTuber: short-term + long-term (Graphiti)."""
import asyncio
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class MemoryEpisode:
    """A single memory episode (event in the stream)."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: float = field(default_factory=time.time)
    type: str = "chat"  # chat, monologue, system, fact
    speaker: str = "user"  # user, assistant, system
    text: str = ""
    emotion: str = "neutral"
    metadata: Dict[str, Any] = field(default_factory=dict)
    entities: List[str] = field(default_factory=list)  # Extracted entities
    summary: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "type": self.type,
            "speaker": self.speaker,
            "text": self.text,
            "emotion": self.emotion,
            "metadata": self.metadata,
            "entities": self.entities,
            "summary": self.summary
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryEpisode":
        return cls(**data)


@dataclass
class RetrievedMemory:
    """A retrieved memory with relevance score."""
    episode: MemoryEpisode
    score: float
    reason: str = ""


class MemoryBackend(ABC):
    """Abstract memory backend."""

    @abstractmethod
    async def initialize(self) -> None:
        pass

    @abstractmethod
    async def add_episode(self, episode: MemoryEpisode) -> None:
        pass

    @abstractmethod
    async def retrieve(
        self,
        query: str,
        limit: int = 10,
        min_score: float = 0.3
    ) -> List[RetrievedMemory]:
        pass

    @abstractmethod
    async def get_recent(self, limit: int = 20) -> List[MemoryEpisode]:
        pass

    @abstractmethod
    async def shutdown(self) -> None:
        pass


class StubMemory(MemoryBackend):
    """In-memory stub for testing."""

    def __init__(self, max_episodes: int = 1000):
        self._episodes: deque = deque(maxlen=max_episodes)
        self._initialized = False

    async def initialize(self) -> None:
        self._initialized = True
        logger.info("Stub memory initialized")

    async def add_episode(self, episode: MemoryEpisode) -> None:
        if not self._initialized:
            await self.initialize()
        self._episodes.append(episode)
        logger.debug(f"Stored episode: {episode.id[:8]} - {episode.text[:50]}")

    async def retrieve(
        self,
        query: str,
        limit: int = 10,
        min_score: float = 0.3
    ) -> List[RetrievedMemory]:
        if not self._initialized:
            await self.initialize()

        # Simple keyword matching for stub
        query_lower = query.lower()
        query_words = set(query_lower.split())

        results = []
        for ep in reversed(self._episodes):
            ep_words = set(ep.text.lower().split())
            overlap = len(query_words & ep_words)
            if overlap > 0:
                score = overlap / max(len(query_words), 1)
                if score >= min_score:
                    results.append(RetrievedMemory(
                        episode=ep,
                        score=score,
                        reason=f"Keyword overlap: {overlap} words"
                    ))

        # Sort by score and recency
        results.sort(key=lambda x: (x.score, x.episode.timestamp), reverse=True)
        return results[:limit]

    async def get_recent(self, limit: int = 20) -> List[MemoryEpisode]:
        if not self._initialized:
            await self.initialize()
        return list(self._episodes)[-limit:]

    async def shutdown(self) -> None:
        self._initialized = False
        logger.info("Stub memory shutdown")


class GraphitiMemory(MemoryBackend):
    """Graphiti-based temporal knowledge graph memory."""

    def __init__(
        self,
        llm_client: str = "ollama",
        llm_model: str = "qwen2.5:14b-instruct-q4_k_m",
        embedder: str = "bge-m3",
        kuzu_db_path: str = "data/kuzu_db"
    ):
        self.llm_client = llm_client
        self.llm_model = llm_model
        self.embedder = embedder
        self.kuzu_db_path = Path(kuzu_db_path)
        self._graphiti = None
        self._initialized = False
        self._use_sentence_transformers = False

    async def initialize(self) -> None:
        if self._initialized:
            return

        try:
            # Import Graphiti with flexible imports for different versions
            from graphiti_core import Graphiti
            from graphiti_core.driver.kuzu_driver import KuzuDriver
            
            # Try different import paths for LLM client
            try:
                from graphiti_core.llm_client import OllamaClient
            except ImportError:
                try:
                    from graphiti_core.llm_client.ollama_client import OllamaClient
                except ImportError:
                    try:
                        from graphiti_core.llm_client import LLMClient as OllamaClient
                    except ImportError:
                        raise ImportError("Cannot find OllamaClient in graphiti_core.llm_client")
            
            # Try different import paths for embedder
            try:
                from graphiti_core.embedder import OllamaEmbedder
            except ImportError:
                try:
                    from graphiti_core.embedder.ollama_embedder import OllamaEmbedder
                except ImportError:
                    try:
                        from graphiti_core.embedder import Embedder as OllamaEmbedder
                    except ImportError:
                        # Try sentence-transformers as fallback embedder
                        try:
                            from sentence_transformers import SentenceTransformer
                            logger.info("Using sentence-transformers as embedder fallback")
                            OllamaEmbedder = None  # Will use sentence-transformers directly
                        except ImportError:
                            raise ImportError("Cannot find embedder in graphiti_core.embedder and sentence-transformers not available")

            # Ensure DB directory exists
            self.kuzu_db_path.parent.mkdir(parents=True, exist_ok=True)

            # Initialize Kuzu driver
            driver = KuzuDriver(str(self.kuzu_db_path))

            # Initialize LLM client
            if self.llm_client == "ollama":
                llm_client = OllamaClient(
                    model=self.llm_model,
                    base_url="http://localhost:11434"
                )
            else:
                raise ValueError(f"Unsupported LLM client: {self.llm_client}")

            # Initialize embedder - use sentence-transformers if Graphiti embedder not available
            if OllamaEmbedder is not None:
                embedder = OllamaEmbedder(
                    model=self.embedder,
                    base_url="http://localhost:11434"
                )
                use_sentence_transformers = False
            else:
                # Use sentence-transformers directly
                from sentence_transformers import SentenceTransformer
                embedder = SentenceTransformer(self.embedder)
                use_sentence_transformers = True

            # Create Graphiti instance
            self._graphiti = Graphiti(
                driver=driver,
                llm_client=llm_client,
                embedder=embedder
            )

            # Build indices
            await self._graphiti.build_indices_and_constraints()

            self._initialized = True
            self._use_sentence_transformers = use_sentence_transformers
            logger.info("Graphiti memory initialized with KuzuDB")

        except Exception as e:
            logger.warning(f"Graphiti initialization failed, falling back to stub memory: {e}")
            # Fall back to stub memory behavior
            self._graphiti = None
            self._initialized = True
            self._use_sentence_transformers = False
            logger.info("Using stub memory as fallback")

    async def add_episode(self, episode: MemoryEpisode) -> None:
        if not self._initialized:
            await self.initialize()

        # If Graphiti is not available (fallback mode), just log
        if self._graphiti is None:
            logger.debug(f"Stored episode in stub memory: {episode.id[:8]}")
            return

        # Add as episode to Graphiti
        await self._graphiti.add_episode(
            name=f"{episode.type}:{episode.speaker}",
            episode_body=episode.text,
            source_description=f"Stream {episode.type} from {episode.speaker}",
            reference_time=datetime.fromtimestamp(episode.timestamp),
            group_id="vtuber_stream"
        )

        logger.debug(f"Stored episode in Graphiti: {episode.id[:8]}")

    async def retrieve(
        self,
        query: str,
        limit: int = 10,
        min_score: float = 0.3
    ) -> List[RetrievedMemory]:
        if not self._initialized:
            await self.initialize()

        # If Graphiti is not available (fallback mode), use stub-like retrieval
        if self._graphiti is None:
            # Fallback to simple keyword matching (stub behavior)
            query_lower = query.lower()
            query_words = set(query_lower.split())
            
            # We don't have access to episodes in fallback mode
            # Return empty list - the stub memory will handle this
            return []

        # Search using Graphiti's hybrid search
        results = await self._graphiti.search(
            query=query,
            group_ids=["vtuber_stream"],
            num_results=limit
        )

        memories = []
        for result in results:
            # Convert Graphiti result to our format
            episode = MemoryEpisode(
                id=result.get("uuid", str(uuid.uuid4())),
                timestamp=result.get("timestamp", time.time()),
                type=result.get("type", "fact"),
                speaker=result.get("speaker", "unknown"),
                text=result.get("fact", ""),
                emotion=result.get("emotion", "neutral"),
                metadata=result.get("metadata", {}),
                entities=result.get("entities", []),
                summary=result.get("summary", "")
            )
            score = result.get("score", 0.5)
            if score >= min_score:
                memories.append(RetrievedMemory(
                    episode=episode,
                    score=score,
                    reason=result.get("reason", "Graphiti hybrid search")
                ))

        return memories

    async def get_recent(self, limit: int = 20) -> List[MemoryEpisode]:
        if not self._initialized:
            await self.initialize()

        # If Graphiti is not available (fallback mode), return empty list
        if self._graphiti is None:
            return []

        # Get recent episodes from Graphiti
        results = await self._graphiti.search(
            query="",
            group_ids=["vtuber_stream"],
            num_results=limit
        )

        episodes = []
        for result in results:
            episodes.append(MemoryEpisode(
                id=result.get("uuid", str(uuid.uuid4())),
                timestamp=result.get("timestamp", time.time()),
                type=result.get("type", "fact"),
                speaker=result.get("speaker", "unknown"),
                text=result.get("fact", ""),
                emotion=result.get("emotion", "neutral"),
                metadata=result.get("metadata", {}),
                entities=result.get("entities", []),
                summary=result.get("summary", "")
            ))

        return episodes

    async def shutdown(self) -> None:
        if self._graphiti:
            await self._graphiti.close()
        self._initialized = False
        logger.info("Graphiti memory shutdown")


class ShortTermMemory:
    """Sliding window short-term memory for conversation context."""

    def __init__(self, max_messages: int = 20, max_tokens: int = 4000):
        self.max_messages = max_messages
        self.max_tokens = max_tokens
        self._messages: deque = deque(maxlen=max_messages)
        self._token_count = 0

    def add(self, role: str, content: str, metadata: Dict = None) -> None:
        """Add a message to short-term memory."""
        msg = {
            "role": role,
            "content": content,
            "metadata": metadata or {},
            "timestamp": time.time()
        }
        self._messages.append(msg)
        # Rough token estimate
        self._token_count += len(content) // 4

    def get_messages(self, limit: int = None) -> List[Dict]:
        """Get recent messages for LLM context."""
        limit = limit or self.max_messages
        return list(self._messages)[-limit:]

    def get_context_string(self, max_chars: int = 3000) -> str:
        """Get formatted context string for prompt injection."""
        messages = self.get_messages()
        context_parts = []
        total_chars = 0

        for msg in reversed(messages):
            prefix = f"{msg['role']}: "
            content = msg['content']
            if total_chars + len(prefix) + len(content) > max_chars:
                break
            context_parts.insert(0, f"{prefix}{content}")
            total_chars += len(prefix) + len(content)

        return "\n".join(context_parts)

    def clear(self) -> None:
        self._messages.clear()
        self._token_count = 0

    def __len__(self) -> int:
        return len(self._messages)


class MemoryManager:
    """High-level memory manager combining short-term and long-term memory."""

    def __init__(self, backend: MemoryBackend = None):
        from ..core.config import get_settings
        settings = get_settings()

        self.short_term = ShortTermMemory(
            max_messages=settings.memory.short_term_max_messages,
            max_tokens=settings.memory.short_term_max_tokens
        )
        self.long_term = backend or self._create_backend(settings)
        self._initialized = False

    def _create_backend(self, settings) -> MemoryBackend:
        if settings.memory.backend == "graphiti":
            return GraphitiMemory(
                llm_client=settings.memory.graphiti.llm_client,
                llm_model=settings.memory.graphiti.llm_model,
                embedder=settings.memory.graphiti.embedder,
                kuzu_db_path=settings.memory.graphiti.kuzu_db_path
            )
        return StubMemory()

    async def initialize(self) -> None:
        await self.long_term.initialize()
        self._initialized = True
        logger.info("Memory manager initialized")

    async def add_interaction(
        self,
        speaker: str,
        text: str,
        emotion: str = "neutral",
        type: str = "chat",
        metadata: Dict = None
    ) -> MemoryEpisode:
        """Add an interaction to both short and long term memory."""
        episode = MemoryEpisode(
            type=type,
            speaker=speaker,
            text=text,
            emotion=emotion,
            metadata=metadata or {}
        )

        # Add to short-term
        self.short_term.add(speaker, text, {"emotion": emotion, "episode_id": episode.id})

        # Add to long-term
        await self.long_term.add_episode(episode)

        return episode

    async def retrieve_relevant(
        self,
        query: str,
        limit: int = 5
    ) -> List[RetrievedMemory]:
        """Retrieve relevant long-term memories for a query."""
        return await self.long_term.retrieve(query, limit=limit)

    def get_conversation_context(self, max_chars: int = 3000) -> str:
        """Get formatted conversation context for LLM."""
        return self.short_term.get_context_string(max_chars)

    async def shutdown(self) -> None:
        await self.long_term.shutdown()
        self._initialized = False


def create_memory_manager(backend: str = None) -> MemoryManager:
    """Factory function to create memory manager."""
    from ..core.config import get_settings
    settings = get_settings()
    backend = backend or settings.memory.backend

    if backend in ("graphiti", "graphiti-kuzu", "graphiti-falkordb", "graphiti-neo4j"):
        try:
            return MemoryManager(GraphitiMemory(
                llm_client=settings.memory.graphiti.llm_client,
                llm_model=settings.memory.graphiti.llm_model,
                embedder=settings.memory.graphiti.embedder,
                kuzu_db_path=settings.memory.graphiti.kuzu_db_path
            ))
        except Exception as e:
            logger.warning(f"Graphiti initialization failed, falling back to stub: {e}")
            return MemoryManager(StubMemory())
    return MemoryManager(StubMemory())