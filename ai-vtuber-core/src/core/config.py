"""Configuration loader for AI-VTuber Core."""
from pathlib import Path
from typing import Optional
import yaml
from pydantic import BaseModel, Field


class HardwareConfig(BaseModel):
    gpu: str = "RTX 4080 Super"
    vram_gb: int = 16
    os: str = "Windows"
    cuda_version: str = "12.4"


class LLMConfig(BaseModel):
    backend: str = "ollama"  # ollama, lmstudio, openai-compatible, stub
    model: str = "qwen2.5:14b-instruct-q4_k_m"
    base_url: str = "http://localhost:11434"
    api_key: str = ""
    temperature: float = 0.8
    top_p: float = 0.9
    max_tokens: int = 512
    stream: bool = True
    system_prompt: str = ""
    context_window: int = 8192


class TTSConfig(BaseModel):
    backend: str = "chatterbox-turbo"  # chatterbox, chatterbox-turbo, stub
    model: str = "chatterbox-turbo"
    device: str = "cuda"
    voice_reference: str = "config/voice_ref.wav"
    exaggeration: float = 0.7
    cfg_weight: float = 0.5
    temperature: float = 0.8
    stream_chunk_size: int = 50
    sample_rate: int = 24000


class GraphitiConfig(BaseModel):
    llm_client: str = "ollama"
    llm_model: str = "qwen2.5:14b-instruct-q4_k_m"
    embedder: str = "bge-m3"
    kuzu_db_path: str = "data/kuzu_db"
    falkordb_host: str = "localhost"
    falkordb_port: int = 6379
    falkordb_graph: str = "vtuber_memory"


class MemoryConfig(BaseModel):
    backend: str = "graphiti"  # stub, graphiti
    graphiti: GraphitiConfig = Field(default_factory=GraphitiConfig)
    short_term_max_messages: int = 20
    short_term_max_tokens: int = 4000
    episode_window: int = 50
    retrieval_limit: int = 10


class InputConfig(BaseModel):
    backend: str = "terminal"  # terminal, twitch, youtube, discord
    twitch_channel: str = ""
    twitch_oauth: str = ""
    twitch_client_id: str = ""
    youtube_channel_id: str = ""
    youtube_api_key: str = ""
    rate_limit_max_per_minute: int = 10
    rate_limit_cooldown_seconds: int = 5
    priority_mention_bonus: float = 2.0
    priority_question_bonus: float = 1.5
    priority_spam_penalty: float = -0.5
    priority_min_score: float = 0.3
    min_message_length: int = 2
    max_message_length: int = 500


class OutputConfig(BaseModel):
    backend: str = "audio"  # audio, stdout, websocket
    ws_host: str = "0.0.0.0"
    ws_port: int = 8765
    ws_path: str = "/vtuber/events"
    audio_device_index: Optional[int] = None
    audio_volume: float = 1.0


class AutonomyConfig(BaseModel):
    enabled: bool = True
    idle_timeout_seconds: float = 30.0
    monologue_chance: float = 0.3
    novelty_decay: float = 0.95


class LoggingConfig(BaseModel):
    level: str = "INFO"
    format: str = "json"
    file: str = "logs/vtuber.log"


class Settings(BaseModel):
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    tts: TTSConfig = Field(default_factory=TTSConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    input: InputConfig = Field(default_factory=InputConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    autonomy: AutonomyConfig = Field(default_factory=AutonomyConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


_settings: Optional[Settings] = None


def load_settings(config_path: Optional[str] = None) -> Settings:
    """Load settings from YAML config file."""
    global _settings
    if _settings is not None:
        return _settings

    if config_path is None:
        # Default to config/settings.yaml relative to project root
        config_path = Path(__file__).parent.parent.parent / "config" / "settings.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    _settings = Settings(**data)
    return _settings


def get_settings() -> Settings:
    """Get cached settings instance."""
    if _settings is None:
        return load_settings()
    return _settings