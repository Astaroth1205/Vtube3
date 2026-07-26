# AI-VTuber Core

> **Autonomous AI VTuber Backend** — Neuro-sama style streaming agent with long-term memory, proactive behavior, and real-time voice pipeline.

## 🎯 Project Status: Phase 2 Complete

| Phase | Status | Description |
|-------|--------|-------------|
| **1** | ✅ **Done** | Text E2E prototype: LLM → TTS pipeline with stubs |
| **2** | ✅ **Done** | **Graphiti + KuzuDB** long-term memory (temporal knowledge graph) |
| 3 | 🔄 Next | Real chat integration (Twitch/YouTube) + Priority queue |
| 4 | ⏳ Planned | **Chatterbox Turbo TTS** integration (voice cloning, streaming) |
| 5 | ⏳ Planned | Proactive monologues + autonomy logic |
| 6 | ⏳ Planned | WebSocket event bus for VTube Studio |

---

## 🏗 Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────┐     ┌──────────┐     ┌────────────┐
│   Input     │────▶│  Attention   │────▶│  Brain  │────▶│   TTS    │────▶│  Output    │
│  (Chat)     │     │  (Priority)  │     │ (LLM)   │     │(Chatterbox)│    │(Audio/WS)  │
└─────────────┘     └──────────────┘     └────┬────┘     └──────────┘     └────────────┘
                                               │
                    ┌──────────────────────────┼──────────────────────────┐
                    ▼                          ▼                          ▼
             ┌─────────────┐            ┌─────────────┐            ┌─────────────┐
             │ Short-term  │            │  Long-term  │            │  Emotion    │
             │  Memory     │            │  (Graphiti) │            │  Tags       │
             │ (Sliding    │            │  + KuzuDB   │            │  [emotion:  │
             │  Window)    │            │             │            │   joy]      │
             └─────────────┘            └─────────────┘            └─────────────┘
```

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+**
- **RTX 4080 Super 16GB** (or any GPU with 12GB+ VRAM for local models)
- **Ollama** installed and running (`ollama serve`)

### Installation

```bash
# Clone / navigate to project
cd ai-vtuber-core

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Pull LLM models (Qwen2.5 14B Q4 - fits in 16GB VRAM)
ollama pull qwen2.5:14b-instruct-q4_k_m
ollama pull bge-m3  # For Graphiti embeddings

# Run Phase 2 prototype (with Graphiti memory)
python main.py
```

### Test the Pipeline

```bash
# Run automated tests
python scripts/test_phase1.py
```

---

## 💬 Usage

### Interactive Chat (Phase 2)

```bash
python main.py
```

Type messages in terminal. The VTuber responds with:
- **Personality-driven responses** (system prompt in `config/settings.yaml`)
- **Emotion tags** → `[emotion: радость]`, `[emotion: сарказм]`, etc.
- **Simulated TTS streaming** → chunked audio events
- **Long-term memory** → recalls facts from previous sessions via Graphiti

### Commands

| Command | Description |
|---------|-------------|
| `/quit` | Exit |
| `/mem` | Show memory stats |
| `/state` | Show internal state |
| `/help` | Show commands |

---

## ⚙ Configuration

All settings in `config/settings.yaml`:

```yaml
# Hardware profile
hardware:
  gpu: "RTX 4080 Super"
  vram_gb: 16

# LLM (Ollama local)
llm:
  backend: "ollama"
  model: "qwen2.5:14b-instruct-q4_k_m"
  base_url: "http://localhost:11434"
  temperature: 0.8
  system_prompt: |
    Ты — Нейро-стример, живой, проактивный, с характером.
    Ответы короткие (1-3 предложения).
    В конце добавляй [emotion: радость/грусть/злость/удивление/спокойствие/смех/сарказм]

# TTS (Phase 2: stub, Phase 4: Chatterbox Turbo)
tts:
  backend: "chatterbox-turbo"
  model: "chatterbox-turbo"
  voice_reference: "config/voice_ref.wav"  # Your 5-10 sec reference audio
  exaggeration: 0.7

# Memory (Phase 2: Graphiti + KuzuDB)
memory:
  backend: "graphiti"

# Chat input
chat:
  platform: "terminal"  # twitch, youtube, discord later

# Autonomy (Phase 5+)
autonomy:
  enabled: true
  idle_timeout_seconds: 30
  monologue_chance: 0.3
```

---

## 📁 Project Structure

```
ai-vtuber-core/
├── main.py                    # Entry point
├── config/
│   ├── settings.yaml          # Main configuration
│   └── voice_ref.wav          # Placeholder for voice reference
├── scripts/
│   └── test_phase1.py         # Automated pipeline tests
├── src/
│   ├── core/
│   │   ├── brain.py           # Main orchestrator (VTuberBrain)
│   │   ├── config.py          # Pydantic settings loader
│   │   ├── events.py          # Event bus (EventType, EventBus)
│   │   └── orchestrator.py    # Alternative orchestrator
│   ├── llm/
│   │   └── llm.py             # LLM backends (Stub, Ollama, OpenAI-compat)
│   ├── tts/
│   │   └── tts.py             # TTS backends (Stub, Chatterbox, Turbo)
│   ├── memory/
│   │   └── memory.py          # Memory (Stub, Graphiti+Kuzu, ShortTerm)
│   ├── input/
│   │   ├── chat.py            # Chat sources + PriorityQueue
│   │   └── input_manager.py   # Input coordination
│   └── output/
│       └── output.py          # Output backends (Stdout, WebSocket, Audio)
└── requirements.txt
```

---

## 🔧 Tech Stack Decisions

| Component | Choice | Rationale |
|-----------|--------|-----------|
| **LLM** | Ollama (Qwen2.5 14B Q4) | Local, free, Russian support, fits 16GB VRAM |
| **TTS** | Chatterbox Turbo (MIT) | Streaming, paralinguistic tags, voice cloning, ~75ms latency |
| **Memory** | Graphiti + KuzuDB | Temporal KG, embedded (no server), Apache 2.0 |
| **Chat** | Twitch IRC / YouTube API | Official APIs, Phase 3+ |
| **Event Bus** | Custom async + WebSocket | Decoupled, VTube Studio ready |
| **Audio** | sounddevice | Low-latency playback |

### Why Not...?

| Alternative | Reason |
|-------------|--------|
| **Neo4j** | Heavy, needs Docker, overkill for local |
| **Zep Cloud** | Community Edition deprecated, paid only |
| **LangChain/LlamaIndex** | Too heavy, not built for streaming autonomy |
| **OpenAI API** | Not free, latency, privacy |
| **Coqui TTS / XTTS** | Slower, no streaming, Russian quality lower |

---

## 🧪 Testing

```bash
# Full pipeline test
python scripts/test_phase1.py

# Individual component tests
python -c "from src.llm.llm import create_llm_backend; import asyncio; llm=create_llm_backend('stub'); asyncio.run(llm.initialize()); print('LLM OK')"
python -c "from src.tts.tts import create_tts_backend; import asyncio; tts=create_tts_backend('stub'); asyncio.run(tts.initialize()); print('TTS OK')"
```

---

## 🗺 Roadmap

### Phase 2: Long-Term Memory (Graphiti + KuzuDB) ✅
- [x] Install Graphiti + KuzuDB
- [x] Implement episode storage after each interaction
- [x] Hybrid retrieval (semantic + graph traversal)
- [x] Memory decay & consolidation

### Phase 3: Real Chat Integration
- [ ] Twitch IRC + EventSub
- [ ] YouTube Live Chat API
- [ ] Rate limiting & spam filtering
- [ ] Priority queue tuning

### Phase 4: Chatterbox Turbo TTS
- [ ] Install `chatterbox-tts` with CUDA
- [ ] Voice cloning from reference audio
- [ ] Streaming sentence-by-sentence
- [ ] Emotion exaggeration parameter mapping

### Phase 5: Autonomy & Proactivity
- [ ] Idle detection → monologue trigger
- [ ] Topic tracking & context awareness
- [ ] Viewer recognition & personalization
- [ ] Scheduled events (raid reactions, etc.)

### Phase 6: VTube Studio Bridge
- [ ] WebSocket server on `:8765`
- [ ] Events: `speech_start`, `speech_chunk`, `emotion_change`
- [ ] Lip-sync timing data
- [ ] Live2D parameter mapping

---

## 📝 License

MIT License — Free for personal and commercial use.

---

## 🙏 Credits

- **Chatterbox** by Resemble AI (MIT)
- **Graphiti** by Zep (Apache 2.0)
- **KuzuDB** (MIT)
- **Ollama** (MIT)
- **Qwen2.5** by Alibaba Cloud (Apache 2.0)

---

**Built for the AI VTuber community** — inspired by Neuro-sama (vedal987) and Нейроны (FURRYDEV2007).

```bash
# Phase 1: Text-only prototype (no GPU needed)
python main.py

# You'll see:
# 🎤 [SPEECH START] радость: Привет! Как дела?...
#   └─ Chunk: 'Привет! Как дела?' (0-1200ms)
# 🔇 [SPEECH END] Duration: 1200ms
#
# Type messages in terminal to chat!
```

## ⚙️ Configuration Reference

| Section | Key | Description |
|---------|-----|-------------|
| `hardware` | `gpu`, `vram_gb` | Your GPU specs (auto-detected) |
| `llm` | `backend` | `stub` \| `ollama` \| `openai-compatible` |
| `llm` | `model` | Model name (e.g., `qwen2.5:7b-instruct-q4_k_m`) |
| `llm` | `temperature` | Creativity (0.7-0.9 recommended) |
| `tts` | `backend` | `stub` \| `chatterbox` \| `chatterbox-turbo` |
| `tts` | `exaggeration` | Emotion intensity 0.0-1.0 |
| `tts` | `voice_reference` | Path to 5-10s reference WAV |
| `memory` | `backend` | `stub` \| `graphiti` |
| `chat` | `platform` | `terminal` \| `twitch` \| `youtube` |
| `autonomy` | `enabled` | Enable proactive monologues |
| `autonomy` | `idle_timeout_seconds` | Silence before monologue |

## 🧠 Phase Roadmap

| Phase | Status | Description |
|-------|--------|-------------|
| **1** | ✅ **Current** | Text E2E prototype: Terminal chat → Stub LLM → Stub TTS → Stdout events |
| **2** | 🔄 Next | Real LLM (Ollama) + Real TTS (Chatterbox Turbo) |
| **3** | ⏳ | Graphiti + KuzuDB long-term memory |
| **4** | ⏳ | Twitch/YouTube chat integration + Priority queue |
| **5** | ⏳ | Proactive monologues + Autonomy logic |
| **6** | ⏳ | WebSocket event bus for VTube Studio |

## 🎮 Testing "Liveness" (Phase 1)

Run the prototype and test these scenarios:

```bash
# 1. Basic conversation
> Привет, как дела?
# Should respond with emotion tag

# 2. Question vs statement
> Как тебя зовут?
> Погода хорошая сегодня
# Questions should get higher priority

# 3. Idle monologue (wait 30s without messages)
# Should trigger autonomous comment

# 4. Memory test (Phase 3+)
> Меня зовут Алексей
# ... 20 min later ...
> Как меня зовут?
# Should recall name naturally
```

## 🔧 Hardware Requirements (Verified)

| Component | Minimum | Recommended | Your RTX 4080 Super |
|-----------|---------|-------------|---------------------|
| **GPU VRAM** | 8 GB | 12-16 GB | ✅ 16 GB |
| **RAM** | 16 GB | 32 GB | ✅ |
| **Storage** | 20 GB SSD | 50 GB NVMe | ✅ |
| **OS** | Windows 10+ / Linux | Windows 11 / Ubuntu 22.04 | ✅ |

### Model Sizing for 16GB VRAM

| Model | Quantization | VRAM | Quality |
|-------|--------------|------|---------|
| Qwen2.5-7B | Q4_K_M | ~5 GB | ⭐⭐⭐⭐ |
| Qwen2.5-14B | Q4_K_M | ~9 GB | ⭐⭐⭐⭐⭐ |
| Llama-3.1-8B | Q4_K_M | ~5.5 GB | ⭐⭐⭐⭐ |
| Gemma-2-9B | Q4_K_M | ~6 GB | ⭐⭐⭐⭐ |

**Recommendation**: `qwen2.5:14b-instruct-q4_k_m` (best Russian + English, fits in 16GB with headroom for TTS)

## 🎤 Voice Reference

Place a **5-10 second WAV file** at `config/voice_ref.wav`:
- Clear speech, minimal background noise
- Single speaker
- 24kHz or 48kHz sample rate
- Example: `ffmpeg -i input.mp3 -ar 24000 -ac 1 config/voice_ref.wav`

## 📡 Event Bus (for VTube Studio Integration)

The output layer emits JSON events via WebSocket (`ws://localhost:8765/vtuber/events`):

```json
// Speech start
{"type": "speech_start", "data": {"text": "Привет!", "emotion": "радость", "estimated_duration_ms": 1200}}

// Speech chunk (with lip-sync timing)
{"type": "speech_chunk", "data": {"text_segment": "Привет", "start_ms": 0, "end_ms": 400, "is_final": false}}

// Speech end
{"type": "speech_end", "data": {"full_text": "Привет!", "total_duration_ms": 1200, "emotion": "радость"}}

// Emotion change
{"type": "emotion_change", "data": {"emotion": "удивление", "intensity": 0.8, "trigger": "user_question"}}

// Idle monologue
{"type": "idle_monologue", "data": {"text": "Тишина...", "emotion": "спокойствие", "trigger": "chat_silence"}}
```

## 🛠 Development

```bash
# Format code
black src/ main.py

# Lint
ruff check src/

# Run tests
pytest tests/ -v
```

## 📄 License

MIT License — Free for personal and commercial use.

## 🙏 Credits

- **Chatterbox TTS** by Resemble AI (MIT)
- **Graphiti** by Zep (Apache 2.0)
- **KuzuDB** (MIT)
- **Ollama** (MIT)
- Inspired by **Neuro-sama** (vedal987) and **Нейрона** (FURRYDEV2007)

---

**Built with ❤️ for the VTuber AI community**