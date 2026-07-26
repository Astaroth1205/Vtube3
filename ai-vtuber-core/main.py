#!/usr/bin/env python3
"""
AI-VTuber Core - Main Entry Point
Phase 1: Text E2E Prototype with LLM -> TTS pipeline
"""
import asyncio
import logging
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from src.core.brain import VTuberBrain


def setup_logging():
    """Configure logging."""
    # Ensure logs directory exists
    Path("logs").mkdir(exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler("logs/vtuber.log", encoding="utf-8")
        ]
    )

    # Reduce noise from libraries
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("aiohttp").setLevel(logging.WARNING)


async def main():
    """Main entry point."""
    setup_logging()

    print("""
╔══════════════════════════════════════════════════════════════╗
║                    AI-VTUBER CORE v0.1                       ║
║              Phase 1: Text E2E Prototype                     ║
╚══════════════════════════════════════════════════════════════╝

Commands:
  - Type messages to chat with the VTuber
  - Ctrl+C to exit
  - Empty input to skip

The VTuber will respond with personality, emotions, and (simulated) TTS.
""")

    brain = VTuberBrain()

    try:
        await brain.initialize()
        print("\n✅ Brain initialized. Start chatting!\n")
        await brain.run()
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...")
    except Exception as e:
        logging.error(f"Fatal error: {e}", exc_info=True)
        sys.exit(1)
    finally:
        await brain.shutdown()


if __name__ == "__main__":
    asyncio.run(main())