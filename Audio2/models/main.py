"""
Voice Bot 2 — entry point.

Stack:
  - Qwen2.5-Omni-7B  : end-to-end audio → text + intent + slots
  - RAGOnlyLLM        : DeepSeek streaming Q&A for 咨询/其他 intents
  - CosyVoice TTS     : neural TTS
  - Silero VAD        : speech activity detection

Usage:
  cd /path/to/voice_bot2
  python main.py [config.yaml]
"""
import asyncio
import logging
import sys
from pathlib import Path

import yaml

# Allow importing shared modules from the sibling voice_bot project
_PARENT = Path(__file__).resolve().parent.parent / "voice_bot"
if str(_PARENT) not in sys.path:
    sys.path.insert(0, str(_PARENT))

from Audio2.models.asr_intent import QwenOmniASRIntent
from Audio2.models.vocust_ws import VocustWS
from Audio2.models.pipeline import QwenOmniPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


async def main():
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = load_config(cfg_path)

    logger.info("Initializing voice bot 2 (Qwen-Omni)...")

    # ── Session context ────────────────────────────────────────────────────────
    session = None

    # ── Core components ────────────────────────────────────────────────────────
    omni   = QwenOmniASRIntent(cfg)
    vocust = VocustWS(cfg)

    from Audio.models.tts_factory import create_tts
    tts = create_tts(cfg)

    # ── Pipeline ───────────────────────────────────────────────────────────────
    pipeline = QwenOmniPipeline(
        cfg=cfg,
        omni=omni,
        vocust=vocust,
        tts=tts,
        session=session,
    )

    logger.info("Voice bot 2 ready. Speak to begin.")
    try:
        await pipeline.start()
    except KeyboardInterrupt:
        logger.info("Shutting down...")
        await pipeline.stop()


if __name__ == "__main__":
    asyncio.run(main())
