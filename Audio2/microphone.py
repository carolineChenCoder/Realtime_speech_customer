"""
Microphone capture for Audio/models pipeline.
Reads raw PCM from the default input device and pushes to a queue.
"""
import asyncio
import logging

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


class Microphone:
    def __init__(self, cfg: dict):
        self.sample_rate = cfg["audio"]["sample_rate"]
        self.channels = cfg["audio"].get("channels", 1)
        self.chunk_ms = cfg["audio"]["chunk_ms"]
        self.device = cfg["audio"].get("input_device", None)
        self.chunk_frames = int(self.sample_rate * self.chunk_ms / 1000)

    async def capture(self, queue: asyncio.Queue):
        loop = asyncio.get_event_loop()
        logger.info("Microphone capture started (device=%s)", self.device)

        def callback(indata, frames, time, status):
            if status:
                logger.warning("Mic status: %s", status)
            pcm = indata[:, 0].astype(np.int16).tobytes()
            try:
                queue.put_nowait(pcm)
            except asyncio.QueueFull:
                pass  # drop frame if pipeline is lagging

        with sd.InputStream(
            device=self.device,
            samplerate=self.sample_rate,
            channels=1,
            dtype="int16",
            blocksize=self.chunk_frames,
            callback=callback,
        ):
            try:
                while True:
                    await asyncio.sleep(1)
            except asyncio.CancelledError:
                pass
