"""
Interrupt-aware audio playback for Audio/models pipeline.
Reads AudioChunk items from queue and plays to speaker,
stopping immediately when the user interrupts.
"""
import asyncio
import logging

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)


class AudioPlayer:
    def __init__(self, cfg: dict):
        tts_cfg = cfg.get("tts", {}) if isinstance(cfg.get("tts"), dict) else {}
        self.sample_rate = int(tts_cfg.get("output_sample_rate") or cfg["audio"]["sample_rate"])
        self.device = cfg["audio"].get("output_device", None)

    async def play(self, queue: asyncio.Queue, coordinator):
        loop = asyncio.get_event_loop()

        # Resolve output device — fall back to system default if configured device
        # has no output channels (e.g. device 0 is mic-only on this machine).
        device = self.device
        try:
            dev_info = sd.query_devices(device, "output")
            out_channels = int(dev_info["max_output_channels"])
            if out_channels == 0:
                raise ValueError("no output channels")
            out_channels = min(2, out_channels)
        except Exception:
            device = None  # sounddevice default output
            try:
                dev_info = sd.query_devices(device, "output")
                out_channels = min(2, int(dev_info["max_output_channels"]))
            except Exception:
                out_channels = 1
        logger.info("AudioPlayer using device=%s (%d ch)", device, out_channels)

        with sd.OutputStream(
            device=device,
            samplerate=self.sample_rate,
            channels=out_channels,
            dtype="int16",
        ) as stream:
            try:
                while True:
                    try:
                        chunk = await asyncio.wait_for(queue.get(), timeout=0.5)
                    except asyncio.TimeoutError:
                        continue

                    # Drop stale audio from old turns
                    if not coordinator.is_current_turn(chunk.turn_id):
                        continue

                    await coordinator.on_bot_speaking()

                    # If interrupted, drain stale chunks immediately
                    if coordinator.interrupt_event.is_set():
                        logger.info("Interrupt detected, draining stale audio queue")
                        self._drain_stale(queue, coordinator)
                        continue

                    audio = np.frombuffer(chunk.pcm, dtype=np.int16)
                    if out_channels == 2 and audio.ndim == 1:
                        audio = np.column_stack([audio, audio])

                    # 分片播放，每片约 20ms，播完后检查打断信号
                    sub_chunk_size = self.sample_rate // 50  # 20ms
                    interrupted = False
                    for i in range(0, len(audio), sub_chunk_size):
                        if coordinator.interrupt_event.is_set() or not coordinator.is_current_turn(chunk.turn_id):
                            logger.info("Interrupt mid-chunk at offset %d, stopping playback", i)
                            self._drain_stale(queue, coordinator)
                            interrupted = True
                            break
                        sub = audio[i:i + sub_chunk_size]
                        await loop.run_in_executor(None, stream.write, sub)
                    if interrupted:
                        continue
                    
                    if queue.empty():
                        await asyncio.sleep(1.2)
                        if queue.empty():
                            # 写入 300ms 静音，确保 sounddevice 缓冲区里的音频播完
                            silence_frames = self.sample_rate * 300 // 1000  # 300ms
                            silence = np.zeros((silence_frames, out_channels), dtype=np.int16) if out_channels == 2 else np.zeros(silence_frames, dtype=np.int16)
                            await loop.run_in_executor(None, stream.write, silence)
                            await coordinator.on_bot_done()
            except asyncio.CancelledError:
                pass

    def _drain_stale(self, queue: asyncio.Queue, coordinator):
        """Synchronously drain queue items that belong to old turns."""
        items_to_keep = []
        while not queue.empty():
            try:
                item = queue.get_nowait()
                if coordinator.is_current_turn(item.turn_id):
                    items_to_keep.append(item)
            except Exception:
                break
        for item in items_to_keep:
            try:
                queue.put_nowait(item)
            except asyncio.QueueFull:
                pass
