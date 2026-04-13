"""
QwenOmniPipeline: mic → VAD → Qwen2.5-Omni (ASR+Intent) → slot/dict → LLM(RAG) → TTS → player

Stages:
  1. Microphone  : raw PCM → vad_queue
  2. VAD         : speech detection → buffered PCM segments → omni_queue
  3. QwenOmni    : PCM → {text, intent, slots} → action_queue
  4. Action      : slot filling + dictionary validation → tts_queue (text sentences)
  5. TTS         : text → PCM chunks → audio_queue
  6. AudioPlayer : PCM chunks → speakers
"""
import asyncio
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from collections import deque
from typing import AsyncIterator, List, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)
_ECHO_PROMPT_HINTS = (
    "请问有什么可以帮您",
    "还有什么可以帮您",
    "请问还需要其他帮助吗",
    "请问还需要我继续帮您",
    "好的我来帮您确认一下",
)
_SHORT_FILLER_TOKENS = {
    "嗯",
    "恩",
    "啊",
    "哦",
    "诶",
    "唉",
    "哎",
    "en",
    "em",
    "uh",
    "hmm",
    "mm",
    "你好",
    "hello"
}

# ── Shared queue sentinel ──────────────────────────────────────────────────────
SENTINEL = None


# ── Simple coordinator (state machine + turn_id) ──────────────────────────────

from enum import Enum, auto


class BotState(Enum):
    IDLE = auto()
    LISTENING = auto()
    PROCESSING = auto()
    SPEAKING = auto()


class ConversationManager:
    def __init__(self):
        self.state = BotState.IDLE
        self.turn_id: int = 0
        self.interrupt_event = asyncio.Event()
        self.active_llm_task: Optional[asyncio.Task] = None
        self._lock = asyncio.Lock()

    async def commit_speech_turn(self) -> int:
        """
        Called by the Omni stage AFTER ASR has confirmed a real, non-empty
        user utterance. Bumps turn_id and interrupts the bot's current reply.

        If VAD already called _do_interrupt() (early barge-in), state will
        already be PROCESSING — in that case we skip the extra bump so
        turn_id is not incremented twice.
        """
        async with self._lock:
            if self.state == BotState.SPEAKING:
                await self._do_interrupt()
            elif self.state != BotState.PROCESSING:
                # Only bump turn_id when IDLE or LISTENING.
                # If already PROCESSING, VAD already interrupted — reuse turn_id.
                self.turn_id += 1
                self.state = BotState.PROCESSING
                logger.info(f"Speech committed → turn_id={self.turn_id}")
            return self.turn_id

    async def on_bot_speaking(self):
        async with self._lock:
            self.state = BotState.SPEAKING
            self.interrupt_event.clear()

    async def on_bot_done(self):
        async with self._lock:
            self.state = BotState.IDLE

    async def _do_interrupt(self):
        self.turn_id += 1
        self.interrupt_event.set()
        if self.active_llm_task and not self.active_llm_task.done():
            self.active_llm_task.cancel()
        self.state = BotState.PROCESSING
        logger.info(f"Interrupted → new turn_id={self.turn_id}")

    def is_current_turn(self, turn_id: int) -> bool:
        return turn_id == self.turn_id


# ── Dataclasses ────────────────────────────────────────────────────────────────

@dataclass
class OmniResult:
    """Output of QwenOmniASRIntent for one utterance."""
    turn_id: int
    text: str
    intent: str
    audio_seconds: float = 0.0


@dataclass
class TTSSentence:
    turn_id: int
    text: str
    pause_ms: int = 0  # if > 0, sleep this many ms instead of calling TTS


@dataclass
class TurnLatency:
    turn_id: int
    vad_end_ts: float | None = None
    asr_done_ts: float | None = None
    first_sentence_ts: float | None = None
    first_tts_chunk_ts: float | None = None
    first_audio_enqueue_ts: float | None = None
    done_ts: float | None = None


# ── Silero VAD (inline, no parent-package import) ────────────────────────────

SILERO_LOCAL = str(Path(__file__).parent.parent / "voice_bot" / "models" / "silero-vad" / "hub")


class SileroVAD:
    def __init__(self, cfg: dict):
        self.threshold = cfg["vad"]["threshold"]
        self.min_silence_ms = cfg["vad"]["min_silence_ms"]
        self._cooldown_ms = cfg["vad"].get("post_speech_cooldown_ms", 600)
        self.sample_rate = cfg["audio"]["sample_rate"]
        self.chunk_ms = cfg["audio"]["chunk_ms"]
        # Barge-in: stricter thresholds + warmup period + adaptive echo tracking
        self._barge_in_enabled = cfg["vad"].get("barge_in_enabled", True)
        self._barge_in_threshold = cfg["vad"].get("barge_in_threshold", 0.85)
        self._barge_in_ms = cfg["vad"].get("barge_in_min_ms", 800)
        self._barge_in_energy = cfg["vad"].get("barge_in_min_energy", 3000)
        self._barge_in_warmup_ms = cfg["vad"].get("barge_in_warmup_ms", 500)
        self._echo_multiplier = cfg["vad"].get("barge_in_echo_multiplier", 3.5)
        self._model = None
        self._speech_buffer: List[bytes] = []
        self._silent_frames = 0
        self._in_speech = False

    def _load_model(self):
        import os
        local = SILERO_LOCAL
        if os.path.isdir(local):
            model, _ = torch.hub.load(local, "silero_vad", source="local",
                                      force_reload=False, onnx=False)
        else:
            model, _ = torch.hub.load("snakers4/silero-vad", "silero_vad",
                                      force_reload=False, onnx=False)
        model.eval()
        self._model = model
        logger.info("Silero VAD loaded. Listening for speech...")

    def _is_speech(self, pcm: bytes) -> float:
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32767.0
        tensor = torch.from_numpy(audio)
        with torch.no_grad():
            return self._model(tensor, self.sample_rate).item()

    async def process(self, queue: asyncio.Queue,
                      coordinator: ConversationManager) -> AsyncIterator[bytes]:
        """Yield fully buffered speech PCM blobs."""
        if self._model is None:
            await asyncio.get_event_loop().run_in_executor(None, self._load_model)

        min_silence_frames = self.min_silence_ms // self.chunk_ms
        cooldown_frames = max(1, self._cooldown_ms // self.chunk_ms)
        cooldown_count = 0

        # Barge-in: higher threshold + sustained duration + energy check + warmup
        barge_in_frames_needed = max(3, self._barge_in_ms // self.chunk_ms)
        barge_in_speech_count = 0
        # Warmup: skip barge-in detection for first N frames after bot starts speaking
        warmup_frames = max(1, self._barge_in_warmup_ms // self.chunk_ms)
        speaking_frame_count = 0  # how many frames since bot started speaking
        was_bot_speaking = False
        # Track echo energy baseline while bot speaks to adaptively filter
        echo_energy_ema = 0.0  # exponential moving average of energy during bot speech
        echo_seed_energy = 1500.0  # pre-seed EMA so first frames aren't unprotected

        while True:
            pcm: bytes = await queue.get()

            bot_speaking = coordinator.state == BotState.SPEAKING

            # Short cooldown after bot stops (absorb reverb tail)
            if not bot_speaking and cooldown_count > 0:
                cooldown_count -= 1
                continue

            prob = await asyncio.get_event_loop().run_in_executor(
                None, self._is_speech, pcm
            )
            is_speech = prob >= self.threshold

            # ── Bot speaking: barge-in detection with echo rejection ──
            if bot_speaking:
                if not self._barge_in_enabled:
                    continue

                # Track how long the bot has been speaking
                if not was_bot_speaking:
                    # Bot just started speaking — pre-seed echo baseline
                    speaking_frame_count = 0
                    echo_energy_ema = echo_seed_energy
                    barge_in_speech_count = 0
                was_bot_speaking = True
                speaking_frame_count += 1

                # Warmup: unconditionally skip first N frames (EMA stabilization)
                if speaking_frame_count <= warmup_frames:
                    audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
                    rms_energy = np.sqrt(np.mean(audio ** 2))
                    echo_energy_ema = 0.85 * echo_energy_ema + 0.15 * rms_energy
                    continue

                audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
                rms_energy = np.sqrt(np.mean(audio ** 2))
                echo_energy_ema = 0.85 * echo_energy_ema + 0.15 * rms_energy

                is_barge_in = prob >= self._barge_in_threshold
                if is_barge_in:
                    echo_adaptive_floor = max(self._barge_in_energy,
                                              echo_energy_ema * self._echo_multiplier)
                    if rms_energy < echo_adaptive_floor:
                        is_barge_in = False

                if is_barge_in:
                    barge_in_speech_count += 1
                    if barge_in_speech_count >= barge_in_frames_needed:
                        logger.info(
                            "Potential barge-in captured: %d frames, prob=%.3f, energy=%.0f (echo_base=%.0f) — not interrupting until ASR confirms",
                            barge_in_speech_count, prob, rms_energy, echo_energy_ema,
                        )
                        # 立即打断 bot，不等 ASR 确认。
                        # commit_speech_turn() 在 ASR 完成后会检测到 state==PROCESSING
                        # 并跳过二次 bump，所以 turn_id 不会被累加两次。
                        await coordinator._do_interrupt()
                        logger.info(
                            "Barge-in immediate interrupt: prob=%.3f, energy=%.0f",
                            prob, rms_energy,
                        )
                        self._in_speech = True
                        self._speech_buffer.clear()
                        self._speech_buffer.append(pcm)
                        self._silent_frames = 0
                        barge_in_speech_count = 0
                        cooldown_count = 0
                        echo_energy_ema = 0.0
                else:
                    barge_in_speech_count = 0
                continue
            else:
                if was_bot_speaking:
                    # Bot just stopped — start cooldown to absorb reverb tail
                    was_bot_speaking = False
                    speaking_frame_count = 0
                    cooldown_count = cooldown_frames
                    logger.debug("Bot stopped speaking, cooldown %d frames", cooldown_frames)

            # Reset when bot is not speaking
            echo_energy_ema = 0.0

            # Reset barge-in counter when not speaking
            barge_in_speech_count = 0

            # ── Normal VAD (bot is idle / listening / processing) ──
            if is_speech:
                if not self._in_speech:
                    self._in_speech = True
                    # Same deferred-commit policy as barge-in: capture audio
                    # but don't bump turn_id / interrupt yet. Omni stage will
                    # commit only after ASR returns non-empty real text.
                    self._speech_buffer.clear()
                    self._silent_frames = 0
                self._speech_buffer.append(pcm)
                self._silent_frames = 0
            else:
                if self._in_speech:
                    self._silent_frames += 1
                    self._speech_buffer.append(pcm)
                    if self._silent_frames >= min_silence_frames:
                        self._in_speech = False
                        cooldown_count = cooldown_frames
                        blob = b"".join(self._speech_buffer)
                        self._speech_buffer.clear()
                        self._silent_frames = 0
                        yield blob


# ── Pipeline ──────────────────────────────────────────────────────────────────

class QwenOmniPipeline:
    """
    Full voice bot pipeline using Qwen2.5-Omni-7B for ASR+Intent,
    with vocust_ai as the backend for all response generation.

    Parameters
    ----------
    cfg         : parsed config.yaml dict
    omni        : QwenOmniASRIntent instance
    vocust      : VocustWS instance (streaming client for vocust_ai)
    tts         : TTS provider (must have .synthesize(text) -> AsyncIterator[bytes])
    session     : SessionContext
    """

    def __init__(self, cfg, omni, vocust, tts, session, **_kwargs):
        self.cfg = cfg
        self.omni = omni
        self.vocust = vocust
        self.tts = tts
        self.session = session
        self.coordinator = ConversationManager()

        # Queues
        self._q_vad    = asyncio.Queue(maxsize=200)
        self._q_omni   = asyncio.Queue(maxsize=10)
        self._q_action = asyncio.Queue(maxsize=10)   # OmniResult → action_stage
        self._q_tts    = asyncio.Queue(maxsize=cfg.get("pipeline", {}).get("tts_queue_size", 20))
        self._q_audio  = asyncio.Queue(maxsize=cfg.get("pipeline", {}).get("audio_queue_size", 50))

        self._vad = SileroVAD(cfg)
        self._is_first_turn = True
        self._tasks: List[asyncio.Task] = []
        self._latency: dict[int, TurnLatency] = {}
        self._recent_bot_texts: deque[str] = deque(maxlen=8)
        # 新增：记录上一轮用户提交的文本和时间，用于重复检测
        self._last_committed_text: str = ""
        self._last_committed_time: float = 0.0
        # Set once the backend has told us the user wants to end the call;
        # start() waits on this and gracefully shuts the pipeline down after
        # the goodbye reply has drained through TTS/player.
        self._shutdown_event: asyncio.Event = asyncio.Event()

    # ── Public API ─────────────────────────────────────────────────────────────

    async def start(self):
        """Start all pipeline stages. Blocks until cancelled."""
        from Audio.microphone import Microphone
        from Audio.player import AudioPlayer

        mic    = Microphone(self.cfg)
        player = AudioPlayer(self.cfg)

        # Prewarm fixed-phrase TTS cache in the background. Greeting and
        # progress fillers become zero-latency once this finishes; if the
        # greeting fires first it just populates the cache on the normal path.
        prewarm = getattr(self.tts, "prewarm", None)
        if callable(prewarm):
            asyncio.create_task(prewarm(), name="tts_prewarm")

        self._tasks = [
            asyncio.create_task(self._greeting_stage(),               name="greeting"),
            asyncio.create_task(mic.capture(self._q_vad),         name="mic"),
            asyncio.create_task(self._vad_stage(),                 name="vad"),
            asyncio.create_task(self._omni_stage(),                name="omni"),
            asyncio.create_task(self._action_stage(),              name="action"),
            asyncio.create_task(self._tts_stage(),                 name="tts"),
            asyncio.create_task(player.play(self._q_audio, self.coordinator), name="player"),
        ]
        shutdown_waiter = asyncio.create_task(self._shutdown_event.wait(), name="shutdown_waiter")
        gather_task = asyncio.ensure_future(
            asyncio.gather(*self._tasks, return_exceptions=True)
        )
        try:
            done, _pending = await asyncio.wait(
                [gather_task, shutdown_waiter],
                return_when=asyncio.FIRST_COMPLETED,
            )
            if shutdown_waiter in done:
                logger.info("Pipeline shutdown event set — stopping stages.")
                await self.stop()
                # Drain the gather task so its aggregated exceptions are
                # retrieved and don't produce "never awaited" warnings.
                try:
                    await gather_task
                except Exception:
                    pass
        except asyncio.CancelledError:
            pass
        finally:
            if not shutdown_waiter.done():
                shutdown_waiter.cancel()

    async def stop(self):
        for t in self._tasks:
            t.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)

    # ── Stage: VAD ─────────────────────────────────────────────────────────────

    async def _vad_stage(self):
        try:
            async for blob in self._vad.process(self._q_vad, self.coordinator):
                # Stamp time-of-vad-end here. turn_id isn't known yet — it is
                # assigned by the Omni stage after ASR confirms real speech.
                await self._q_omni.put((blob, time.perf_counter()))
        except asyncio.CancelledError:
            pass

    # ── Stage: Qwen-Omni ASR + Intent ─────────────────────────────────────────

    async def _omni_stage(self):
        try:
            while True:
                blob, vad_end_ts = await self._q_omni.get()
                try:
                    # Always run full intent detection, even during slot-filling.
                    # The "transcribe-only" optimization saved ~200ms but traps
                    # the user inside the service FSM: the backend has no way
                    # to know when the user pivots to a new question (e.g.
                    # "早餐在哪里吃" in the middle of 运送物品 slot-filling).
                    in_slot_filling = self.vocust.in_service_flow
                    result = await self.omni.process(blob, transcribe_only=False)
                    audio_seconds = len(blob) / max(1, self.cfg["audio"]["sample_rate"] * 2)
                    text = (result.get("text") or "").strip()
                    intent = result.get("intent", "其他")

                    # ── Pre-commit filtering ──
                    # These checks run BEFORE bumping turn_id / interrupting
                    # the bot, so that spurious VAD triggers never clobber an
                    # in-flight reply.
                    if not text:
                        logger.info(
                            "[NoiseGuard] empty ASR (audio=%.2fs) — keeping bot reply alive",
                            audio_seconds,
                        )
                        continue
                    if _is_short_filler_text(text): #and not in_slot_filling:
                        logger.warning(
                            "[NoiseGuard] dropped filler text=%r audio=%.2fs",
                            text, audio_seconds,
                        )
                        continue
                    normalized_text = _normalize_echo_text(text)
                    if any(hint in normalized_text for hint in _ECHO_PROMPT_HINTS):
                        logger.warning("[EchoGuard] dropped possible bot-echo text=%r", text)
                        continue
                    if self._looks_like_recent_bot_echo(normalized_text):
                        logger.warning("[EchoGuard] dropped recent bot echo text=%r", text)
                        continue
                    # ── 重复话语检测 ──
                    # 如果用户在 8 秒内说了和上一轮几乎一样的话，认为是重复，跳过
                    _DUP_WINDOW_SECS = 8.0
                    _DUP_SIMILARITY_THRESHOLD = 0.85

                    now_ts = time.perf_counter()
                    if (
                        self._last_committed_text
                        and (now_ts - self._last_committed_time) < _DUP_WINDOW_SECS
                        and _text_similarity(text, self._last_committed_text) >= _DUP_SIMILARITY_THRESHOLD
                    ):
                        logger.warning(
                            "[DupGuard] dropped duplicate utterance=%r (similar to last=%r, %.1fs ago)",
                            text, self._last_committed_text, now_ts - self._last_committed_time,
                        )
                        continue

                    # ── Commit ──
                    turn_id = await self.coordinator.commit_speech_turn()
                    self._last_committed_text = text
                    self._last_committed_time = now_ts

                    # # ── Commit: NOW bump turn_id / interrupt bot if speaking ──
                    # turn_id = await self.coordinator.commit_speech_turn()
                    t = self._latency.setdefault(turn_id, TurnLatency(turn_id=turn_id))
                    t.vad_end_ts = vad_end_ts
                    t.asr_done_ts = time.perf_counter()

                    omni = OmniResult(
                        turn_id=turn_id,
                        audio_seconds=audio_seconds,
                        text=text,
                        intent=intent,
                    )
                    logger.info(
                        f"[Omni] intent={omni.intent!r} text={omni.text!r} slot_filling={in_slot_filling}"
                    )
                    await self._q_action.put(omni)
                except asyncio.CancelledError:
                    raise
                except Exception as e:
                    logger.error(f"[Omni] error: {e}")
        except asyncio.CancelledError:
            pass

    # ── Stage: Action / slot-filling / RAG ────────────────────────────────────

    async def _action_stage(self):
        """Reads OmniResult, decides response, writes TTSSentence items."""
        try:
            while True:
                omni: OmniResult = await self._q_action.get()
                if not self.coordinator.is_current_turn(omni.turn_id):
                    continue

                gen_task = asyncio.create_task(
                    self._handle_omni(omni), name=f"action_{omni.turn_id}"
                )
                self.coordinator.active_llm_task = gen_task
                try:
                    await gen_task
                except asyncio.CancelledError:
                    logger.info(f"Action cancelled (turn {omni.turn_id})")
                except Exception as e:
                    logger.error(f"Action error: {e}")
        except asyncio.CancelledError:
            pass

    async def _handle_omni(self, omni: OmniResult):
        """Forward confirmed user utterance to vocust_ai for processing.

        All filtering (empty / filler / echo / hallucination) has already
        happened in _omni_stage before commit; by the time we get here the
        turn_id has been bumped and the bot's prior reply (if any) has
        already been interrupted.
        """
        logger.info("[vocust] intent=%r text=%r → forwarding", omni.intent, omni.text)

        # ── 本地即时垫话：ASR 返回 intent 的瞬间立刻播一句，不等后端 ──────────
        # 垫话短语已在 CachedTTS.prewarm() 里预合成，播放延迟 < 50ms。
        # 这样用户在 ASR 结束后几乎立刻听到回应，消除 0.6s 沉默感。
        local_filler = _pick_local_filler(omni.intent)
        if local_filler and self.coordinator.is_current_turn(omni.turn_id):
            await self._say(omni.turn_id, local_filler)
            # 垫话播完后插入短暂停顿，避免与后端第一句紧密相连
            await self._q_tts.put(TTSSentence(turn_id=omni.turn_id, text="", pause_ms=1000))

        async for sentence in self.vocust.chat(
            omni.text,
            omni.turn_id,
            self.coordinator,
            intent=omni.intent,
        ):
            if not self.coordinator.is_current_turn(omni.turn_id):
                break
            t = self._latency.setdefault(omni.turn_id, TurnLatency(turn_id=omni.turn_id))
            if t.first_sentence_ts is None:
                t.first_sentence_ts = time.perf_counter()
                self._log_turn_latency_stage(omni.turn_id, "first_sentence")
            await self._say(omni.turn_id, sentence)

        # If the backend flagged this turn as the user's goodbye, wait for the
        # TTS/player queues to drain so the farewell is actually heard, then
        # signal the pipeline to shut down.
        if self.vocust.call_ended:
            logger.info("[vocust] call_ended — waiting for goodbye playback before shutdown")
            asyncio.create_task(self._graceful_shutdown_after_playback(), name="graceful_shutdown")

    async def _graceful_shutdown_after_playback(self):
        """Wait until the TTS and audio queues have drained, then set the
        shutdown event so start() can stop all stages."""
        try:
            # Allow up to ~12s for the goodbye to finish playing.
            deadline = time.perf_counter() + 12.0
            while time.perf_counter() < deadline:
                if self._q_tts.empty() and self._q_audio.empty():
                    # Give the player one more beat to flush the last chunk.
                    await asyncio.sleep(0.6)
                    break
                await asyncio.sleep(0.15)
        finally:
            logger.info("Pipeline: goodbye playback drained, requesting shutdown")
            self._shutdown_event.set()

    # ── Stage: TTS ─────────────────────────────────────────────────────────────

    async def _tts_stage(self):
        """Convert TTSSentence items from tts queue to PCM and push to audio queue."""
        try:
            while True:
                item: TTSSentence = await self._q_tts.get()
                if not self.coordinator.is_current_turn(item.turn_id):
                    continue

                # Silence pause — just sleep, no TTS synthesis
                if item.pause_ms > 0:
                    await asyncio.sleep(item.pause_ms / 1000.0)
                    continue

                await self.coordinator.on_bot_speaking()
                try:
                    async for chunk in self.tts.synthesize(item):
                        if not self.coordinator.is_current_turn(item.turn_id):
                            logger.info("TTS interrupted, stopping synthesis for turn %d", item.turn_id)
                            break
                        t = self._latency.setdefault(item.turn_id, TurnLatency(turn_id=item.turn_id))
                        now = time.perf_counter()
                        if t.first_tts_chunk_ts is None:
                            t.first_tts_chunk_ts = now
                            self._log_turn_latency_stage(item.turn_id, "first_tts_chunk")
                        await self._q_audio.put(chunk)
                        if t.first_audio_enqueue_ts is None:
                            t.first_audio_enqueue_ts = now
                            self._log_turn_latency_stage(item.turn_id, "first_audio_enqueue")
                except Exception as e:
                    logger.error(f"TTS error: {e}")
                finally:
                    if self._q_tts.empty():
                        t = self._latency.setdefault(item.turn_id, TurnLatency(turn_id=item.turn_id))
                        t.done_ts = time.perf_counter()
                        self._log_turn_latency_summary(item.turn_id)
                        await self.coordinator.on_bot_done()
        except asyncio.CancelledError:
            pass

    # ── Stage: Greeting ────────────────────────────────────────────────────────

    async def _greeting_stage(self):
        """Synthesize and play welcome message directly, bypassing turn_id checks."""
        try:
            greeting = self.cfg.get("pipeline", {}).get(
                "greeting", "您好，我是智能管家小华，很高兴为您服务，请问有什么可以帮您？"
            )
            await asyncio.sleep(0.8)  # wait for audio player to be ready
            await self.coordinator.on_bot_speaking()
            async for chunk in self.tts.synthesize(TTSSentence(turn_id=0, text=greeting)):
                await self._q_audio.put(chunk)
            # Do NOT call on_bot_done() or advance turn_id here.
            # The player calls on_bot_done() once it drains the queue,
            # and on_speech_start() will advance turn_id when the user first speaks.
            # Calling them early drops the queued audio chunks before they are played.
        except asyncio.CancelledError:
            pass

    # ── Helpers ────────────────────────────────────────────────────────────────

    async def _say(self, turn_id: int, text: str):
        """Push a TTS sentence into the TTS queue. Skips if turn is stale."""
        if not self.coordinator.is_current_turn(turn_id):
            return
        normalized_bot_text = _normalize_echo_text(text)
        if normalized_bot_text:
            self._recent_bot_texts.append(normalized_bot_text)
        await self._q_tts.put(TTSSentence(turn_id=turn_id, text=text))

    def _looks_like_recent_bot_echo(self, normalized_user_text: str) -> bool:
        if not normalized_user_text or len(normalized_user_text) < 4:
            return False
        # Prefer precision: only short/medium utterances are treated as likely echo.
        if len(normalized_user_text) > 28:
            return False
        for bot_text in self._recent_bot_texts:
            if not bot_text:
                continue
            if normalized_user_text in bot_text or bot_text in normalized_user_text:
                return True
        return False

    def _log_turn_latency_stage(self, turn_id: int, stage: str) -> None:
        t = self._latency.get(turn_id)
        if not t or t.vad_end_ts is None:
            return
        now = time.perf_counter()
        total_ms = (now - t.vad_end_ts) * 1000.0
        logger.info("[Latency] turn=%d stage=%s vad_end→now=%.0fms", turn_id, stage, total_ms)

    def _log_turn_latency_summary(self, turn_id: int) -> None:
        t = self._latency.get(turn_id)
        if not t or t.vad_end_ts is None:
            return

        def _delta_ms(ts: float | None) -> str:
            if ts is None:
                return "-"
            return f"{(ts - t.vad_end_ts) * 1000.0:.0f}ms"

        total = _delta_ms(t.done_ts)
        logger.info(
            "[Latency] turn=%d summary vad_end→asr_done=%s, vad_end→first_sentence=%s, "
            "vad_end→first_tts_chunk=%s, vad_end→first_audio_enqueue=%s, vad_end→done=%s",
            turn_id,
            _delta_ms(t.asr_done_ts),
            _delta_ms(t.first_sentence_ts),
            _delta_ms(t.first_tts_chunk_ts),
            _delta_ms(t.first_audio_enqueue_ts),
            total,
        )

        # Keep the map bounded.
        if len(self._latency) > 64:
            oldest_turn = min(self._latency.keys())
            self._latency.pop(oldest_turn, None)


def _normalize_echo_text(text: str) -> str:
    normalized = (text or "").strip()
    normalized = normalized.replace("？", "?").replace("。", "").replace("，", "")
    normalized = normalized.replace("！", "").replace(" ", "")
    return normalized


def _is_short_filler_text(text: str) -> bool:
    normalized = _normalize_echo_text(text).lower()
    if not normalized:
        return False
    return normalized in _SHORT_FILLER_TOKENS


# ── 本地即时垫话：按 intent 选一句预热好的短语 ────────────────────────────────
# 这些短语必须与 tts_factory._DEFAULT_PREWARM_PHRASES 保持一致，
# 否则 CachedTTS 会 miss，退化为实时 TTS 合成（仍然有效，只是慢一点）。
_LOCAL_FILLER_BY_INTENT: dict[str, str] = {
    "送物服务": "好的呀～我这边再帮您确认一下具体需要的东西和数量哈，别弄错了。",
    "打扫清洁服务": "嗯好的，我这边先帮您看一下清洁安排哈，稍微确认一下细节。",
    "维修服务": "好的，我帮您联系一下工程师这边，确认一下问题～哈。",
    "叫醒服务": "好的呢～我帮您安排一下叫醒时间，您放心哈。",
    "咨询": "好的，我帮您查一下哈，稍等我一下。",
    "其他": "嗯，收到，我这边先帮您确认一下具体情况哈。"
}
_LOCAL_FILLER_DEFAULT = "我马上帮您查一下。"


def _pick_local_filler(intent: str) -> str:
    """
    根据 ASR 返回的 intent 选一句本地垫话。
    返回空字符串表示不播垫话（例如 intent 为闲聊时不需要）。
    """
    intent_normalized = (intent or "").strip()
    # 闲聊不需要垫话，直接让 LLM 回复
    if intent_normalized in ("闲聊",):
        return ""
    return _LOCAL_FILLER_BY_INTENT.get(intent_normalized, _LOCAL_FILLER_DEFAULT)

def _text_similarity(a: str, b: str) -> float:
    """Simple character-level Jaccard similarity for short Chinese utterances."""
    a_chars = set(_normalize_echo_text(a))
    b_chars = set(_normalize_echo_text(b))
    if not a_chars and not b_chars:
        return 1.0
    if not a_chars or not b_chars:
        return 0.0
    intersection = len(a_chars & b_chars)
    union = len(a_chars | b_chars)
    return intersection / union
