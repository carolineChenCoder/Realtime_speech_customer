"""
TTS factory for Audio/models pipeline.
Supports openai_tts (siliconflow / any OpenAI-compatible TTS API).
"""
import asyncio
import io
import json
import logging
import ssl
import threading
import wave
from collections import OrderedDict
from dataclasses import dataclass
from typing import AsyncIterator
from urllib.error import HTTPError
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


@dataclass
class AudioChunk:
    turn_id: int
    pcm: bytes

CHUNK_SIZE = 4096


class OpenAITTS:
    def __init__(self, cfg: dict):
        tts_cfg = cfg["tts"]
        self.api_key: str = tts_cfg.get("api_key", "")
        self.base_url: str = tts_cfg.get("base_url", "https://api.openai.com/v1").rstrip("/")
        self.model: str = tts_cfg.get("model", "tts-1")
        self.voice: str = tts_cfg.get("voice", "alloy")
        self.response_format: str = tts_cfg.get("response_format", "wav")
        self.speed: float = float(tts_cfg.get("speed", 1.0))
        # Player/TTS output rate. Defaults to audio.sample_rate so the change is
        # transparent; set tts.output_sample_rate to the TTS model's native rate
        # (e.g. 22050 for CosyVoice2) to enable the zero-subprocess fast path.
        self.sample_rate: int = int(
            tts_cfg.get("output_sample_rate") or cfg["audio"]["sample_rate"]
        )
        self.insecure_skip_verify: bool = bool(tts_cfg.get("insecure_skip_verify", False))

    def _ssl_context(self):
        if self.insecure_skip_verify:
            logger.warning("TTS SSL verification disabled by config (insecure_skip_verify=true).")
            return ssl._create_unverified_context()
        try:
            import certifi

            return ssl.create_default_context(cafile=certifi.where())
        except Exception:
            return ssl.create_default_context()

    async def synthesize(self, sentence) -> AsyncIterator[AudioChunk]:
        """
        Yield AudioChunk objects (turn_id + PCM bytes) progressively.

        Streaming path: HTTP body is read in CHUNK_SIZE blocks as it arrives.
        - wav fast path: peek the header, then forward raw frames immediately.
        - mp3/opus/other: pipe through a per-request ffmpeg subprocess whose
          stdin is fed by the HTTP reader thread and whose stdout is drained
          in parallel. First PCM bytes reach the player before the TTS server
          has finished sending audio.
        """
        text = sentence.text.strip()
        if not text:
            return

        loop = asyncio.get_event_loop()
        queue: asyncio.Queue = asyncio.Queue(maxsize=64)
        sentinel = object()

        def worker():
            try:
                for pcm_chunk in self._blocking_stream(text):
                    if not pcm_chunk:
                        continue
                    fut = asyncio.run_coroutine_threadsafe(queue.put(pcm_chunk), loop)
                    fut.result()
            except Exception as exc:  # pragma: no cover - defensive
                logger.error("TTS stream worker failed: %s", exc)
            finally:
                asyncio.run_coroutine_threadsafe(queue.put(sentinel), loop).result()

        loop.run_in_executor(None, worker)

        while True:
            item = await queue.get()
            if item is sentinel:
                return
            # Re-chunk to CHUNK_SIZE so downstream buffering stays uniform.
            for i in range(0, len(item), CHUNK_SIZE):
                yield AudioChunk(turn_id=sentence.turn_id, pcm=item[i:i + CHUNK_SIZE])

    # ── Blocking streaming primitives (run in executor thread) ───────────────

    def _blocking_stream(self, text: str):
        """
        Generator (sync) of PCM byte chunks. Raises or returns early on error.
        """
        url = self.base_url + "/audio/speech"
        payload = {
            "model": self.model,
            "input": text,
            "voice": self.voice,
            "response_format": self.response_format,
            "speed": self.speed,
        }
        req = Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            resp = urlopen(req, timeout=15, context=self._ssl_context())
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            logger.error("TTS API error %s: %s", exc.code, body)
            return
        except Exception as exc:
            logger.error("TTS API error: %s", exc)
            return

        fmt = (self.response_format or "").lower()
        try:
            if fmt == "pcm":
                yield from self._stream_passthrough(resp)
            elif fmt == "wav":
                yield from self._stream_wav(resp)
            else:
                yield from self._stream_ffmpeg(resp)
        finally:
            try:
                resp.close()
            except Exception:
                pass

    def _stream_passthrough(self, resp):
        while True:
            chunk = resp.read(CHUNK_SIZE)
            if not chunk:
                return
            yield chunk

    def _stream_wav(self, resp):
        """
        Parse the WAV header on the fly, then either pass frames through
        (format matches) or buffer and decode via ffmpeg (mismatch).
        """
        buf = bytearray()
        data_offset: int | None = None
        wav_rate = wav_channels = wav_width = None

        # Read until the "data" subchunk marker has been located + 8 header
        # bytes consumed so wave.open can parse format params.
        while data_offset is None:
            chunk = resp.read(CHUNK_SIZE)
            if not chunk:
                return
            buf.extend(chunk)
            pos = buf.find(b"data")
            if pos == -1 or len(buf) < pos + 8:
                continue
            try:
                with wave.open(io.BytesIO(bytes(buf[: pos + 8])), "rb") as wf:
                    wav_rate = wf.getframerate()
                    wav_channels = wf.getnchannels()
                    wav_width = wf.getsampwidth()
            except wave.Error as exc:
                logger.warning(
                    "TTS wav header parse failed mid-stream (%s), flushing to ffmpeg",
                    exc,
                )
                # Drain remainder, decode whole thing via ffmpeg.
                while True:
                    extra = resp.read(CHUNK_SIZE)
                    if not extra:
                        break
                    buf.extend(extra)
                yield from self._ffmpeg_decode_blob(bytes(buf))
                return
            data_offset = pos + 8

        if (wav_rate, wav_channels, wav_width) != (self.sample_rate, 1, 2):
            logger.info(
                "TTS wav rate/layout mismatch (rate=%d ch=%d width=%d), decoding via ffmpeg",
                wav_rate, wav_channels, wav_width,
            )
            # Keep reading then push everything through ffmpeg in one pass.
            while True:
                extra = resp.read(CHUNK_SIZE)
                if not extra:
                    break
                buf.extend(extra)
            yield from self._ffmpeg_decode_blob(bytes(buf))
            return

        # Fast path — flush any PCM already buffered past the header, then
        # stream the rest of the HTTP body as raw frames.
        body = bytes(buf[data_offset:])
        if body:
            yield body
        while True:
            chunk = resp.read(CHUNK_SIZE)
            if not chunk:
                return
            yield chunk

    def _stream_ffmpeg(self, resp):
        """
        Streaming decode: one ffmpeg subprocess per request, with a writer
        thread feeding stdin from the HTTP response while the main thread
        yields stdout PCM. Cuts first-byte latency vs. 'read all then decode'.
        """
        import subprocess
        import threading

        proc = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0",
                "-f", "s16le",
                "-ar", str(self.sample_rate),
                "-ac", "1",
                "pipe:1",
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )

        writer_error: list[Exception] = []

        def writer():
            try:
                while True:
                    chunk = resp.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    try:
                        proc.stdin.write(chunk)
                    except BrokenPipeError:
                        break
            except Exception as exc:  # pragma: no cover - defensive
                writer_error.append(exc)
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass

        t = threading.Thread(target=writer, name="tts-ffmpeg-writer", daemon=True)
        t.start()

        try:
            while True:
                pcm = proc.stdout.read(CHUNK_SIZE)
                if not pcm:
                    break
                yield pcm
        finally:
            t.join(timeout=2)
            try:
                proc.stdout.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=1)
            if writer_error:
                logger.warning("TTS ffmpeg writer error: %s", writer_error[0])

    def _ffmpeg_decode_blob(self, audio_bytes: bytes):
        """Fallback blob-mode ffmpeg decode — yields PCM in CHUNK_SIZE blocks."""
        import subprocess
        result = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0",
                "-f", "s16le",
                "-ar", str(self.sample_rate),
                "-ac", "1",
                "pipe:1",
            ],
            input=audio_bytes,
            capture_output=True,
        )
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg decode failed: {result.stderr.decode()}")
        pcm = result.stdout
        for i in range(0, len(pcm), CHUNK_SIZE):
            yield pcm[i:i + CHUNK_SIZE]


# ── Phrase cache ───────────────────────────────────────────────────────────
# Fixed short phrases (greeting, progress filler, "好的"/"还有什么可以帮您吗"…)
# are spoken over and over. Pre-synthesizing them once at startup and serving
# them from an in-memory PCM cache avoids a ~500ms TTS round-trip on every use.
# Cache keys are normalized text; values are already-decoded PCM bytes ready to
# be re-chunked with the caller's turn_id.

def _normalize_phrase_key(text: str) -> str:
    return " ".join((text or "").split()).strip()


# Phrases we know the backend sends literally. Keep this list in sync with
# vocust_ai_3/backend/app/api/v1/voice_ws.py progress-sentence pools, plus
# the greeting defined in config.yaml. Missed phrases fall back to normal TTS
# and are cached opportunistically.
_DEFAULT_PREWARM_PHRASES: tuple[str, ...] = (
    # Generic short progress (local filler, no "好的" prefix)
    "我马上帮您查一下。",
    "我现在就帮您看下。",
    "收到，我这边帮您确认一下。",
    # Generic long progress
    "正在认真帮您核对信息，稍等一小会儿，马上给您结果。",
    "我正在飞快查询中，答案马上就来，先别着急呀。",
    "我这边已经在加速处理啦，稍等片刻就回复您。",
    # 服务-specific short progress (local filler, no "好的" prefix)
    "我来帮您安排一下。",
    "收到，我马上为您处理这个服务请求。",
    "我这边立刻帮您跟进。",
    # 服务-specific long progress
    "我正在帮您核对服务细节，稍等一下，很快给您安排好。",
    "我已经在处理这项服务啦，马上给您确认结果。",
    "这边正在加速为您安排中，请稍候片刻。",
)


class CachedTTS:
    """
    Decorator around a base TTS provider that memoizes fully-decoded PCM by
    normalized text. Hot phrases are served with zero network / decode cost.
    """

    def __init__(self, base, cfg: dict, max_entries: int = 64):
        self._base = base
        self._max_entries = max_entries
        self._cache: "OrderedDict[str, bytes]" = OrderedDict()
        self._lock = threading.Lock()
        tts_cfg = cfg.get("tts", {}) if isinstance(cfg.get("tts"), dict) else {}
        pipeline_cfg = cfg.get("pipeline", {}) if isinstance(cfg.get("pipeline"), dict) else {}
        self._prewarm_phrases: list[str] = list(_DEFAULT_PREWARM_PHRASES)
        extra = tts_cfg.get("prewarm_phrases") or []
        if isinstance(extra, list):
            self._prewarm_phrases.extend(str(p) for p in extra if str(p).strip())
        greeting = pipeline_cfg.get("greeting")
        if isinstance(greeting, str) and greeting.strip():
            self._prewarm_phrases.append(greeting.strip())

    async def prewarm(self) -> None:
        """
        Synthesize every configured phrase once and populate the cache. Runs
        concurrently so total warm-up stays bounded by the slowest call, not
        the sum. Failures are non-fatal — misses just fall through at runtime.
        """
        unique: list[str] = []
        seen: set[str] = set()
        for phrase in self._prewarm_phrases:
            key = _normalize_phrase_key(phrase)
            if not key or key in seen:
                continue
            seen.add(key)
            unique.append(phrase)

        if not unique:
            return

        logger.info("TTS cache: prewarming %d phrases", len(unique))
        results = await asyncio.gather(
            *(self._synthesize_to_pcm(phrase) for phrase in unique),
            return_exceptions=True,
        )
        warmed = 0
        for phrase, pcm in zip(unique, results):
            if isinstance(pcm, Exception):
                logger.warning("TTS prewarm failed for %r: %s", phrase, pcm)
                continue
            if pcm:
                self._store(phrase, pcm)
                warmed += 1
        logger.info("TTS cache: prewarmed %d/%d phrases", warmed, len(unique))

    async def synthesize(self, sentence) -> AsyncIterator[AudioChunk]:
        text = (sentence.text or "").strip()
        if not text:
            return

        cached_pcm = self._lookup(text)
        if cached_pcm is None:
            # Cache miss → go through base provider, opportunistically store.
            try:
                cached_pcm = await self._synthesize_to_pcm(text)
            except Exception as exc:
                logger.error("TTS synth failed (%r): %s", text, exc)
                return
            if cached_pcm:
                self._store(text, cached_pcm)

        if not cached_pcm:
            return

        for i in range(0, len(cached_pcm), CHUNK_SIZE):
            yield AudioChunk(turn_id=sentence.turn_id, pcm=cached_pcm[i:i + CHUNK_SIZE])

    async def _synthesize_to_pcm(self, text: str) -> bytes:
        """Run the underlying provider once and return a single PCM blob."""
        dummy = _DummySentence(turn_id=0, text=text)
        buf = bytearray()
        async for chunk in self._base.synthesize(dummy):
            buf.extend(chunk.pcm)
        return bytes(buf)

    def _lookup(self, text: str) -> bytes | None:
        key = _normalize_phrase_key(text)
        if not key:
            return None
        with self._lock:
            pcm = self._cache.get(key)
            if pcm is not None:
                self._cache.move_to_end(key)
            return pcm

    def _store(self, text: str, pcm: bytes) -> None:
        key = _normalize_phrase_key(text)
        if not key:
            return
        with self._lock:
            self._cache[key] = pcm
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)


@dataclass
class _DummySentence:
    turn_id: int
    text: str


def create_tts(cfg: dict):
    provider = cfg.get("tts", {}).get("provider", "openai_tts")
    if provider == "openai_tts":
        base = OpenAITTS(cfg)
        return CachedTTS(base, cfg)
    raise ValueError(f"Unknown TTS provider: {provider}")
