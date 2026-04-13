"""
VocustWS: streaming client for vocust_ai WebSocket voice chat endpoint.

Connects to ws://host/api/v1/voice-chat/{hotel_code}, sends transcribed text,
and yields reply sentences one by one for immediate TTS synthesis.

Protocol:
  → {"type": "text", "text": "...", "session_id": "..."}
  ← {"type": "sentence", "text": "...", "session_id": "..."}  (one or more)
  ← {"type": "done", "session_id": "..."}
  ← {"type": "error", "message": "..."}
"""
import asyncio
import json
import logging
import os
from typing import AsyncIterator, Optional

import websockets
from websockets.exceptions import ConnectionClosed

# Bypass system SOCKS proxy for localhost WebSocket connections
_no_proxy = os.environ.get("no_proxy", "")
if "localhost" not in _no_proxy:
    os.environ["no_proxy"] = ",".join(filter(None, [_no_proxy, "localhost,127.0.0.1"]))

logger = logging.getLogger(__name__)


class VocustWS:
    """
    Streaming vocust_ai client.  Maintains a persistent WebSocket connection
    and a per-session session_id so multi-turn context is preserved.

    Usage:
        client = VocustWS(cfg)
        async for sentence in client.chat("帮我送两瓶水", turn_id, coordinator):
            await tts(sentence)
    """

    def __init__(self, cfg: dict):
        vocust_cfg = cfg.get("vocust", {})
        self.ws_url: str = vocust_cfg.get(
            "ws_url", "ws://localhost:8000/api/v1/voice-chat/demo-hotel"
        )
        self.reconnect_delay: float = vocust_cfg.get("reconnect_delay", 2.0)
        self._ws = None
        self._session_id: Optional[str] = None
        self._lock = asyncio.Lock()
        self._pending_drain: Optional[asyncio.Task] = None
        # Track vocust dialogue state so pipeline can skip intent recognition
        # during slot filling / confirmation turns
        self._dialogue_state: str = "idle"
        # Set to True when the backend signals the user wants to end the call
        # (e.g. user said "再见" / "挂了"). The pipeline reads this flag and
        # shuts the loop down after the goodbye reply is played.
        self._call_ended: bool = False

    # States where user is answering follow-up questions (no new intent needed)
    _SLOT_FILLING_STATES = {"slot_filling", "clarifying"}

    @property
    def in_service_flow(self) -> bool:
        """True only during slot filling — confirming still uses full ASR+intent
        so that user can say a new request instead of just yes/no."""
        return self._dialogue_state in self._SLOT_FILLING_STATES

    @property
    def call_ended(self) -> bool:
        """True once the backend has flagged the call as ended (goodbye)."""
        return self._call_ended

    # ── Connection management ─────────────────────────────────────────────────

    async def _connect(self):
        if self._ws is not None:
            try:
                await self._ws.ping()
                return
            except Exception:
                self._ws = None

        logger.info("VocustWS connecting to %s", self.ws_url)
        self._ws = await websockets.connect(self.ws_url, ping_interval=20)
        logger.info("VocustWS connected")

    async def _ensure_connected(self):
        while True:
            try:
                await self._connect()
                return
            except Exception as exc:
                logger.warning("VocustWS connect failed: %s — retry in %.1fs", exc, self.reconnect_delay)
                self._ws = None
                await asyncio.sleep(self.reconnect_delay)

    # ── Public streaming API ──────────────────────────────────────────────────

    async def chat(
        self,
        text: str,
        turn_id: int,
        coordinator,
        intent: str | None = None,
    ) -> AsyncIterator[str]:
        """
        Send user text to vocust_ai and yield reply sentences as they arrive.
        Stops early if coordinator.is_current_turn(turn_id) becomes False.
        """
        text = text.strip()
        if not text:
            return

        # Wait for any in-flight drain from a previous interrupted turn so the
        # WebSocket is clean and session context is intact before sending.
        if self._pending_drain and not self._pending_drain.done():
            await self._pending_drain
        self._pending_drain = None

        async with self._lock:
            await self._ensure_connected()

        msg = json.dumps({
            "type": "text",
            "text": text,
            "session_id": self._session_id,
            "intent": (intent or "").strip(),
        })

        try:
            await self._ws.send(msg)
        except ConnectionClosed:
            logger.warning("VocustWS closed on send, reconnecting")
            self._ws = None
            await self._ensure_connected()
            await self._ws.send(msg)

        try:
            emitted_sentence = False
            async for raw in self._ws:
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue

                etype = event.get("type")

                # Check turn staleness AFTER parsing so we can log *what* got
                # dropped. The old behaviour silently drained everything — if a
                # late reply arrived because DeepSeek was slow and a stray
                # barge-in bumped turn_id, we'd see nothing in logs. Now a
                # dropped sentence is visible.
                if not coordinator.is_current_turn(turn_id):
                    if etype == "sentence":
                        dropped = (event.get("text") or "").strip()
                        logger.warning(
                            "VocustWS: turn %d stale, dropping late sentence %r",
                            turn_id, dropped,
                        )
                    else:
                        logger.info(
                            "VocustWS: turn %d stale, draining %s event",
                            turn_id, etype,
                        )
                    self._pending_drain = asyncio.create_task(self._drain())
                    return

                if etype == "sentence":
                    self._session_id = event.get("session_id", self._session_id)
                    sentence = event.get("text", "").strip()
                    if sentence:
                        emitted_sentence = True
                        yield sentence
                    else:
                        logger.warning(
                            "VocustWS turn %d received empty sentence event", turn_id,
                        )

                elif etype == "done":
                    self._session_id = event.get("session_id", self._session_id)
                    self._dialogue_state = event.get("dialogue_state") or "idle"
                    if event.get("call_ended"):
                        self._call_ended = True
                    logger.info(
                        "VocustWS done, dialogue_state=%r call_ended=%s",
                        self._dialogue_state,
                        self._call_ended,
                    )
                    if not emitted_sentence:
                        logger.warning("VocustWS turn %d done without sentence", turn_id)
                    return

                elif etype == "debug":
                    route_debug = event.get("route_debug") or {}
                    logger.warning(
                        "VocustWS route_debug turn=%d matched_intent=%r matched_type=%r source=%r "
                        "strategy=%r confidence=%r knowledge_id=%r knowledge_name=%r",
                        turn_id,
                        route_debug.get("matched_intent"),
                        route_debug.get("matched_intent_type"),
                        route_debug.get("source"),
                        route_debug.get("reply_strategy"),
                        route_debug.get("confidence"),
                        route_debug.get("knowledge_id"),
                        route_debug.get("knowledge_name"),
                    )

                elif etype == "error":
                    logger.error("VocustWS server error: %s", event.get("message"))
                    return

        except ConnectionClosed as exc:
            logger.error("VocustWS closed during receive: %s", exc)
            self._ws = None
            return

    async def _drain(self):
        """Consume remaining messages after an interrupt to keep connection clean."""
        if self._ws is None:
            return
        try:
            async for raw in self._ws:
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if event.get("type") in ("done", "error"):
                    return
        except Exception:
            self._ws = None
