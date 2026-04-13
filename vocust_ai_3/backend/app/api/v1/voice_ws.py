"""
WebSocket endpoint for real-time voice conversation.

Protocol (JSON messages over WebSocket):

  Client → Server:
    {"type": "text", "text": "用户说的话", "session_id": "xxx或null"}

  Server → Client:
    {"type": "sentence", "text": "回复句子", "session_id": "xxx", "sentence_index": 0}
    {"type": "done", "session_id": "xxx", "dialogue_state": "..."}
    {"type": "error", "message": "错误信息"}

Streaming behaviour
-------------------
When the backend routes to a consultation reply that calls DeepSeek, the LLM
response is streamed sentence-by-sentence via a sink callback installed in the
executor thread.  Each complete sentence is pushed into an asyncio.Queue and
forwarded to the WebSocket client immediately — so TTS can start playing the
first sentence while DeepSeek is still generating the rest of the answer.

For service-FSM turns (slot filling, confirmation, etc.) the reply is a short
template string that is ready instantly, so the streaming path is a no-op and
the existing behaviour is preserved.
"""
import asyncio
import json
import logging
import re

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.modules.conversation.service import run_test_message
from app.schemas.conversation import TestMessageRequest
from app.services.llm_gateway import (
    reset_consultation_sentence_sink,
    set_consultation_sentence_sink,
)

router = APIRouter()
logger = logging.getLogger(__name__)

_FIRST_SENTENCE_TIMEOUT_SECONDS = 5.0
_PROGRESS_SHORT_SENTENCES = (
    "好的，我马上帮您查一下。",
    "收到，我这边帮您确认一下。",
    "好的，我现在就帮您看下。",
)
_PROGRESS_LONG_SENTENCES = (
    "正在认真帮您核对信息，稍等一小会儿，马上给您结果。",
    "我正在飞快查询中，答案马上就来，先别着急呀。",
    "我这边已经在加速处理啦，稍等片刻就回复您。",
)
_SECOND_PROGRESS_DELAY_SECONDS = 2.2

# Sentinel pushed into the sentence queue when the executor thread finishes
# (either successfully or with an error) so the consumer loop can exit cleanly.
_QUEUE_DONE = object()


def _pick_progress_sentence(options: tuple[str, ...], seed_text: str) -> str:
    normalized = (seed_text or "").strip()
    if not options:
        return ""
    if not normalized:
        return options[0]
    idx = sum(ord(ch) for ch in normalized) % len(options)
    return options[idx]


def _progress_sentence_pools(asr_intent: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    normalized = asr_intent.strip()
    if normalized in ("服务", "送物服务", "打扫清洁服务", "维修服务"):
        return (
            (
                "好的，我来帮您安排一下。",
                "收到，我马上为您处理这个服务请求。",
                "好的，我这边立刻帮您跟进。",
            ),
            (
                "我正在帮您核对服务细节，稍等一下，很快给您安排好。",
                "我已经在处理这项服务啦，马上给您确认结果。",
                "这边正在加速为您安排中，请稍候片刻。",
            ),
        )
    if normalized == "咨询":
        return (
            (
                "好的，我马上帮您查一下。",
                "收到，我这边帮您确认一下。",
                "好的，我现在就帮您看下。",
            ),
            (
                "正在认真帮您核对信息，稍等一小会儿，马上给您结果。",
                "我正在飞快查询中，答案马上就来，先别着急呀。",
                "我这边已经在加速处理啦，稍等片刻就回复您。",
            ),
        )
    return _PROGRESS_SHORT_SENTENCES, _PROGRESS_LONG_SENTENCES


@router.websocket("/voice-chat/{hotel_code}")
async def voice_chat(websocket: WebSocket, hotel_code: str):
    await websocket.accept()
    logger.info("VoiceWS connected hotel_code=%s", hotel_code)
    try:
        while True:
            raw = await websocket.receive_text()
            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                await websocket.send_text(json.dumps({"type": "error", "message": "invalid json"}))
                continue

            if msg.get("type") != "text":
                continue

            user_text: str = (msg.get("text") or "").strip()
            session_id: str | None = msg.get("session_id") or None
            asr_intent: str = (msg.get("intent") or "").strip()
            asr_slots: dict = msg.get("slots") or {}

            if not user_text:
                continue

            if asr_intent or asr_slots:
                logger.info("VoiceWS asr_intent=%r asr_slots=%r", asr_intent, asr_slots)

            try:
                payload = TestMessageRequest(
                    session_id=session_id,
                    user_message=user_text,
                    asr_intent=asr_intent or None,
                )

                # ── Streaming setup ───────────────────────────────────────────
                # sentence_queue carries individual sentences from the executor
                # thread to this asyncio coroutine.  The sink is a plain
                # thread-safe call (call_soon_threadsafe) so it never blocks the
                # executor.  A sentinel (_QUEUE_DONE) is pushed after the
                # executor finishes so the consumer loop below can exit.
                loop = asyncio.get_event_loop()
                sentence_queue: asyncio.Queue = asyncio.Queue()

                def _sink(sentence: str) -> None:
                    loop.call_soon_threadsafe(sentence_queue.put_nowait, sentence)

                sink_token = set_consultation_sentence_sink(_sink)

                def _run_and_signal():
                    try:
                        return run_test_message(hotel_code, payload)
                    finally:
                        # Always push sentinel so the consumer loop exits even
                        # if an exception is raised inside run_test_message.
                        loop.call_soon_threadsafe(sentence_queue.put_nowait, _QUEUE_DONE)

                response_future = loop.run_in_executor(None, _run_and_signal)

                # ── Streaming consumer ────────────────────────────────────────
                # Drain the sentence queue while the executor is running.
                # We also handle the progress-sentence fallback for slow turns.
                sentence_index = 0
                sent_progress_sentence = False
                sent_long_progress_sentence = False
                streamed_sentences: list[str] = []  # sentences already sent via streaming

                async def _consume_streaming_sentences() -> None:
                    nonlocal sentence_index, sent_progress_sentence, sent_long_progress_sentence
                    while True:
                        try:
                            item = await asyncio.wait_for(sentence_queue.get(), timeout=_FIRST_SENTENCE_TIMEOUT_SECONDS)
                        except asyncio.TimeoutError:
                            # First timeout: send short progress sentence
                            if not sent_progress_sentence:
                                short_pool, _long_pool = _progress_sentence_pools(asr_intent)
                                short_progress = _pick_progress_sentence(short_pool, user_text)
                                await websocket.send_text(json.dumps({
                                    "type": "sentence",
                                    "text": short_progress,
                                    "session_id": session_id,
                                    "sentence_index": sentence_index,
                                }, ensure_ascii=False))
                                sentence_index += 1
                                sent_progress_sentence = True
                            try:
                                item = await asyncio.wait_for(sentence_queue.get(), timeout=_SECOND_PROGRESS_DELAY_SECONDS)
                            except asyncio.TimeoutError:
                                # Second timeout: send long progress sentence
                                if not sent_long_progress_sentence:
                                    _short_pool, long_pool = _progress_sentence_pools(asr_intent)
                                    long_progress = _pick_progress_sentence(long_pool, user_text)
                                    await websocket.send_text(json.dumps({
                                        "type": "sentence",
                                        "text": long_progress,
                                        "session_id": session_id,
                                        "sentence_index": sentence_index,
                                    }, ensure_ascii=False))
                                    sentence_index += 1
                                    sent_long_progress_sentence = True
                                # Wait indefinitely for the next item
                                item = await sentence_queue.get()

                        if item is _QUEUE_DONE:
                            return

                        # Real streamed sentence from LLM
                        sentence = str(item).strip()
                        if sentence:
                            streamed_sentences.append(sentence)
                            await websocket.send_text(json.dumps({
                                "type": "sentence",
                                "text": sentence,
                                "session_id": session_id,
                                "sentence_index": sentence_index,
                            }, ensure_ascii=False))
                            sentence_index += 1

                await _consume_streaming_sentences()

                try:
                    response = await response_future
                except Exception as exc:
                    logger.exception("voice_chat run_test_message error")
                    await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
                    continue
                finally:
                    reset_consultation_sentence_sink(sink_token)

            except Exception as exc:
                logger.exception("voice_chat setup error")
                await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
                continue

            reply: str = response.assistant_message
            new_session_id = response.session.id
            if isinstance(response.debug, dict):
                debug_payload = response.debug
            elif hasattr(response.debug, "model_dump"):
                debug_payload = response.debug.model_dump()
            else:
                debug_payload = {}

            await websocket.send_text(json.dumps({
                "type": "debug",
                "session_id": new_session_id,
                "route_debug": {
                    "matched_intent": debug_payload.get("matched_intent"),
                    "matched_intent_type": debug_payload.get("matched_intent_type"),
                    "source": debug_payload.get("source"),
                    "reply_strategy": debug_payload.get("reply_strategy"),
                    "confidence": debug_payload.get("confidence"),
                    "knowledge_id": debug_payload.get("knowledge_id"),
                    "knowledge_name": debug_payload.get("knowledge_name"),
                },
            }, ensure_ascii=False))

            # ── Send any remaining sentences not yet streamed ─────────────────
            # For service-FSM turns the reply is a template string that was
            # never pushed through the sink, so we split and send it here.
            # For consultation turns the LLM already streamed all sentences, but
            # we do a dedup check to avoid re-sending them.
            streamed_set = set(streamed_sentences)
            remaining_sentences = _split_sentences(reply)

            # If streaming already covered the full reply, skip re-sending.
            # We compare by checking whether all split sentences were already
            # streamed (order-insensitive, since the LLM may split differently).
            already_covered = bool(streamed_sentences) and all(
                s in streamed_set for s in remaining_sentences
            )

            if not already_covered:
                for sentence in remaining_sentences:
                    if sentence in streamed_set:
                        # Already sent via streaming — skip to avoid duplicate TTS
                        sentence_index += 1
                        continue
                    await websocket.send_text(json.dumps({
                        "type": "sentence",
                        "text": sentence,
                        "session_id": new_session_id,
                        "sentence_index": sentence_index,
                    }, ensure_ascii=False))
                    sentence_index += 1
                    await asyncio.sleep(0)

            call_ended = False
            if isinstance(debug_payload, dict):
                call_ended = bool(debug_payload.get("call_ended"))
            if not call_ended:
                session_status = getattr(response.session, "status", None)
                if session_status and str(session_status) == "closed":
                    call_ended = True

            # ── 追加收尾语（仅在对话完成、非 slot filling 状态时）──
            _CLOSING_SENTENCES = (
                "请问还有什么可以帮您？",
                "还有其他需要吗？",
                "请问还需要我帮您安排什么吗？",
                "有什么其他需要尽管提，随时为您效劳呀",
            )
            dialogue_state_now = str(getattr(response.session, "dialogue_state", "idle") or "idle")
            if not call_ended and dialogue_state_now == "idle":
                import random
                closing = random.choice(_CLOSING_SENTENCES)
                await websocket.send_text(json.dumps({
                    "type": "sentence",
                    "text": closing,
                    "session_id": new_session_id,
                    "sentence_index": sentence_index,
                }, ensure_ascii=False))
                sentence_index += 1

            await websocket.send_text(json.dumps({
                "type": "done",
                "session_id": new_session_id,
                "dialogue_state": response.session.dialogue_state,
                "call_ended": call_ended,
            }))

    except WebSocketDisconnect:
        logger.info("VoiceWS disconnected hotel_code=%s", hotel_code)
    except Exception:
        logger.exception("VoiceWS unexpected error")


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？，；\n])", text.strip())
    sentences = []
    buf = ""
    for part in parts:
        buf += part
        if re.search(r"[。！？\n]$", buf) or len(buf) >= 40:
            s = buf.strip()
            if s:
                sentences.append(s)
            buf = ""
    if buf.strip():
        sentences.append(buf.strip())
    return sentences if sentences else [text.strip()]
