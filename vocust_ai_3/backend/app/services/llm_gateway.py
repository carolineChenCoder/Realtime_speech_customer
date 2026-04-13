from __future__ import annotations

import contextvars
from dataclasses import dataclass
from datetime import datetime
import json
import logging
import os
import random
import re
import time
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from app.core.config import settings

logger = logging.getLogger(__name__)

_DEEPSEEK_NETWORK_CIRCUIT_UNTIL_MONOTONIC = 0.0

# ── Streaming sentence sink ───────────────────────────────────────────────────
# Real-time voice path: callers (voice_ws) install a sink callback that gets
# invoked with each completed sentence as it streams in from the LLM, so they
# can TTS-play the reply while DeepSeek is still generating the tail of the
# answer. Non-voice callers (HTTP test endpoint, tests, etc.) leave this as
# None and get the existing blocking behaviour.
#
# The sink runs in the executor thread that called run_test_message; it is
# responsible for safely handing the sentence back to the asyncio loop.
_consultation_sentence_sink: contextvars.ContextVar[Callable[[str], None] | None] = (
    contextvars.ContextVar("consultation_sentence_sink", default=None)
)


def set_consultation_sentence_sink(sink: Callable[[str], None] | None):
    """
    Install (or clear) the per-turn streaming sink. Returns the contextvar
    Token so the caller can reset it in a finally block.
    """
    return _consultation_sentence_sink.set(sink)


def reset_consultation_sentence_sink(token) -> None:
    _consultation_sentence_sink.reset(token)


_SENTENCE_BOUNDARY_RE = re.compile(r"[。！？\n]|[\.!\?](?!\d)|[;；]")


def _flush_sentences(buffer: str) -> tuple[list[str], str]:
    """
    Split `buffer` at sentence boundaries. Returns (complete_sentences, tail).
    Tail is everything after the last boundary, still pending more characters.
    """
    out: list[str] = []
    start = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(buffer):
        end = match.end()
        segment = buffer[start:end].strip()
        if segment:
            out.append(segment)
        start = end
    tail = buffer[start:]
    return out, tail


@dataclass(slots=True)
class ConsultationRewriteResult:
    answer: str
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class ConsultationRAGResult:
    answer: str
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class ChitchatReplyResult:
    answer: str
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class ContextualIntentResult:
    intent_type: str
    consultation_query: str | None
    confidence: float
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class PrimaryRouteArbitrationResult:
    intent_type: str | None
    service_intent_code: str | None
    confidence: float
    reason: str | None
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class ServiceSlotExtractionResult:
    extracted_slots: dict[str, Any]
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class ServiceIntentRoutingResult:
    intent_code: str | None
    confidence: float
    extracted_slots: dict[str, Any]
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class DocumentQAPairsResult:
    pairs: list[tuple[str, str]]
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class DocumentTextCleanResult:
    cleaned_text: str
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class DocumentChunkTagResult:
    tags: list[str]
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class TurnQualityAuditResult:
    answer_accuracy_score: int
    answer_accuracy_reason: str
    intent_recognition_score: int
    intent_recognition_reason: str
    slot_extraction_score: int
    slot_extraction_reason: str
    humanization_score: int
    humanization_reason: str
    knowledge_gap: bool
    knowledge_gap_reason: str | None
    suggested_uncovered_question: str | None
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class UncoveredClusterSummaryResult:
    cluster_type: str
    suggested_question: str
    suggested_answer: str
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


@dataclass(slots=True)
class BusinessOpportunityInsightResult:
    is_opportunity: bool
    opportunity_type: str | None
    opportunity_name: str | None
    reason: str | None
    suggested_action: str | None
    confidence: float
    provider: str | None
    model: str | None
    strategy: str
    error: str | None = None


_CONTEXT_FOLLOW_UP_MARKERS = (
    "那",
    "那个",
    "这个",
    "呢",
    "还有",
    "要是",
    "如果",
    "那住店",
    "那不住店",
)
_SHORT_ATTRIBUTE_FOLLOW_UP_MARKERS = (
    "几点",
    "几时",
    "什么时候",
    "时间",
    "在哪里",
    "在哪",
    "哪里",
    "哪儿",
    "几楼",
    "多少钱",
    "怎么收费",
    "收费",
    "现在可以去吗",
    "现在能去吗",
    "现在开着吗",
    "现在还开吗",
    "现在营业吗",
    "现在能用吗",
    "现在可以用吗",
)
_WEAK_CONTEXT_USER_MESSAGES = (
    "好的",
    "好",
    "知道了",
    "明白了",
    "谢谢",
    "收到",
    "行",
    "嗯",
    "哦",
    "ok",
)

_WAITING_HINT_MESSAGES = (
    "我这边先帮您查一下，请稍等片刻。",
    "您稍等一下，我马上为您核对信息。",
    "好的，我正在帮您快速确认，请稍候。",
)

_NOT_FOUND_ANSWERS = (
    "这个问题我不太清楚，帮您转人工同事处理，请稍等。",
    "抱歉，这个我暂时不太确定，我帮您转人工同事进一步确认。",
    "这个问题我不太清楚，我先帮您联系人工同事，马上跟进您。",)

_CHITCHAT_FALLBACK_ANSWERS = (
    "在的，我是酒店智能助手，有需要我随时帮您。",
    "我是机器人助手，可以为您解答问题，也可以帮您转人工同事。",
    "不客气，能帮到您我很开心。还有其他需要吗？",
    "好的，收到。有需要随时告诉我。",
)

_BUSINESS_OPPORTUNITY_TYPE_LABELS: dict[str, str] = {
    "room_booking": "订房需求",
    "catering_order": "订餐送餐需求",
    "room_upgrade": "升级加购机会",
    "stay_extension": "续住延退机会",
    "transport_service": "接送与叫车需求",
    "laundry_service": "洗衣烘干需求",
    "complaint_recovery": "投诉补救机会",
    "manual_followup": "人工跟进机会",
    "other": "其他商机",
}

_BUSINESS_OPPORTUNITY_KEYWORD_RULES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "room_booking",
        ("订房", "预订", "预定", "开房", "房型", "订一间", "订个房", "住一晚"),
        "建议前台优先跟进订房线索，并提供可选房型与价格方案。",
    ),
    (
        "catering_order",
        ("订餐", "点餐", "送餐", "餐送", "外卖", "晚餐", "午餐", "早餐送"),
        "建议安排餐饮团队快速承接，并推荐高客单组合与活动套餐。",
    ),
    (
        "room_upgrade",
        ("升级", "换房", "套房", "更好房型", "高楼层", "大床房", "行政"),
        "建议推送升级方案，明确差价与权益，提升客单价。",
    ),
    (
        "stay_extension",
        ("续住", "延迟退房", "晚退房", "延住", "多住", "加住"),
        "建议优先确认可售库存并给出续住/延退价格，减少流失。",
    ),
    (
        "transport_service",
        ("叫车", "打车", "接机", "送机", "去机场", "接送"),
        "建议转接交通服务流程，确认时间地点并可推荐合作车队。",
    ),
    (
        "laundry_service",
        ("洗衣", "烘干", "洗烘", "衣服洗"),
        "建议引导洗衣服务下单，并同步收费与时效信息。",
    ),
    (
        "complaint_recovery",
        ("投诉", "不满意", "太差", "退款", "生气", "失望", "差评"),
        "建议进入服务补救流程，优先人工安抚并给出补偿方案。",
    ),
    (
        "manual_followup",
        ("人工", "真人", "经理", "前台", "转人工", "同事跟进"),
        "建议即时人工承接并记录需求，避免错失转化窗口。",
    ),
)


def _normalize_answer(value: str) -> str:
    return " ".join(value.split()).strip()


def _normalize_document_text(value: str) -> str:
    normalized = value.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _normalize_token(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _normalize_text(value: str) -> str:
    return re.sub(r"[\s，。！？；：、,.!?;:（）()\"'“”]+", "", value).casefold()


def _is_weak_context_message(value: str) -> bool:
    normalized = _normalize_text(value)
    if not normalized:
        return True
    if any(_normalize_text(item) == normalized for item in _WEAK_CONTEXT_USER_MESSAGES):
        return True

    # Support combined polite fillers like "好的谢谢".
    residue = normalized
    for token in sorted((_normalize_text(item) for item in _WEAK_CONTEXT_USER_MESSAGES), key=len, reverse=True):
        if not token:
            continue
        residue = residue.replace(token, "")

    return residue == ""


def _looks_like_short_attribute_follow_up(value: str) -> bool:
    normalized = _normalize_text(value)
    if not normalized:
        return False
    return any(_normalize_text(marker) in normalized for marker in _SHORT_ATTRIBUTE_FOLLOW_UP_MARKERS)


def _looks_like_context_follow_up(value: str) -> bool:
    normalized = _normalize_text(value)
    if not normalized:
        return False

    return any(_normalize_text(marker) in normalized for marker in _CONTEXT_FOLLOW_UP_MARKERS)


def _looks_like_current_time_follow_up(value: str) -> bool:
    normalized = _normalize_text(value)
    if not normalized:
        return False

    return (
        ("现在" in normalized and ("可以去" in normalized or "能去" in normalized or "开着" in normalized))
        or ("现在" in normalized and ("营业" in normalized or "能用" in normalized or "可以用" in normalized))
    )


def _safe_json_loads(value: str) -> Any:
    raw = value.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw)


def _deepseek_endpoint() -> str:
    base_url = settings.deepseek_base_url.rstrip("/")
    return f"{base_url}/chat/completions"


def _extract_deepseek_text(payload: dict[str, Any]) -> str | None:
    choices = payload.get("choices")
    if not isinstance(choices, list):
        return None

    for choice in choices:
        if not isinstance(choice, dict):
            continue

        message = choice.get("message")
        if isinstance(message, dict):
            content = message.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()

        delta = choice.get("delta")
        if isinstance(delta, dict):
            content = delta.get("content")
            if isinstance(content, str) and content.strip():
                return content.strip()

    return None


def _should_retry_runtime_error(message: str) -> bool:
    normalized = message.casefold()
    return any(
        token in normalized
        for token in (
            "_http_429",
            "_http_500",
            "_http_502",
            "_http_503",
            "_http_504",
            "network_error",
            "timed out",
            "timeout",
            "rate_limit",
        )
    )


def _sleep_with_backoff(attempt: int) -> None:
    base = max(0.05, float(settings.llm_retry_backoff_seconds))
    # add a tiny jitter to avoid synchronized retries
    jitter = random.uniform(0.0, 0.15)
    time.sleep(base * (2**attempt) + jitter)


def _deepseek_network_circuit_remaining_seconds() -> float:
    remaining = _DEEPSEEK_NETWORK_CIRCUIT_UNTIL_MONOTONIC - time.monotonic()
    return remaining if remaining > 0 else 0.0


def _open_deepseek_network_circuit(reason: str) -> None:
    global _DEEPSEEK_NETWORK_CIRCUIT_UNTIL_MONOTONIC
    cooldown_seconds = max(4.0, float(settings.llm_timeout_seconds))
    _DEEPSEEK_NETWORK_CIRCUIT_UNTIL_MONOTONIC = time.monotonic() + cooldown_seconds
    logger.warning(
        "DeepSeek network circuit opened for %.1fs, reason=%s",
        cooldown_seconds,
        reason,
    )


def _close_deepseek_network_circuit() -> None:
    global _DEEPSEEK_NETWORK_CIRCUIT_UNTIL_MONOTONIC
    _DEEPSEEK_NETWORK_CIRCUIT_UNTIL_MONOTONIC = 0.0


def _call_deepseek_chat_completion(
    prompt: str,
    *,
    model_name: str,
    temperature: float = 0.2,
    max_tokens: int = 512,
    timeout: float | None = None,
    max_attempts: int | None = None,
) -> str:
    circuit_remaining = _deepseek_network_circuit_remaining_seconds()
    if circuit_remaining > 0:
        raise RuntimeError(f"deepseek_network_circuit_open:{circuit_remaining:.2f}s")

    request_payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }

    effective_timeout = (
        float(timeout) if timeout is not None and timeout > 0 else float(settings.llm_timeout_seconds)
    )
    effective_max_attempts = max(
        1,
        int(max_attempts) if max_attempts is not None else int(settings.llm_retry_max_attempts),
    )
    last_error: RuntimeError | None = None

    for attempt in range(effective_max_attempts):
        request = Request(
            _deepseek_endpoint(),
            data=json.dumps(request_payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {settings.deepseek_api_key}",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=effective_timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            error = RuntimeError(f"deepseek_http_{exc.code}:{detail[:220]}")
            if attempt + 1 < effective_max_attempts and _should_retry_runtime_error(str(error)):
                last_error = error
                _sleep_with_backoff(attempt)
                continue
            raise error from exc
        except URLError as exc:
            error = RuntimeError(f"deepseek_network_error:{exc.reason}")
            _open_deepseek_network_circuit(str(error))
            if attempt + 1 < effective_max_attempts and _should_retry_runtime_error(str(error)):
                last_error = error
                break
            raise error from exc

        text = _extract_deepseek_text(payload)
        if text:
            _close_deepseek_network_circuit()
            return text

        error = RuntimeError("deepseek_empty_response")
        if attempt + 1 < effective_max_attempts:
            last_error = error
            _sleep_with_backoff(attempt)
            continue
        raise error

    if last_error is not None:
        raise last_error
    raise RuntimeError("deepseek_unknown_error")


def _call_qwen_text_completion(
    prompt: str,
    *,
    model_name: str = "qwen-plus",
    api_key: str,
    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature: float = 0.7,
    max_tokens: int = 180,
    timeout: float = 15.0,
) -> str:
    """
    Call DashScope OpenAI-compatible chat endpoint with a text-only Qwen model.
    Used for chitchat generation when DeepSeek is disabled.
    """
    endpoint = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    req = Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"qwen_http_{exc.code}:{body[:200]}") from exc
    except URLError as exc:
        raise RuntimeError(f"qwen_network_error:{exc.reason}") from exc

    try:
        text = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError) as exc:
        raise RuntimeError("qwen_empty_response") from exc
    return text.strip()


def _stream_deepseek_chat_completion(
    prompt: str,
    *,
    model_name: str,
    temperature: float = 0.25,
    max_tokens: int = 512,
    timeout: float | None = None,
):
    """
    Generator that yields text deltas from DeepSeek's SSE streaming API.
    Opens a single HTTP request (no retry) — callers pair this with a
    non-streaming fallback when the whole stream errors out.
    """
    circuit_remaining = _deepseek_network_circuit_remaining_seconds()
    if circuit_remaining > 0:
        raise RuntimeError(f"deepseek_network_circuit_open:{circuit_remaining:.2f}s")

    request_payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    effective_timeout = (
        float(timeout) if timeout is not None and timeout > 0 else float(settings.llm_timeout_seconds)
    )

    request = Request(
        _deepseek_endpoint(),
        data=json.dumps(request_payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {settings.deepseek_api_key}",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    try:
        resp = urlopen(request, timeout=effective_timeout)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"deepseek_http_{exc.code}:{detail[:220]}") from exc
    except URLError as exc:
        _open_deepseek_network_circuit(str(exc.reason))
        raise RuntimeError(f"deepseek_network_error:{exc.reason}") from exc

    try:
        for raw_line in resp:
            try:
                line = raw_line.decode("utf-8", errors="replace").strip()
            except Exception:
                continue
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                payload = json.loads(payload_str)
            except json.JSONDecodeError:
                continue
            try:
                delta = payload["choices"][0]["delta"].get("content") or ""
            except (KeyError, IndexError, TypeError, AttributeError):
                continue
            if delta:
                yield delta
    finally:
        try:
            resp.close()
        except Exception:
            pass
    _close_deepseek_network_circuit()


def _critical_tokens(standard_answer: str) -> list[str]:
    tokens: set[str] = set()
    tokens.update(re.findall(r"\d+(?::\d+)?", standard_answer))
    tokens.update(re.findall(r"[A-Za-z0-9][A-Za-z0-9_./-]{2,}", standard_answer))
    tokens.update(
        re.findall(
            r"[零一二两三四五六七八九十百千万]+(?:楼|层|点|分钟|小时|号|瓶|份|个|间|晚)",
            standard_answer,
        )
    )
    return sorted({token.strip() for token in tokens if token.strip()}, key=len, reverse=True)


def _validate_rewrite(standard_answer: str, rewritten_answer: str) -> str | None:
    standard_normalized = _normalize_answer(standard_answer)
    rewritten_normalized = _normalize_answer(rewritten_answer)

    if not rewritten_normalized:
        return "empty_rewrite_result"

    minimum_length = max(6, int(len(standard_normalized) * 0.35))
    if len(rewritten_normalized) < minimum_length:
        return "rewrite_too_short"

    rewritten_token_space = _normalize_token(rewritten_normalized)
    missing_tokens = [
        token
        for token in _critical_tokens(standard_normalized)
        if _normalize_token(token) not in rewritten_token_space
    ]
    if missing_tokens:
        return f"missing_critical_tokens:{','.join(missing_tokens[:3])}"

    return None


def _build_rewrite_prompt(user_message: str, standard_answer: str) -> str:
    return (
        "你是酒店 AI 客服的回复润色器。\n"
        "请把标准答案改写成自然、礼貌、亲切、可直接播报的中文回复。\n"
        "必须遵守：\n"
        "1. 只能基于标准答案，不得新增、猜测或篡改事实。\n"
        "2. 时间、数字、地点、政策必须与标准答案一致。\n"
        "3. 不要输出解释，不要输出多版本，不要项目符号。\n"
        "4. 只输出最终回复文本。\n"
        f"用户问题：{user_message.strip()}\n"
        f"标准答案：{standard_answer.strip()}\n"
        "请输出："
    )


def rewrite_consultation_answer(user_message: str, standard_answer: str) -> ConsultationRewriteResult:
    normalized_answer = _normalize_answer(standard_answer)
    deepseek_model = settings.deepseek_model.strip() or "deepseek-chat"

    if not normalized_answer:
        return ConsultationRewriteResult(
            answer="",
            provider=None,
            model=None,
            strategy="empty_standard_answer",
            error="empty_standard_answer",
        )

    prompt = _build_rewrite_prompt(user_message, normalized_answer)

    # ── Try DeepSeek first ──────────────────────────────────────────────────
    if settings.deepseek_api_key.strip():
        try:
            rewritten = _normalize_answer(
                _call_deepseek_chat_completion(
                    prompt,
                    model_name=deepseek_model,
                    temperature=0.2,
                    max_tokens=220,
                )
            )
            validation_error = _validate_rewrite(normalized_answer, rewritten)
            if validation_error is None and rewritten:
                return ConsultationRewriteResult(
                    answer=rewritten,
                    provider="deepseek",
                    model=deepseek_model,
                    strategy="deepseek_controlled_rewrite",
                    error=None,
                )
        except Exception as exc:  # pragma: no cover
            logger.warning("DeepSeek rewrite failed, trying Qwen: %s", exc)

    # ── Fallback: Qwen ──────────────────────────────────────────────────────
    _qwen_api_key = os.environ.get("QWEN_CHITCHAT_API_KEY", "").strip()
    _qwen_base_url = os.environ.get(
        "QWEN_CHITCHAT_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ).strip()
    _qwen_model = os.environ.get("QWEN_CHITCHAT_MODEL", "qwen-plus").strip()
    if _qwen_api_key:
        try:
            rewritten = _normalize_answer(
                _call_qwen_text_completion(
                    prompt,
                    model_name=_qwen_model,
                    api_key=_qwen_api_key,
                    base_url=_qwen_base_url,
                    temperature=0.4,
                    max_tokens=220,
                    timeout=8.0,
                )
            )
            validation_error = _validate_rewrite(normalized_answer, rewritten)
            if validation_error is None and rewritten:
                return ConsultationRewriteResult(
                    answer=rewritten,
                    provider="qwen",
                    model=_qwen_model,
                    strategy="qwen_controlled_rewrite",
                    error=None,
                )
        except Exception as exc:  # pragma: no cover
            logger.warning("Qwen rewrite failed: %s", exc)

    return ConsultationRewriteResult(
        answer=normalized_answer,
        provider=None,
        model=None,
        strategy="rewrite_fallback_original",
        error="no_llm_available",
    )


def _extract_semantic_summary_anchor(summary: str | None) -> str | None:
    if not summary:
        return None

    match = re.search(r"用户诉求[:：]([^；\n]+)", summary)
    if match is None:
        return None

    anchor = match.group(1).strip()
    return anchor or None


def _last_meaningful_history_user_message(history_turns: list[tuple[str, str]]) -> str | None:
    for user_text, _assistant_text in reversed(history_turns):
        cleaned = user_text.strip()
        if not cleaned:
            continue
        if _is_weak_context_message(cleaned):
            continue
        return cleaned
    return None


def _rule_based_contextual_query(
    user_message: str,
    history_turns: list[tuple[str, str]],
    semantic_memory_summary: str | None,
) -> str:
    current = user_message.strip()
    anchor = _last_meaningful_history_user_message(history_turns) or _extract_semantic_summary_anchor(
        semantic_memory_summary
    )

    if not anchor:
        return current

    normalized_current = _normalize_text(current)
    normalized_anchor = _normalize_text(anchor)

    stay_guest_follow_up = bool(re.search(r"住店(?:的)?客人", normalized_current))
    non_stay_guest_follow_up = bool(re.search(r"(?:不住店|非住店)(?:的)?客人", normalized_current))

    if stay_guest_follow_up and any(token in normalized_anchor for token in ("停车", "停车场", "车位", "泊车")):
        return "住店客人停车怎么收费"

    if non_stay_guest_follow_up and any(token in normalized_anchor for token in ("停车", "停车场", "车位", "泊车")):
        return "不住店客人停车怎么收费"

    return f"{anchor}；补充追问：{current}"


def _build_contextual_intent_prompt(
    *,
    user_message: str,
    history_turns: list[tuple[str, str]],
    semantic_memory_summary: str | None,
) -> str:
    history_lines = []
    for index, (user_text, assistant_text) in enumerate(history_turns[-8:], start=1):
        history_lines.append(f"{index}. 用户：{user_text}")
        history_lines.append(f"   助手：{assistant_text}")

    summary_text = semantic_memory_summary.strip() if semantic_memory_summary else "无"
    history_block = "\n".join(history_lines) if history_lines else "无历史对话"

    return (
        "你是酒店智能客服的上下文意图分析器。\n"
        "请根据历史多轮对话，理解用户当前这句是否是追问，并输出 JSON。\n"
        "要求：\n"
        "1. 只输出 JSON 对象，不要解释。\n"
        '2. 字段：intent_type(consultation/service/fallback), consultation_query(字符串或null), confidence(0~1)。\n'
        "3. 若是咨询追问，请把 consultation_query 改写成完整可检索问题。\n"
        "4. 不要输出思考过程。\n"
        f"语义记忆摘要：{summary_text}\n"
        f"历史对话：\n{history_block}\n"
        f"当前用户消息：{user_message.strip()}\n"
        "输出 JSON："
    )


def _build_chitchat_reply_prompt(
    *,
    user_message: str,
    history_turns: list[tuple[str, str]] | None = None,
    semantic_memory_summary: str | None = None,
) -> str:
    history_lines: list[str] = []
    for index, (user_text, assistant_text) in enumerate((history_turns or [])[-6:], start=1):
        history_lines.append(f"{index}. 用户：{user_text}")
        history_lines.append(f"   助手：{assistant_text}")

    history_block = "\n".join(history_lines) if history_lines else "无历史对话"
    summary_text = semantic_memory_summary.strip() if semantic_memory_summary else "无"

    return (
        "你是酒店电话客服系统中的闲聊助手。\n"
        "请针对用户当前这句话给出自然、礼貌、简短的中文回复。\n"
        "约束：\n"
        "1. 回复长度控制在 1~2 句。\n"
        "2. 不编造酒店政策、价格、营业时间等事实信息。\n"
        "3. 若用户明显在问业务问题，请温和引导其说明需求，不要强行闲聊。\n"
        "4. 不要输出思考过程。\n"
        f"语义记忆摘要：{summary_text}\n"
        f"历史对话：\n{history_block}\n"
        f"当前用户消息：{user_message.strip()}\n"
        "只输出最终回复："
    )


def generate_chitchat_reply(
    *,
    user_message: str,
    history_turns: list[tuple[str, str]] | None = None,
    semantic_memory_summary: str | None = None,
) -> ChitchatReplyResult:
    current = user_message.strip()
    if not current:
        return ChitchatReplyResult(
            answer=random.choice(_CHITCHAT_FALLBACK_ANSWERS),
            provider=None,
            model=None,
            strategy="empty_user_message_fallback",
            error="empty_user_message",
        )

    deepseek_model = settings.deepseek_model.strip() or "deepseek-chat"
    fallback_answer = random.choice(_CHITCHAT_FALLBACK_ANSWERS)

    prompt = _build_chitchat_reply_prompt(
        user_message=current,
        history_turns=history_turns,
        semantic_memory_summary=semantic_memory_summary,
    )

    # ── Try DeepSeek first ──────────────────────────────────────────────────
    if settings.deepseek_api_key.strip():
        try:
            answer = _normalize_answer(
                _call_deepseek_chat_completion(
                    prompt,
                    model_name=deepseek_model,
                    temperature=0.5,
                    max_tokens=180,
                )
            )
            if not answer:
                raise ValueError("empty_chitchat_answer")
            return ChitchatReplyResult(
                answer=answer,
                provider="deepseek",
                model=deepseek_model,
                strategy="deepseek_chitchat",
                error=None,
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("DeepSeek chitchat reply failed, trying Qwen: %s", exc)

    # ── Fallback: Qwen via DashScope OpenAI-compatible endpoint ────────────
    _qwen_api_key = os.environ.get("QWEN_CHITCHAT_API_KEY", "").strip()
    _qwen_base_url = os.environ.get(
        "QWEN_CHITCHAT_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ).strip()
    _qwen_model = os.environ.get("QWEN_CHITCHAT_MODEL", "qwen-plus").strip()
    if _qwen_api_key:
        try:
            answer = _normalize_answer(
                _call_qwen_text_completion(
                    prompt,
                    model_name=_qwen_model,
                    api_key=_qwen_api_key,
                    base_url=_qwen_base_url,
                    temperature=0.7,
                    max_tokens=180,
                )
            )
            if not answer:
                raise ValueError("empty_qwen_answer")
            return ChitchatReplyResult(
                answer=answer,
                provider="qwen",
                model=_qwen_model,
                strategy="qwen_chitchat",
                error=None,
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("Qwen chitchat reply failed: %s", exc)

    return ChitchatReplyResult(
        answer=fallback_answer,
        provider=None,
        model=None,
        strategy="template_fallback",
        error="no_llm_available",
    )


_INTENT_LABEL_MAP: dict[str, str] = {
    "deliver_items": "送物",
    "wakeup_appointment": "叫醒服务",
    "housekeeping_appointment": "打扫清洁",
    "repair": "维修报修",
}


def generate_service_completion_message(
    *,
    intent_code: str,
    slot_values: dict,
    fallback_message: str,
    timeout: float = 3.0,
) -> str:
    """
    Generate a natural-sounding service completion message using Qwen.
    Falls back to `fallback_message` if LLM is unavailable or too slow.

    Only called for intent codes where template output is mechanical
    (e.g. deliver_items, wakeup_appointment).
    """
    _qwen_api_key = os.environ.get("QWEN_CHITCHAT_API_KEY", "").strip()
    _qwen_base_url = os.environ.get(
        "QWEN_CHITCHAT_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ).strip()
    _qwen_model = os.environ.get("QWEN_CHITCHAT_MODEL", "qwen-plus").strip()

    if not _qwen_api_key:
        return fallback_message

    intent_label = _INTENT_LABEL_MAP.get(intent_code, intent_code)

    # Build a compact slot summary for the prompt
    slot_lines: list[str] = []
    for k, v in slot_values.items():
        if v is None or v == "" or k.startswith("_"):
            continue
        if isinstance(v, list):
            # items list: [{item_name, quantity, ...}, ...]
            parts = []
            for item in v:
                if isinstance(item, dict):
                    name = item.get("item_name") or item.get("name", "")
                    qty = item.get("quantity", 1)
                    if name:
                        parts.append(f"{qty}份{name}" if qty and qty != 1 else name)
            if parts:
                slot_lines.append(f"物品：{'、'.join(parts)}")
        else:
            label = {
                "delivery_time": "送达时间",
                "placement_location": "放置位置",
                "wakeup_time": "叫醒时间",
                "target_room_number": "房间号",
                "item_name": "物品",
                "allow_entry": "是否可进入",
                "request_time": "安排时间",
            }.get(k, k)
            slot_lines.append(f"{label}：{v}")

    slot_block = "\n".join(slot_lines) if slot_lines else "（无额外信息）"

    prompt = (
        "你是酒店语音助手，用一句自然流畅的口语（15~35字）向客人确认刚才安排好的服务。\n"
        "要求：\n"
        "1. 不要以'好的'开头（前面已有确认音）。\n"
        "2. 不要用冒号列举，要像人说话一样连贯。\n"
        "3. 结尾可加'请稍候'或'如有问题随时告诉我'之类的收尾语。\n"
        "4. 只输出最终回复，不要任何解释，不要使用英文单词。\n"
        "5. 必须表达服务【已经安排好】，用'已为您安排'或'已帮您安排'等已完成语气，"
        "不要用'帮您登记''稍后确认''我来帮您'等未完成或待办语气。\n\n"
        f"服务类型：{intent_label}\n"
        f"{slot_block}\n\n"
        "只输出最终回复："
    )

    try:
        answer = _normalize_answer(
            _call_qwen_text_completion(
                prompt,
                model_name=_qwen_model,
                api_key=_qwen_api_key,
                base_url=_qwen_base_url,
                temperature=0.6,
                max_tokens=80,
                timeout=timeout,
            )
        )
        if answer:
            logger.info("[completion_msg] intent=%s llm=%r", intent_code, answer)
            return answer
    except Exception as exc:
        logger.warning("[completion_msg] LLM failed (%s), using fallback", exc)

    return fallback_message


# ── Query decomposition ────────────────────────────────────────────────────────

@dataclass(slots=True)
class QueryDecomposeResult:
    sub_queries: list[str]   # decomposed sub-questions, each suitable for RAG lookup
    strategy: str            # "llm_decompose" | "fallback_original"
    error: str | None = None


def decompose_consultation_query(user_message: str, *, timeout: float = 4.0) -> QueryDecomposeResult:
    """
    Use a fast LLM call to split a compound user query into individual sub-questions,
    each suitable for independent RAG lookup.

    Only call this when both n-gram and embedding scores are low AND the message
    looks like it contains multiple topics. Falls back to [user_message] on any error.
    """
    _qwen_api_key = os.environ.get("QWEN_CHITCHAT_API_KEY", "").strip()
    _qwen_base_url = os.environ.get(
        "QWEN_CHITCHAT_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ).strip()
    _qwen_model = os.environ.get("QWEN_CHITCHAT_MODEL", "qwen-plus").strip()

    if not _qwen_api_key:
        return QueryDecomposeResult(sub_queries=[user_message], strategy="fallback_original", error="no_llm_key")

    prompt = (
        "你是酒店语音助手的查询理解模块。\n"
        "用户问了一个问题，请判断其中包含几个独立的咨询点，每个点用简短的中文问句表达（10字以内）。\n"
        "输出格式：每行一个子问题，不要编号，不要解释，不要其他内容。\n"
        "如果只有一个问题，只输出一行。\n\n"
        f"用户问题：{user_message.strip()}\n\n"
        "子问题列表："
    )

    try:
        raw = _call_qwen_text_completion(
            prompt,
            model_name=_qwen_model,
            api_key=_qwen_api_key,
            base_url=_qwen_base_url,
            temperature=0.1,
            max_tokens=80,
            timeout=timeout,
        )
        lines = [ln.strip().lstrip("•-–—·□▪▸").strip() for ln in raw.splitlines()]
        sub_queries = [ln for ln in lines if ln and len(ln) <= 30]
        if not sub_queries:
            return QueryDecomposeResult(sub_queries=[user_message], strategy="fallback_original", error="empty_llm_output")
        logger.info("[QueryDecompose] %r → %r", user_message, sub_queries)
        return QueryDecomposeResult(sub_queries=sub_queries, strategy="llm_decompose")
    except Exception as exc:
        logger.warning("[QueryDecompose] failed (%s), keeping original", exc)
        return QueryDecomposeResult(sub_queries=[user_message], strategy="fallback_original", error=str(exc))


def analyze_contextual_user_intent(
    *,
    user_message: str,
    history_turns: list[tuple[str, str]],
    semantic_memory_summary: str | None = None,
) -> ContextualIntentResult:
    current = user_message.strip()

    if not current:
        return ContextualIntentResult(
            intent_type="consultation",
            consultation_query=None,
            confidence=0.0,
            provider=None,
            model=None,
            strategy="rule_based_contextual_intent_fast_path",
            error="empty_user_message",
        )

    # Attribute follow-up (e.g. "几点啊") is handled via deterministic anchor rewriting.
    normalized_current = _normalize_text(current)
    is_short_attribute_follow_up = (
        _looks_like_short_attribute_follow_up(current)
        and (
            _looks_like_context_follow_up(current)
            or _looks_like_current_time_follow_up(current)
            or len(normalized_current) <= 4
        )
    )
    if history_turns and is_short_attribute_follow_up:
        return ContextualIntentResult(
            intent_type="consultation",
            consultation_query=_rule_based_contextual_query(current, history_turns, semantic_memory_summary),
            confidence=0.82,
            provider=None,
            model=None,
            strategy="rule_based_contextual_intent",
            error=None,
        )

    if not history_turns or not _looks_like_context_follow_up(current):
        return ContextualIntentResult(
            intent_type="consultation",
            consultation_query=current,
            confidence=0.9,
            provider=None,
            model=None,
            strategy="rule_based_contextual_intent_fast_path",
            error=None,
        )

    # During pytest we default to rule path unless tests explicitly patch PYTEST_CURRENT_TEST.
    if os.getenv("PYTEST_CURRENT_TEST"):
        return ContextualIntentResult(
            intent_type="consultation",
            consultation_query=_rule_based_contextual_query(current, history_turns, semantic_memory_summary),
            confidence=0.78,
            provider=None,
            model=None,
            strategy="rule_based_contextual_intent",
            error=None,
        )

    deepseek_model = settings.deepseek_model.strip() or "deepseek-chat"
    fallback_query = _rule_based_contextual_query(current, history_turns, semantic_memory_summary)

    if not settings.deepseek_api_key.strip():
        return ContextualIntentResult(
            intent_type="consultation",
            consultation_query=fallback_query,
            confidence=0.74,
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_missing_key_fallback",
            error="missing_deepseek_api_key",
        )

    prompt = _build_contextual_intent_prompt(
        user_message=current,
        history_turns=history_turns,
        semantic_memory_summary=semantic_memory_summary,
    )

    try:
        raw = _call_deepseek_chat_completion(prompt, model_name=deepseek_model, temperature=0.1, max_tokens=220)
    except Exception as exc:  # pragma: no cover
        logger.warning("DeepSeek contextual intent failed: %s", exc)
        return ContextualIntentResult(
            intent_type="consultation",
            consultation_query=fallback_query,
            confidence=0.72,
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_error_fallback",
            error=str(exc),
        )

    try:
        payload = _safe_json_loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("deepseek_invalid_json_object")

        intent_type = str(payload.get("intent_type") or "consultation").strip().casefold()
        if intent_type not in {"consultation", "service", "fallback"}:
            intent_type = "consultation"

        consultation_query_raw = payload.get("consultation_query")
        consultation_query: str | None
        if isinstance(consultation_query_raw, str):
            consultation_query = consultation_query_raw.strip() or None
        else:
            consultation_query = None

        confidence_raw = payload.get("confidence")
        try:
            confidence = float(confidence_raw)
        except (TypeError, ValueError):
            confidence = 0.72
        confidence = max(0.0, min(1.0, confidence))

        if intent_type == "consultation" and not consultation_query:
            consultation_query = fallback_query

        return ContextualIntentResult(
            intent_type=intent_type,
            consultation_query=consultation_query,
            confidence=confidence,
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_contextual_intent",
            error=None,
        )
    except Exception as exc:
        logger.warning("DeepSeek contextual intent JSON parse failed: %s", exc)
        return ContextualIntentResult(
            intent_type="consultation",
            consultation_query=fallback_query,
            confidence=0.72,
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_invalid_response_fallback",
            error="deepseek_invalid_json_object",
        )


def _build_primary_route_arbitration_prompt(
    *,
    user_message: str,
    history_turns: list[tuple[str, str]] | None,
    semantic_memory_summary: str | None,
    route_scores: dict[str, float],
    service_candidates: list[dict[str, Any]],
    consultation_candidates: list[dict[str, Any]],
    transfer_candidates: list[dict[str, Any]],
) -> str:
    history_lines: list[str] = []
    for index, pair in enumerate((history_turns or [])[-6:], start=1):
        user_text, assistant_text = pair
        history_lines.append(f"{index}. 用户：{user_text}")
        history_lines.append(f"   助手：{assistant_text}")

    history_block = "\n".join(history_lines) if history_lines else "无历史对话"
    summary_text = semantic_memory_summary.strip() if semantic_memory_summary else "无"

    service_lines: list[str] = []
    for item in service_candidates[:6]:
        intent_code = str(item.get("intent_code") or "").strip()
        if not intent_code:
            continue
        intent_name = str(item.get("intent_name") or intent_code).strip()
        score_raw = item.get("score")
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            score = 0.0
        service_lines.append(f"- intent_code={intent_code}, intent_name={intent_name}, score={score:.3f}")

    consultation_lines: list[str] = []
    for item in consultation_candidates[:4]:
        title = str(item.get("title") or "").strip() or "未知咨询知识"
        source = str(item.get("source") or "qa_pair").strip()
        score_raw = item.get("score")
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            score = 0.0
        consultation_lines.append(f"- source={source}, title={title}, score={score:.3f}")

    transfer_lines: list[str] = []
    for item in transfer_candidates[:4]:
        title = str(item.get("title") or "").strip() or "未知转接知识"
        target = str(item.get("target_name") or "").strip() or "人工同事"
        score_raw = item.get("score")
        try:
            score = float(score_raw)
        except (TypeError, ValueError):
            score = 0.0
        transfer_lines.append(f"- title={title}, target_name={target}, score={score:.3f}")

    top_score_text = (
        f"service={float(route_scores.get('service', 0.0)):.3f}, "
        f"transfer={float(route_scores.get('transfer', 0.0)):.3f}, "
        f"consultation={float(route_scores.get('consultation', 0.0)):.3f}"
    )

    return (
        "你是酒店智能客服的主路由仲裁器。\n"
        "任务：在 consultation/transfer/service/fallback 四类中选择本轮最佳意图类型。\n"
        "判定原则：\n"
        "1. 用户明确要求“转接/转到/联系某部门”时优先 transfer。\n"
        "2. 用户是在提问酒店规则/事实信息时优先 consultation。\n"
        "3. 用户是在发起服务办理（送物/维修/叫醒等）时优先 service。\n"
        "4. 无法可靠判断时 fallback。\n"
        "5. 只输出 JSON 对象，不要解释，不要输出思考过程。\n"
        "输出字段：intent_type, service_intent_code, confidence, reason。\n"
        "- intent_type 只能是 consultation/transfer/service/fallback。\n"
        "- service_intent_code 仅当 intent_type=service 时填写候选 code，否则为 null。\n"
        "- confidence 取 0~1。\n"
        f"语义记忆摘要：{summary_text}\n"
        f"历史对话：\n{history_block}\n"
        f"当前用户消息：{user_message.strip()}\n"
        f"现有规则分数：{top_score_text}\n"
        "候选服务意图：\n"
        f"{chr(10).join(service_lines) if service_lines else '- 无'}\n"
        "候选咨询知识：\n"
        f"{chr(10).join(consultation_lines) if consultation_lines else '- 无'}\n"
        "候选转接知识：\n"
        f"{chr(10).join(transfer_lines) if transfer_lines else '- 无'}\n"
        "输出 JSON："
    )


def arbitrate_primary_route_with_llm(
    *,
    user_message: str,
    history_turns: list[tuple[str, str]] | None = None,
    semantic_memory_summary: str | None = None,
    route_scores: dict[str, float] | None = None,
    service_candidates: list[dict[str, Any]] | None = None,
    consultation_candidates: list[dict[str, Any]] | None = None,
    transfer_candidates: list[dict[str, Any]] | None = None,
) -> PrimaryRouteArbitrationResult:
    normalized_message = user_message.strip()
    deepseek_model = settings.deepseek_model.strip() or "deepseek-chat"

    if not normalized_message:
        return PrimaryRouteArbitrationResult(
            intent_type=None,
            service_intent_code=None,
            confidence=0.0,
            reason=None,
            provider=None,
            model=None,
            strategy="empty_user_message_fallback",
            error="empty_user_message",
        )

    if not settings.deepseek_api_key.strip():
        return PrimaryRouteArbitrationResult(
            intent_type=None,
            service_intent_code=None,
            confidence=0.0,
            reason=None,
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_missing_key_fallback",
            error="missing_deepseek_api_key",
        )

    safe_route_scores = route_scores if isinstance(route_scores, dict) else {}
    safe_service_candidates = service_candidates if isinstance(service_candidates, list) else []
    safe_consultation_candidates = consultation_candidates if isinstance(consultation_candidates, list) else []
    safe_transfer_candidates = transfer_candidates if isinstance(transfer_candidates, list) else []
    allowed_service_codes = {
        str(item.get("intent_code")).strip()
        for item in safe_service_candidates
        if isinstance(item, dict) and str(item.get("intent_code") or "").strip()
    }

    prompt = _build_primary_route_arbitration_prompt(
        user_message=normalized_message,
        history_turns=history_turns,
        semantic_memory_summary=semantic_memory_summary,
        route_scores=safe_route_scores,
        service_candidates=safe_service_candidates,
        consultation_candidates=safe_consultation_candidates,
        transfer_candidates=safe_transfer_candidates,
    )

    try:
        raw = _call_deepseek_chat_completion(
            prompt,
            model_name=deepseek_model,
            temperature=0.1,
            max_tokens=260,
        )
        payload = _safe_json_loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("deepseek_invalid_json_object")
    except ValueError:
        return PrimaryRouteArbitrationResult(
            intent_type=None,
            service_intent_code=None,
            confidence=0.0,
            reason=None,
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_invalid_response_fallback",
            error="deepseek_invalid_json_object",
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("DeepSeek primary-route arbitration failed: %s", exc)
        return PrimaryRouteArbitrationResult(
            intent_type=None,
            service_intent_code=None,
            confidence=0.0,
            reason=None,
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_error_fallback",
            error=str(exc),
        )

    intent_type = str(payload.get("intent_type") or "").strip().casefold()
    if intent_type not in {"consultation", "transfer", "service", "fallback"}:
        intent_type = ""

    service_intent_code = str(payload.get("service_intent_code") or "").strip()
    if intent_type != "service" or service_intent_code not in allowed_service_codes:
        service_intent_code = ""

    confidence_raw = payload.get("confidence")
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    reason_raw = payload.get("reason")
    reason = reason_raw.strip() if isinstance(reason_raw, str) and reason_raw.strip() else None

    return PrimaryRouteArbitrationResult(
        intent_type=intent_type or None,
        service_intent_code=service_intent_code or None,
        confidence=confidence,
        reason=reason,
        provider="deepseek",
        model=deepseek_model,
        strategy="deepseek_primary_route_arbitration",
        error=None,
    )


def _build_service_slot_extraction_prompt(
    *,
    intent_name: str,
    intent_code: str,
    user_message: str,
    schema_items: list[dict[str, Any]],
    existing_slot_values: dict[str, Any],
    history_turns: list[tuple[str, str]] | None,
    semantic_memory_summary: str | None,
    item_catalog_entries: list[dict[str, Any]] | None = None,
) -> str:
    schema_lines: list[str] = []
    for item in schema_items:
        slot_key = str(item.get("slot_key") or "").strip()
        if not slot_key:
            continue
        slot_name = str(item.get("slot_name") or slot_key).strip()
        slot_type = str(item.get("slot_type") or "text").strip()
        is_required = bool(item.get("is_required"))
        allow_llm_guess = bool(item.get("allow_llm_guess", True))
        is_multi_value = bool(item.get("is_multi_value", False))
        enum_options = [
            str(option).strip()
            for option in (item.get("enum_options") or [])
            if isinstance(option, str) and option.strip()
        ]
        validation_rules = [
            str(rule).strip()
            for rule in (item.get("validation_rules") or [])
            if isinstance(rule, str) and rule.strip()
        ]

        schema_lines.append(
            (
                f"- slot_key={slot_key}, slot_name={slot_name}, slot_type={slot_type}, "
                f"is_required={is_required}, allow_llm_guess={allow_llm_guess}, "
                f"is_multi_value={is_multi_value}, enum_options={enum_options}, "
                f"validation_rules={validation_rules}"
            )
        )

    history_lines: list[str] = []
    for index, pair in enumerate((history_turns or [])[-6:], start=1):
        user_text, assistant_text = pair
        history_lines.append(f"{index}. 用户：{user_text}")
        history_lines.append(f"   助手：{assistant_text}")

    history_block = "\n".join(history_lines) if history_lines else "无历史对话"
    summary_text = semantic_memory_summary.strip() if semantic_memory_summary else "无"
    item_catalog_block = "无"
    if item_catalog_entries:
        lines: list[str] = []
        for item in item_catalog_entries[:80]:
            if not isinstance(item, dict):
                continue
            item_name = str(item.get("item_name") or "").strip()
            if not item_name:
                continue
            aliases = [
                str(alias).strip()
                for alias in (item.get("aliases") or [])
                if isinstance(alias, str) and str(alias).strip()
            ][:20]
            option_values = [
                str(option).strip()
                for option in (item.get("option_values") or [])
                if isinstance(option, str) and str(option).strip()
            ][:20]
            lines.append(
                f"- item_name={item_name}, aliases={aliases or ['无']}, option_values={option_values or ['无']}"
            )
        if lines:
            item_catalog_block = "\n".join(lines)

    return (
        "你是酒店服务意图的槽位提取器。\n"
        "请根据给定槽位 schema，从当前用户消息中提取槽位值，并输出 JSON 对象。\n"
        "硬规则：\n"
        "1. 只能输出 schema 内存在的 slot_key。\n"
        "2. 不确定就填 null，禁止编造。\n"
        "3. 当 allow_llm_guess=false 时，除非用户当前消息明确表达，否则必须填 null。\n"
        "4. number 输出正整数；boolean 输出“是”或“否”；multi_select 输出字符串数组。\n"
        "5. 若槽位包含 item_name/items，必须从“物品词典候选”中选择最匹配的标准 item_name 输出；"
        "不要输出用户原话，不要输出词典外的新物品名。"
        "若可唯一确定，item_name 输出单个字符串；若有多个高匹配候选，item_name 输出候选字符串数组。\n"
        "6. 不要输出思考过程，不要输出额外说明。\n"
        f"服务意图：{intent_name} ({intent_code})\n"
        f"语义记忆摘要：{summary_text}\n"
        f"历史对话：\n{history_block}\n"
        f"当前已收集槽位：{existing_slot_values}\n"
        f"当前用户消息：{user_message.strip()}\n"
        f"物品词典候选：\n{item_catalog_block}\n"
        "槽位 schema：\n"
        f"{chr(10).join(schema_lines) if schema_lines else '- 无'}\n"
        "请输出 JSON 对象，格式如下：\n"
        '{"extracted_slots":{"slot_key_1":值或null,"slot_key_2":值或null}}'
    )


def _normalize_service_slot_payload(
    payload: dict[str, Any],
    *,
    schema_items: list[dict[str, Any]],
) -> dict[str, Any]:
    extracted_raw = payload.get("extracted_slots")
    candidate = extracted_raw if isinstance(extracted_raw, dict) else payload
    if not isinstance(candidate, dict):
        return {}

    allowed_slot_keys = {
        str(item.get("slot_key")).strip()
        for item in schema_items
        if isinstance(item, dict) and item.get("slot_key")
    }
    normalized: dict[str, Any] = {}
    for key, value in candidate.items():
        if not isinstance(key, str):
            continue
        normalized_key = key.strip()
        if not normalized_key or normalized_key not in allowed_slot_keys:
            continue
        normalized[normalized_key] = value
    return normalized


def extract_service_slots_with_llm(
    *,
    intent_name: str,
    intent_code: str,
    user_message: str,
    schema_items: list[dict[str, Any]],
    existing_slot_values: dict[str, Any] | None = None,
    history_turns: list[tuple[str, str]] | None = None,
    semantic_memory_summary: str | None = None,
    item_catalog_entries: list[dict[str, Any]] | None = None,
) -> ServiceSlotExtractionResult:
    normalized_message = user_message.strip()
    deepseek_model = settings.deepseek_model.strip() or "deepseek-chat"
    existing_values = existing_slot_values or {}

    if not normalized_message:
        return ServiceSlotExtractionResult(
            extracted_slots={},
            provider=None,
            model=None,
            strategy="empty_user_message_fallback",
            error="empty_user_message",
        )

    if not schema_items:
        return ServiceSlotExtractionResult(
            extracted_slots={},
            provider=None,
            model=None,
            strategy="empty_schema_fallback",
            error="empty_schema",
        )

    if not settings.deepseek_api_key.strip():
        return ServiceSlotExtractionResult(
            extracted_slots={},
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_missing_key_fallback",
            error="missing_deepseek_api_key",
        )

    prompt = _build_service_slot_extraction_prompt(
        intent_name=intent_name,
        intent_code=intent_code,
        user_message=normalized_message,
        schema_items=schema_items,
        existing_slot_values=existing_values,
        history_turns=history_turns,
        semantic_memory_summary=semantic_memory_summary,
        item_catalog_entries=item_catalog_entries,
    )

    try:
        raw = _call_deepseek_chat_completion(
            prompt,
            model_name=deepseek_model,
            temperature=0.1,
            max_tokens=420,
        )
        payload = _safe_json_loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("deepseek_invalid_json_object")
    except ValueError:
        return ServiceSlotExtractionResult(
            extracted_slots={},
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_invalid_response_fallback",
            error="deepseek_invalid_json_object",
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("DeepSeek service slot extraction failed: %s", exc)
        return ServiceSlotExtractionResult(
            extracted_slots={},
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_error_fallback",
            error=str(exc),
        )

    normalized_slots = _normalize_service_slot_payload(payload, schema_items=schema_items)
    return ServiceSlotExtractionResult(
        extracted_slots=normalized_slots,
        provider="deepseek",
        model=deepseek_model,
        strategy="deepseek_service_slot_extraction",
        error=None,
    )


def _build_service_intent_routing_prompt(
    *,
    user_message: str,
    intent_schemas: list[dict[str, Any]],
    history_turns: list[tuple[str, str]] | None,
    semantic_memory_summary: str | None,
) -> str:
    intent_lines: list[str] = []
    for item in intent_schemas:
        intent_code = str(item.get("intent_code") or "").strip()
        if not intent_code:
            continue

        intent_name = str(item.get("intent_name") or intent_code).strip()
        description = str(item.get("description") or "").strip()
        examples = [
            str(example).strip()
            for example in (item.get("example_utterances") or [])
            if isinstance(example, str) and example.strip()
        ][:8]
        schema_items = item.get("schema_items") if isinstance(item.get("schema_items"), list) else []
        schema_lines: list[str] = []
        for schema_item in schema_items:
            if not isinstance(schema_item, dict):
                continue
            slot_key = str(schema_item.get("slot_key") or "").strip()
            if not slot_key:
                continue
            slot_name = str(schema_item.get("slot_name") or slot_key).strip()
            slot_type = str(schema_item.get("slot_type") or "text").strip()
            required = bool(schema_item.get("is_required"))
            allow_llm_guess = bool(schema_item.get("allow_llm_guess", True))
            schema_lines.append(
                f"{slot_key}({slot_name}, type={slot_type}, required={required}, allow_llm_guess={allow_llm_guess})"
            )

        intent_lines.append(
            (
                f"- intent_code={intent_code}, intent_name={intent_name}, description={description or '无'}, "
                f"examples={examples or ['无']}, slots={schema_lines or ['无']}"
            )
        )

    history_lines: list[str] = []
    for index, pair in enumerate((history_turns or [])[-6:], start=1):
        user_text, assistant_text = pair
        history_lines.append(f"{index}. 用户：{user_text}")
        history_lines.append(f"   助手：{assistant_text}")

    history_block = "\n".join(history_lines) if history_lines else "无历史对话"
    summary_text = semantic_memory_summary.strip() if semantic_memory_summary else "无"

    return (
        "你是酒店客服系统的服务意图路由器。\n"
        "请判断当前用户消息是否命中某个服务意图，并同时提取该意图下已明确给出的槽位。\n"
        "必须遵守：\n"
        "1. intent_code 只能是候选列表里的值，若无法确定则输出 null。\n"
        "2. 只有命中服务意图时才输出 extracted_slots；否则输出空对象 {}。\n"
        "3. 不确定的槽位值填 null，不得编造。\n"
        "4. 只输出 JSON 对象，不要解释，不要输出思考过程。\n"
        "输出字段：intent_code, confidence(0~1), extracted_slots(对象)。\n"
        f"语义记忆摘要：{summary_text}\n"
        f"历史对话：\n{history_block}\n"
        f"当前用户消息：{user_message.strip()}\n"
        "服务意图候选：\n"
        f"{chr(10).join(intent_lines) if intent_lines else '- 无'}\n"
        "输出 JSON："
    )


def detect_service_intent_and_slots_with_llm(
    *,
    user_message: str,
    intent_schemas: list[dict[str, Any]],
    history_turns: list[tuple[str, str]] | None = None,
    semantic_memory_summary: str | None = None,
) -> ServiceIntentRoutingResult:
    normalized_message = user_message.strip()
    deepseek_model = settings.deepseek_model.strip() or "deepseek-chat"

    if not normalized_message:
        return ServiceIntentRoutingResult(
            intent_code=None,
            confidence=0.0,
            extracted_slots={},
            provider=None,
            model=None,
            strategy="empty_user_message_fallback",
            error="empty_user_message",
        )

    if not intent_schemas:
        return ServiceIntentRoutingResult(
            intent_code=None,
            confidence=0.0,
            extracted_slots={},
            provider=None,
            model=None,
            strategy="empty_intent_schema_fallback",
            error="empty_intent_schema",
        )

    if not settings.deepseek_api_key.strip():
        return ServiceIntentRoutingResult(
            intent_code=None,
            confidence=0.0,
            extracted_slots={},
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_missing_key_fallback",
            error="missing_deepseek_api_key",
        )

    prompt = _build_service_intent_routing_prompt(
        user_message=normalized_message,
        intent_schemas=intent_schemas,
        history_turns=history_turns,
        semantic_memory_summary=semantic_memory_summary,
    )

    try:
        raw = _call_deepseek_chat_completion(
            prompt,
            model_name=deepseek_model,
            temperature=0.1,
            max_tokens=560,
        )
        payload = _safe_json_loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("deepseek_invalid_json_object")
    except ValueError:
        return ServiceIntentRoutingResult(
            intent_code=None,
            confidence=0.0,
            extracted_slots={},
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_invalid_response_fallback",
            error="deepseek_invalid_json_object",
        )
    except Exception as exc:  # pragma: no cover
        logger.warning("DeepSeek service-intent routing failed: %s", exc)
        return ServiceIntentRoutingResult(
            intent_code=None,
            confidence=0.0,
            extracted_slots={},
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_error_fallback",
            error=str(exc),
        )

    allowed_intents: dict[str, list[dict[str, Any]]] = {}
    for item in intent_schemas:
        if not isinstance(item, dict):
            continue
        intent_code = str(item.get("intent_code") or "").strip()
        if not intent_code:
            continue
        schema_items = item.get("schema_items") if isinstance(item.get("schema_items"), list) else []
        allowed_intents[intent_code] = [schema_item for schema_item in schema_items if isinstance(schema_item, dict)]

    raw_intent_code = payload.get("intent_code")
    intent_code = str(raw_intent_code).strip() if isinstance(raw_intent_code, str) else ""
    if intent_code not in allowed_intents:
        intent_code = ""

    confidence_raw = payload.get("confidence")
    try:
        confidence = float(confidence_raw)
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    extracted_slots: dict[str, Any] = {}
    if intent_code:
        extracted_raw = payload.get("extracted_slots")
        extracted_payload = extracted_raw if isinstance(extracted_raw, dict) else {}
        extracted_slots = _normalize_service_slot_payload(
            extracted_payload,
            schema_items=allowed_intents.get(intent_code, []),
        )

    return ServiceIntentRoutingResult(
        intent_code=intent_code or None,
        confidence=confidence,
        extracted_slots=extracted_slots,
        provider="deepseek",
        model=deepseek_model,
        strategy="deepseek_service_intent_routing",
        error=None,
    )


def _build_consultation_generation_prompt(
    *,
    user_message: str,
    contexts: list[str],
    previous_user_message: str | None,
    previous_assistant_message: str | None,
    current_time_context: str,
) -> str:
    context_block = "\n\n".join(item.strip() for item in contexts if item.strip())
    previous_user = previous_user_message.strip() if previous_user_message else "无"
    previous_assistant = previous_assistant_message.strip() if previous_assistant_message else "无"

    return (
        "你是酒店 AI 管家。请基于给定知识片段回答用户问题。\n"
        "硬规则：\n"
        "1. 只能基于知识片段作答，不得编造。\n"
        "2. 只回答当前用户追问焦点，不要重复无关信息。\n"
        "3. 语气要自然、礼貌、亲和。\n"
        "4. 若知识片段无法支持结论，请明确说暂未检索到，不要硬答。\n"
        "5. 若用户在问“现在/现在可以去吗/现在开着吗”等即时可用性问题，"
        "要结合当前时间与知识片段中的时间信息判断；若证据不足，请明确无法判断。\n"
        "6. 不要输出思考过程。\n"
        f"当前系统时间（酒店本地）：{current_time_context}\n"
        f"上一轮用户：{previous_user}\n"
        f"上一轮助手：{previous_assistant}\n"
        f"当前用户：{user_message.strip()}\n"
        f"知识片段：\n{context_block}\n"
        "请直接输出给用户的话术："
    )


def _collect_streaming_consultation_answer(
    prompt: str,
    *,
    model_name: str,
    temperature: float,
    max_tokens: int,
    timeout: float,
    sink: Callable[[str], None],
) -> str:
    """
    Consume DeepSeek's streaming SSE, emit each complete sentence to `sink`
    as soon as it's formed, and return the fully concatenated answer.

    The sink is invoked from this thread — it must be non-blocking. If the
    sink raises, we log and keep streaming so the full answer is still
    returned for logging / persistence.
    """
    buffer = ""
    full_parts: list[str] = []
    try:
        for delta in _stream_deepseek_chat_completion(
            prompt,
            model_name=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        ):
            full_parts.append(delta)
            buffer += delta
            sentences, buffer = _flush_sentences(buffer)
            for sentence in sentences:
                try:
                    sink(sentence)
                except Exception as sink_exc:  # pragma: no cover - defensive
                    logger.warning("consultation sentence sink raised: %s", sink_exc)
    except Exception:
        # Propagate so the caller falls back to the non-streaming path /
        # fallback answer. Any partial sentences already delivered to the
        # sink stay with the client.
        raise

    tail = buffer.strip()
    if tail:
        try:
            sink(tail)
        except Exception as sink_exc:  # pragma: no cover
            logger.warning("consultation sentence sink tail raised: %s", sink_exc)

    return "".join(full_parts)


def generate_consultation_answer_from_context(
    user_message: str,
    contexts: list[str],
    *,
    fallback_answer: str,
    previous_user_message: str | None = None,
    previous_assistant_message: str | None = None,
    time_context_text: str | None = None,
) -> ConsultationRAGResult:
    fallback = _normalize_answer(fallback_answer) or random.choice(_NOT_FOUND_ANSWERS)
    deepseek_model = settings.deepseek_model.strip() or "deepseek-chat"
    current_time_context = (
        time_context_text.strip()
        if isinstance(time_context_text, str) and time_context_text.strip()
        else datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %z")
    )

    prompt = _build_consultation_generation_prompt(
        user_message=user_message,
        contexts=contexts,
        previous_user_message=previous_user_message,
        previous_assistant_message=previous_assistant_message,
        current_time_context=current_time_context,
    )

    sink = _consultation_sentence_sink.get()

    # ── Try DeepSeek first ──────────────────────────────────────────────────
    if settings.deepseek_api_key.strip():
        try:
            if sink is not None:
                answer = _normalize_answer(
                    _collect_streaming_consultation_answer(
                        prompt,
                        model_name=deepseek_model,
                        temperature=0.25,
                        max_tokens=260,
                        timeout=8.0,
                        sink=sink,
                    )
                )
                strategy = "deepseek_grounded_streaming"
            else:
                answer = _normalize_answer(
                    _call_deepseek_chat_completion(
                        prompt,
                        model_name=deepseek_model,
                        temperature=0.25,
                        max_tokens=260,
                        timeout=4.0,
                        max_attempts=1,
                    )
                )
                strategy = "deepseek_grounded_generation"
            if answer:
                return ConsultationRAGResult(
                    answer=answer,
                    provider="deepseek",
                    model=deepseek_model,
                    strategy=strategy,
                    error=None,
                )
            raise RuntimeError("deepseek_empty_response")
        except Exception as deepseek_exc:
            logger.warning("DeepSeek consultation generation failed, trying Qwen: %s", deepseek_exc)

    # ── Fallback: Qwen ──────────────────────────────────────────────────────
    _qwen_api_key = os.environ.get("QWEN_CHITCHAT_API_KEY", "").strip()
    _qwen_base_url = os.environ.get(
        "QWEN_CHITCHAT_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
    ).strip()
    _qwen_model = os.environ.get("QWEN_CHITCHAT_MODEL", "qwen-plus").strip()
    if _qwen_api_key:
        try:
            answer = _normalize_answer(
                _call_qwen_text_completion(
                    prompt,
                    model_name=_qwen_model,
                    api_key=_qwen_api_key,
                    base_url=_qwen_base_url,
                    temperature=0.3,
                    max_tokens=260,
                    timeout=6.0,
                )
            )
            if answer:
                if sink is not None:
                    # Push complete answer as a single chunk to the sink
                    try:
                        sink(answer)
                    except Exception:  # pragma: no cover
                        pass
                return ConsultationRAGResult(
                    answer=answer,
                    provider="qwen",
                    model=_qwen_model,
                    strategy="qwen_grounded_generation",
                    error=None,
                )
        except Exception as qwen_exc:
            logger.warning("Qwen consultation generation failed: %s", qwen_exc)

    return ConsultationRAGResult(
        answer=fallback,
        provider=None,
        model=None,
        strategy="no_llm_fallback",
        error="no_llm_available",
    )


def _parse_pairs_array(payload_text: str, *, error_code: str) -> list[tuple[str, str]]:
    try:
        payload = _safe_json_loads(payload_text)
    except Exception as exc:
        raise ValueError(error_code) from exc

    if not isinstance(payload, list):
        raise ValueError(error_code)

    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for item in payload:
        if not isinstance(item, dict):
            continue

        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if not question or not answer:
            continue

        key = f"{_normalize_text(question)}|{_normalize_text(answer)}"
        if key in seen:
            continue
        seen.add(key)
        pairs.append((question, answer))

    return pairs


def _parse_tag_array(payload_text: str, *, error_code: str) -> list[str]:
    try:
        payload = _safe_json_loads(payload_text)
    except Exception as exc:
        raise ValueError(error_code) from exc

    if not isinstance(payload, list):
        raise ValueError(error_code)

    tags: list[str] = []
    seen: set[str] = set()
    for item in payload:
        text = str(item).strip()
        if not text:
            continue
        normalized = _normalize_text(text)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        tags.append(text[:24])
        if len(tags) >= 12:
            break
    return tags


def _fallback_chunk_tags(content: str) -> list[str]:
    tags: list[str] = []
    seen: set[str] = set()

    def add_tag(value: str) -> None:
        text = value.strip()
        if not text:
            return
        normalized = _normalize_text(text)
        if not normalized or normalized in seen:
            return
        seen.add(normalized)
        tags.append(text[:24])
        if len(tags) >= 12:
            return

    normalized_content = _normalize_text(content)
    for token in ("spa", "wifi", "wlan", "gym", "ktv"):
        if token in normalized_content:
            add_tag(token.upper() if token != "spa" else "SPA")

    for matched in re.findall(r"[\u4e00-\u9fffA-Za-z0-9]{2,18}?(?:馆|室|池|场|房|厅|中心|乐园|区|桩|服务)", content):
        add_tag(matched)
        if len(tags) >= 12:
            break

    return tags


def _build_chunk_tag_prompt(content: str) -> str:
    return (
        "你是酒店知识打标助手。请基于文档片段提取 1~12 个检索标签。\n"
        "要求：\n"
        "1. 标签用于知识检索，尽量是设施名、服务名、核心实体词。\n"
        "2. 去掉无意义词，如“酒店”“咨询问题”“回复答案”。\n"
        "3. 标签尽量短，不超过 8 个汉字或 20 个英文字符。\n"
        "4. 只输出 JSON 数组，例如：[\"SPA\",\"健身房\",\"棋牌室\"]。\n"
        "5. 不要输出解释。\n"
        f"片段内容：\n{content}\n"
        "输出 JSON 数组："
    )


def extract_document_chunk_tags_with_llm(content: str) -> DocumentChunkTagResult:
    normalized_content = content.strip()
    deepseek_model = _deepseek_extraction_model()

    if not normalized_content:
        return DocumentChunkTagResult(
            tags=[],
            provider=None,
            model=None,
            strategy="empty_chunk_content",
            error="empty_chunk_content",
        )

    fallback_tags = _fallback_chunk_tags(normalized_content)
    if settings.llm_provider == "disabled":
        return DocumentChunkTagResult(
            tags=fallback_tags,
            provider=settings.llm_provider,
            model=None,
            strategy="llm_disabled_fallback",
            error="provider_disabled",
        )

    prompt = _build_chunk_tag_prompt(normalized_content)
    deepseek_error: str | None = None

    if settings.deepseek_api_key.strip():
        try:
            raw = _call_deepseek_chat_completion(
                prompt,
                model_name=deepseek_model,
                temperature=0.1,
                max_tokens=220,
            )
            tags = _parse_tag_array(raw, error_code="deepseek_invalid_json_array")
            return DocumentChunkTagResult(
                tags=tags,
                provider="deepseek",
                model=deepseek_model,
                strategy="deepseek_chunk_tag_extract",
                error=None,
            )
        except ValueError:
            deepseek_error = "deepseek_invalid_json_array"
        except Exception as exc:  # pragma: no cover
            deepseek_error = str(exc)
            logger.warning("DeepSeek chunk-tag extraction failed: %s", exc)
    else:
        deepseek_error = "missing_deepseek_api_key"

    fallback_strategy = "deepseek_error_fallback"
    if deepseek_error == "missing_deepseek_api_key":
        fallback_strategy = "deepseek_missing_key_fallback"
    elif deepseek_error == "deepseek_invalid_json_array":
        fallback_strategy = "deepseek_invalid_response_fallback"

    return DocumentChunkTagResult(
        tags=fallback_tags,
        provider="deepseek",
        model=deepseek_model,
        strategy=fallback_strategy,
        error=deepseek_error,
    )


def _build_document_clean_prompt(document_name: str, document_text: str) -> str:
    return (
        "你是酒店知识文本清洗助手。\n"
        "请对网页或文档抽取文本做“去噪+结构化整理”，并保持事实准确。\n"
        "必须遵守：\n"
        "1. 只基于原文，不编造信息。\n"
        "2. 删除菜单、导航、按钮、广告、版权、无意义标题等噪声。\n"
        "2.1 删除住客点评、热门城市列表、品牌推荐、站点页脚版权信息。\n"
        "3. 保留对问答有价值的信息：设施、时间、地点、规则、费用、联系方式、注意事项。\n"
        "4. 若原文存在“查看详情/更多”等字样但无具体内容，不要保留这些空信息。\n"
        "5. 输出为可读的纯文本，按主题分段，可使用“【标题】”组织结构。\n"
        "6. 不要输出解释或额外前后缀，只输出清洗后的最终文本。\n"
        f"文档名：{document_name}\n"
        f"原文内容：\n{document_text}\n"
        "请输出清洗后的文本："
    )


def clean_document_text_with_llm(document_name: str, document_text: str) -> DocumentTextCleanResult:
    normalized_source = _normalize_document_text(document_text)
    deepseek_model = _deepseek_extraction_model()

    if not normalized_source:
        return DocumentTextCleanResult(
            cleaned_text="",
            provider=None,
            model=None,
            strategy="empty_document_text",
            error="empty_document_text",
        )

    if settings.llm_provider == "disabled":
        logger.info("Skip document cleaning because llm provider is disabled. document=%s", document_name)
        return DocumentTextCleanResult(
            cleaned_text=normalized_source,
            provider=settings.llm_provider,
            model=None,
            strategy="llm_disabled_fallback",
            error="provider_disabled",
        )

    prompt = _build_document_clean_prompt(document_name, normalized_source)
    provider = _document_extract_provider()

    deepseek_error: str | None = None
    if provider in {"deepseek", "auto"}:
        if settings.deepseek_api_key.strip():
            try:
                cleaned = _normalize_document_text(
                    _call_deepseek_chat_completion(
                        prompt,
                        model_name=deepseek_model,
                        temperature=0.1,
                        max_tokens=2200,
                    )
                )
                if cleaned:
                    return DocumentTextCleanResult(
                        cleaned_text=cleaned,
                        provider="deepseek",
                        model=deepseek_model,
                        strategy="deepseek_document_clean",
                        error=None,
                    )
                raise RuntimeError("deepseek_empty_response")
            except Exception as exc:  # pragma: no cover
                logger.warning("DeepSeek document cleaning failed: %s", exc)
                deepseek_error = str(exc)
        elif provider == "deepseek":
            logger.warning(
                "DeepSeek key missing for document cleaning. document=%s model=%s",
                document_name,
                deepseek_model,
            )
            deepseek_error = "missing_deepseek_api_key"

    if provider == "deepseek" and deepseek_error is not None:
        fallback_strategy = (
            "deepseek_missing_key_fallback"
            if deepseek_error == "missing_deepseek_api_key"
            else "deepseek_error_fallback"
        )
        return DocumentTextCleanResult(
            cleaned_text=normalized_source,
            provider="deepseek",
            model=deepseek_model,
            strategy=fallback_strategy,
            error=deepseek_error,
        )

    return DocumentTextCleanResult(
        cleaned_text=normalized_source,
        provider="deepseek",
        model=deepseek_model,
        strategy="deepseek_missing_key_fallback",
        error="missing_deepseek_api_key",
    )


def _build_document_extract_prompt(document_name: str, document_text: str, max_pairs: int) -> str:
    return (
        "你是酒店知识库文档解析器。\n"
        "请从文档中抽取高质量问答对。\n"
        "要求：\n"
        "1. 只输出 JSON 数组。\n"
        "2. 每个元素格式：{\"question\":\"...\",\"answer\":\"...\"}。\n"
        "3. 问题要精炼清晰，不要口头语。\n"
        "4. 答案必须忠于原文，不编造。\n"
        f"5. 最多输出 {max_pairs} 条。\n"
        f"文档名：{document_name}\n"
        f"文档内容：\n{document_text}\n"
        "输出 JSON 数组："
    )


def _build_fact_extract_prompt(document_name: str, facts: list[str], max_pairs: int) -> str:
    facts_block = "\n".join(f"- {item}" for item in facts if item.strip())
    return (
        "你是酒店知识库结构化抽取器。\n"
        "请根据给定事实句生成问答对。\n"
        "只输出 JSON 数组，元素结构为 question/answer。\n"
        f"最多输出 {max_pairs} 条。\n"
        f"文档名：{document_name}\n"
        f"事实列表：\n{facts_block}\n"
        "输出 JSON 数组："
    )


def _build_polish_pairs_prompt(document_name: str, pairs: list[tuple[str, str]], max_pairs: int) -> str:
    source_lines = "\n".join(f"- Q:{q}\n  A:{a}" for q, a in pairs)
    return (
        "你是酒店知识运营编辑。\n"
        "请将给定问答对优化为更规范、自然的版本。\n"
        "只输出 JSON 数组，元素结构为 question/answer。\n"
        "不要增加原文不存在的事实。\n"
        f"最多输出 {max_pairs} 条。\n"
        f"文档名：{document_name}\n"
        f"待优化问答：\n{source_lines}\n"
        "输出 JSON 数组："
    )


def _document_extract_provider() -> str:
    provider = str(getattr(settings, "knowledge_extract_provider", "deepseek") or "").strip().casefold()
    if provider in {"deepseek", "auto"}:
        return provider
    return "deepseek"


def _deepseek_extraction_model() -> str:
    return (
        str(getattr(settings, "deepseek_extraction_model", "") or "").strip()
        or settings.deepseek_model.strip()
        or "deepseek-reasoner"
    )


def _run_deepseek_document_extract(
    prompt: str,
    *,
    invalid_json_error_code: str,
) -> tuple[list[tuple[str, str]] | None, str | None]:
    deepseek_model = _deepseek_extraction_model()
    if not settings.deepseek_api_key.strip():
        return None, "missing_deepseek_api_key"

    try:
        raw = _call_deepseek_chat_completion(
            prompt,
            model_name=deepseek_model,
            temperature=0.1,
            max_tokens=1200,
        )
        pairs = _parse_pairs_array(raw, error_code=invalid_json_error_code)
        return pairs, None
    except ValueError:
        return [], invalid_json_error_code
    except Exception as exc:  # pragma: no cover
        logger.warning("DeepSeek document extraction failed: %s", exc)
        return [], str(exc)


def extract_document_qa_pairs(
    document_name: str,
    document_text: str,
    *,
    max_pairs: int = 50,
) -> DocumentQAPairsResult:
    deepseek_model = _deepseek_extraction_model()

    if settings.llm_provider == "disabled":
        return DocumentQAPairsResult(
            pairs=[],
            provider=settings.llm_provider,
            model=None,
            strategy="llm_disabled_fallback",
            error="provider_disabled",
        )

    prompt = _build_document_extract_prompt(document_name, document_text, max_pairs=max_pairs)
    provider = _document_extract_provider()

    if provider in {"deepseek", "auto"}:
        ds_pairs, ds_error = _run_deepseek_document_extract(
            prompt,
            invalid_json_error_code="deepseek_invalid_json_array",
        )
        if ds_pairs is not None:
            if ds_error is None:
                pairs = ds_pairs
                if max_pairs > 0:
                    pairs = pairs[:max_pairs]
                return DocumentQAPairsResult(
                    pairs=pairs,
                    provider="deepseek",
                    model=deepseek_model,
                    strategy="deepseek_document_extract",
                    error=None,
                )
            if provider == "deepseek":
                strategy = (
                    "deepseek_invalid_response_fallback"
                    if ds_error == "deepseek_invalid_json_array"
                    else "deepseek_error_fallback"
                )
                return DocumentQAPairsResult(
                    pairs=[],
                    provider="deepseek",
                    model=deepseek_model,
                    strategy=strategy,
                    error=ds_error,
                )
        elif provider == "deepseek":
            return DocumentQAPairsResult(
                pairs=[],
                provider="deepseek",
                model=deepseek_model,
                strategy="deepseek_missing_key_fallback",
                error="missing_deepseek_api_key",
            )

    return DocumentQAPairsResult(
        pairs=[],
        provider="deepseek",
        model=deepseek_model,
        strategy="deepseek_missing_key_fallback",
        error="missing_deepseek_api_key",
    )


def extract_document_qa_pairs_from_facts(
    document_name: str,
    facts: list[str],
    *,
    max_pairs: int = 50,
) -> DocumentQAPairsResult:
    deepseek_model = _deepseek_extraction_model()

    if settings.llm_provider == "disabled":
        return DocumentQAPairsResult(
            pairs=[],
            provider=settings.llm_provider,
            model=None,
            strategy="llm_disabled_fallback",
            error="provider_disabled",
        )

    prompt = _build_fact_extract_prompt(document_name, facts, max_pairs=max_pairs)
    provider = _document_extract_provider()

    if provider in {"deepseek", "auto"}:
        ds_pairs, ds_error = _run_deepseek_document_extract(
            prompt,
            invalid_json_error_code="deepseek_invalid_json_array",
        )
        if ds_pairs is not None:
            if ds_error is None:
                pairs = ds_pairs
                if max_pairs > 0:
                    pairs = pairs[:max_pairs]
                return DocumentQAPairsResult(
                    pairs=pairs,
                    provider="deepseek",
                    model=deepseek_model,
                    strategy="deepseek_document_extract_from_facts",
                    error=None,
                )
            if provider == "deepseek":
                strategy = (
                    "deepseek_invalid_response_fallback"
                    if ds_error == "deepseek_invalid_json_array"
                    else "deepseek_error_fallback"
                )
                return DocumentQAPairsResult(
                    pairs=[],
                    provider="deepseek",
                    model=deepseek_model,
                    strategy=strategy,
                    error=ds_error,
                )
        elif provider == "deepseek":
            return DocumentQAPairsResult(
                pairs=[],
                provider="deepseek",
                model=deepseek_model,
                strategy="deepseek_missing_key_fallback",
                error="missing_deepseek_api_key",
            )

    return DocumentQAPairsResult(
        pairs=[],
        provider="deepseek",
        model=deepseek_model,
        strategy="deepseek_missing_key_fallback",
        error="missing_deepseek_api_key",
    )


def polish_document_qa_pairs(
    document_name: str,
    pairs: list[tuple[str, str]],
    *,
    max_pairs: int = 50,
) -> DocumentQAPairsResult:
    deepseek_model = _deepseek_extraction_model()

    if settings.llm_provider == "disabled":
        return DocumentQAPairsResult(
            pairs=pairs[: max_pairs or None],
            provider=settings.llm_provider,
            model=None,
            strategy="llm_disabled_fallback",
            error="provider_disabled",
        )

    prompt = _build_polish_pairs_prompt(document_name, pairs, max_pairs=max_pairs)
    provider = _document_extract_provider()

    if provider in {"deepseek", "auto"}:
        ds_pairs, ds_error = _run_deepseek_document_extract(
            prompt,
            invalid_json_error_code="deepseek_invalid_json_array",
        )
        if ds_pairs is not None:
            if ds_error is None:
                polished = ds_pairs
                if max_pairs > 0:
                    polished = polished[:max_pairs]
                return DocumentQAPairsResult(
                    pairs=polished,
                    provider="deepseek",
                    model=deepseek_model,
                    strategy="deepseek_document_polish_pairs",
                    error=None,
                )
            if provider == "deepseek":
                strategy = (
                    "deepseek_invalid_response_fallback"
                    if ds_error == "deepseek_invalid_json_array"
                    else "deepseek_error_fallback"
                )
                return DocumentQAPairsResult(
                    pairs=pairs[: max_pairs or None],
                    provider="deepseek",
                    model=deepseek_model,
                    strategy=strategy,
                    error=ds_error,
                )
        elif provider == "deepseek":
            return DocumentQAPairsResult(
                pairs=pairs[: max_pairs or None],
                provider="deepseek",
                model=deepseek_model,
                strategy="deepseek_missing_key_fallback",
                error="missing_deepseek_api_key",
            )

    return DocumentQAPairsResult(
        pairs=pairs[: max_pairs or None],
        provider="deepseek",
        model=deepseek_model,
        strategy="deepseek_missing_key_fallback",
        error="missing_deepseek_api_key",
    )


def _to_int_score(value: Any, default: int) -> int:
    try:
        score = int(float(value))
    except (TypeError, ValueError):
        score = default
    return max(0, min(100, score))


def _to_bool(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1", "yes", "是", "有"}:
            return True
        if normalized in {"false", "0", "no", "否", "无"}:
            return False
    return default


def _to_float(value: Any, default: float, *, minimum: float = 0.0, maximum: float = 1.0) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError):
        score = default
    return max(minimum, min(maximum, score))


def _build_turn_quality_prompt(
    *,
    user_message: str,
    assistant_message: str,
    matched_intent: str,
    matched_intent_type: str,
    source: str,
    expected_answer: str | None,
    expected_slots: list[str] | None,
    slot_values: dict[str, Any] | None,
    missing_slots: list[str] | None,
    service_state: str | None,
) -> str:
    return (
        "你是酒店客服质检官，请对单轮对话质检并输出 JSON 对象。\n"
        "字段：\n"
        "answer_accuracy_score, answer_accuracy_reason,\n"
        "intent_recognition_score, intent_recognition_reason,\n"
        "slot_extraction_score, slot_extraction_reason,\n"
        "humanization_score, humanization_reason,\n"
        "knowledge_gap, knowledge_gap_reason, suggested_uncovered_question。\n"
        "只输出 JSON 对象，不要解释。\n"
        f"用户消息：{user_message}\n"
        f"助手回复：{assistant_message}\n"
        f"命中意图：{matched_intent}\n"
        f"意图类型：{matched_intent_type}\n"
        f"命中来源：{source}\n"
        f"期望答案：{expected_answer or '无'}\n"
        f"期望槽位：{expected_slots or []}\n"
        f"已提取槽位：{slot_values or {}}\n"
        f"缺失槽位：{missing_slots or []}\n"
        f"服务状态：{service_state or '无'}\n"
        "输出 JSON："
    )


def _default_turn_quality_result(
    *,
    user_message: str,
    strategy: str,
    provider: str,
    model: str,
    error: str | None,
    knowledge_gap: bool,
) -> TurnQualityAuditResult:
    return TurnQualityAuditResult(
        answer_accuracy_score=68,
        answer_accuracy_reason="未启用模型质检，使用保守默认评分。",
        intent_recognition_score=72,
        intent_recognition_reason="未启用模型质检，使用保守默认评分。",
        slot_extraction_score=70,
        slot_extraction_reason="未启用模型质检，使用保守默认评分。",
        humanization_score=68,
        humanization_reason="未启用模型质检，使用保守默认评分。",
        knowledge_gap=knowledge_gap,
        knowledge_gap_reason="当前轮次建议纳入人工复核。" if knowledge_gap else "",
        suggested_uncovered_question=user_message if knowledge_gap else "",
        provider=provider,
        model=model,
        strategy=strategy,
        error=error,
    )


def _quality_model_name() -> str:
    configured = settings.deepseek_model.strip() or "deepseek-chat"
    # Quality evaluation prefers non-reasoning model for latency and stability.
    if "reasoner" in configured.casefold():
        return "deepseek-chat"
    return configured


def audit_conversation_turn_quality(
    *,
    user_message: str,
    assistant_message: str,
    matched_intent: str,
    matched_intent_type: str,
    source: str,
    expected_answer: str | None = None,
    expected_slots: list[str] | None = None,
    slot_values: dict[str, Any] | None = None,
    missing_slots: list[str] | None = None,
    service_state: str | None = None,
) -> TurnQualityAuditResult:
    deepseek_model = _quality_model_name()

    if settings.llm_provider == "disabled":
        return _default_turn_quality_result(
            user_message=user_message,
            strategy="llm_disabled_fallback",
            provider=settings.llm_provider,
            model=deepseek_model,
            error="provider_disabled",
            knowledge_gap=True,
        )

    prompt = _build_turn_quality_prompt(
        user_message=user_message,
        assistant_message=assistant_message,
        matched_intent=matched_intent,
        matched_intent_type=matched_intent_type,
        source=source,
        expected_answer=expected_answer,
        expected_slots=expected_slots,
        slot_values=slot_values,
        missing_slots=missing_slots,
        service_state=service_state,
    )

    deepseek_error: str | None = None
    if settings.deepseek_api_key.strip():
        try:
            raw = _call_deepseek_chat_completion(
                prompt,
                model_name=deepseek_model,
                temperature=0.1,
                max_tokens=560,
            )
            payload = _safe_json_loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("deepseek_invalid_json_object")

            return TurnQualityAuditResult(
                answer_accuracy_score=_to_int_score(payload.get("answer_accuracy_score"), 75),
                answer_accuracy_reason=str(payload.get("answer_accuracy_reason") or ""),
                intent_recognition_score=_to_int_score(payload.get("intent_recognition_score"), 75),
                intent_recognition_reason=str(payload.get("intent_recognition_reason") or ""),
                slot_extraction_score=_to_int_score(payload.get("slot_extraction_score"), 75),
                slot_extraction_reason=str(payload.get("slot_extraction_reason") or ""),
                humanization_score=_to_int_score(payload.get("humanization_score"), 75),
                humanization_reason=str(payload.get("humanization_reason") or ""),
                knowledge_gap=_to_bool(payload.get("knowledge_gap"), False),
                knowledge_gap_reason=(str(payload.get("knowledge_gap_reason") or "") or None),
                suggested_uncovered_question=(str(payload.get("suggested_uncovered_question") or "") or None),
                provider="deepseek",
                model=deepseek_model,
                strategy="deepseek_turn_quality_audit",
                error=None,
            )
        except ValueError:
            deepseek_error = "deepseek_invalid_json_object"
            logger.warning("DeepSeek turn-quality audit returned invalid JSON.")
        except Exception as exc:  # pragma: no cover
            deepseek_error = str(exc)
            logger.warning("DeepSeek turn-quality audit failed: %s", exc)
    else:
        deepseek_error = "missing_deepseek_api_key"

    if deepseek_error == "missing_deepseek_api_key":
        return _default_turn_quality_result(
            user_message=user_message,
            strategy="deepseek_missing_key_fallback",
            provider="deepseek",
            model=deepseek_model,
            error=deepseek_error,
            knowledge_gap=True,
        )

    if deepseek_error == "deepseek_invalid_json_object":
        return _default_turn_quality_result(
            user_message=user_message,
            strategy="deepseek_invalid_response_fallback",
            provider="deepseek",
            model=deepseek_model,
            error=deepseek_error,
            knowledge_gap=True,
        )

    return _default_turn_quality_result(
        user_message=user_message,
        strategy="deepseek_error_fallback",
        provider="deepseek",
        model=deepseek_model,
        error=deepseek_error,
        knowledge_gap=True,
    )


def _build_uncovered_cluster_prompt(sample_questions: list[str], ask_count: int) -> str:
    question_block = "\n".join(f"- {item}" for item in sample_questions if item.strip())
    return (
        "你是酒店知识运营分析助手。请根据一组未覆盖问题做聚类总结。\n"
        "输出 JSON 对象，字段：cluster_type, suggested_question, suggested_answer。\n"
        "只输出 JSON，不要解释。\n"
        f"提问次数：{ask_count}\n"
        f"样本问题：\n{question_block}\n"
        "输出 JSON："
    )


def _default_cluster_summary(sample_questions: list[str]) -> tuple[str, str, str]:
    question = next((item.strip() for item in sample_questions if item.strip()), "该问题怎么办？")
    if not question.endswith(("？", "?")):
        question = f"{question}？"

    return (
        "未覆盖咨询",
        question,
        "您好，这个问题当前还没有形成统一标准答案，建议先转人工同事处理并补充知识库。",
    )


def summarize_uncovered_cluster(
    sample_questions: list[str],
    *,
    ask_count: int,
) -> UncoveredClusterSummaryResult:
    deepseek_model = _quality_model_name()
    default_cluster_type, default_question, default_answer = _default_cluster_summary(sample_questions)

    if settings.llm_provider == "disabled":
        return UncoveredClusterSummaryResult(
            cluster_type=default_cluster_type,
            suggested_question=default_question,
            suggested_answer=default_answer,
            provider=settings.llm_provider,
            model=deepseek_model,
            strategy="llm_disabled_fallback",
            error="provider_disabled",
        )

    prompt = _build_uncovered_cluster_prompt(sample_questions, ask_count)

    deepseek_error: str | None = None
    if settings.deepseek_api_key.strip():
        try:
            raw = _call_deepseek_chat_completion(
                prompt,
                model_name=deepseek_model,
                temperature=0.1,
                max_tokens=360,
            )
            payload = _safe_json_loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("deepseek_invalid_json_object")

            cluster_type = str(payload.get("cluster_type") or "").strip() or default_cluster_type
            suggested_question = str(payload.get("suggested_question") or "").strip() or default_question
            suggested_answer = str(payload.get("suggested_answer") or "").strip() or default_answer

            return UncoveredClusterSummaryResult(
                cluster_type=cluster_type,
                suggested_question=suggested_question,
                suggested_answer=suggested_answer,
                provider="deepseek",
                model=deepseek_model,
                strategy="deepseek_cluster_summary",
                error=None,
            )
        except ValueError:
            deepseek_error = "deepseek_invalid_json_object"
            logger.warning("DeepSeek uncovered-cluster summary returned invalid JSON.")
        except Exception as exc:  # pragma: no cover
            deepseek_error = str(exc)
            logger.warning("DeepSeek uncovered-cluster summary failed: %s", exc)
    else:
        deepseek_error = "missing_deepseek_api_key"

    if deepseek_error == "missing_deepseek_api_key":
        return UncoveredClusterSummaryResult(
            cluster_type=default_cluster_type,
            suggested_question=default_question,
            suggested_answer=default_answer,
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_missing_key_fallback",
            error=deepseek_error,
        )

    if deepseek_error == "deepseek_invalid_json_object":
        return UncoveredClusterSummaryResult(
            cluster_type=default_cluster_type,
            suggested_question=default_question,
            suggested_answer=default_answer,
            provider="deepseek",
            model=deepseek_model,
            strategy="deepseek_invalid_response_fallback",
            error=deepseek_error,
        )

    return UncoveredClusterSummaryResult(
        cluster_type=default_cluster_type,
        suggested_question=default_question,
        suggested_answer=default_answer,
        provider="deepseek",
        model=deepseek_model,
        strategy="deepseek_error_fallback",
        error=deepseek_error,
    )


def _build_business_opportunity_prompt(
    *,
    user_message: str,
    assistant_message: str,
    recognized_intent: str | None,
    root_cause_code: str | None,
    root_cause_analysis: str | None,
) -> str:
    category_schema = ", ".join(
        f"{code}({label})" for code, label in _BUSINESS_OPPORTUNITY_TYPE_LABELS.items()
    )
    return (
        "你是酒店运营增长分析助手，需要基于单轮对话判断是否存在可执行商机。\n"
        "商机定义：可推动营收、转化、复购、服务补救或人工跟进的线索。\n"
        "请输出 JSON 对象，字段：\n"
        "is_opportunity(boolean), opportunity_type(string), opportunity_name(string), "
        "reason(string), suggested_action(string), confidence(number 0~1)。\n"
        f"opportunity_type 必须来自：{category_schema}。\n"
        "如果不是商机：is_opportunity=false，其他字段可为空字符串，confidence 给 0~0.4。\n"
        "只输出 JSON 对象，不要解释。\n"
        f"用户消息：{user_message}\n"
        f"助手回复：{assistant_message}\n"
        f"识别意图：{recognized_intent or '未知'}\n"
        f"质检根因代码：{root_cause_code or '无'}\n"
        f"质检根因分析：{root_cause_analysis or '无'}\n"
        "输出 JSON："
    )


def _default_business_opportunity_result(
    *,
    user_message: str,
    assistant_message: str,
    recognized_intent: str | None,
    root_cause_code: str | None,
    strategy: str,
    provider: str | None,
    model: str | None,
    error: str | None,
) -> BusinessOpportunityInsightResult:
    normalized_text = _normalize_text(f"{user_message} {assistant_message}")

    for opportunity_type, keywords, suggested_action in _BUSINESS_OPPORTUNITY_KEYWORD_RULES:
        matched = [keyword for keyword in keywords if _normalize_text(keyword) in normalized_text]
        if not matched:
            continue

        label = _BUSINESS_OPPORTUNITY_TYPE_LABELS.get(opportunity_type, opportunity_type)
        confidence = min(0.93, 0.68 + len(matched) * 0.08)
        return BusinessOpportunityInsightResult(
            is_opportunity=True,
            opportunity_type=opportunity_type,
            opportunity_name=label,
            reason=f"命中线索词：{', '.join(matched[:4])}",
            suggested_action=suggested_action,
            confidence=confidence,
            provider=provider,
            model=model,
            strategy=strategy,
            error=error,
        )

    if root_cause_code in {"knowledge_not_covered", "vector_retrieval_failed"}:
        return BusinessOpportunityInsightResult(
            is_opportunity=True,
            opportunity_type="manual_followup",
            opportunity_name=_BUSINESS_OPPORTUNITY_TYPE_LABELS["manual_followup"],
            reason="用户诉求存在知识缺口或检索失败，需人工跟进防止流失。",
            suggested_action="建议客服主管分配人工跟进，并同步补齐知识后复测。",
            confidence=0.62,
            provider=provider,
            model=model,
            strategy=strategy,
            error=error,
        )

    if recognized_intent and ("预订" in recognized_intent or "订房" in recognized_intent):
        return BusinessOpportunityInsightResult(
            is_opportunity=True,
            opportunity_type="room_booking",
            opportunity_name=_BUSINESS_OPPORTUNITY_TYPE_LABELS["room_booking"],
            reason="会话意图识别为预订相关，具备转化可能。",
            suggested_action="建议在后续回复中直接给出房型与价格选项，推动下单。",
            confidence=0.58,
            provider=provider,
            model=model,
            strategy=strategy,
            error=error,
        )

    return BusinessOpportunityInsightResult(
        is_opportunity=False,
        opportunity_type=None,
        opportunity_name=None,
        reason="未命中明确商机信号。",
        suggested_action=None,
        confidence=0.2,
        provider=provider,
        model=model,
        strategy=strategy,
        error=error,
    )


def analyze_business_opportunity_from_turn(
    *,
    user_message: str,
    assistant_message: str,
    recognized_intent: str | None = None,
    root_cause_code: str | None = None,
    root_cause_analysis: str | None = None,
) -> BusinessOpportunityInsightResult:
    deepseek_model = _quality_model_name()
    prompt = _build_business_opportunity_prompt(
        user_message=user_message,
        assistant_message=assistant_message,
        recognized_intent=recognized_intent,
        root_cause_code=root_cause_code,
        root_cause_analysis=root_cause_analysis,
    )

    if settings.llm_provider == "disabled":
        return _default_business_opportunity_result(
            user_message=user_message,
            assistant_message=assistant_message,
            recognized_intent=recognized_intent,
            root_cause_code=root_cause_code,
            strategy="llm_disabled_keyword_fallback",
            provider=settings.llm_provider,
            model=deepseek_model,
            error="provider_disabled",
        )

    deepseek_error: str | None = None
    if settings.deepseek_api_key.strip():
        try:
            raw = _call_deepseek_chat_completion(
                prompt,
                model_name=deepseek_model,
                temperature=0.1,
                max_tokens=420,
            )
            payload = _safe_json_loads(raw)
            if not isinstance(payload, dict):
                raise ValueError("deepseek_invalid_json_object")

            is_opportunity = _to_bool(payload.get("is_opportunity"), False)
            raw_type = str(payload.get("opportunity_type") or "").strip()
            normalized_type = raw_type if raw_type in _BUSINESS_OPPORTUNITY_TYPE_LABELS else "other"
            opportunity_name = (
                str(payload.get("opportunity_name") or "").strip()
                or _BUSINESS_OPPORTUNITY_TYPE_LABELS.get(normalized_type, normalized_type)
            )
            reason = str(payload.get("reason") or "").strip() or "模型未提供原因。"
            suggested_action = str(payload.get("suggested_action") or "").strip()
            if is_opportunity and not suggested_action:
                suggested_action = "建议安排人工或业务同事跟进该线索，并记录后续转化结果。"

            return BusinessOpportunityInsightResult(
                is_opportunity=is_opportunity,
                opportunity_type=(normalized_type if is_opportunity else None),
                opportunity_name=(opportunity_name if is_opportunity else None),
                reason=reason,
                suggested_action=(suggested_action if is_opportunity else None),
                confidence=_to_float(
                    payload.get("confidence"),
                    0.75 if is_opportunity else 0.2,
                    minimum=0.0,
                    maximum=1.0,
                ),
                provider="deepseek",
                model=deepseek_model,
                strategy="deepseek_business_opportunity_insight",
                error=None,
            )
        except ValueError:
            deepseek_error = "deepseek_invalid_json_object"
            logger.warning("DeepSeek business-opportunity insight returned invalid JSON.")
        except Exception as exc:  # pragma: no cover
            deepseek_error = str(exc)
            logger.warning("DeepSeek business-opportunity insight failed: %s", exc)
    else:
        deepseek_error = "missing_deepseek_api_key"

    fallback_strategy = "deepseek_keyword_fallback"
    if deepseek_error == "missing_deepseek_api_key":
        fallback_strategy = "deepseek_missing_key_keyword_fallback"
    elif deepseek_error == "deepseek_invalid_json_object":
        fallback_strategy = "deepseek_invalid_response_keyword_fallback"

    return _default_business_opportunity_result(
        user_message=user_message,
        assistant_message=assistant_message,
        recognized_intent=recognized_intent,
        root_cause_code=root_cause_code,
        strategy=fallback_strategy,
        provider="deepseek",
        model=deepseek_model,
        error=deepseek_error,
    )


__all__ = [
    "ConsultationRAGResult",
    "ConsultationRewriteResult",
    "ChitchatReplyResult",
    "ContextualIntentResult",
    "BusinessOpportunityInsightResult",
    "DocumentChunkTagResult",
    "DocumentQAPairsResult",
    "ServiceIntentRoutingResult",
    "ServiceSlotExtractionResult",
    "TurnQualityAuditResult",
    "UncoveredClusterSummaryResult",
    "analyze_contextual_user_intent",
    "generate_chitchat_reply",
    "analyze_business_opportunity_from_turn",
    "audit_conversation_turn_quality",
    "extract_document_chunk_tags_with_llm",
    "extract_document_qa_pairs",
    "extract_document_qa_pairs_from_facts",
    "detect_service_intent_and_slots_with_llm",
    "extract_service_slots_with_llm",
    "generate_consultation_answer_from_context",
    "polish_document_qa_pairs",
    "rewrite_consultation_answer",
    "summarize_uncovered_cluster",
]
