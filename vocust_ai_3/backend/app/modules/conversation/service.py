from collections import OrderedDict
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path


import hashlib
import logging
import math
import re
import threading
from types import SimpleNamespace
from typing import Any

logger = logging.getLogger(__name__)
UTC = timezone.utc
from fastapi import HTTPException, status

from app.core.config import settings
from app.modules.knowledge.service import (
    _build_bailian_embeddings,
    detect_chunk_object_groups,
    detect_query_object_groups,
    get_document_chunk_effective_tags,
    get_rag_retrieval_profile,
    list_drafts,
    list_qa_pairs,
)
from app.modules.service_config.service import (
    get_retrieval_strategy_config,
    get_service_intent,
    get_slot_definition,
    list_intent_slot_bindings,
    list_item_catalog,
    list_service_intents,
)
from app.services.llm_gateway import (
    ConsultationRewriteResult,
    analyze_contextual_user_intent,
    arbitrate_primary_route_with_llm,
    decompose_consultation_query,
    detect_service_intent_and_slots_with_llm,
    extract_service_slots_with_llm,
    generate_chitchat_reply,
    generate_consultation_answer_from_context,
    generate_service_completion_message,
    rewrite_consultation_answer,
)
from app.storage.state_store import get_state_store, model_dump_jsonable
from app.schemas.conversation import (
    BotQuestionType,
    ConversationDebugInfo,
    ConversationDetailRead,
    ConversationIntentType,
    ConversationListResponse,
    ConversationSessionRecord,
    ConversationSource,
    ConversationStatus,
    ConversationTurnRecord,
    KnowledgeEvidenceRead,
    PendingActionRead,
    QueuedIntentRead,
    ServiceDialogueState,
    SimulatedActionRead,
    TestMessageRequest,
    TestMessageResponse,
    build_conversation_session_record,
    build_conversation_turn_record,
)
from app.schemas.knowledge import AnswerMode, DraftStatus, KnowledgeStatus, QACategory
from app.schemas.service_config import ItemCatalogRead, ServiceIntentRead

_session_store: dict[str, list[ConversationSessionRecord]] = {"demo-hotel": []}
_turn_store: dict[str, list[ConversationTurnRecord]] = {}
_LOCAL_BGE_MODEL = None
_LOCAL_BGE_MODEL_LOCK = threading.Lock()

# ── Dense-embedding content cache ────────────────────────────────────────────
# RAG QA retrieval re-embeds every published QA on every turn. Since the QA
# corpus rarely changes, we cache embeddings by SHA1(text) so only genuinely new
# texts pay the model-call cost. Key is (provider, sha1_hex) — provider is part
# of the key so switching EMBEDDING_PROVIDER doesn't pollute the cache.
# OrderedDict gives us O(1) LRU behaviour.
_EMBEDDING_CACHE_MAX_ENTRIES = 10_000
_embedding_cache: "OrderedDict[tuple[str, str], list[float]]" = OrderedDict()
_embedding_cache_lock = threading.Lock()


def _embedding_cache_key(provider: str, text: str) -> tuple[str, str]:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
    return (provider, digest)


def _embed_texts_cached(texts: list[str], provider: str) -> list[list[float]]:
    """
    Return embeddings for `texts` in input order, hitting an in-process cache
    for texts already seen. Empty strings map to [] to preserve the empty
    sentinel used by the existing retrieval code. On provider failure the
    return value is [] for every uncached text (same as the raw helpers
    returning None), so callers stay on the n-gram fallback path.
    """
    if not texts:
        return []

    results: list[list[float]] = [[] for _ in texts]
    missing_indices: list[int] = []
    missing_texts: list[str] = []
    missing_keys: list[tuple[str, str]] = []

    with _embedding_cache_lock:
        for idx, text in enumerate(texts):
            stripped = (text or "").strip()
            if not stripped:
                continue
            key = _embedding_cache_key(provider, stripped)
            cached = _embedding_cache.get(key)
            if cached is not None:
                # LRU touch
                _embedding_cache.move_to_end(key)
                results[idx] = cached
            else:
                missing_indices.append(idx)
                missing_texts.append(stripped)
                missing_keys.append(key)

    if not missing_texts:
        return results

    if provider == "bailian":
        fresh = _build_bailian_embeddings(missing_texts) or []
    elif provider == "local":
        fresh = _build_local_bge_embeddings(missing_texts) or []
    else:
        fresh = []

    if len(fresh) != len(missing_texts):
        # Provider failed or returned a short list — leave those slots empty
        # so the caller can fall back to n-gram scoring for them.
        return results

    with _embedding_cache_lock:
        for idx, key, vec in zip(missing_indices, missing_keys, fresh):
            if isinstance(vec, list) and vec:
                normalized = [float(v) for v in vec if isinstance(v, (int, float))]
                results[idx] = normalized
                _embedding_cache[key] = normalized
                _embedding_cache.move_to_end(key)
        # Enforce LRU cap
        while len(_embedding_cache) > _EMBEDDING_CACHE_MAX_ENTRIES:
            _embedding_cache.popitem(last=False)

    return results


def _resolve_local_embedding_model_path() -> Path:
    raw_path = Path(str(getattr(settings, "local_embedding_model_path", "models/bge-small-zh-v1.5") or "").strip())
    if raw_path.is_absolute():
        return raw_path
    backend_root = Path(__file__).resolve().parents[3]
    return (backend_root / raw_path).resolve()


def _load_local_bge_model():
    global _LOCAL_BGE_MODEL
    if _LOCAL_BGE_MODEL is not None:
        return _LOCAL_BGE_MODEL
    with _LOCAL_BGE_MODEL_LOCK:
        if _LOCAL_BGE_MODEL is not None:
            return _LOCAL_BGE_MODEL
        model_path = _resolve_local_embedding_model_path()
        try:
            from sentence_transformers import SentenceTransformer

            _LOCAL_BGE_MODEL = SentenceTransformer(str(model_path), device="cpu")
            logger.info("Loaded local embedding model from %s", model_path)
            return _LOCAL_BGE_MODEL
        except Exception as exc:
            logger.warning("Failed to load local embedding model from %s: %s", model_path, exc)
            return None


def _build_local_bge_embeddings(texts: list[str]) -> list[list[float]] | None:
    if not texts:
        return []
    model = _load_local_bge_model()
    if model is None:
        return None
    try:
        batch_size = max(1, int(getattr(settings, "local_embedding_batch_size", 16) or 16))
        vectors = model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        if hasattr(vectors, "tolist"):
            return vectors.tolist()
        return [list(row) for row in vectors]
    except Exception as exc:
        logger.warning("Local embedding encode failed: %s", exc)
        return None


def preload_embedding_model() -> bool:
    embedding_provider = str(getattr(settings, "embedding_provider", "local") or "").strip().casefold()
    if embedding_provider != "local":
        logger.info("Skip embedding preload because EMBEDDING_PROVIDER=%s", embedding_provider or "unknown")
        return False
    model = _load_local_bge_model()
    return model is not None

_STATE_STORE = get_state_store()
_CONVERSATION_STATE_LOCK = threading.RLock()
_CONVERSATION_STATE_NAMESPACE = "conversation"
_CONVERSATION_SESSION_STATE_KEY = "session_store"
_CONVERSATION_TURN_STATE_KEY = "turn_store"


def _hydrate_conversation_state() -> None:
    global _session_store, _turn_store

    raw_session_store = _STATE_STORE.load_json(
        _CONVERSATION_STATE_NAMESPACE,
        _CONVERSATION_SESSION_STATE_KEY,
        default=None,
    )
    if isinstance(raw_session_store, dict):
        loaded_sessions: dict[str, list[ConversationSessionRecord]] = {}
        for hotel_code, items in raw_session_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[ConversationSessionRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(ConversationSessionRecord(**item))
                except Exception:
                    continue
            loaded_sessions[hotel_code] = parsed_items
        _session_store = loaded_sessions

    raw_turn_store = _STATE_STORE.load_json(
        _CONVERSATION_STATE_NAMESPACE,
        _CONVERSATION_TURN_STATE_KEY,
        default=None,
    )
    if isinstance(raw_turn_store, dict):
        loaded_turns: dict[str, list[ConversationTurnRecord]] = {}
        for session_id, items in raw_turn_store.items():
            if not isinstance(session_id, str) or not isinstance(items, list):
                continue
            parsed_items: list[ConversationTurnRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(ConversationTurnRecord(**item))
                except Exception:
                    continue
            loaded_turns[session_id] = parsed_items
        _turn_store = loaded_turns


def _persist_conversation_state() -> None:
    with _CONVERSATION_STATE_LOCK:
        _STATE_STORE.save_json(
            _CONVERSATION_STATE_NAMESPACE,
            _CONVERSATION_SESSION_STATE_KEY,
            model_dump_jsonable(_session_store),
        )
        _STATE_STORE.save_json(
            _CONVERSATION_STATE_NAMESPACE,
            _CONVERSATION_TURN_STATE_KEY,
            model_dump_jsonable(_turn_store),
        )


_hydrate_conversation_state()

SERVICE_CONTINUE_STATES = {
    ServiceDialogueState.SLOT_FILLING,
    ServiceDialogueState.CLARIFYING,
    ServiceDialogueState.CONFIRMING,
}

AFFIRMATIVE_WORDS = ("好", "好的", "确认", "可以", "行", "没问题", "是", "对", "需要")
NEGATIVE_WORDS = ("不要", "不用", "不需要", "取消", "算了", "没了", "没有了")
MORE_HELP_ENDING_WORDS = ("没有其他了", "不需要更多帮助", "没有更多需要", "没有了谢谢", "不用了谢谢")
# Phrases that indicate the user is ready to end the call.  Matched anywhere in
# the utterance so "好的再见" / "就这样吧谢谢" / "挂了吧" all trigger.  Kept narrow
# so it does not collide with normal service/consultation content — e.g. "再见"
# is the only single-word entry, everything else needs a multi-char phrase.
CALL_END_KEYWORDS = (
    "再见",
    "拜拜",
    "挂了",
    "挂机",
    "挂断",
    "就这样吧",
    "就这样了",
    "先这样吧",
    "先这样了",
    "没别的了",
    "没什么了",
    "没其他了",
    "没事了谢谢",
    "不聊了",
    "我要挂",
    "先挂",
)
REPAIR_DEVICE_KEYWORDS = ("空调", "电视", "灯", "灯光", "门锁", "热水器", "马桶", "淋浴", "花洒", "电话")
REPAIR_ISSUE_KEYWORDS = (
    "不制冷",
    "不工作",
    "打不开",
    "坏了",
    "漏水",
    "不亮",
    "没反应",
    "异响",
    "堵了",
    "没热水",
    "不出水",
)
CLEANING_REQUEST_KEYWORDS = (
    "打扫",
    "清扫",
    "清洁",
    "保洁",
    "搞卫生",
    "做卫生",
    "收拾",
    "整理房间",
    "客房整理",
)
PLACEMENT_KEYWORDS = ("门口", "门外", "门把手", "前台", "房门口", "桌上", "沙发上")
ITEM_ALIAS_STRIP_PREFIXES = (
    "纯净",
    "矿泉",
    "瓶装",
    "饮用",
    "一次性",
    "客房",
    "酒店",
    "房间",
)
ITEM_REQUEST_PREFIXES = (
    "请",
    "麻烦你",
    "麻烦",
    "帮我",
    "给我",
    "我要",
    "我想要",
    "我想",
    "我需要",
    "需要",
    "想要",
    "送",
    "拿",
    "来",
    "再来",
    "再送",
)
ITEM_REQUEST_SUFFIXES = (
    "谢谢你",
    "谢谢",
    "可以吗",
    "好吗",
    "吧",
    "呀",
    "呢",
    "就行",
    "就可以",
)
ITEM_MENTION_STOP_WORDS = (
    "好的",
    "好",
    "可以",
    "行",
    "知道了",
    "麻烦了",
    "谢谢",
    "谢谢你",
)
ITEM_MATCH_NOISE_TOKENS = ("那个", "这个", "这种", "那种", "一个", "一种", "一下", "呀", "呢", "啊", "的")
ITEM_QUANTITY_CLASSIFIERS = (
    "瓶", "双", "个", "根", "份", "条", "包", "杯", "张", "支", "件",
    "床", "套", "只", "条", "盒", "袋", "桶", "罐", "片", "块", "卷", "本", "台",
)
ITEM_QUANTITY_CLASSIFIERS_PATTERN = "|".join(dict.fromkeys(ITEM_QUANTITY_CLASSIFIERS))
ITEM_GENERIC_SINGLE_CHAR_TOKENS = ("笔",)
ITEM_WATER_ALIAS_TOKENS = ("水", "矿泉水", "纯净水", "瓶装水", "饮用水")
ITEM_PEN_CONTEXT_TOKENS = (
    "笔",
    "水笔",
    "墨水笔",
    "圆珠笔",
    "签字笔",
    "中性笔",
    "铅笔",
    "马克笔",
    "荧光笔",
    "毛笔",
    "粉笔",
)
ITEM_FLOOR_TOWEL_CONTEXT_TOKENS = (
    "地上垫",
    "地垫",
    "脚垫",
    "垫脚",
    "浴室垫",
    "地上",
    "脚下",
)
ITEM_TERM_EQUIVALENT_GROUPS: tuple[tuple[str, ...], ...] = (
    ("水", "矿泉水", "纯净水", "瓶装水", "饮用水"),
    ("吹风机", "电吹风", "电吹风机", "吹风"),
    ("充电线", "数据线", "充电器线", "充电器"),
    ("拖鞋", "一次性拖鞋"),
    ("衣架", "衣服撑子", "衣撑子", "挂衣架", "衣服架", "撑衣架"),
    ("浴缸套", "浴缸膜", "浴缸薄膜", "一次性浴缸套", "一次性浴缸膜", "浴缸一次性薄膜", "洗澡的一次性薄膜"),
)
ITEM_GENERIC_QUERY_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "喝的": ("饮料", "饮品", "水"),
    "喝水": ("水", "饮用水"),
    "饮料": ("饮品", "水"),
    "饮品": ("饮料", "水"),
}
ITEM_TOKEN_COLLOQUIAL_REPLACEMENTS: dict[str, tuple[str, ...]] = {
    "套装": ("套装", "套", "包"),
    "一次性": ("一次性", ""),
    "儿童": ("儿童", "小孩", "小朋友", "宝宝"),
    "婴儿": ("婴儿", "宝宝", "小孩"),
    "男士": ("男士", "男用", "男生"),
    "女士": ("女士", "女用", "女生"),
    "凉拖鞋": ("凉拖鞋", "凉拖", "拖鞋"),
    "拖鞋": ("拖鞋", "拖"),
    "沐浴液": ("沐浴液", "沐浴露", "沐浴乳"),
    "儿童沐浴露": ("儿童沐浴露", "宝宝沐浴露", "儿童沐浴液"),
    "洗发水": ("洗发水", "洗头水"),
    "儿童洗发水": ("儿童洗发水", "宝宝洗发水", "儿童洗头水"),
    "卷纸": ("卷纸", "卫生纸", "手纸", "厕纸"),
    "抽纸": ("抽纸", "纸巾", "面巾纸"),
    "湿巾": ("湿巾", "湿纸巾"),
    "口罩": ("口罩", "医用口罩"),
    "创口贴": ("创口贴", "ok绷", "ok蹦"),
    "充电器": ("充电器", "充电头", "电源适配器"),
    "转换插头": ("转换插头", "转接头", "转换头"),
    "电吹风": ("电吹风", "吹风机"),
    "烧水壶": ("烧水壶", "热水壶", "电水壶"),
    "插排": ("插排", "排插", "插线板"),
    "体重秤": ("体重秤", "体重计"),
    "电子秤": ("电子秤", "电子称"),
    "一次性纸杯": ("一次性纸杯", "纸杯", "一次性杯子"),
    "U型枕": ("U型枕", "U形枕", "U枕", "颈枕"),
    "雨伞": ("雨伞", "伞"),
    "安全套": ("安全套", "避孕套", "套套"),
    "一次性马桶垫": ("一次性马桶垫", "马桶垫", "马桶套"),
    "一次性内裤": ("一次性内裤", "一次性裤衩", "一次性底裤"),
    "垃圾袋": ("垃圾袋", "垃圾袋子"),
    "防滑垫": ("防滑垫", "防滑地垫"),
}
ITEM_EXPLICIT_COLLOQUIAL_ALIASES: dict[str, tuple[str, ...]] = {
    "纯净水": ("矿泉水", "瓶装水", "饮用水", "喝的水", "喝的"),
    "牙具套装": ("牙刷牙膏", "牙具", "刷牙套装", "洗漱牙具"),
    "儿童牙具套装": ("儿童牙刷牙膏", "宝宝牙具", "小朋友牙具"),
    "洗漱用品套装": ("洗漱包", "洗漱用品", "洗护套装"),
    "儿童洗浴用品套装": ("儿童洗漱包", "宝宝洗护套装"),
    "浴缸套": ("浴缸膜", "浴缸一次性膜", "洗澡薄膜"),
    "抽纸": ("抽纸巾", "面巾纸"),
    "卷纸": ("卫生卷纸", "厕所纸"),
    "漱口水": ("口腔漱口水",),
    "刷牙杯": ("牙刷杯", "漱口杯"),
    "指甲钳": ("指甲剪",),
    "指甲锉": ("磨甲锉",),
    "挖耳勺": ("掏耳勺", "耳勺"),
    "充电线": ("数据线",),
    "转换插头": ("万能转换头",),
    "五号电池": ("5号电池", "AA电池"),
    "七号电池": ("7号电池", "AAA电池"),
    "A4纸": ("打印纸", "复印纸"),
    "熨烫机": ("挂烫机",),
    "驱蚊器": ("灭蚊器",),
    "花露水": ("驱蚊花露水",),
    "体重秤": ("称体重的",),
    "烧水壶": ("热水壶",),
    "插排": ("排插", "插线板"),
    "扑克牌": ("纸牌",),
    "咖啡伴侣": ("奶精",),
    "口罩": ("医用面罩",),
    "护理包": ("急救包", "医药包"),
    "碘伏棉签": ("消毒棉签",),
    "热水袋": ("暖水袋",),
    "空气净化器": ("净化器",),
    "电风扇": ("风扇",),
    "空调扇": ("冷风扇",),
    "排风扇": ("换气扇",),
    "抽湿机": ("除湿机",),
    "加湿器": ("空气加湿器",),
    "儿童椅": ("宝宝椅",),
    "儿童坐便器": ("宝宝坐便器",),
    "尿不湿": ("纸尿裤", "尿片"),
    "婴儿车": ("宝宝推车",),
    "透明胶带": ("胶带",),
    "双面胶带": ("双面胶",),
    "茶包": ("茶叶包",),
    "胶囊咖啡": ("咖啡胶囊",),
    "挂耳咖啡": ("挂耳式咖啡",),
    "速溶咖啡": ("冲泡咖啡",),
    "方便面": ("泡面",),
    "一次性雨衣": ("雨披",),
    "电蚊拍": ("灭蚊拍",),
    "拉拉裤": ("学步裤",),
    "安睡裤": ("夜用拉拉裤",),
    "酒精棉片": ("酒精棉", "消毒棉片"),
    "酒精湿巾": ("消毒湿巾",),
    "粘毛器": ("粘毛滚", "除毛器"),
    "地巾": ("地上垫那个毛巾", "地上垫的毛巾", "地垫毛巾", "脚垫毛巾", "浴室地垫毛巾"),
}
BOOLEAN_YES_TOKENS = ("是", "可以", "允许", "能", "要", "需要", "yes", "true")
BOOLEAN_NO_TOKENS = ("否", "不", "不要", "不用", "不需要", "不行", "no", "false")
CONSULTATION_FOLLOW_UP_MARKERS = (
    "那",
    "那住店",
    "住店呢",
    "住店的",
    "不住店呢",
    "这个呢",
    "那个呢",
    "还有呢",
    "那如果",
    "那要是",
    "那么",
    "附近",
    "附近的",
    "酒店附近",
    "酒店附近的",
    "呢",
)
PARKING_TOPIC_KEYWORDS = ("停车", "停车场", "停车位", "泊车")
SHORT_ATTRIBUTE_FOLLOW_UP_MARKERS = (
    "几点",
    "几时",
    "什么时候",
    "时间",
    "到几点",
    "几点开始",
    "几点结束",
    "在哪",
    "哪里",
    "哪儿",
    "附近",
    "附近的",
    "酒店附近",
    "酒店附近的",
    "在几楼",
    "几楼",
    "多少钱",
    "费用",
    "价格",
    "怎么收费",
    "现在可以去吗",
    "现在能去吗",
    "现在开着吗",
    "现在还开吗",
    "现在营业吗",
    "现在能用吗",
    "现在可以用吗",
    "电话",
    "联系方式",
)
CONSULTATION_PRICE_HINT_TOKENS = ("免费", "收费", "价格", "费用", "多少钱", "付费", "要钱")
CONSULTATION_TIME_HINT_TOKENS = ("几点", "几时", "什么时候", "时间", "营业", "开放")
CONSULTATION_LOCATION_HINT_TOKENS = ("在哪", "哪里", "哪儿", "几楼", "位置")
CONSULTATION_CONTACT_HINT_TOKENS = ("电话", "联系方式", "联系")
CONSULTATION_PASSWORD_HINT_TOKENS = ("密码", "pass", "password")
WIFI_ALIAS_HINT_TOKENS = ("wifi", "wi-fi", "无线网", "无线网络", "wlan")
WEAK_CONTEXT_USER_MESSAGES = (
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

CHITCHAT_DIRECT_TOKENS = (
    "你好",
    "您好",
    "哈喽",
    "在吗",
    "在不在",
    "你是谁",
    "你是机器人吗",
    "你是人工吗",
    "谢谢",
    "感谢",
    "辛苦了",
    "再见",
    "晚安",
)

CHITCHAT_NEGATIVE_BUSINESS_HINTS = (
    "送",
    "维修",
    "打扫",
    "叫醒",
    "订餐",
    "订房",
    "续住",
    "退房",
    "转接",
    "人工",
    "客服",
    "几点",
    "多少钱",
    "有没有",
    "是否",
    "可以提供",
)

OPTIONAL_SLOT_FOLLOW_UP_REASON_PREFIX = "optional_slot_follow_up:"
OPTIONAL_SLOT_SKIP_WORDS = ("跳过", "先跳过", "略过", "先不说", "不方便说", "不知道", "不清楚")
OPTIONAL_SLOT_SKIPPED_MARKER = "|skipped="
ITEM_OVER_LIMIT_REASON_PREFIX = "item_over_limit:"

MANUAL_HANDOFF_REQUEST_TOKENS = (
    "转人工",
    "人工客服",
    "真人客服",
    "人工同事",
    "转接人工",
    "我要人工",
    "给我转人工",
    "找人工",
)

TRANSFER_ACTION_HINT_TOKENS = (
    "转接",
    "转到",
    "转去",
    "帮我转",
    "给我转",
    "转",
    "接到",
    "接通",
    "联系",
)

EXPLICIT_TRANSFER_TARGET_HINTS = (
    "礼宾部",
    "礼宾",
    "前台",
    "客服",
    "客房部",
    "总机",
    "管家中心",
    "管家",
    "值班经理",
)

TRANSFER_CATEGORY_HINT_TOKENS = (
    "转接",
    "转人工",
    "人工客服",
    "真人客服",
    "转宾客",
    "转客服",
    "前台接线",
)

EXISTENCE_QUERY_MARKERS = (
    "有吗",
    "有没有",
    "有无",
    "是否有",
    "是否提供",
    "提供吗",
    "能用吗",
    "可以用吗",
)
EXISTENCE_NEGATIVE_PREFIXES = ("没有", "无", "不提供", "未提供", "不设", "未设", "暂无", "不支持")
EXISTENCE_POSITIVE_PREFIXES = ("有", "设有", "提供", "开放", "可用", "可使用", "可以使用", "能使用")
EXISTENCE_POSITIVE_HINTS = ("开放时间", "营业时间", "可前往", "可使用", "可以使用", "才能使用")

PENDING_ACTION_TRANSFER_TARGETS = ("客房部", "前台", "服务中心", "管家中心", "人工")
PENDING_ACTION_FORM_COMPLETION_MARKERS = (
    "填好了",
    "填写好了",
    "填完了",
    "填好啦",
    "写好了",
    "写完了",
    "已填好",
    "我填好了",
    "我写好了",
    "已经填写完成",
)
PENDING_ACTION_GENERIC_COMPLETION_MARKERS = (
    "好了",
    "完成了",
    "弄好了",
    "搞定了",
    "可以了",
    "办好了",
)

CHINESE_NUMBER_MAP = {
    "零": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}
CHINESE_PHONE_DIGIT_MAP = {
    "零": "0",
    "〇": "0",
    "○": "0",
    "Ｏ": "0",
    "一": "1",
    "壹": "1",
    "幺": "1",
    "二": "2",
    "贰": "2",
    "两": "2",
    "三": "3",
    "叁": "3",
    "四": "4",
    "肆": "4",
    "五": "5",
    "伍": "5",
    "六": "6",
    "陆": "6",
    "七": "7",
    "柒": "7",
    "八": "8",
    "捌": "8",
    "九": "9",
    "玖": "9",
}
PLATE_ALNUM_TRANSLATION_TABLE = str.maketrans(
    "０１２３４５６７８９ＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚ",
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
)
MAINLAND_PLATE_PATTERN = re.compile(
    r"([京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼][A-Z][A-Z0-9挂学警港澳领使]{5,6})"
)
ROOM_NUMBER_PATTERN = re.compile(r"([A-Z]?\d{2,6}[A-Z]?)")

HOTEL_LOCAL_TIMEZONE = timezone(timedelta(hours=8))
SERVICE_EXECUTION_MODE_COLLECT = "collect_and_execute"
SERVICE_EXECUTION_MODE_MANUAL_TRANSFER = "manual_transfer"
ROUTE_ARBITRATION_MIN_TOP_SCORE = 0.78
ROUTE_ARBITRATION_MAX_GAP = 0.12
ROUTE_ARBITRATION_TRANSFER_RISK_SCORE = 0.9
ROUTE_ARBITRATION_MIN_CONFIDENCE = 0.72
SERVICE_PERIODIC_SUMMARY_INTERVAL = 4
DELIVER_ITEMS_MERGE_DECISION_REASON = "deliver_items_merge_decision"
PENDING_DELIVER_ITEMS_SLOT_VALUES_KEY = "__pending_deliver_items_slot_values"


def _normalize_text(value: str) -> str:
    return re.sub(r"[\s，。！？；：、,.!?;:（）()\"'“”_\-—–]+", "", value).casefold()


def _hotel_local_now() -> datetime:
    return datetime.now(HOTEL_LOCAL_TIMEZONE)


def _hotel_local_time_context() -> str:
    now = _hotel_local_now()
    weekday_labels = ("周一", "周二", "周三", "周四", "周五", "周六", "周日")
    weekday_label = weekday_labels[now.weekday()]
    return f"{now.strftime('%Y-%m-%d %H:%M:%S')} (GMT+8, {weekday_label})"


def _retrieval_strategy_config(hotel_code: str):
    return get_retrieval_strategy_config(hotel_code)


def _normalized_token_tuple(values: list[str], fallback: tuple[str, ...]) -> tuple[str, ...]:
    if not values:
        return fallback

    normalized: list[str] = []
    seen: set[str] = set()
    for value in values:
        token = _normalize_text(value)
        if not token or token in seen:
            continue
        seen.add(token)
        normalized.append(token)

    return tuple(normalized) if normalized else fallback


def _existence_query_markers_for_hotel(hotel_code: str) -> tuple[str, ...]:
    config = _retrieval_strategy_config(hotel_code)
    return _normalized_token_tuple(config.existence_query_markers, EXISTENCE_QUERY_MARKERS)


def _existence_negative_prefixes_for_hotel(hotel_code: str) -> tuple[str, ...]:
    config = _retrieval_strategy_config(hotel_code)
    return _normalized_token_tuple(config.existence_negative_prefixes, EXISTENCE_NEGATIVE_PREFIXES)


def _existence_positive_prefixes_for_hotel(hotel_code: str) -> tuple[str, ...]:
    config = _retrieval_strategy_config(hotel_code)
    return _normalized_token_tuple(config.existence_positive_prefixes, EXISTENCE_POSITIVE_PREFIXES)


def _existence_positive_hints_for_hotel(hotel_code: str) -> tuple[str, ...]:
    config = _retrieval_strategy_config(hotel_code)
    return _normalized_token_tuple(config.existence_positive_hints, EXISTENCE_POSITIVE_HINTS)


def _object_alias_groups_normalized_for_hotel(hotel_code: str) -> dict[str, tuple[str, ...]]:
    config = _retrieval_strategy_config(hotel_code)
    normalized_groups: dict[str, tuple[str, ...]] = {}
    for group, aliases in config.object_alias_groups.items():
        group_key = group.strip()
        if not group_key:
            continue
        normalized_aliases = _normalized_token_tuple(aliases, ())
        if normalized_aliases:
            normalized_groups[group_key] = normalized_aliases
    return normalized_groups


def _build_ngrams(value: str, size: int = 2) -> set[str]:
    normalized = _normalize_text(value)

    if not normalized:
        return set()

    if len(normalized) <= size:
        return {normalized}

    return {normalized[index : index + size] for index in range(len(normalized) - size + 1)}


def _score_text_match(query: str, candidate: str) -> float:
    normalized_query = _normalize_text(query)
    normalized_candidate = _normalize_text(candidate)

    if not normalized_query or not normalized_candidate:
        return 0.0

    if normalized_query == normalized_candidate:
        return 1.0

    if normalized_query in normalized_candidate or normalized_candidate in normalized_query:
        return 0.92

    query_ngrams = _build_ngrams(normalized_query)
    candidate_ngrams = _build_ngrams(normalized_candidate)

    if not query_ngrams or not candidate_ngrams:
        return 0.0

    return len(query_ngrams & candidate_ngrams) / len(query_ngrams | candidate_ngrams)


def _looks_like_consultation_follow_up(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    if not normalized:
        return False

    if len(normalized) <= 18 and normalized.endswith("呢"):
        return True

    return len(normalized) <= 18 and any(
        _normalize_text(marker) in normalized for marker in CONSULTATION_FOLLOW_UP_MARKERS
    )


def _looks_like_short_attribute_follow_up(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    if not normalized:
        return False

    if len(normalized) > 14:
        return False

    return any(
        _normalize_text(marker) in normalized for marker in SHORT_ATTRIBUTE_FOLLOW_UP_MARKERS
    )


def _is_weak_context_user_message(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    if not normalized:
        return True

    weak_tokens = {_normalize_text(item) for item in WEAK_CONTEXT_USER_MESSAGES}
    if normalized in weak_tokens:
        return True

    return len(normalized) <= 8 and any(token in normalized for token in weak_tokens)


def _looks_like_manual_handoff_request(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    if not normalized:
        return False
    return any(_normalize_text(token) in normalized for token in MANUAL_HANDOFF_REQUEST_TOKENS)


def _transfer_target_candidates_for_hotel(hotel_code: str) -> list[str]:
    target_names: list[str] = [item for item in EXPLICIT_TRANSFER_TARGET_HINTS]

    for qa_item in list_qa_pairs(hotel_code).items:
        if _qa_category_value(qa_item) != QACategory.TRANSFER.value:
            continue

        target_name = str(getattr(qa_item, "transfer_target_name", "") or "").strip()
        if not target_name:
            continue

        target_names.append(target_name)
        if target_name.endswith("部") and len(target_name) > 1:
            target_names.append(target_name[:-1])

    deduped = _dedupe_texts([item for item in target_names if item.strip()])
    return sorted(deduped, key=len, reverse=True)


def _extract_explicit_transfer_target(hotel_code: str, user_message: str) -> str | None:
    normalized = _normalize_text(user_message)
    if not normalized:
        return None

    if not any(_normalize_text(token) in normalized for token in TRANSFER_ACTION_HINT_TOKENS):
        return None

    for target_name in _transfer_target_candidates_for_hotel(hotel_code):
        normalized_target = _normalize_text(target_name)
        if not normalized_target:
            continue
        if normalized_target in normalized:
            return target_name

    return None


def _build_route_candidate_scores(
    *,
    adjusted_service_score: float,
    best_transfer_score: float,
    best_consultation_score: float,
) -> dict[str, float]:
    return {
        "service": min(1.0, max(0.0, adjusted_service_score)),
        "transfer": min(1.0, max(0.0, best_transfer_score)),
        "consultation": min(1.0, max(0.0, best_consultation_score)),
    }


def _should_run_route_arbitration(user_message: str, route_scores: dict[str, float]) -> bool:
    if not route_scores:
        return False

    ranked = sorted(route_scores.items(), key=lambda item: item[1], reverse=True)
    top_score = ranked[0][1]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    score_gap = top_score - second_score

    normalized_message = _normalize_text(user_message)
    has_transfer_risk_signal = (
        any(_normalize_text(token) in normalized_message for token in TRANSFER_ACTION_HINT_TOKENS)
        or any(_normalize_text(token) in normalized_message for token in TRANSFER_CATEGORY_HINT_TOKENS)
    )
    top_route_is_transfer = ranked[0][0] == "transfer"

    return (
        top_score < ROUTE_ARBITRATION_MIN_TOP_SCORE
        or score_gap < ROUTE_ARBITRATION_MAX_GAP
        or (
            (top_route_is_transfer or has_transfer_risk_signal)
            and top_score < ROUTE_ARBITRATION_TRANSFER_RISK_SCORE
        )
    )


def _looks_like_chitchat(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    if not normalized:
        return False

    if any(_normalize_text(token) in normalized for token in MANUAL_HANDOFF_REQUEST_TOKENS):
        return False

    # If message contains strong business hints, keep routing to业务链路.
    if any(_normalize_text(token) in normalized for token in CHITCHAT_NEGATIVE_BUSINESS_HINTS):
        return False

    has_chitchat_signal = any(_normalize_text(token) in normalized for token in CHITCHAT_DIRECT_TOKENS)
    if has_chitchat_signal:
        return True

    return len(normalized) <= 4 and normalized in {
        _normalize_text("嗯"),
        _normalize_text("哦"),
        _normalize_text("好"),
        _normalize_text("好的"),
        _normalize_text("在"),
    }


def _extract_follow_up_subject(user_message: str) -> str | None:
    normalized = _normalize_text(user_message)
    if not normalized:
        return None

    if "不住店" in normalized or "非住店" in normalized:
        return "不住店客人"
    if "住店" in normalized:
        return "住店客人"

    return None


def _extract_previous_topic(previous_user_message: str) -> str | None:
    normalized = _normalize_text(previous_user_message)
    if any(_normalize_text(keyword) in normalized for keyword in PARKING_TOPIC_KEYWORDS):
        return "停车收费"
    return None


def _build_follow_up_topic_query(
    *,
    current_message: str,
    previous_user_message: str,
) -> str | None:
    subject = _extract_follow_up_subject(current_message)
    if not subject:
        return None

    topic = _extract_previous_topic(previous_user_message)
    if topic == "停车收费":
        return f"{subject}停车怎么收费"

    return f"{subject}相关规则"


def _build_contextual_consultation_query(
    session: ConversationSessionRecord,
    user_message: str,
) -> str:
    current_message = user_message.strip()
    previous_user_message = (session.last_user_message or "").strip()

    if not previous_user_message:
        return current_message

    if session.current_intent_type != ConversationIntentType.CONSULTATION:
        return current_message

    if not _looks_like_consultation_follow_up(current_message):
        if _looks_like_short_attribute_follow_up(current_message):
            return f"{previous_user_message}；补充追问：{current_message}"
        return current_message

    focused_query = _build_follow_up_topic_query(
        current_message=current_message,
        previous_user_message=previous_user_message,
    )
    if focused_query:
        return focused_query

    if current_message in previous_user_message or previous_user_message in current_message:
        return current_message

    return f"{previous_user_message}；补充追问：{current_message}"


SHORT_ATTRIBUTE_FOLLOW_UP_MARKERS_NORMALIZED = tuple(
    _normalize_text(marker) for marker in SHORT_ATTRIBUTE_FOLLOW_UP_MARKERS if marker
)
CONSULTATION_PRICE_HINT_TOKENS_NORMALIZED = tuple(
    _normalize_text(token) for token in CONSULTATION_PRICE_HINT_TOKENS if token
)
CONSULTATION_TIME_HINT_TOKENS_NORMALIZED = tuple(
    _normalize_text(token) for token in CONSULTATION_TIME_HINT_TOKENS if token
)
CONSULTATION_LOCATION_HINT_TOKENS_NORMALIZED = tuple(
    _normalize_text(token) for token in CONSULTATION_LOCATION_HINT_TOKENS if token
)
CONSULTATION_CONTACT_HINT_TOKENS_NORMALIZED = tuple(
    _normalize_text(token) for token in CONSULTATION_CONTACT_HINT_TOKENS if token
)
CONSULTATION_PASSWORD_HINT_TOKENS_NORMALIZED = tuple(
    _normalize_text(token) for token in CONSULTATION_PASSWORD_HINT_TOKENS if token
)
WIFI_ALIAS_HINT_TOKENS_NORMALIZED = tuple(
    _normalize_text(token) for token in WIFI_ALIAS_HINT_TOKENS if token
)
CONSULTATION_SEGMENT_CUE_TOKENS = (
    "几点",
    "几时",
    "什么时候",
    "时间",
    "在哪",
    "哪里",
    "哪儿",
    "几楼",
    "怎么",
    "如何",
    "有吗",
    "是否",
    "能否",
    "可以吗",
    "吗",
    "?",
    "？",
)
CONSULTATION_SEGMENT_CUE_TOKENS_NORMALIZED = tuple(
    _normalize_text(token) for token in CONSULTATION_SEGMENT_CUE_TOKENS if token
)
MEAL_QUERY_OBJECTS = ("早餐", "午餐", "晚餐", "早饭", "午饭", "晚饭")

# ── Compound-query detection ───────────────────────────────────────────────────
# Groups of topic words. A message that hits ≥2 words from the same group,
# or ≥1 word from each of ≥2 different groups, is considered a compound query
# candidate worth decomposing with an LLM before RAG matching.
_COMPOUND_TOPIC_GROUPS: tuple[tuple[str, ...], ...] = (
    ("早餐", "午餐", "晚餐", "早饭", "午饭", "晚饭", "宵夜", "下午茶"),
    ("停车", "车位", "停车场", "泊车"),
    ("游泳", "泳池", "游泳池"),
    ("健身", "健身房", "gym"),
    ("spa", "温泉", "按摩"),
    ("wifi", "网络", "密码", "上网"),
    ("退房", "入住", "check in", "check out", "离店"),
    ("早餐时间", "晚餐时间", "营业时间", "开放时间"),
)

_COMPOUND_MIN_CHARS = 8   # short utterances can't be compound


def _looks_like_compound_query(text: str) -> bool:
    """
    Heuristic: returns True when the message is long enough and mentions
    topics from ≥2 groups, or ≥2 distinct topics within the same group.
    Pure in-memory, zero latency.
    """
    if len(text.strip()) < _COMPOUND_MIN_CHARS:
        return False
    normalized = _normalize_text(text)
    hit_groups: list[int] = []
    for group_idx, group_words in enumerate(_COMPOUND_TOPIC_GROUPS):
        hits = sum(1 for w in group_words if _normalize_text(w) in normalized)
        if hits >= 2:
            # ≥2 words from same group (e.g. "早餐" + "晚餐") is enough
            return True
        if hits == 1:
            hit_groups.append(group_idx)
    return len(hit_groups) >= 2


def _contains_any_normalized_token(text: str, tokens: tuple[str, ...]) -> bool:
    return any(token and token in text for token in tokens)


def _looks_like_consultation_segment(segment: str) -> bool:
    normalized = _normalize_text(segment)
    if not normalized:
        return False
    return _contains_any_normalized_token(normalized, CONSULTATION_SEGMENT_CUE_TOKENS_NORMALIZED)


def _infer_consultation_attribute_key(normalized_query: str) -> str | None:
    if _contains_any_normalized_token(normalized_query, CONSULTATION_PASSWORD_HINT_TOKENS_NORMALIZED):
        return "password"
    if _contains_any_normalized_token(normalized_query, CONSULTATION_PRICE_HINT_TOKENS_NORMALIZED):
        return "price"
    if _contains_any_normalized_token(normalized_query, CONSULTATION_TIME_HINT_TOKENS_NORMALIZED):
        return "time"
    if _contains_any_normalized_token(normalized_query, CONSULTATION_LOCATION_HINT_TOKENS_NORMALIZED):
        return "location"
    if _contains_any_normalized_token(normalized_query, CONSULTATION_CONTACT_HINT_TOKENS_NORMALIZED):
        return "contact"
    return None


def _detect_query_object_groups(hotel_code: str, normalized_query: str) -> set[str]:
    alias_groups = _object_alias_groups_normalized_for_hotel(hotel_code)
    if not normalized_query or not alias_groups:
        return set()

    detected: set[str] = set()
    for group, aliases in alias_groups.items():
        if any(alias in normalized_query for alias in aliases):
            detected.add(group)
    return detected


def _consultation_query_candidates_for_matching(
    *,
    hotel_code: str,
    contextual_query: str,
    user_message: str,
) -> list[str]:
    base_query = contextual_query.strip() or user_message.strip()
    if not base_query:
        return []

    normalized_query = _normalize_text(base_query)
    if not normalized_query:
        return [base_query]

    candidates: list[str] = [base_query]
    attribute_key = _infer_consultation_attribute_key(normalized_query)
    is_short_query = len(normalized_query) <= 14

    if is_short_query:
        retrieval_strategy = _retrieval_strategy_config(hotel_code)
        object_groups = _detect_query_object_groups(hotel_code, normalized_query)

        for object_group in sorted(object_groups):
            templates = retrieval_strategy.object_query_expansion_templates.get(object_group, {})
            if attribute_key and attribute_key in templates:
                candidates.extend(templates.get(attribute_key, []))
            elif not attribute_key:
                candidates.extend(templates.get("general", []))

    if is_short_query and _contains_any_normalized_token(normalized_query, WIFI_ALIAS_HINT_TOKENS_NORMALIZED):
        if attribute_key == "password":
            candidates.extend(("wifi密码是多少", "无线网密码是多少", "房间wifi怎么连"))
        else:
            candidates.extend(("wifi密码是多少", "无线网密码是多少", "房间wifi怎么连", "wifi名称是什么"))

    # Existence-query normalization:
    # "附近有游泳池吗" -> "是否有游泳池/有没有游泳池/游泳池有吗"
    # Improves recall for consultation QA such as "咨询是否有游泳池".
    if (
        "有" in normalized_query
        and ("吗" in normalized_query or "么" in normalized_query or "是否" in normalized_query)
    ):
        existence_base = normalized_query
        for noise in ("请问", "酒店", "酒店里", "酒店内", "附近", "周边", "这里", "这边", "有", "吗", "么", "呢", "呀", "啊"):
            existence_base = existence_base.replace(noise, "")
        existence_base = existence_base.strip()
        if existence_base:
            candidates.extend(
                (
                    f"是否有{existence_base}",
                    f"有没有{existence_base}",
                    f"{existence_base}有吗",
                )
            )

    # Meal query normalization for common spoken variants:
    # "早餐去哪吃/晚餐在哪吃/晚饭在哪里吃/几点开始"
    for meal in MEAL_QUERY_OBJECTS:
        if meal not in normalized_query:
            continue
        if any(token in normalized_query for token in ("去哪吃", "在哪吃", "哪里吃", "哪儿吃", "哪里用餐")):
            candidates.extend(
                (
                    f"{meal}在哪里吃",
                    f"{meal}在哪个餐厅",
                    f"{meal}用餐地点",
                )
            )
        if any(token in normalized_query for token in ("几点", "几时", "什么时候", "时间", "营业", "开始", "结束")):
            candidates.extend(
                (
                    f"{meal}几点开始",
                    f"{meal}供应时间",
                    f"{meal}营业时间",
                )
            )

    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized_candidate = _normalize_text(candidate)
        if not normalized_candidate or normalized_candidate in seen:
            continue
        deduped.append(candidate.strip())
        seen.add(normalized_candidate)
        if len(deduped) >= 10:
            break

    return deduped


def _recent_turn_pairs_for_context(session_id: str, *, max_turns: int = 8) -> list[tuple[str, str]]:
    turns = _turn_store.get(session_id, [])
    if not turns:
        return []

    return [(item.user_message, item.assistant_message) for item in turns[-max_turns:]]


def _split_semantic_memory_entries(summary: str | None) -> list[str]:
    if not summary:
        return []

    return [item.strip() for item in summary.split("；") if item.strip()]


NOT_FOUND_REPLY_TEMPLATES = (
    "这个问题我不太清楚，帮您转人工同事处理，请稍等。",
    "抱歉，这个我暂时不太确定，我帮您转人工同事进一步确认。",
    "这个问题我不太清楚，我先帮您联系人工同事，马上跟进您。",
    "不好意思，这个我暂时答不上来，帮您转人工同事处理。",
    "这个问题我不太清楚，我帮您转人工同事确认一下，请稍等。",
)


def _knowledge_not_found_answer(seed_text: str | None = None) -> str:
    seed = _normalize_text(seed_text or "fallback_not_found") or "fallback_not_found"
    digest = hashlib.md5(seed.encode("utf-8")).hexdigest()
    index = int(digest[:8], 16) % len(NOT_FOUND_REPLY_TEMPLATES)
    return NOT_FOUND_REPLY_TEMPLATES[index]


def _normalize_phrase_tokens(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(_normalize_text(item) for item in values if item.strip())


PENDING_ACTION_FORM_COMPLETION_MARKERS_NORMALIZED = _normalize_phrase_tokens(PENDING_ACTION_FORM_COMPLETION_MARKERS)
PENDING_ACTION_GENERIC_COMPLETION_MARKERS_NORMALIZED = _normalize_phrase_tokens(PENDING_ACTION_GENERIC_COMPLETION_MARKERS)


def _build_semantic_memory_summary(
    *,
    current_summary: str | None,
    user_message: str,
    source: ConversationSource,
    knowledge_name: str | None,
) -> str | None:
    entries = _split_semantic_memory_entries(current_summary)

    if knowledge_name:
        normalized_knowledge_name = knowledge_name.strip()
        if normalized_knowledge_name:
            entries.append(f"主题:{normalized_knowledge_name[:42]}")

    normalized_user_message = user_message.strip()
    if normalized_user_message and not _is_weak_context_user_message(normalized_user_message):
        entries.append(f"用户诉求:{normalized_user_message[:42]}")

    if source == ConversationSource.SERVICE_FSM and normalized_user_message:
        entries.append(f"服务诉求:{normalized_user_message[:42]}")

    deduped: list[str] = []
    seen: set[str] = set()
    for entry in entries:
        normalized = _normalize_text(entry)
        if not normalized or normalized in seen:
            continue
        deduped.append(entry)
        seen.add(normalized)

    if not deduped:
        return None

    return "；".join(deduped[-8:])


def _build_pending_action_evidence(pending_action: PendingActionRead) -> list[KnowledgeEvidenceRead]:
    parts = []
    if pending_action.topic:
        parts.append(f"主题：{pending_action.topic}")
    if pending_action.target_name:
        parts.append(f"目标：{pending_action.target_name}")
    if pending_action.trigger_hint:
        parts.append(f"触发条件：{pending_action.trigger_hint}")
    content = "；".join(parts) if parts else "会话中识别到需跟进的待办动作。"

    return [
        KnowledgeEvidenceRead(
            source=pending_action.source,
            title="会话待办动作",
            content=content,
            score=pending_action.confidence,
            knowledge_id=None,
            knowledge_name=pending_action.topic,
        )
    ]


def _extract_pending_action_from_text(
    text: str,
    *,
    source: ConversationSource,
    confidence: float,
) -> PendingActionRead | None:
    if not text.strip():
        return None

    normalized = _normalize_text(text)
    if "转" not in normalized:
        return None

    has_form_completion_hint = any(
        marker in normalized for marker in ("填好", "填完", "填写", "写好", "写完", "已填", "完成")
    )
    has_prompting_phrase = any(
        phrase in text for phrase in ("如已", "如果已", "完成后", "请对我说", "请说", "可转", "请转")
    )
    if not has_form_completion_hint or not has_prompting_phrase:
        return None

    target_name = None
    for target in PENDING_ACTION_TRANSFER_TARGETS:
        if target in text:
            target_name = target
            break

    if target_name is None and "转人工" in text:
        target_name = "人工"

    topic = None
    if "洗衣" in text or "洗衣单" in text:
        topic = "洗衣服务"

    return PendingActionRead(
        action_type="transfer",
        target_name=target_name,
        topic=topic,
        trigger_hint="form_completed",
        source=source,
        confidence=max(0.6, min(1.0, confidence)),
        awaiting_confirmation=False,
    )


def _extract_pending_action_from_result(result: dict[str, Any]) -> PendingActionRead | None:
    matched_intent_type = result.get("matched_intent_type")
    if matched_intent_type != ConversationIntentType.CONSULTATION:
        return None

    source = result.get("source")
    if source not in {ConversationSource.RAG, ConversationSource.QA_PAIR, ConversationSource.DOCUMENT_DRAFT}:
        return None

    confidence = float(result.get("confidence", 0.0))
    texts: list[str] = []

    assistant_message = str(result.get("assistant_message", "")).strip()
    if assistant_message:
        texts.append(assistant_message)

    debug_payload = result.get("debug") or {}
    knowledge_evidences = debug_payload.get("knowledge_evidences") or []
    for item in knowledge_evidences:
        if not isinstance(item, dict):
            continue
        content = str(item.get("content", "")).strip()
        if content:
            texts.append(content)

    for text in texts:
        pending_action = _extract_pending_action_from_text(
            text,
            source=source,
            confidence=confidence,
        )
        if pending_action is not None:
            return pending_action

    return None


def _pending_action_trigger_score(user_message: str, pending_action: PendingActionRead) -> float:
    normalized = _normalize_text(user_message)
    if not normalized:
        return 0.0

    for marker in PENDING_ACTION_FORM_COMPLETION_MARKERS_NORMALIZED:
        if marker in normalized:
            return 0.95

    if any(marker in normalized for marker in ("填好", "填完", "写好", "写完", "完成")):
        return 0.86

    for marker in PENDING_ACTION_GENERIC_COMPLETION_MARKERS_NORMALIZED:
        if marker in normalized:
            return 0.66

    if pending_action.trigger_hint == "form_completed" and "好" == normalized:
        return 0.6

    return 0.0


def _pending_action_consultation_result(
    *,
    session: ConversationSessionRecord,
    user_message: str,
    answer: str,
    confidence: float,
    reply_strategy: str,
    pending_action: PendingActionRead | None,
) -> dict[str, Any]:
    knowledge_evidences = _build_pending_action_evidence(pending_action) if pending_action else []
    result = _consultation_result(
        session=session,
        user_message=user_message,
        matched_intent="consultation",
        source=ConversationSource.RAG,
        answer=answer,
        knowledge_id=None,
        knowledge_name=(pending_action.topic if pending_action else None),
        matched_question=None,
        confidence=max(0.01, min(1.0, confidence)),
        reply_strategy=reply_strategy,
        fallback_reason=None,
        llm_provider=None,
        llm_model=None,
        llm_error=None,
        knowledge_evidences=knowledge_evidences,
    )
    result["session_update"]["pending_action"] = pending_action
    return result


def _try_handle_pending_action_turn(
    session: ConversationSessionRecord,
    user_message: str,
) -> dict[str, Any] | None:
    pending_action = session.pending_action
    if pending_action is None or pending_action.action_type != "transfer":
        return None

    target_name = pending_action.target_name or "人工同事"
    topic_text = f"{pending_action.topic}" if pending_action.topic else "相关事项"

    if pending_action.awaiting_confirmation:
        if _looks_affirmative(user_message):
            return _pending_action_consultation_result(
                session=session,
                user_message=user_message,
                answer=f"收到，我现在为您转接{target_name}继续跟进{topic_text}，请稍候。",
                confidence=max(0.85, pending_action.confidence),
                reply_strategy="pending_action_transfer_execute",
                pending_action=None,
            )

        if _looks_negative(user_message):
            updated_pending_action = pending_action.model_copy(update={"awaiting_confirmation": False})
            return _pending_action_consultation_result(
                session=session,
                user_message=user_message,
                answer=f"明白，先不为您转接{target_name}。您需要时告诉我，我随时帮您处理。",
                confidence=0.82,
                reply_strategy="pending_action_confirm_cancelled",
                pending_action=updated_pending_action,
            )

    trigger_score = _pending_action_trigger_score(user_message, pending_action)
    if trigger_score < 0.6:
        return None

    if trigger_score >= 0.88:
        return _pending_action_consultation_result(
            session=session,
            user_message=user_message,
            answer=f"收到，我现在为您转接{target_name}继续跟进{topic_text}，请稍候。",
            confidence=max(0.86, pending_action.confidence),
            reply_strategy="pending_action_transfer_execute",
            pending_action=None,
        )

    confirmation_pending_action = pending_action.model_copy(update={"awaiting_confirmation": True})
    return _pending_action_consultation_result(
        session=session,
        user_message=user_message,
        answer=f"确认一下，您是说相关表单已经填写完成，需要我现在为您转接{target_name}吗？",
        confidence=0.74,
        reply_strategy="pending_action_confirm_guard",
        pending_action=confirmation_pending_action,
    )


def _rag_retrieval_query_candidates(
    *,
    session: ConversationSessionRecord,
    user_message: str,
    retrieval_query: str | None,
) -> list[str]:
    candidates: list[str] = []

    if retrieval_query and retrieval_query.strip():
        candidates.append(retrieval_query.strip())

    normalized_user_message = user_message.strip()
    if normalized_user_message:
        candidates.append(normalized_user_message)

    previous_user_message = (session.last_user_message or "").strip()
    if previous_user_message and _looks_like_short_attribute_follow_up(normalized_user_message):
        candidates.append(f"{previous_user_message}；补充追问：{normalized_user_message}")
        candidates.append(f"{previous_user_message} {normalized_user_message}")
        candidates.append(previous_user_message)

    for entry in reversed(_split_semantic_memory_entries(session.semantic_memory_summary)):
        if entry.startswith("用户诉求:"):
            inferred_query = entry.split("用户诉求:", maxsplit=1)[1].strip()
            if inferred_query:
                candidates.append(inferred_query)
            break

    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        normalized = _normalize_text(item)
        if not normalized or normalized in seen:
            continue
        deduped.append(item)
        seen.add(normalized)

    return deduped


def _parse_number_token(token: str | None) -> int | None:
    if not token:
        return None

    stripped = token.strip()
    if not stripped:
        return None

    if stripped.isdigit():
        return int(stripped)

    if stripped in CHINESE_NUMBER_MAP:
        return CHINESE_NUMBER_MAP[stripped]

    if len(stripped) == 2 and stripped[0] == "十" and stripped[1] in CHINESE_NUMBER_MAP:
        return 10 + CHINESE_NUMBER_MAP[stripped[1]]

    if len(stripped) == 2 and stripped[1] == "十" and stripped[0] in CHINESE_NUMBER_MAP:
        return CHINESE_NUMBER_MAP[stripped[0]] * 10

    if (
        len(stripped) == 3
        and stripped[1] == "十"
        and stripped[0] in CHINESE_NUMBER_MAP
        and stripped[2] in CHINESE_NUMBER_MAP
    ):
        return CHINESE_NUMBER_MAP[stripped[0]] * 10 + CHINESE_NUMBER_MAP[stripped[2]]

    return None


def _find_session(hotel_code: str, session_id: str) -> ConversationSessionRecord:
    for session in _session_store.get(hotel_code, []):
        if session.id == session_id:
            return session

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation session not found.")


def _upsert_session(hotel_code: str, session: ConversationSessionRecord) -> None:
    sessions = _session_store.setdefault(hotel_code, [])

    for index, item in enumerate(sessions):
        if item.id == session.id:
            sessions[index] = session
            return

    sessions.append(session)


def _enabled_service_intents(hotel_code: str) -> list[ServiceIntentRead]:
    return [
        item
        for item in list_service_intents(hotel_code).items
        if item.is_enabled and _is_service_intent_valid_now(item)
    ]


def _enabled_items(hotel_code: str) -> list[ItemCatalogRead]:
    return [item for item in list_item_catalog(hotel_code).items if item.is_enabled]


def _item_catalog_entries_for_llm(hotel_code: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for item in _enabled_items(hotel_code):
        aliases = [str(alias).strip() for alias in (item.aliases or []) if str(alias).strip()]
        option_values = [
            str(option).strip()
            for option in (getattr(item, "option_values", []) or [])
            if str(option).strip()
        ]
        entries.append(
            {
                "item_name": str(item.item_name).strip(),
                "aliases": aliases[:20],
                "option_values": option_values[:20],
            }
        )
    return entries[:120]


def _qa_category_value(item: Any) -> str:
    raw_value = getattr(item, "qa_category", None)
    enum_value = getattr(raw_value, "value", raw_value)
    if isinstance(enum_value, str):
        normalized = enum_value.strip().casefold()
        if normalized in {QACategory.CONSULTATION.value, QACategory.TRANSFER.value}:
            return normalized

    # Backward compatibility for historical rows without qa_category.
    if str(getattr(item, "transfer_target_name", "") or "").strip():
        return QACategory.TRANSFER.value
    if str(getattr(item, "transfer_target_number", "") or "").strip():
        return QACategory.TRANSFER.value
    if str(getattr(item, "work_order_type_id", "") or "").strip():
        return QACategory.TRANSFER.value

    question_text = str(getattr(item, "question", "") or "")
    if question_text:
        normalized_question = _normalize_text(question_text)
        if any(_normalize_text(token) in normalized_question for token in TRANSFER_CATEGORY_HINT_TOKENS):
            return QACategory.TRANSFER.value

    return QACategory.CONSULTATION.value


def _best_qa_match(
    hotel_code: str,
    user_message: str,
    *,
    qa_category: str | None = None,
) -> tuple[Any | None, str | None, float]:
    best_item = None
    best_phrase = None
    best_score = 0.0

    for qa_item in list_qa_pairs(hotel_code).items:
        if qa_item.status != KnowledgeStatus.PUBLISHED:
            continue
        if qa_category and _qa_category_value(qa_item) != qa_category:
            continue

        phrases = [qa_item.question, *qa_item.similar_questions]

        for phrase in phrases:
            score = _score_text_match(user_message, phrase)
            if score > best_score:
                best_item = qa_item
                best_phrase = phrase
                best_score = score

    normalized_query = _normalize_text(user_message)
    meal_query_relaxed = (
        any(token in normalized_query for token in ("早餐", "早饭", "午餐", "午饭", "晚餐", "晚饭"))
        and any(token in normalized_query for token in ("几点", "时间", "在哪", "哪里", "哪儿", "几楼", "去哪吃", "在哪吃"))
    )
    threshold = 0.18 if meal_query_relaxed else 0.25
    if best_score < threshold:
        return None, None, 0.0

    return best_item, best_phrase, round(best_score, 4)


def _best_qa_match_from_queries(
    hotel_code: str,
    query_candidates: list[str],
    *,
    qa_category: str | None = None,
) -> tuple[Any | None, str | None, float]:
    best_item = None
    best_phrase = None
    best_score = 0.0

    for candidate in query_candidates:
        qa_item, matched_phrase, qa_score = _best_qa_match(hotel_code, candidate, qa_category=qa_category)
        if qa_score > best_score:
            best_item = qa_item
            best_phrase = matched_phrase
            best_score = qa_score

    return best_item, best_phrase, round(best_score, 4)


def _qa_text_vector(value: str, *, size: int = 2) -> dict[str, float]:
    normalized = _normalize_text(value)
    if not normalized:
        return {}
    if len(normalized) <= size:
        return {normalized: 1.0}
    vector: dict[str, float] = {}
    for index in range(len(normalized) - size + 1):
        token = normalized[index : index + size]
        vector[token] = vector.get(token, 0.0) + 1.0
    return vector


def _qa_cosine_similarity(vector_a: dict[str, float], vector_b: dict[str, float]) -> float:
    if not vector_a or not vector_b:
        return 0.0
    dot_product = sum(weight * vector_b.get(token, 0.0) for token, weight in vector_a.items())
    norm_a = math.sqrt(sum(weight * weight for weight in vector_a.values()))
    norm_b = math.sqrt(sum(weight * weight for weight in vector_b.values()))
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return dot_product / (norm_a * norm_b)


def _qa_cosine_similarity_dense(vector_a: list[float], vector_b: list[float]) -> float:
    if not vector_a or not vector_b:
        return 0.0
    length = min(len(vector_a), len(vector_b))
    if length <= 0:
        return 0.0
    dot_product = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for index in range(length):
        va = float(vector_a[index])
        vb = float(vector_b[index])
        dot_product += va * vb
        norm_a += va * va
        norm_b += vb * vb
    if norm_a <= 0 or norm_b <= 0:
        return 0.0
    return max(0.0, min(1.0, dot_product / (math.sqrt(norm_a) * math.sqrt(norm_b))))


def _rrf_score(rank: int, *, k: int = 60) -> float:
    return 1.0 / (k + max(1, rank))


# Keyword expansion map for QA question embedding.
# When a question contains any key, the corresponding synonyms are appended
# so that semantically equivalent queries with different wording can still match.
_QA_QUESTION_EXPAND_MAP: list[tuple[tuple[str, ...], str]] = [
    (("时间", "几点", "开门", "营业", "开放", "开始", "结束", "关门"),
     "时间 几点 开始 结束 营业 开放 开门 关门 什么时候"),
    (("在哪", "在哪里", "地址", "位置", "地点", "哪里", "哪儿", "几楼", "楼层"),
     "在哪里 位置 地址 地点 哪里 哪儿 几楼 楼层 怎么走"),
    (("早餐", "早饭"), "早餐 早饭 早食"),
    (("午餐", "午饭", "中餐"), "午餐 午饭 中餐"),
    (("晚餐", "晚饭"), "晚餐 晚饭"),
    (("价格", "收费", "费用", "多少钱", "多少"), "价格 费用 收费 多少钱 多少 免费"),
    (("退房", "check out", "离店"), "退房 离店 check out 几点"),
    (("入住", "check in", "办理"), "入住 办理 check in"),
    (("停车", "车位", "停车场"), "停车 车位 停车场 费用"),
    (("wifi", "网络", "上网", "密码"), "wifi 网络 上网 密码 怎么连"),
    (("游泳", "泳池"), "游泳 泳池 几点 开放"),
    (("健身", "健身房", "gym"), "健身 健身房 gym 几点 开放"),
    (("spa", "温泉", "按摩"), "spa 温泉 按摩 几点 预约"),
]


def _expand_qa_question_for_embedding(question_text: str) -> str:
    """Append semantically related keywords to a QA question for richer embedding."""
    if not question_text:
        return question_text
    normalized = _normalize_text(question_text)
    extras: list[str] = []
    seen: set[str] = set()
    for trigger_words, expansion in _QA_QUESTION_EXPAND_MAP:
        if any(_normalize_text(t) in normalized for t in trigger_words):
            key = expansion
            if key not in seen:
                seen.add(key)
                extras.append(expansion)
    if not extras:
        return question_text
    return f"{question_text} {' '.join(extras)}"


def _retrieve_qa_chunks_for_query(
    hotel_code: str,
    query: str,
    *,
    limit: int = 5,
) -> list[tuple[Any, float]]:
    """
    RAG retrieval over published consultation QA pairs only.
    Returns pseudo chunk objects with {id, document_name, content} so downstream
    RAG logic can stay unchanged.
    """
    normalized_query = _normalize_text(query)
    if not normalized_query:
        return []

    query_vector = _qa_text_vector(normalized_query)

    qa_candidates: list[dict[str, Any]] = []
    for qa_item in list_qa_pairs(hotel_code).items:
        if qa_item.status != KnowledgeStatus.PUBLISHED:
            continue
        if _qa_category_value(qa_item) != QACategory.CONSULTATION.value:
            continue
        question = str(getattr(qa_item, "question", "") or "").strip()
        answer = str(getattr(qa_item, "standard_answer", "") or "").strip()
        if not question and not answer:
            continue
        phrase_candidates = [question, *list(getattr(qa_item, "similar_questions", []) or [])]
        phrase_candidates = [str(phrase).strip() for phrase in phrase_candidates if str(phrase).strip()]
        qa_id = str(getattr(qa_item, "id", "") or "")
        # Build a richer question-side text by expanding with common paraphrase patterns.
        # e.g. if Q mentions "时间" also include "几点/开门/开放" so that
        # queries like "几点开门" can match even when those words aren't in the Q.
        q_text = " ".join(phrase_candidates)
        q_expanded = _expand_qa_question_for_embedding(q_text)
        qa_candidates.append(
            {
                "item": qa_item,
                "id": qa_id,
                "question": question,
                "answer": answer,
                "phrases": phrase_candidates,
                "q_text": q_expanded,        # question-side index text
                "a_text": answer,            # answer-side index text (separate)
                "dense_text": " ".join([q_expanded, answer]).strip(),  # kept for compat
            }
        )

    embedding_provider = str(getattr(settings, "embedding_provider", "local") or "").strip().casefold()
    use_dense_embedding = embedding_provider in {"bailian", "local"}
    dense_query_embedding: list[float] = []
    dense_q_embeddings_by_id: dict[str, list[float]] = {}   # question-side
    dense_a_embeddings_by_id: dict[str, list[float]] = {}   # answer-side
    if use_dense_embedding and qa_candidates:
        try:
            query_embs = _embed_texts_cached([query], embedding_provider)
            if query_embs and query_embs[0]:
                dense_query_embedding = query_embs[0]

            # Embed Q and A separately so retrieval can match on either side
            q_texts = [str(c["q_text"]) for c in qa_candidates]
            a_texts = [str(c["a_text"]) for c in qa_candidates]
            q_embs = _embed_texts_cached(q_texts, embedding_provider)
            a_embs = _embed_texts_cached(a_texts, embedding_provider)
            for candidate, q_emb, a_emb in zip(qa_candidates, q_embs, a_embs):
                cid = str(candidate["id"])
                if q_emb:
                    dense_q_embeddings_by_id[cid] = q_emb
                if a_emb:
                    dense_a_embeddings_by_id[cid] = a_emb
        except Exception as exc:
            logger.warning("QA embedding retrieval unavailable, fallback to n-gram vectors: %s", exc)
            use_dense_embedding = False

    semantic_rank: list[tuple[Any, float, str, str]] = []
    sparse_rank: list[tuple[Any, float, str, str]] = []
    for candidate in qa_candidates:
        qa_item = candidate["item"]
        qa_id = str(candidate["id"])
        question = str(candidate["question"])
        answer = str(candidate["answer"])
        phrase_candidates = list(candidate["phrases"])

        lexical_score = max((_score_text_match(query, phrase) for phrase in phrase_candidates), default=0.0)
        sparse_score = lexical_score

        if use_dense_embedding and dense_query_embedding and (
            qa_id in dense_q_embeddings_by_id or qa_id in dense_a_embeddings_by_id
        ):
            # Score against question embedding and answer embedding separately,
            # then take a weighted max so that a query like "几点开门" can match
            # the *answer* side ("早餐7点-10点") even when the question is just "早餐时间".
            q_emb = dense_q_embeddings_by_id.get(qa_id, [])
            a_emb = dense_a_embeddings_by_id.get(qa_id, [])
            q_sim = _qa_cosine_similarity_dense(dense_query_embedding, q_emb) if q_emb else 0.0
            a_sim = _qa_cosine_similarity_dense(dense_query_embedding, a_emb) if a_emb else 0.0
            # Q-match is primary; A-match supplements at 80% weight
            semantic_score = max(q_sim, a_sim * 0.80)
            logger.debug("[QA dense] id=%s q_sim=%.3f a_sim=%.3f → semantic=%.3f", qa_id, q_sim, a_sim, semantic_score)
        else:
            phrase_vector_score = max(
                (_qa_cosine_similarity(query_vector, _qa_text_vector(phrase)) for phrase in phrase_candidates),
                default=0.0,
            )
            answer_vector_score = _qa_cosine_similarity(query_vector, _qa_text_vector(answer)) if answer else 0.0
            semantic_score = phrase_vector_score * 0.70 + answer_vector_score * 0.30

        if semantic_score < 0.10 and sparse_score < 0.10:
            continue
        semantic_rank.append((qa_item, float(semantic_score), qa_id, question))
        sparse_rank.append((qa_item, float(sparse_score), qa_id, question))

    semantic_rank.sort(key=lambda item: item[1], reverse=True)
    sparse_rank.sort(key=lambda item: item[1], reverse=True)

    rank_by_semantic: dict[str, int] = {}
    rank_by_sparse: dict[str, int] = {}
    score_by_semantic: dict[str, float] = {}
    score_by_sparse: dict[str, float] = {}
    item_by_id: dict[str, Any] = {}
    question_by_id: dict[str, str] = {}

    for idx, (item, score, qa_id, question) in enumerate(semantic_rank, start=1):
        if not qa_id:
            continue
        rank_by_semantic.setdefault(qa_id, idx)
        score_by_semantic.setdefault(qa_id, score)
        item_by_id.setdefault(qa_id, item)
        question_by_id.setdefault(qa_id, question)
    for idx, (item, score, qa_id, question) in enumerate(sparse_rank, start=1):
        if not qa_id:
            continue
        rank_by_sparse.setdefault(qa_id, idx)
        score_by_sparse.setdefault(qa_id, score)
        item_by_id.setdefault(qa_id, item)
        question_by_id.setdefault(qa_id, question)

    fused: list[tuple[str, float]] = []
    for qa_id in item_by_id:
        r_sem = rank_by_semantic.get(qa_id, 10_000)
        r_spa = rank_by_sparse.get(qa_id, 10_000)
        rrf = _rrf_score(r_sem) + _rrf_score(r_spa)
        # Small linear term keeps score smooth for debugging and tie-break.
        sem_s = score_by_semantic.get(qa_id, 0.0)
        spa_s = score_by_sparse.get(qa_id, 0.0)
        fused_score = rrf + sem_s * 0.10 + spa_s * 0.10
        fused.append((qa_id, fused_score))

    fused.sort(key=lambda item: item[1], reverse=True)

    candidates: list[tuple[Any, float]] = []
    for qa_id, fused_score in fused[: max(1, limit)]:
        qa_item = item_by_id[qa_id]
        question = question_by_id.get(qa_id, "") or "正式问答"
        answer = str(getattr(qa_item, "standard_answer", "") or "").strip()
        content = f"问：{question}\n答：{answer}".strip()
        pseudo_chunk = SimpleNamespace(
            id=qa_id,
            document_name=question,
            content=content,
            chunk_index=None,
        )
        # Normalize to a readable 0~1 band for downstream confidence display.
        normalized_score = min(1.0, max(0.0, fused_score * 15.0))
        candidates.append((pseudo_chunk, round(normalized_score, 4)))
    return candidates


def _parse_positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        normalized = value.strip()
        if normalized.isdigit():
            parsed = int(normalized)
            return parsed if parsed > 0 else None
    return None


def _normalize_action_type(value: Any) -> str:
    if value is None:
        return ""

    enum_value = getattr(value, "value", None)
    if isinstance(enum_value, str):
        return enum_value.strip().casefold()

    return str(value).strip().casefold()


def _to_hotel_local_datetime(value: Any) -> datetime | None:
    if not isinstance(value, datetime):
        return None

    if value.tzinfo is None:
        return value.replace(tzinfo=HOTEL_LOCAL_TIMEZONE)

    return value.astimezone(HOTEL_LOCAL_TIMEZONE)


def _is_service_intent_valid_now(intent: ServiceIntentRead, *, now: datetime | None = None) -> bool:
    current_time = now or _hotel_local_now()
    validity_type = _normalize_action_type(getattr(intent, "validity_type", None))
    if not validity_type or validity_type == "permanent":
        return True

    valid_from = _to_hotel_local_datetime(getattr(intent, "valid_from", None))
    valid_to = _to_hotel_local_datetime(getattr(intent, "valid_to", None))

    if validity_type == "fixed_time":
        if valid_from is not None and current_time < valid_from:
            return False
        if valid_to is not None and current_time > valid_to:
            return False
        return True

    if validity_type != "cycle_time":
        return True

    if valid_from is not None and valid_to is not None and valid_from.date() > valid_to.date():
        return False

    if valid_from is not None and current_time.date() < valid_from.date():
        return False
    if valid_to is not None and current_time.date() > valid_to.date():
        return False

    if valid_from is None and valid_to is None:
        return True

    current_minutes = current_time.hour * 60 + current_time.minute
    start_minutes = None if valid_from is None else valid_from.hour * 60 + valid_from.minute
    end_minutes = None if valid_to is None else valid_to.hour * 60 + valid_to.minute

    if start_minutes is None:
        return end_minutes is not None and current_minutes <= end_minutes

    if end_minutes is None:
        return current_minutes >= start_minutes

    if start_minutes <= end_minutes:
        return start_minutes <= current_minutes <= end_minutes

    return current_minutes >= start_minutes or current_minutes <= end_minutes


def _resolve_qa_transfer_threshold(qa_item: Any) -> tuple[int | None, bool]:
    manual_round = _parse_positive_int(getattr(qa_item, "manual_transfer_round", None))
    if manual_round is not None:
        return manual_round, True

    action_type = _normalize_action_type(getattr(qa_item, "action_type", None))
    if action_type == "broadcast_and_manual":
        return 1, False

    return None, False


def _parse_hhmm_minutes(value: Any) -> int | None:
    if not isinstance(value, str):
        return None

    normalized = value.strip()
    if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", normalized) is None:
        return None

    hour, minute = normalized.split(":")
    return int(hour) * 60 + int(minute)


def _window_weekdays(value: Any) -> list[int]:
    if not isinstance(value, list):
        return []

    normalized: list[int] = []
    seen: set[int] = set()
    for item in value:
        if not isinstance(item, int) or item < 1 or item > 7:
            continue
        if item in seen:
            continue
        seen.add(item)
        normalized.append(item)
    return normalized


def _service_execution_mode_and_rule(
    intent: ServiceIntentRead,
    *,
    now: datetime | None = None,
) -> tuple[str, dict[str, Any] | None]:
    raw_windows = getattr(intent, "execution_windows", None)
    if not isinstance(raw_windows, list) or not raw_windows:
        return SERVICE_EXECUTION_MODE_COLLECT, None

    current_time = now or _hotel_local_now()
    current_weekday = current_time.weekday() + 1
    current_minutes = current_time.hour * 60 + current_time.minute
    matched: list[tuple[int, int, dict[str, Any]]] = []

    for index, raw_window in enumerate(raw_windows):
        is_enabled = bool(getattr(raw_window, "is_enabled", True))
        if not is_enabled:
            continue

        mode = _normalize_action_type(getattr(raw_window, "mode", None))
        if mode not in {SERVICE_EXECUTION_MODE_COLLECT, SERVICE_EXECUTION_MODE_MANUAL_TRANSFER}:
            continue

        weekdays = _window_weekdays(getattr(raw_window, "weekdays", []))
        if weekdays and current_weekday not in weekdays:
            continue

        start_minutes = _parse_hhmm_minutes(getattr(raw_window, "start_time", None))
        end_minutes = _parse_hhmm_minutes(getattr(raw_window, "end_time", None))
        if start_minutes is not None or end_minutes is not None:
            if start_minutes is None:
                in_time_window = end_minutes is not None and current_minutes <= end_minutes
            elif end_minutes is None:
                in_time_window = current_minutes >= start_minutes
            elif start_minutes <= end_minutes:
                in_time_window = start_minutes <= current_minutes <= end_minutes
            else:
                in_time_window = current_minutes >= start_minutes or current_minutes <= end_minutes

            if not in_time_window:
                continue

        priority_raw = getattr(raw_window, "priority", 100)
        if isinstance(priority_raw, int):
            priority = priority_raw
        elif isinstance(priority_raw, str) and priority_raw.strip().lstrip("-").isdigit():
            priority = int(priority_raw.strip())
        else:
            priority = 100

        rule_name_raw = getattr(raw_window, "rule_name", None)
        rule_name = rule_name_raw.strip() if isinstance(rule_name_raw, str) else ""
        matched.append(
            (
                priority,
                index,
                {
                    "mode": mode,
                    "rule_name": rule_name or None,
                    "weekdays": weekdays,
                    "start_time": getattr(raw_window, "start_time", None),
                    "end_time": getattr(raw_window, "end_time", None),
                    "priority": priority,
                },
            )
        )

    if not matched:
        return SERVICE_EXECUTION_MODE_COLLECT, None

    matched.sort(key=lambda item: (item[0], item[1]))
    selected_rule = matched[0][2]
    return str(selected_rule["mode"]), selected_rule


def _build_service_manual_transfer_answer(intent: ServiceIntentRead, matched_rule: dict[str, Any] | None) -> str:
    target_name = str(getattr(intent, "transfer_target_name", "")).strip() or "人工同事"
    target_number = str(getattr(intent, "transfer_target_number", "")).strip()
    target_number_text = f"（号码：{target_number}）" if target_number else ""

    rule_name = ""
    if isinstance(matched_rule, dict):
        rule_name_raw = matched_rule.get("rule_name")
        if isinstance(rule_name_raw, str):
            rule_name = rule_name_raw.strip()

    reason = f"当前命中{rule_name}规则，" if rule_name else "当前时段，"
    return f"{reason}该服务由人工处理，我先为您转接{target_name}{target_number_text}，请稍候。"


def _build_service_manual_transfer_action(
    intent: ServiceIntentRead,
    *,
    matched_rule: dict[str, Any] | None = None,
) -> SimulatedActionRead:
    payload: dict[str, Any] = {
        "service_intent_id": intent.id,
        "service_intent_name": intent.intent_name,
        "transfer_target_name": getattr(intent, "transfer_target_name", None),
        "transfer_target_number": getattr(intent, "transfer_target_number", None),
    }

    if isinstance(matched_rule, dict):
        payload["execution_rule"] = matched_rule

    return SimulatedActionRead(
        action_type=f"manual_transfer_{intent.intent_code}",
        status="queued",
        payload=payload,
    )


def _qa_previous_hit_count(session: ConversationSessionRecord, qa_id: str) -> int:
    turns = _turn_store.get(session.id, [])
    return sum(
        1
        for turn in turns
        if turn.source == ConversationSource.QA_PAIR and turn.knowledge_id == qa_id
    )


def _build_qa_transfer_answer(qa_answer: str, qa_item: Any) -> str:
    normalized_answer = qa_answer.strip()
    target_name = str(getattr(qa_item, "transfer_target_name", "")).strip() or "人工同事"
    target_number = str(getattr(qa_item, "transfer_target_number", "")).strip()
    target_number_text = f"（号码：{target_number}）" if target_number else ""

    transfer_sentence = f"我这边先为您转接{target_name}{target_number_text}继续跟进，请稍候。"
    if not normalized_answer:
        return transfer_sentence

    if normalized_answer[-1] not in "。！？!?":
        normalized_answer = f"{normalized_answer}。"

    return f"{normalized_answer}{transfer_sentence}"


def _build_manual_handoff_answer() -> str:
    return "收到，我马上为您转接人工同事，请稍候。"


def _build_explicit_transfer_target_answer(target_name: str) -> str:
    normalized_target_name = target_name.strip() or "人工同事"
    return f"好的，我马上为您转接{normalized_target_name}，请稍候。"


def _best_document_draft_match(hotel_code: str, user_message: str) -> tuple[Any | None, float]:
    best_item = None
    best_score = 0.0

    for draft in list_drafts(hotel_code).items:
        if draft.status != DraftStatus.PENDING_REVIEW:
            continue

        score = _score_text_match(user_message, draft.question)
        if score > best_score:
            best_item = draft
            best_score = score

    if best_score < 0.22:
        return None, 0.0

    return best_item, round(best_score, 4)


def _best_document_draft_match_from_queries(hotel_code: str, query_candidates: list[str]) -> tuple[Any | None, float]:
    best_item = None
    best_score = 0.0

    for candidate in query_candidates:
        draft_item, draft_score = _best_document_draft_match(hotel_code, candidate)
        if draft_score > best_score:
            best_item = draft_item
            best_score = draft_score

    return best_item, round(best_score, 4)


def _resolve_consultation_segment_answer(hotel_code: str, segment: str) -> tuple[str | None, float]:
    query_candidates = _consultation_query_candidates_for_matching(
        hotel_code=hotel_code,
        contextual_query=segment,
        user_message=segment,
    )
    if not query_candidates:
        query_candidates = [segment]

    consultation_qa_item, _matched_phrase, consultation_qa_score = _best_qa_match_from_queries(
        hotel_code,
        query_candidates,
        qa_category=QACategory.CONSULTATION.value,
    )
    draft_item, draft_score = _best_document_draft_match_from_queries(hotel_code, query_candidates)

    if consultation_qa_item is not None and consultation_qa_score >= max(0.25, draft_score):
        answer_result = _consultation_answer_result(
            user_message=segment,
            standard_answer=consultation_qa_item.standard_answer,
            answer_mode=consultation_qa_item.answer_mode,
            source=ConversationSource.QA_PAIR,
        )
        return answer_result.answer, consultation_qa_score

    if draft_item is not None and draft_score >= 0.22:
        answer_result = _consultation_answer_result(
            user_message=segment,
            standard_answer=draft_item.standard_answer,
            answer_mode=draft_item.answer_mode,
            source=ConversationSource.DOCUMENT_DRAFT,
        )
        return answer_result.answer, draft_score

    return None, 0.0


def _contains_any(text: str, values: tuple[str, ...] | list[str]) -> bool:
    return any(value in text for value in values)


def _looks_cleaning_request(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    if not normalized:
        return False
    return any(_normalize_text(token) in normalized for token in CLEANING_REQUEST_KEYWORDS)


def _is_cleaning_intent(intent: ServiceIntentRead) -> bool:
    code = _normalize_text(str(intent.intent_code or ""))
    name = _normalize_text(str(intent.intent_name or ""))
    hints = ("clean", "housekeep", "cleaning", "打扫", "清洁", "保洁", "卫生")
    return any(token in code or token in name for token in hints)


def _service_intent_candidates(hotel_code: str, user_message: str) -> list[tuple[ServiceIntentRead, float]]:
    candidates: list[tuple[ServiceIntentRead, float]] = []
    normalized_message = _normalize_text(user_message)
    inferred_item_candidates = _extract_items_from_message(hotel_code, user_message)
    inferred_item_hit = bool(inferred_item_candidates)
    has_structured_item_phrase = bool(
        re.search(
            rf"[零一二两三四五六七八九十\d]+\s*(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})\s*[\u4e00-\u9fff]{{1,10}}",
            user_message,
        )
    )
    enabled_items = _enabled_items(hotel_code)
    cleaning_request = _looks_cleaning_request(user_message)

    for intent in _enabled_service_intents(hotel_code):
        score = 0.0
        phrases = [intent.intent_name, *(intent.example_utterances or [])]
        schema_items = _service_schema(hotel_code, intent.id)
        schema_slot_keys = {
            str(item.get("slot_key"))
            for item in schema_items
            if isinstance(item, dict) and item.get("slot_key")
        }
        supports_item_catalog = "item_name" in schema_slot_keys or "items" in schema_slot_keys

        for phrase in phrases:
            score = max(score, _score_text_match(user_message, phrase))

        if supports_item_catalog:
            item_hit = inferred_item_hit or any(
                _normalize_text(alias) in normalized_message
                for item in enabled_items
                for alias in [item.item_name, *item.aliases]
            )
            if item_hit and _contains_any(user_message, ("送", "拿", "给我来", "帮我送", "送来")):
                score = max(score, 0.88)
            if has_structured_item_phrase and _contains_any(user_message, ("送", "拿", "来", "给我", "帮我")):
                score = max(score, 0.93)

        if intent.intent_code == "repair":
            device_hit = _contains_any(user_message, REPAIR_DEVICE_KEYWORDS)
            issue_hit = _contains_any(user_message, REPAIR_ISSUE_KEYWORDS)
            if device_hit and issue_hit:
                score = max(score, 0.86)
            if cleaning_request and not (device_hit or issue_hit):
                # Hard separation: cleaning-only requests should not route to repair.
                score = 0.0

        if cleaning_request and _is_cleaning_intent(intent):
            score = max(score, 0.92)

        if score >= 0.35:
            candidates.append((intent, round(score, 4)))

    candidates.sort(key=lambda item: (-item[1], item[0].priority, item[0].intent_name))
    return candidates


def _best_service_intent_match(hotel_code: str, user_message: str) -> tuple[ServiceIntentRead | None, float]:
    candidates = _service_intent_candidates(hotel_code, user_message)

    if not candidates:
        return None, 0.0

    return candidates[0]


def _split_service_intent_segments(user_message: str) -> list[str]:
    raw = user_message.strip()
    if not raw:
        return []

    segments = [
        segment.strip()
        for segment in re.split(r"(?:，|,|。|；|;|然后|并且|而且|另外|以及|同时|接着|\s+再\s+|\s+并\s+|\s+和\s+)", raw)
        if segment.strip()
    ]

    if len(segments) <= 1 and " " in raw:
        segments = [segment.strip() for segment in re.split(r"\s+", raw) if segment.strip()]

    deduped: list[str] = []
    seen: set[str] = set()
    for segment in segments:
        normalized = _normalize_text(segment)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(segment)

    return deduped


def _service_schema(hotel_code: str, service_intent_id: str) -> list[dict[str, Any]]:
    schema_items: list[dict[str, Any]] = []
    bindings = list_intent_slot_bindings(hotel_code, service_intent_id=service_intent_id).items

    for binding in bindings:
        if not binding.is_enabled:
            continue

        slot = get_slot_definition(hotel_code, binding.slot_id)
        if not slot.is_enabled:
            continue

        schema_items.append(
            {
                "slot_key": slot.slot_key,
                "slot_name": slot.slot_name,
                "slot_type": slot.slot_type,
                "is_required": binding.is_required,
                "display_order": binding.display_order,
                "default_value": (
                    binding.override_default_value
                    if binding.override_default_value is not None
                    else slot.default_value
                ),
                "follow_up_prompt": binding.override_follow_up_prompt or slot.follow_up_prompt,
                "clarify_prompt": binding.override_clarify_prompt or slot.clarify_prompt,
                "has_override_follow_up_prompt": bool(
                    isinstance(binding.override_follow_up_prompt, str) and binding.override_follow_up_prompt.strip()
                ),
                "has_override_clarify_prompt": bool(
                    isinstance(binding.override_clarify_prompt, str) and binding.override_clarify_prompt.strip()
                ),
                "validation_rules": (
                    binding.override_validation_rules
                    if binding.override_validation_rules
                    else slot.validation_rules
                ),
                "confirm_label": slot.confirm_label,
                "enum_options": slot.enum_options,
                "allow_llm_guess": slot.allow_llm_guess,
                "is_multi_value": slot.is_multi_value,
            }
        )

    return sorted(schema_items, key=lambda item: item["display_order"])


def _slot_schema_by_key(schema_items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["slot_key"]: item for item in schema_items}


def _schema_supports_item_catalog(schema_items: list[dict[str, Any]] | None) -> bool:
    schema_slot_keys = {
        str(item.get("slot_key"))
        for item in (schema_items or [])
        if isinstance(item, dict) and item.get("slot_key")
    }
    return "item_name" in schema_slot_keys or "items" in schema_slot_keys


def _slot_prompt_template(
    *,
    hotel_code: str,
    intent_code: str,
    slot_key: str,
    clarify: bool,
    seed_text: str,
) -> tuple[str | None, str | None]:
    config = _retrieval_strategy_config(hotel_code)
    template_mapping = (
        config.service_slot_clarify_templates
        if clarify
        else config.service_slot_follow_up_templates
    )

    if not isinstance(template_mapping, dict):
        return None, None

    prompt_type = "clarify" if clarify else "follow_up"
    candidate_keys = [f"{intent_code}.{slot_key}", slot_key]
    normalized_seed = seed_text.strip() or "slot_prompt"

    for template_key in candidate_keys:
        values = template_mapping.get(template_key) or []
        candidates = [
            str(item).strip()
            for item in values
            if str(item).strip()
        ]
        if not candidates:
            continue

        digest = hashlib.md5(
            f"{normalized_seed}|{template_key}|{prompt_type}".encode("utf-8")
        ).hexdigest()
        index = int(digest[:8], 16) % len(candidates)
        return candidates[index], f"template_{prompt_type}:{template_key}"

    return None, None


def _extract_delivery_method(user_message: str) -> str | None:
    if "机器人" in user_message:
        return "机器人"
    if _contains_any(user_message, ("人工", "服务员", "阿姨")):
        return "人工"
    return None


def _extract_time_expression(user_message: str) -> str | None:
    if not user_message.strip():
        return None

    # Strip filler words from the beginning for short follow-up answers
    cleaned = re.sub(r"[\s，。！？、,.!?;:：；]+", "", user_message)
    cleaned = re.sub(r"^(?:嗯+|哦+|好的|好|那就|那|就)", "", cleaned)

    _NUM = r"[零一二两三四五六七八九十\d]"

    patterns = (
        # e.g. 明天8点之后 / 今天 08:30 / 晚上10点半 / 下午五点
        rf"((?:今天|明天|后天|今晚|今早|今晨|明早|明晨|明晚|今天早上|今天晚上|明天早上|明天晚上|上午|中午|下午|晚上)?\s*{_NUM}{{1,2}}\s*(?:[:：]{_NUM}{{1,2}}|点(?:半|{_NUM}{{0,2}}分?)?)\s*(?:左右|之前|以后|之后|前后|后|前)?)",
        # e.g. 明天早上 / 后天晚上
        r"((?:今天|明天|后天)(?:早上|上午|中午|下午|晚上))",
        # e.g. 15分钟后 / 三十分钟后
        rf"({_NUM}+\s*分钟(?:后|以后|之后)?)",
        # e.g. 半个小时后 / 半小时后 / 2小时后 / 两小时后
        rf"((?:半个?|{_NUM}+)\s*(?:个)?小时(?:后|以后|之后|左右)?)",
        # e.g. 半个钟头后 / 一钟头后
        rf"((?:半个?|{_NUM}+)\s*钟头(?:后|以后|之后|左右)?)",
        # relative quick time hints
        r"(马上|尽快|一会儿?|现在|立刻|越快越好)",
        # bare number + 点 for short follow-up like "五点" "6点"
        rf"^({_NUM}{{1,2}}点(?:半|{_NUM}{{0,2}}分?)?)$",
        # bare number only (e.g. user just says "五" or "6" after being asked time)
        rf"^({_NUM}{{1,2}})$",
    )

    for pattern in patterns:
        match = re.search(pattern, cleaned)
        if match:
            result = re.sub(r"\s+", "", match.group(1).strip())
            # If bare number, append 点 for clarity
            if re.fullmatch(rf"{_NUM}{{1,2}}", result):
                result = result + "点"
            return result

    return None


def _extract_delivery_time(user_message: str) -> str | None:
    return _extract_time_expression(user_message)


def _extract_wakeup_time(user_message: str) -> str | None:
    return _extract_time_expression(user_message)


def _extract_placement_location(user_message: str) -> str | None:
    explicit = re.search(r"(?:放在|放到|送到)([^，。！？]{1,10})", user_message)
    if explicit:
        return explicit.group(1).strip()

    for keyword in PLACEMENT_KEYWORDS:
        if keyword in user_message:
            return keyword

    return None


def _normalize_phone_text(user_message: str) -> str:
    text = user_message.strip()
    if not text:
        return ""

    converted_chars: list[str] = []
    for char in text:
        if char in CHINESE_PHONE_DIGIT_MAP:
            converted_chars.append(CHINESE_PHONE_DIGIT_MAP[char])
            continue
        converted_chars.append(char)

    converted = "".join(converted_chars)
    converted = converted.replace("＋", "+")
    converted = re.sub(r"(转|转到|分机|ext)\s*\d+", "", converted, flags=re.IGNORECASE)
    return converted


def _extract_contact_phone(user_message: str) -> str | None:
    normalized = _normalize_phone_text(user_message)
    if not normalized:
        return None

    # Prefer mainland mobile patterns first.
    mobile_match = re.search(r"(?:\+?86[-\s]?)?(1[3-9]\d[-\s]?\d{4}[-\s]?\d{4})", normalized)
    if mobile_match:
        return re.sub(r"[-\s]", "", mobile_match.group(1))

    # Fallback for other dialable numbers with/without area code.
    generic_match = re.search(r"(\+?\d[\d\s-]{6,18}\d)", normalized)
    if not generic_match:
        return None

    candidate = re.sub(r"[\s-]", "", generic_match.group(1))
    if candidate.startswith("+"):
        candidate_digits = candidate[1:]
    else:
        candidate_digits = candidate

    if not candidate_digits.isdigit():
        return None
    if not (7 <= len(candidate_digits) <= 20):
        return None
    return candidate


def _normalize_plate_text(user_message: str) -> str:
    text = user_message.strip()
    if not text:
        return ""

    converted_chars: list[str] = []
    for char in text:
        if char in CHINESE_PHONE_DIGIT_MAP:
            converted_chars.append(CHINESE_PHONE_DIGIT_MAP[char])
            continue
        converted_chars.append(char)

    converted = "".join(converted_chars).translate(PLATE_ALNUM_TRANSLATION_TABLE).upper()
    converted = re.sub(r"[\s\-—_·•,，。:：;；/\\]+", "", converted)
    return converted


def _extract_car_plate_number(user_message: str) -> str | None:
    normalized = _normalize_plate_text(user_message)
    if not normalized:
        return None

    plate_match = MAINLAND_PLATE_PATTERN.search(normalized)
    if not plate_match:
        return None
    return plate_match.group(1)


def _normalize_room_number_text(user_message: str) -> str:
    text = user_message.strip()
    if not text:
        return ""

    converted_chars: list[str] = []
    for char in text:
        if char in CHINESE_PHONE_DIGIT_MAP:
            converted_chars.append(CHINESE_PHONE_DIGIT_MAP[char])
            continue
        converted_chars.append(char)

    converted = "".join(converted_chars).translate(PLATE_ALNUM_TRANSLATION_TABLE).upper()
    converted = re.sub(r"[，。！？；：,.!?;:（）()\[\]【】\s]+", "", converted)
    return converted


def _extract_room_number(user_message: str, *, allow_bare: bool = False) -> str | None:
    normalized = _normalize_room_number_text(user_message)
    if not normalized:
        return None

    explicit_patterns = (
        r"(?:房号|房间号|房间|客房|目标房号|服务房号|到)([A-Z]?\d{2,6}[A-Z]?)",
        r"([A-Z]?\d{2,6}[A-Z]?)(?:房|号房)",
    )
    for pattern in explicit_patterns:
        match = re.search(pattern, normalized)
        if match:
            return match.group(1)

    if allow_bare and ROOM_NUMBER_PATTERN.fullmatch(normalized):
        return normalized

    return None


def _parse_optional_follow_up_reason(reason: str | None) -> tuple[str | None, set[str]]:
    if not isinstance(reason, str) or not reason.startswith(OPTIONAL_SLOT_FOLLOW_UP_REASON_PREFIX):
        return None, set()

    payload = reason.replace(OPTIONAL_SLOT_FOLLOW_UP_REASON_PREFIX, "", 1).strip()
    if not payload:
        return None, set()

    slot_key = payload
    skipped_raw = ""
    if OPTIONAL_SLOT_SKIPPED_MARKER in payload:
        slot_key, skipped_raw = payload.split(OPTIONAL_SLOT_SKIPPED_MARKER, maxsplit=1)

    normalized_slot_key = slot_key.strip() or None
    skipped_slots = {
        item.strip()
        for item in skipped_raw.split(",")
        if item.strip()
    }
    return normalized_slot_key, skipped_slots


def _build_optional_follow_up_reason(slot_key: str, skipped_slots: set[str] | None = None) -> str:
    normalized_slot_key = slot_key.strip()
    normalized_skipped = sorted({item.strip() for item in (skipped_slots or set()) if item.strip()})
    if normalized_skipped:
        skipped_text = ",".join(normalized_skipped)
        return f"{OPTIONAL_SLOT_FOLLOW_UP_REASON_PREFIX}{normalized_slot_key}{OPTIONAL_SLOT_SKIPPED_MARKER}{skipped_text}"
    return f"{OPTIONAL_SLOT_FOLLOW_UP_REASON_PREFIX}{normalized_slot_key}"


def _build_item_over_limit_reason(item_id: str, base_quantity: int) -> str:
    normalized_item_id = item_id.strip()
    safe_base_quantity = max(0, int(base_quantity))
    return f"{ITEM_OVER_LIMIT_REASON_PREFIX}{normalized_item_id}|base={safe_base_quantity}"


def _parse_item_over_limit_reason(reason: str | None) -> tuple[str, int] | None:
    if not isinstance(reason, str) or not reason.startswith(ITEM_OVER_LIMIT_REASON_PREFIX):
        return None

    payload = reason.replace(ITEM_OVER_LIMIT_REASON_PREFIX, "", 1).strip()
    if not payload:
        return None

    item_id = payload
    base_raw = ""
    if "|base=" in payload:
        item_id, base_raw = payload.split("|base=", maxsplit=1)

    normalized_item_id = item_id.strip()
    if not normalized_item_id:
        return None

    try:
        base_quantity = int(base_raw.strip()) if base_raw.strip() else 0
    except ValueError:
        base_quantity = 0

    return normalized_item_id, max(0, base_quantity)


def _dedupe_texts(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()
    for value in values:
        normalized = _normalize_text(value)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(value.strip())
    return deduped


def _expand_item_term_variants(term: str, *, include_generic_query_terms: bool) -> list[str]:
    normalized_term = term.strip()
    if not normalized_term:
        return []

    variants: list[str] = [normalized_term]

    queue: list[str] = [normalized_term]
    while queue:
        current = queue.pop(0)
        for prefix in ITEM_ALIAS_STRIP_PREFIXES:
            if not current.startswith(prefix):
                continue
            stripped = current[len(prefix) :].strip()
            if not stripped:
                continue
            if stripped not in variants:
                variants.append(stripped)
                queue.append(stripped)

    term_normalized = _normalize_text(normalized_term)
    for group in ITEM_TERM_EQUIVALENT_GROUPS:
        normalized_group = {_normalize_text(value) for value in group if value.strip()}
        if term_normalized not in normalized_group:
            continue
        for value in group:
            if value.strip():
                variants.append(value.strip())

    for canonical_term, colloquials in ITEM_EXPLICIT_COLLOQUIAL_ALIASES.items():
        if term_normalized != _normalize_text(canonical_term):
            continue
        for value in colloquials:
            if value.strip():
                variants.append(value.strip())

    token_expanded: list[str] = [normalized_term]
    for token, replacements in ITEM_TOKEN_COLLOQUIAL_REPLACEMENTS.items():
        next_values: list[str] = []
        for value in token_expanded:
            if token not in value:
                next_values.append(value)
                continue
            for replacement in replacements:
                candidate = value.replace(token, replacement).strip()
                if candidate:
                    next_values.append(candidate)
        token_expanded = _dedupe_texts(next_values)[:80]
    variants.extend(token_expanded)

    if include_generic_query_terms:
        for generic_key, replacements in ITEM_GENERIC_QUERY_EQUIVALENTS.items():
            if term_normalized != _normalize_text(generic_key):
                continue
            for value in replacements:
                if value.strip():
                    variants.append(value.strip())

    return _dedupe_texts(variants)


def _clean_item_mention_phrase(raw_text: str) -> str:
    cleaned = raw_text.strip(" \t\r\n，。！？；;:：、")
    if not cleaned:
        return ""

    changed = True
    while changed and cleaned:
        changed = False

        quantity_prefix = re.match(
            rf"^[零一二两三四五六七八九十\d]+\s*(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})?",
            cleaned,
        )
        if quantity_prefix:
            cleaned = cleaned[quantity_prefix.end() :].strip()
            changed = True

        unit_prefix = re.match(rf"^(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})", cleaned)
        if unit_prefix and len(cleaned) > unit_prefix.end():
            cleaned = cleaned[unit_prefix.end() :].strip()
            changed = True

        for prefix in ITEM_REQUEST_PREFIXES:
            if cleaned.startswith(prefix) and len(cleaned) > len(prefix):
                cleaned = cleaned[len(prefix) :].strip()
                changed = True

        for suffix in ITEM_REQUEST_SUFFIXES:
            if cleaned.endswith(suffix) and len(cleaned) > len(suffix):
                cleaned = cleaned[: -len(suffix)].strip()
                changed = True

    return cleaned.strip(" \t\r\n，。！？；;:：、")


def _extract_item_mention_candidates(user_message: str) -> list[str]:
    raw_candidates: list[str] = [user_message]
    request_patterns = (
        r"(?:送|拿|来|送来|给我|帮我|麻烦你|麻烦|请|要|想要|需要)\s*([^，。！？；;]{1,24})",
    )
    for pattern in request_patterns:
        for match in re.finditer(pattern, user_message):
            captured = match.group(1).strip()
            if captured:
                raw_candidates.append(captured)

    normalized_stop_words = {_normalize_text(value) for value in ITEM_MENTION_STOP_WORDS}
    mention_candidates: list[str] = []

    for raw in raw_candidates:
        # First split by explicit conjunctions
        segments = re.split(r"(?:和|跟|及|与|还有|再来|再送|、|,|，|/|并且|以及)", raw)
        # Then split segments that contain multiple "number+classifier+item" patterns
        # e.g. "两双拖鞋一瓶水一个毛巾" → ["两双拖鞋", "一瓶水", "一个毛巾"]
        expanded_segments = []
        for seg in segments:
            sub_items = re.findall(
                rf"[零一二两三四五六七八九十\d]+\s*(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})\s*[\u4e00-\u9fff]{{1,6}}?(?=[零一二两三四五六七八九十\d]|[，,、和及与还]|\s|$)",
                seg,
            )
            if len(sub_items) >= 2:
                expanded_segments.extend(sub_items)
            else:
                expanded_segments.append(seg)
        for segment in expanded_segments:
            cleaned = _clean_item_mention_phrase(segment)
            if not cleaned:
                continue
            expanded = _expand_item_term_variants(cleaned, include_generic_query_terms=True)
            for candidate in expanded:
                normalized = _normalize_text(candidate)
                if not normalized or normalized in normalized_stop_words:
                    continue
                if len(normalized) <= 1 and normalized not in {"水", "伞", "鞋"}:
                    continue
                mention_candidates.append(candidate)

    deduped = _dedupe_texts(mention_candidates)
    if not deduped:
        cleaned_message = _clean_item_mention_phrase(user_message)
        if cleaned_message:
            return [cleaned_message]
    return deduped


def _looks_like_explicit_multi_item_request(user_message: str) -> bool:
    return bool(re.search(r"(和|跟|及|还有|另外|以及|、|再来|再送)", user_message))


def _item_alias_candidates(item: ItemCatalogRead) -> list[str]:
    candidates: list[str] = []
    for alias in [item.item_name, *(item.aliases or [])]:
        normalized_alias = str(alias).strip()
        if not normalized_alias:
            continue
        candidates.extend(
            _expand_item_term_variants(normalized_alias, include_generic_query_terms=False)
        )
    deduped = _dedupe_texts(candidates)
    return sorted(deduped, key=len, reverse=True)


def _native_item_aliases(item: ItemCatalogRead) -> list[str]:
    aliases = [str(item.item_name).strip(), *[str(alias).strip() for alias in (item.aliases or [])]]
    deduped = _dedupe_texts([alias for alias in aliases if alias])
    return sorted(deduped, key=len, reverse=True)


def _best_item_alias_for_mention(mention: str, alias_candidates: list[str]) -> tuple[str | None, float]:
    best_alias: str | None = None
    best_score = 0.0
    for alias in alias_candidates:
        score = _score_item_alias_match(mention, alias)
        if score > best_score:
            best_score = score
            best_alias = alias
    return best_alias, best_score


def _normalize_item_match_text(value: str) -> str:
    normalized = _normalize_text(value)
    if not normalized:
        return ""
    for token in ITEM_MATCH_NOISE_TOKENS:
        normalized = normalized.replace(_normalize_text(token), "")
    normalized = normalized.replace(_normalize_text("的"), "")
    return normalized


def _alias_occurrences(text: str, alias: str) -> list[tuple[int, int]]:
    if not text or not alias:
        return []
    return [
        (match.start(), match.end())
        for match in re.finditer(re.escape(alias), text)
    ]


def _is_alias_only_within_longer_alias(
    normalized_message: str,
    *,
    short_alias: str,
    long_alias: str,
) -> bool:
    if not normalized_message or not short_alias or not long_alias:
        return False
    if short_alias == long_alias or short_alias not in long_alias:
        return False

    short_spans = _alias_occurrences(normalized_message, short_alias)
    long_spans = _alias_occurrences(normalized_message, long_alias)
    if not short_spans or not long_spans:
        return False

    for short_start, short_end in short_spans:
        covered = any(
            long_start <= short_start and short_end <= long_end
            for long_start, long_end in long_spans
        )
        if not covered:
            return False
    return True


def _dedupe_contained_item_alias_matches(
    normalized_message: str,
    matched_by_id: dict[str, tuple[ItemCatalogRead, str]],
) -> dict[str, tuple[ItemCatalogRead, str]]:
    if len(matched_by_id) <= 1:
        return matched_by_id

    keep_ids = set(matched_by_id.keys())
    entries = [
        (
            item_id,
            item,
            matched_alias,
            _normalize_item_match_text(matched_alias or item.item_name),
        )
        for item_id, (item, matched_alias) in matched_by_id.items()
    ]

    for item_id, _item, _alias, normalized_alias in entries:
        if item_id not in keep_ids or not normalized_alias:
            continue
        for other_id, _other_item, _other_alias, normalized_other_alias in entries:
            if item_id == other_id or other_id not in keep_ids:
                continue
            if not normalized_other_alias or len(normalized_other_alias) <= len(normalized_alias):
                continue
            if _is_alias_only_within_longer_alias(
                normalized_message,
                short_alias=normalized_alias,
                long_alias=normalized_other_alias,
            ):
                keep_ids.discard(item_id)
                break

    return {item_id: matched_by_id[item_id] for item_id in matched_by_id if item_id in keep_ids}


def _score_item_alias_match(query: str, candidate: str) -> float:
    base_score = _score_text_match(query, candidate)
    normalized_query = _normalize_item_match_text(query)
    normalized_candidate = _normalize_item_match_text(candidate)

    if not normalized_query or not normalized_candidate:
        return base_score

    normalized_water_alias_tokens = {_normalize_text(token) for token in ITEM_WATER_ALIAS_TOKENS}
    normalized_pen_context_tokens = {_normalize_text(token) for token in ITEM_PEN_CONTEXT_TOKENS}
    if normalized_candidate in normalized_water_alias_tokens and any(
        token and token in normalized_query for token in normalized_pen_context_tokens
    ):
        return 0.0

    normalized_floor_towel_context_tokens = {_normalize_text(token) for token in ITEM_FLOOR_TOWEL_CONTEXT_TOKENS}
    if normalized_candidate == _normalize_text("毛巾") and any(
        token and token in normalized_query for token in normalized_floor_towel_context_tokens
    ):
        return 0.08

    if normalized_query == normalized_candidate:
        return max(base_score, 1.0)

    if normalized_query in normalized_candidate or normalized_candidate in normalized_query:
        if len(normalized_candidate) == 1 and len(normalized_query) > 1:
            return max(base_score, 0.34)
        return max(base_score, 0.95)

    query_ngrams = _build_ngrams(normalized_query)
    candidate_ngrams = _build_ngrams(normalized_candidate)
    if not query_ngrams or not candidate_ngrams:
        return base_score

    fuzzy_score = len(query_ngrams & candidate_ngrams) / len(query_ngrams | candidate_ngrams)
    return max(base_score, fuzzy_score)


def _extract_item_quantity_for_alias(user_message: str, alias: str) -> int | None:
    # Prefer segment-local matching to avoid cross-item quantity leakage in
    # utterances like "两瓶水，一条毛巾，一双拖鞋".
    segments = [
        segment.strip()
        for segment in re.split(r"[，。！？；;、,]|(?:和|跟|及|与|还有|并且|以及)", user_message)
        if segment.strip()
    ]
    for segment in segments:
        if alias not in segment:
            continue
        # Support replacement utterances where item comes first:
        # "把水换成4瓶" / "水改成四瓶".
        reverse_segment_pattern = re.search(
            rf"{re.escape(alias)}\s*(?:改成|换成|改为|调整为|改)\s*([零一二两三四五六七八九十\d]+)\s*"
            rf"(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})?",
            segment,
        )
        if reverse_segment_pattern:
            parsed = _parse_number_token(reverse_segment_pattern.group(1))
            if parsed and parsed > 0:
                return parsed

        segment_pattern = re.search(
            rf"([零一二两三四五六七八九十\d]+)\s*(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})?\s*{re.escape(alias)}",
            segment,
        )
        if not segment_pattern:
            continue
        parsed = _parse_number_token(segment_pattern.group(1))
        if parsed and parsed > 0:
            return parsed

    strict_pattern = re.search(
        rf"([零一二两三四五六七八九十\d]+)\s*(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})?\s*{re.escape(alias)}",
        user_message,
    )
    if strict_pattern:
        parsed = _parse_number_token(strict_pattern.group(1))
        if parsed and parsed > 0:
            return parsed

    reverse_strict_pattern = re.search(
        rf"{re.escape(alias)}\s*(?:改成|换成|改为|调整为|改)\s*([零一二两三四五六七八九十\d]+)\s*"
        rf"(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})?",
        user_message,
    )
    if reverse_strict_pattern:
        parsed = _parse_number_token(reverse_strict_pattern.group(1))
        if parsed and parsed > 0:
            return parsed

    alias_matches = list(re.finditer(re.escape(alias), user_message))
    if not alias_matches:
        return None

    for alias_match in alias_matches:
        lookback_start = max(0, alias_match.start() - 16)
        lookback_text = user_message[lookback_start : alias_match.start()]
        relaxed_matches = list(
            re.finditer(
                rf"([零一二两三四五六七八九十\d]+)\s*({ITEM_QUANTITY_CLASSIFIERS_PATTERN})?",
                lookback_text,
            )
        )
        if not relaxed_matches:
            continue

        latest_match = relaxed_matches[-1]
        unit_token = latest_match.group(2)
        if not unit_token:
            continue

        parsed = _parse_number_token(latest_match.group(1))
        if parsed is None or parsed <= 0 or parsed > 20:
            continue
        return parsed

    return None


def _extract_items_from_message(hotel_code: str, user_message: str) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    normalized_message = _normalize_text(user_message)
    mention_candidates = _extract_item_mention_candidates(user_message)
    enabled_items = _enabled_items(hotel_code)

    matched_by_id: dict[str, tuple[ItemCatalogRead, str]] = {}
    item_alias_cache: dict[str, list[str]] = {}
    structured_quantity_by_item_id: dict[str, int] = {}

    # Structured multi-item parsing first, e.g. "两瓶水一条毛巾一双拖鞋".
    # Use non-greedy item name + lookahead so "两瓶水一条毛巾" splits into
    # ("两","水") and ("一","毛巾") instead of greedily consuming "水一条毛巾".
    structured_matches = re.findall(
        rf"([零一二两三四五六七八九十\d]+)\s*(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})\s*([\u4e00-\u9fff]{{1,10}}?)(?=[零一二两三四五六七八九十\d]|[，,、和及与还]|\s|$)",
        user_message,
    )
    if structured_matches:
        for raw_qty, raw_item_name in structured_matches:
            parsed_qty = _parse_number_token(raw_qty)
            if parsed_qty is None or parsed_qty <= 0:
                continue

            best_item: ItemCatalogRead | None = None
            best_alias: str | None = None
            best_score = 0.0
            for item in enabled_items:
                aliases = item_alias_cache.get(item.id)
                if aliases is None:
                    aliases = _item_alias_candidates(item)
                    item_alias_cache[item.id] = aliases
                if not aliases:
                    continue

                # Short generic term fallback: prioritize alias containment for terms
                # like "水" in "两瓶水".
                normalized_raw_item_name = _normalize_text(raw_item_name)
                if (
                    normalized_raw_item_name
                    and len(normalized_raw_item_name) <= 2
                    and any(
                        normalized_raw_item_name in _normalize_text(alias)
                        for alias in aliases
                        if _normalize_text(alias)
                    )
                ):
                    alias_hit = next(
                        (
                            alias
                            for alias in aliases
                            if normalized_raw_item_name in _normalize_text(alias)
                        ),
                        aliases[0],
                    )
                    score = 0.6
                    if score > best_score:
                        best_item = item
                        best_alias = alias_hit
                        best_score = score
                    continue

                alias, score = _best_item_alias_for_mention(raw_item_name, aliases)
                if alias is None:
                    continue
                if score > best_score:
                    best_item = item
                    best_alias = alias
                    best_score = score

            # Structured "数量+量词+物品" has stronger prior than free-text mention matching.
            # Use a lower threshold so "两瓶水" can map to catalog items like "纯净水".
            if best_item is None or best_alias is None or best_score < 0.30:
                continue

            matched_by_id[best_item.id] = (best_item, best_alias)
            structured_quantity_by_item_id[best_item.id] = parsed_qty

    for item in enabled_items:
        native_aliases = _native_item_aliases(item)
        matched_native_alias = next(
            (
                alias
                for alias in native_aliases
                if _normalize_text(alias)
                and _normalize_text(alias) in normalized_message
                and _score_item_alias_match(user_message, alias) >= 0.88
            ),
            None,
        )
        if matched_native_alias:
            matched_by_id.setdefault(item.id, (item, matched_native_alias))
        item_alias_cache[item.id] = _item_alias_candidates(item)

    selected_item_ids = set(matched_by_id.keys())
    # If structured segments have already identified items, avoid fuzzy expansion
    # adding unrelated items (e.g. "地巾") from noisy whole-sentence mentions.
    if not structured_quantity_by_item_id:
        for mention in mention_candidates:
            best_item: ItemCatalogRead | None = None
            best_alias: str | None = None
            best_score = 0.0
            second_score = 0.0

            for item in enabled_items:
                if item.id in selected_item_ids:
                    continue
                aliases = item_alias_cache.get(item.id, [])
                if not aliases:
                    continue
                alias, score = _best_item_alias_for_mention(mention, aliases)
                if alias is None:
                    continue
                if score > best_score:
                    second_score = best_score
                    best_score = score
                    best_alias = alias
                    best_item = item
                elif score > second_score:
                    second_score = score

            is_confident = best_score >= 0.82 and (best_score - second_score >= 0.06 or second_score < 0.80)
            if best_item is None or best_alias is None or not is_confident:
                continue

            selected_item_ids.add(best_item.id)
            matched_by_id[best_item.id] = (best_item, best_alias)

    matched_by_id = _dedupe_contained_item_alias_matches(normalized_message, matched_by_id)

    for item_id, (item, matched_alias) in matched_by_id.items():
        aliases = item_alias_cache.get(item_id, []) or _item_alias_candidates(item)

        quantity = None
        if item_id in structured_quantity_by_item_id:
            quantity = structured_quantity_by_item_id[item_id]
        for alias in aliases:
            if quantity is not None:
                break
            quantity = _extract_item_quantity_for_alias(user_message, alias)

        option_values = [
            option.strip()
            for option in getattr(item, "option_values", [])
            if isinstance(option, str) and option.strip()
        ]
        selected_option = _extract_item_option_from_message(user_message, option_values)
        guide_trigger_mode_value = getattr(item, "guide_trigger_mode", "first_hit_always")
        if hasattr(guide_trigger_mode_value, "value"):
            guide_trigger_mode_value = getattr(guide_trigger_mode_value, "value")

        items.append(
            {
                "item_id": item.id,
                "item_name": item.item_name,
                "matched_alias": matched_alias,
                "quantity": quantity or item.default_quantity,
                "quantity_explicit": quantity is not None,
                "max_quantity": item.max_quantity,
                "over_limit_script": item.over_limit_script,
                "guide_script": (item.guide_script or "").strip() or None,
                "guide_trigger_mode": str(guide_trigger_mode_value or "first_hit_always"),
                "guide_prompted": False,
                "option_values": option_values,
                "option_prompt": (item.option_prompt or "").strip() or None,
                "selected_option": selected_option,
            }
        )

    return items


def _build_item_slot_from_catalog_item(item: ItemCatalogRead, *, matched_alias: str | None = None) -> dict[str, Any]:
    option_values = [
        option.strip()
        for option in getattr(item, "option_values", [])
        if isinstance(option, str) and option.strip()
    ]
    guide_trigger_mode_value = getattr(item, "guide_trigger_mode", "first_hit_always")
    if hasattr(guide_trigger_mode_value, "value"):
        guide_trigger_mode_value = getattr(guide_trigger_mode_value, "value")

    return {
        "item_id": item.id,
        "item_name": item.item_name,
        "matched_alias": matched_alias or item.item_name,
        "quantity": item.default_quantity,
        "quantity_explicit": False,
        "max_quantity": item.max_quantity,
        "over_limit_script": item.over_limit_script,
        "guide_script": (item.guide_script or "").strip() or None,
        "guide_trigger_mode": str(guide_trigger_mode_value or "first_hit_always"),
        "guide_prompted": False,
        "option_values": option_values,
        "option_prompt": (item.option_prompt or "").strip() or None,
        "selected_option": None,
    }


def _parse_llm_item_name_candidates(raw_value: Any) -> list[str]:
    candidates: list[str] = []

    if isinstance(raw_value, str):
        candidates = [item.strip() for item in re.split(r"[、,，/;；\n]+", raw_value) if item.strip()]
    elif isinstance(raw_value, list):
        for item in raw_value:
            if not isinstance(item, str):
                continue
            candidates.extend([value.strip() for value in re.split(r"[、,，/;；\n]+", item) if value.strip()])
    elif isinstance(raw_value, dict):
        if isinstance(raw_value.get("item_name"), str):
            candidates.extend(
                [value.strip() for value in re.split(r"[、,，/;；\n]+", raw_value["item_name"]) if value.strip()]
            )
    return _dedupe_texts(candidates)


def _coerce_llm_item_candidate_names(
    hotel_code: str,
    raw_value: Any,
    *,
    max_candidates: int = 5,
) -> list[str]:
    item_name_candidates = _parse_llm_item_name_candidates(raw_value)
    if not item_name_candidates:
        return []

    enabled_items = _enabled_items(hotel_code)
    resolved_names: list[str] = []

    for item_name_candidate in item_name_candidates:
        best_item: ItemCatalogRead | None = None
        best_score = 0.0
        for item in enabled_items:
            alias_candidates = _item_alias_candidates(item)
            if not alias_candidates:
                continue
            _, score = _best_item_alias_for_mention(item_name_candidate, alias_candidates)
            if score > best_score:
                best_score = score
                best_item = item

        if best_item is None or best_score < 0.35:
            continue
        resolved_names.append(best_item.item_name)

    return _dedupe_texts(resolved_names)[:max_candidates]


def _item_candidate_tail_tokens(mention: str) -> list[str]:
    normalized_mention = _normalize_item_match_text(mention)
    if not normalized_mention:
        return []

    tokens: list[str] = []
    if len(normalized_mention) >= 2:
        tokens.append(normalized_mention[-2:])

    single_char_allowed = {_normalize_text(token) for token in ITEM_GENERIC_SINGLE_CHAR_TOKENS}
    last_char = normalized_mention[-1]
    if last_char in single_char_allowed:
        tokens.append(last_char)

    return _dedupe_texts(tokens)


def _coerce_item_candidate_names_from_user_message(
    hotel_code: str,
    user_message: str,
    *,
    max_candidates: int = 5,
) -> list[str]:
    mention_candidates = _extract_item_mention_candidates(user_message)
    if not mention_candidates:
        mention_candidates = [user_message]

    enabled_items = _enabled_items(hotel_code)
    if not enabled_items:
        return []

    item_alias_cache: dict[str, list[str]] = {
        item.id: _item_alias_candidates(item)
        for item in enabled_items
    }

    item_scores: dict[str, float] = {}

    for mention in mention_candidates:
        for item in enabled_items:
            aliases = item_alias_cache.get(item.id, [])
            if not aliases:
                continue
            _, score = _best_item_alias_for_mention(mention, aliases)
            if score < 0.42:
                continue
            current_score = item_scores.get(item.id, 0.0)
            if score > current_score:
                item_scores[item.id] = score

    if not item_scores:
        for mention in mention_candidates:
            tail_tokens = _item_candidate_tail_tokens(mention)
            if not tail_tokens:
                continue

            for item in enabled_items:
                aliases = item_alias_cache.get(item.id, [])
                if not aliases:
                    continue
                normalized_aliases = [
                    _normalize_item_match_text(alias)
                    for alias in aliases
                    if _normalize_item_match_text(alias)
                ]
                if not normalized_aliases:
                    continue

                tail_match_score = 0.0
                for token in tail_tokens:
                    if any(alias.endswith(token) for alias in normalized_aliases):
                        tail_match_score = max(tail_match_score, 0.4 if len(token) >= 2 else 0.36)
                    elif len(token) >= 2 and any(token in alias for alias in normalized_aliases):
                        tail_match_score = max(tail_match_score, 0.34)

                if tail_match_score <= 0.0:
                    continue
                current_score = item_scores.get(item.id, 0.0)
                if tail_match_score > current_score:
                    item_scores[item.id] = tail_match_score

    if not item_scores:
        return []

    item_by_id = {item.id: item for item in enabled_items}
    ranked = sorted(
        (
            (item_by_id[item_id], score)
            for item_id, score in item_scores.items()
            if item_id in item_by_id
        ),
        key=lambda entry: (-entry[1], entry[0].item_name),
    )
    return _dedupe_texts([item.item_name for item, _ in ranked])[:max_candidates]


def _coerce_llm_item_value_to_items(hotel_code: str, raw_value: Any) -> list[dict[str, Any]]:
    item_name_candidates = _parse_llm_item_name_candidates(raw_value)
    if not item_name_candidates:
        return []

    enabled_items = _enabled_items(hotel_code)
    matched_items: list[dict[str, Any]] = []

    for item_name_candidate in item_name_candidates:
        extracted_items = _extract_items_from_message(hotel_code, item_name_candidate)
        if extracted_items:
            matched_items = _merge_items(matched_items, extracted_items)
            continue

        normalized_candidate = _normalize_text(item_name_candidate)
        normalized_item_candidate = _normalize_item_match_text(item_name_candidate)
        if not normalized_candidate:
            continue

        exact_item: ItemCatalogRead | None = None
        for item in enabled_items:
            alias_candidates = _item_alias_candidates(item)
            if any(
                _normalize_text(alias) == normalized_candidate
                or _normalize_item_match_text(alias) == normalized_item_candidate
                for alias in alias_candidates
            ):
                exact_item = item
                break
        if exact_item is not None:
            matched_items = _merge_items(
                matched_items,
                [_build_item_slot_from_catalog_item(exact_item, matched_alias=item_name_candidate)],
            )
            continue

        best_item: ItemCatalogRead | None = None
        best_alias: str | None = None
        best_score = 0.0
        second_score = 0.0
        for item in enabled_items:
            alias_candidates = _item_alias_candidates(item)
            if not alias_candidates:
                continue
            alias, score = _best_item_alias_for_mention(item_name_candidate, alias_candidates)
            if alias is None:
                continue
            if score > best_score:
                second_score = best_score
                best_score = score
                best_alias = alias
                best_item = item
            elif score > second_score:
                second_score = score

        confident_single_choice = best_score >= 0.42 and (best_score - second_score >= 0.08 or second_score < 0.35)
        if best_item is None or best_alias is None or not confident_single_choice:
            continue

        matched_items = _merge_items(
            matched_items,
            [_build_item_slot_from_catalog_item(best_item, matched_alias=best_alias)],
        )

    return matched_items


def _extract_item_quantity_follow_up(user_message: str) -> int | None:
    normalized_message = user_message.strip()
    if not normalized_message:
        return None

    # Strip punctuation and common ASR filler words before matching
    cleaned = re.sub(r"[\s，。！？、,.!?;:：；]+", "", normalized_message)
    cleaned = re.sub(
        r"^(?:嗯+|哦+|啊+|好的|好|那就|那|就|要|来|给我|帮我|送我|想要?|需要|我要|请|再来)",
        "",
        cleaned,
    )
    if not cleaned:
        return None

    # Pattern 1: number + optional classifier + optional tail (e.g. "两瓶就行")
    quantity_match = re.match(
        rf"^([零一二两三四五六七八九十\d]+)\s*(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})?"
        r"\s*(?:就行|即可|就好|就可以|谢谢|吧|的|啊|呀)?\s*$",
        cleaned,
    )
    if quantity_match:
        parsed = _parse_number_token(quantity_match.group(1))
        if parsed is not None and parsed > 0:
            return parsed

    # Pattern 2: number + classifier + item name (e.g. "两双拖鞋", "三瓶水")
    quantity_with_item = re.match(
        rf"^([零一二两三四五六七八九十\d]+)\s*(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})\s*[\u4e00-\u9fff]{{1,6}}"
        r"\s*(?:就行|即可|就好|就可以|谢谢|吧)?\s*$",
        cleaned,
    )
    if quantity_with_item:
        parsed = _parse_number_token(quantity_with_item.group(1))
        if parsed is not None and parsed > 0:
            return parsed

    return None


def _merge_items(
    existing_items: list[dict[str, Any]],
    new_items: list[dict[str, Any]],
    *,
    incremental: bool = False,
) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {item["item_id"]: deepcopy(item) for item in existing_items}

    for item in new_items:
        existing = merged.get(item["item_id"])
        if existing is None:
            merged[item["item_id"]] = item
            continue

        combined = deepcopy(existing)
        new_qty = item.get("quantity") or 0
        new_explicit = item.get("quantity_explicit", False)

        if incremental and new_explicit and existing.get("quantity_explicit"):
            # Accumulate: "再加5瓶水" → existing 2 + new 5 = 7
            combined["quantity"] = (existing.get("quantity") or 0) + new_qty
            combined["quantity_explicit"] = True
        elif new_explicit:
            # New explicit quantity replaces non-explicit default
            combined["quantity"] = new_qty
            combined["quantity_explicit"] = True
        elif existing.get("quantity_explicit"):
            # Keep existing explicit, ignore new non-explicit
            pass
        else:
            combined.update(item)

        if item.get("selected_option"):
            combined["selected_option"] = item["selected_option"]
        elif existing.get("selected_option"):
            combined["selected_option"] = existing["selected_option"]
        if existing.get("guide_prompted") or item.get("guide_prompted"):
            combined["guide_prompted"] = True
        merged[item["item_id"]] = combined

    return list(merged.values())


def _looks_like_incremental_item_request(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    if not normalized:
        return False

    incremental_tokens = (
        "再送",
        "再来",
        "再拿",
        "再要",
        "再给我",
        "再帮我",
        "再加",
        "再补",
        "还要",
        "续",
        "加点",
        "增补",
        "添",
        "补发",
        "追加"
    )
    return any(_normalize_text(token) in normalized for token in incremental_tokens)


def _looks_like_explicit_item_request_message(user_message: str) -> bool:
    if not user_message.strip():
        return False
    normalized = _normalize_text(user_message)
    if not normalized:
        return False

    has_request_verb = any(_normalize_text(token) in normalized for token in ITEM_REQUEST_PREFIXES)
    has_classifier_quantity = bool(
        re.search(rf"[零一二两三四五六七八九十\d]+\s*(?:{ITEM_QUANTITY_CLASSIFIERS_PATTERN})", user_message)
    )
    has_candidates = bool(_extract_item_mention_candidates(user_message))
    return has_candidates and (has_request_verb or has_classifier_quantity)


def _accumulate_item_quantities(
    existing_items: list[dict[str, Any]],
    new_items: list[dict[str, Any]],
    *,
    cap_to_max: bool = True,
) -> list[dict[str, Any]]:
    """Accumulate quantities for overlapping items and optionally cap at max_quantity.

    Returns the merged list.  When *cap_to_max* is True (default) each item's
    quantity is silently capped at its ``max_quantity`` so callers never see a
    value above the catalog limit.
    """
    merged = _merge_items(existing_items, new_items)
    if not existing_items or not new_items:
        if cap_to_max:
            _cap_items_to_max_quantity(merged)
        return merged

    existing_by_item_id = {
        str(item.get("item_id")): item
        for item in existing_items
        if isinstance(item, dict) and item.get("item_id")
    }
    new_by_item_id = {
        str(item.get("item_id")): item
        for item in new_items
        if isinstance(item, dict) and item.get("item_id")
    }

    for item in merged:
        item_id = str(item.get("item_id") or "")
        if not item_id:
            continue

        existing = existing_by_item_id.get(item_id)
        current = new_by_item_id.get(item_id)
        if not existing or not current:
            continue

        existing_qty = int(existing.get("quantity") or 0)
        current_qty = int(current.get("quantity") or 0)
        if existing_qty <= 0 or current_qty <= 0:
            continue

        item["quantity"] = existing_qty + current_qty
        item["quantity_explicit"] = True

    if cap_to_max:
        _cap_items_to_max_quantity(merged)

    return merged


def _cap_items_to_max_quantity(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cap each item's quantity at its max_quantity. Returns the same list (mutated)."""
    for item in items:
        max_qty = item.get("max_quantity")
        if max_qty is None:
            continue
        qty = item.get("quantity") or 0
        if qty > max_qty:
            logger.info(
                "Capping item %s (%s) quantity %d → %d (max_quantity)",
                item.get("item_id"), item.get("item_name"), qty, max_qty,
            )
            item["quantity"] = max_qty
            item["quantity_explicit"] = True
    return items


def _extract_item_option_from_message(user_message: str, option_values: list[str]) -> str | None:
    if not option_values:
        return None

    normalized_message = _normalize_text(user_message)
    if not normalized_message:
        return None

    candidates = [
        option
        for option in option_values
        if _normalize_text(option) and _normalize_text(option) in normalized_message
    ]
    if not candidates:
        return None

    candidates.sort(key=len, reverse=True)
    return candidates[0]


def _apply_item_options_from_message(items: list[dict[str, Any]], user_message: str) -> list[dict[str, Any]]:
    updated_items = deepcopy(items)
    for item in updated_items:
        option_values = item.get("option_values", [])
        if not isinstance(option_values, list) or not option_values:
            continue

        selected_option = _extract_item_option_from_message(user_message, option_values)
        if selected_option:
            item["selected_option"] = selected_option

    return updated_items


def _item_guide_trigger_mode(item: dict[str, Any]) -> str:
    mode = str(item.get("guide_trigger_mode") or "").strip()
    if mode in {"missing_quantity", "first_hit_always"}:
        return mode
    return "first_hit_always"


def _should_trigger_item_guide_script(item: dict[str, Any]) -> bool:
    if bool(item.get("guide_prompted", False)):
        return False
    if _item_guide_trigger_mode(item) == "missing_quantity":
        return not bool(item.get("quantity_explicit"))
    return True


def _needs_item_option_prompt(item: dict[str, Any]) -> bool:
    option_values = item.get("option_values", [])
    if not isinstance(option_values, list) or not option_values:
        return False

    selected_option = str(item.get("selected_option") or "").strip()
    return not selected_option


def _render_item_option_prompt(item: dict[str, Any]) -> str | None:
    option_values = item.get("option_values", [])
    if not isinstance(option_values, list):
        return None

    normalized_options = [
        option.strip()
        for option in option_values
        if isinstance(option, str) and option.strip()
    ]
    if not normalized_options:
        return None

    options_text = "、".join(normalized_options)
    custom_prompt = str(item.get("option_prompt") or "").strip()
    if custom_prompt:
        if "{options}" in custom_prompt:
            return custom_prompt.replace("{options}", options_text)
        return custom_prompt

    return f"我们有{options_text}，请问您要哪一种？"


def _extract_repair_device(user_message: str) -> str | None:
    for keyword in REPAIR_DEVICE_KEYWORDS:
        if keyword in user_message:
            return keyword
    return None


def _extract_repair_issue(user_message: str) -> str | None:
    for keyword in REPAIR_ISSUE_KEYWORDS:
        if keyword in user_message:
            return keyword

    device_match = re.search(r"(空调|电视|灯|灯光|门锁|热水器|马桶|淋浴|花洒|电话)(.+)", user_message)
    if device_match:
        return device_match.group(2).strip("，。！？ ")

    return None


def _extract_allow_entry(user_message: str) -> str | None:
    normalized = _normalize_text(user_message)

    if normalized in {
        "是",
        "是的",
        "可以",
        "允许",
        "能",
        "好的",
        "好",
        "行",
        "可以的",
        "允许的",
        "没问题",
        "对",
        "对的",
        "嗯",
        "嗯嗯",
    }:
        return "是"
    if normalized in {
        "否",
        "不是",
        "不行",
        "不能",
        "不可以",
        "不允许",
        "不用",
        "不要",
        "不需要",
    }:
        return "否"

    negative_patterns = (
        "不是",
        "不可以",
        "不要进房",
        "不能进房",
        "不允许",
        "不行",
        "不让进",
        "不用进房",
        "别进房",
    )
    positive_patterns = (
        "是的",
        "可以",
        "允许",
        "能进",
        "可以进",
        "自己进",
        "刷卡进去",
        "进就行",
        "没问题",
        "好",
        "好的",
        "行",
        "对",
    )

    if any(pattern in normalized for pattern in negative_patterns):
        return "否"
    if any(pattern in normalized for pattern in positive_patterns):
        return "是"
    return None


def _coerce_llm_boolean_value(value: Any) -> str | None:
    if isinstance(value, bool):
        return "是" if value else "否"

    if isinstance(value, str):
        normalized = _normalize_text(value)
        if not normalized:
            return None
        if any(token in normalized for token in BOOLEAN_YES_TOKENS):
            return "是"
        if any(token in normalized for token in BOOLEAN_NO_TOKENS):
            return "否"

    return None


def _match_single_select_option(value: Any, enum_options: list[str]) -> str | None:
    if not isinstance(value, str):
        return None

    normalized_value = _normalize_text(value)
    if not normalized_value:
        return None

    normalized_options = [(option, _normalize_text(option)) for option in enum_options if option.strip()]
    for option, normalized_option in normalized_options:
        if normalized_value == normalized_option:
            return option

    for option, normalized_option in normalized_options:
        if normalized_option and (normalized_option in normalized_value or normalized_value in normalized_option):
            return option

    return None


def _coerce_llm_slot_value(slot_schema: dict[str, Any], value: Any) -> Any | None:
    if value in (None, "", []):
        return None

    slot_type = str(slot_schema.get("slot_type") or "text").strip()
    enum_options = [
        str(option).strip()
        for option in (slot_schema.get("enum_options") or [])
        if isinstance(option, str) and option.strip()
    ]

    if slot_type == "number":
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            parsed = int(value)
            return parsed if parsed > 0 else None
        if isinstance(value, str):
            number_match = re.search(r"[零一二两三四五六七八九十\d]+", value)
            token = number_match.group(0) if number_match else value.strip()
            parsed = _parse_number_token(token) or _parse_positive_int(token)
            return parsed if parsed and parsed > 0 else None
        return None

    if slot_type == "boolean":
        return _coerce_llm_boolean_value(value)

    if slot_type == "single_select":
        return _match_single_select_option(value, enum_options)

    if slot_type == "multi_select":
        raw_values: list[str] = []
        if isinstance(value, str):
            raw_values = [item.strip() for item in re.split(r"[、,，/;；\s]+", value) if item.strip()]
        elif isinstance(value, list):
            raw_values = [str(item).strip() for item in value if str(item).strip()]
        if not raw_values:
            return None
        matched_values: list[str] = []
        for item in raw_values:
            matched = _match_single_select_option(item, enum_options)
            if matched and matched not in matched_values:
                matched_values.append(matched)
        return matched_values or None

    if isinstance(value, str):
        normalized_text = re.sub(r"\s+", " ", value).strip()
        return normalized_text or None

    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)

    return None


def _merge_llm_extracted_slots(
    hotel_code: str,
    slot_values: dict[str, Any],
    llm_extracted_slots: dict[str, Any],
    schema_items: list[dict[str, Any]],
    user_message: str | None = None,
) -> dict[str, Any]:
    if not llm_extracted_slots:
        return slot_values

    slot_schema = _slot_schema_by_key(schema_items)
    merged = deepcopy(slot_values)

    ordered_slot_keys: list[str] = []
    for preferred_key in ("item_name", "items"):
        if preferred_key in llm_extracted_slots:
            ordered_slot_keys.append(preferred_key)
    ordered_slot_keys.extend(
        slot_key
        for slot_key in llm_extracted_slots.keys()
        if slot_key not in {"item_name", "items"}
    )

    for slot_key in ordered_slot_keys:
        raw_value = llm_extracted_slots.get(slot_key)
        schema_item = slot_schema.get(slot_key)
        if schema_item is None:
            continue

        if slot_key in {"item_name", "items"}:
            llm_item_candidate_names = _coerce_llm_item_candidate_names(hotel_code, raw_value, max_candidates=5)
            if len(llm_item_candidate_names) > 1 and not _looks_like_explicit_multi_item_request(user_message or ""):
                continue
            llm_items = _coerce_llm_item_value_to_items(hotel_code, raw_value)
            if not llm_items:
                continue
            existing_items = merged.get("items", [])
            if not isinstance(existing_items, list):
                existing_items = []
            merged["items"] = _merge_items(existing_items, llm_items)
            continue

        if not schema_item.get("allow_llm_guess", True):
            continue

        normalized_value = _coerce_llm_slot_value(schema_item, raw_value)
        if normalized_value in (None, "", []):
            continue

        if slot_key == "quantity":
            existing_items = merged.get("items", [])
            if isinstance(existing_items, list) and existing_items:
                updated_items: list[dict[str, Any]] = []
                for item in existing_items:
                    if not isinstance(item, dict):
                        continue
                    copied_item = deepcopy(item)
                    copied_item["quantity"] = normalized_value
                    copied_item["quantity_explicit"] = True
                    updated_items.append(copied_item)
                if updated_items:
                    merged["items"] = updated_items
                    continue

        if merged.get(slot_key) not in (None, "", []):
            continue
        merged[slot_key] = normalized_value

    return merged


def _required_missing_slots(intent_code: str, schema_items: list[dict[str, Any]], slot_values: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    items_value = slot_values.get("items", [])
    has_items_value = isinstance(items_value, list) and bool(items_value)

    for item in schema_items:
        if not item["is_required"]:
            continue

        slot_key = item["slot_key"]

        if slot_key == "item_name" and has_items_value:
            continue

        if slot_key == "item_name":
            if not slot_values.get("items"):
                missing.append(slot_key)
            continue

        if slot_key == "quantity" and has_items_value:
            if any(
                not isinstance(item_value, dict) or item_value.get("quantity") is None
                for item_value in items_value
            ):
                missing.append(slot_key)
                continue
            if any(
                isinstance(item_value, dict) and not bool(item_value.get("quantity_explicit"))
                for item_value in items_value
            ):
                missing.append(slot_key)
            continue

        value = slot_values.get(slot_key)
        if value in (None, "", []):
            missing.append(slot_key)

    return missing


def _optional_missing_slots(schema_items: list[dict[str, Any]], slot_values: dict[str, Any]) -> list[str]:
    missing: list[str] = []
    items_value = slot_values.get("items", [])
    has_items_value = isinstance(items_value, list) and bool(items_value)

    for item in schema_items:
        if item["is_required"]:
            continue

        slot_key = item["slot_key"]

        if slot_key == "item_name":
            if not slot_values.get("items"):
                missing.append(slot_key)
            continue

        if slot_key == "quantity" and has_items_value:
            if any(
                not isinstance(item_value, dict) or item_value.get("quantity") is None
                for item_value in items_value
            ):
                missing.append(slot_key)
            continue

        value = slot_values.get(slot_key)
        if value in (None, "", []):
            missing.append(slot_key)

    return missing


# ── Built-in slot follow-up prompts (used when no template is configured) ────
_BUILTIN_SLOT_PROMPTS: dict[str, dict[str, str]] = {
    "repair": {
        "device_name": "请问是哪个设备出现了问题？",
        "issue_description": "请问具体是什么故障？",
        "allow_entry": "请问维修人员可以进入房间吗？",
    },
    "housekeeping_appointment": {
        "request_time": "请问您希望什么时候安排打扫？",
        "target_room_number": "请问需要打扫哪个房间？",
    },
    "deliver_items": {
        "item_name": "请问您需要送什么物品？",
        "delivery_time": "请问您希望什么时候送达？",
        "placement_location": "请问放在哪里？",
    },
    "wakeup_appointment": {
        "wakeup_time": "请问您希望几点叫醒？",
        "target_room_number": "请问是哪个房间？",
    },
}
_BUILTIN_SLOT_CLARIFY_PROMPTS: dict[str, dict[str, str]] = {
    "repair": {
        "device_name": "抱歉没听清楚，请问是哪个设备出现了问题？",
        "issue_description": "抱歉没听清楚，请问具体是什么故障？",
        "allow_entry": "请问维修人员是否可以进入房间？",
    },
    "housekeeping_appointment": {
        "request_time": "抱歉没听清楚，请问您希望什么时候安排打扫？",
    },
    "deliver_items": {
        "item_name": "抱歉没听清楚，请问您需要送什么物品？",
        "delivery_time": "抱歉没听清楚，请问您希望什么时候送达？",
    },
}


def _slot_prompt(
    schema_items: list[dict[str, Any]],
    slot_key: str,
    *,
    hotel_code: str,
    intent_code: str,
    seed_text: str,
    clarify: bool = False,
) -> tuple[str, str]:
    template_prompt, template_source = _slot_prompt_template(
        hotel_code=hotel_code,
        intent_code=intent_code,
        slot_key=slot_key,
        clarify=clarify,
        seed_text=seed_text,
    )
    if template_prompt and template_source:
        return template_prompt, template_source

    # Built-in fallback prompts per intent+slot
    builtin_map = _BUILTIN_SLOT_CLARIFY_PROMPTS if clarify else _BUILTIN_SLOT_PROMPTS
    builtin_prompt = builtin_map.get(intent_code, {}).get(slot_key)
    if builtin_prompt:
        return builtin_prompt, f"builtin_{'clarify' if clarify else 'follow_up'}:{intent_code}.{slot_key}"

    # Generic fallback by slot_key
    generic_prompts: dict[str, str] = {
        "device_name": "请问是哪个设备出现了问题？",
        "issue_description": "请问具体是什么故障？",
        "request_time": "请问您希望什么时候安排？",
        "delivery_time": "请问您希望什么时候送达？",
        "placement_location": "请问放在哪里？",
        "wakeup_time": "请问您希望几点叫醒？",
        "target_room_number": "请问是哪个房间？",
        "allow_entry": "请问工作人员是否可以进入房间？",
    }
    generic_prompt = generic_prompts.get(slot_key)
    if generic_prompt:
        return generic_prompt, f"generic_slot_prompt:{slot_key}"

    return "请问还有什么需要补充的吗？", "generic_fallback"


# ── Item unit (量词) mapping ──────────────────────────────────────────────────
# Ordered from most-specific to least-specific so the first match wins.
_ITEM_UNIT_RULES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("拖鞋", "袜子", "袜"), "双"),
    (("水", "可乐", "雪碧", "茶", "咖啡", "果汁", "牛奶", "饮料", "饮品", "啤酒", "红酒", "白酒"), "瓶"),
    (("毛巾", "浴巾", "地巾", "面巾", "手巾"), "条"),
    (("牙刷", "牙具", "剃须刀", "梳子", "洗漱"), "套"),
    (("纸巾", "抽纸", "卷纸", "卫生纸", "湿巾"), "包"),
    (("充电线", "数据线", "充电器线"), "根"),
    (("雨伞", "伞"), "把"),
    (("杯子", "纸杯", "马克杯"), "个"),
    (("枕头", "枕套"), "个"),
    (("被子", "床单", "被套"), "套"),
    (("拖鞋",), "双"),  # fallback for any remaining 拖鞋 variant
)


def _item_unit(name: str) -> str:
    """Return the most appropriate Chinese unit (量词) for the given item name."""
    for keywords, unit in _ITEM_UNIT_RULES:
        if any(kw in name for kw in keywords):
            return unit
    return "个"


def _format_item_natural(item: dict[str, Any]) -> str:
    """Format an item as natural Chinese with proper unit, e.g. '2双拖鞋'."""
    name = str(item.get("item_name", "")).strip()
    qty = item.get("quantity", 1) or 1
    unit = _item_unit(name)
    return f"{qty}{unit}{name}"


def _naturalize_service_reply(user_message: str, reply_text: str) -> ConsultationRewriteResult:
    """Use LLM rewrite for warmer, less template-like service responses."""
    normalized = reply_text.strip()
    if not normalized:
        return ConsultationRewriteResult(
            answer=normalized,
            provider=None,
            model=None,
            strategy="service_reply_empty",
            error=None,
        )
    rewrite = rewrite_consultation_answer(user_message, normalized)
    rewritten = (rewrite.answer or "").strip()
    if rewritten:
        return ConsultationRewriteResult(
            answer=rewritten,
            provider=rewrite.provider,
            model=rewrite.model,
            strategy=f"service_{rewrite.strategy}",
            error=rewrite.error,
        )
    return ConsultationRewriteResult(
        answer=normalized,
        provider=rewrite.provider,
        model=rewrite.model,
        strategy="service_rewrite_fallback_original",
        error=rewrite.error,
    )


def _format_service_summary_value(slot_key: str, value: Any, slot_values: dict[str, Any]) -> str | None:
    if value in (None, "", []):
        return None

    if slot_key == "item_name":
        items = slot_values.get("items", [])
        if isinstance(items, list) and items:
            item_text = "、".join(
                _format_item_natural(item)
                for item in items
                if isinstance(item, dict) and str(item.get("item_name", "")).strip()
            )
            return item_text or None
        return None

    if slot_key == "quantity" and slot_values.get("items"):
        # quantity is already expressed in item summary.
        return None

    if slot_key == "items" and isinstance(value, list):
        item_text = "、".join(
            _format_item_natural(item)
            for item in value
            if isinstance(item, dict) and str(item.get("item_name", "")).strip()
        )
        return item_text or None

    if isinstance(value, list):
        text_list = [str(item).strip() for item in value if str(item).strip()]
        return "、".join(text_list) if text_list else None

    if isinstance(value, bool):
        return "是" if value else "否"

    text = str(value).strip()
    return text or None


def _render_service_summary(
    intent_code: str,
    slot_values: dict[str, Any],
    schema_items: list[dict[str, Any]] | None = None,
) -> str:
    if intent_code == "deliver_items":
        # Natural Chinese summary: "下午6点为您送2份拖鞋、1份水、1份毛巾"
        item_summary = _format_service_summary_value("items", slot_values.get("items"), slot_values)
        if not item_summary:
            item_summary = _format_service_summary_value("item_name", slot_values.get("item_name"), slot_values)

        delivery_time = slot_values.get("delivery_time")
        time_str = str(delivery_time).strip() if delivery_time else ""

        if item_summary and time_str:
            return f"{time_str}为您送{item_summary}"
        elif item_summary:
            return f"为您送{item_summary}"
        elif time_str:
            return f"{time_str}为您送物品"
        return ""

    if intent_code == "wakeup_appointment":
        parts: list[str] = []
        if slot_values.get("wakeup_time"):
            parts.append(f"叫醒时间：{slot_values['wakeup_time']}")
        if slot_values.get("target_room_number"):
            parts.append(f"房间：{slot_values['target_room_number']}")
        if parts:
            return "，".join(parts)

    schema = list(schema_items or [])
    schema_by_key = _slot_schema_by_key(schema)
    ordered_slot_keys = [
        str(item.get("slot_key"))
        for item in schema
        if isinstance(item, dict) and item.get("slot_key")
    ]
    for slot_key in slot_values:
        if slot_key not in ordered_slot_keys:
            ordered_slot_keys.append(slot_key)

    rendered_parts: list[str] = []
    for slot_key in ordered_slot_keys:
        raw_value = slot_values.get(slot_key)
        rendered_value = _format_service_summary_value(slot_key, raw_value, slot_values)
        if not rendered_value:
            continue

        schema_item = schema_by_key.get(slot_key, {})
        label = str(schema_item.get("confirm_label") or schema_item.get("slot_name") or slot_key).strip()
        if not label:
            label = slot_key
        rendered_parts.append(f"{label}：{rendered_value}")

    return "，".join(rendered_parts)


def _render_template(template: str, summary: str) -> str:
    return template.replace("{summary}", summary)


def _service_more_help_message() -> str:
    return "请问还需要我继续帮您处理其他事情吗？"


def _service_cancel_message(intent: ServiceIntentRead) -> str:
    intent_name = str(intent.intent_name or "服务").strip()
    return f"好的，已为您取消本次{intent_name}需求。"


def _service_confirmation_message(summary: str) -> str:
    if summary:
        return f"我已整理好您的需求：{summary}。请确认是否这样安排？"
    return "我已整理好您的需求，请确认是否这样安排？"


def _render_completion_message(
    intent: ServiceIntentRead,
    slot_values: dict[str, Any],
    schema_items: list[dict[str, Any]],
) -> str:
    summary = _render_service_summary(intent.intent_code, slot_values, schema_items).strip()

    # Intent-specific completion messages for better voice experience
    if intent.intent_code == "housekeeping_appointment":
        if summary:
            return f"已为您安排工作人员上门打扫，{summary}，请稍候。"
        return "已为您安排工作人员上门打扫，请稍候。"

    if intent.intent_code == "repair":
        device = slot_values.get("device_name", "")
        issue = slot_values.get("issue_description", "")
        if device and issue:
            return f"已为您安排维修人员上门处理{device}{issue}，请稍候。"
        if device:
            return f"已为您安排维修人员上门检修{device}，请稍候。"
        if summary:
            return f"已为您安排维修人员上门处理，{summary}，请稍候。"
        return "已为您安排维修人员上门处理，请稍候。"

    if intent.intent_code == "deliver_items":
        fallback = f"已为您安排，{summary}，马上送来。" if summary else "已为您安排送物，稍后送到。"
        return generate_service_completion_message(
            intent_code="deliver_items",
            slot_values=slot_values,
            fallback_message=fallback,
        )

    if intent.intent_code == "wakeup_appointment":
        wakeup_time = slot_values.get("wakeup_time", "")
        fallback = f"叫醒服务已安排好，{wakeup_time}准时叫醒您。" if wakeup_time else "叫醒服务已为您安排好，请放心休息。"
        return generate_service_completion_message(
            intent_code="wakeup_appointment",
            slot_values=slot_values,
            fallback_message=fallback,
        )

    if summary:
        return f"已为您安排，{summary}，请稍候。"
    return "已为您安排，请稍候。"


def _service_turn_count(session_id: str) -> int:
    turns = _turn_store.get(session_id, [])
    return sum(
        1
        for turn in turns
        if turn.source == ConversationSource.SERVICE_FSM
        and turn.matched_intent_type == ConversationIntentType.SERVICE
    )


def _periodic_service_summary_payload(
    *,
    session: ConversationSessionRecord,
    service_turn_count: int,
) -> dict[str, Any] | None:
    if service_turn_count <= 0 or service_turn_count % SERVICE_PERIODIC_SUMMARY_INTERVAL != 0:
        return None
    if session.current_intent_type != ConversationIntentType.SERVICE:
        return None

    summary_slot_values_raw = (
        session.service_confirmed_slot_values
        if isinstance(session.service_confirmed_slot_values, dict) and session.service_confirmed_slot_values
        else session.slot_values
    )
    if not isinstance(summary_slot_values_raw, dict) or not summary_slot_values_raw:
        return None

    summary_slot_values = deepcopy(summary_slot_values_raw)
    summary_text: str | None = None

    intent_id = session.current_service_intent_id
    if intent_id:
        try:
            intent = get_service_intent(session.hotel_code, intent_id)
            schema_items = _service_schema(session.hotel_code, intent.id)
            summary_text = _render_service_summary(intent.intent_code, summary_slot_values, schema_items).strip() or None
        except HTTPException:
            summary_text = None

    return {
        "service_periodic_summary_slot_values": summary_slot_values,
        "service_periodic_summary_text": summary_text,
        "service_periodic_summary_turn": session.turn_count,
    }


def _consultation_answer_result(
    *,
    user_message: str,
    standard_answer: str,
    answer_mode: str,
    source: ConversationSource,
) -> ConsultationRewriteResult:
    normalized_answer = standard_answer.strip()

    if answer_mode == AnswerMode.FIXED_SCRIPT:
        return ConsultationRewriteResult(
            answer=normalized_answer,
            provider=None,
            model=None,
            strategy=f"{source.value}_fixed_script",
            error=None,
        )

    rewrite_result = rewrite_consultation_answer(user_message, normalized_answer)

    if rewrite_result.strategy in ("deepseek_controlled_rewrite", "qwen_controlled_rewrite"):
        return ConsultationRewriteResult(
            answer=rewrite_result.answer,
            provider=rewrite_result.provider,
            model=rewrite_result.model,
            strategy=f"{source.value}_{rewrite_result.strategy}",
            error=None,
        )

    return ConsultationRewriteResult(
        answer=rewrite_result.answer or normalized_answer,
        provider=rewrite_result.provider,
        model=rewrite_result.model,
        strategy=f"{source.value}_{rewrite_result.strategy}",
        error=rewrite_result.error,
    )


def _truncate_evidence_content(content: str, limit: int = 320) -> str:
    normalized = content.strip()
    if len(normalized) <= limit:
        return normalized
    return f"{normalized[:limit]}..."


def _build_qa_knowledge_evidences(
    qa_item: Any,
    matched_phrase: str | None,
    confidence: float,
) -> list[KnowledgeEvidenceRead]:
    question = str(getattr(qa_item, "question", "")).strip()
    answer = str(getattr(qa_item, "standard_answer", "")).strip()
    evidence_lines: list[str] = []

    if matched_phrase and matched_phrase.strip() and matched_phrase.strip() != question:
        evidence_lines.append(f"命中问法：{matched_phrase.strip()}")
    if question:
        evidence_lines.append(f"标准问题：{question}")
    if answer:
        evidence_lines.append(f"标准答案：{_truncate_evidence_content(answer)}")

    return [
        KnowledgeEvidenceRead(
            source=ConversationSource.QA_PAIR,
            title="正式问答",
            content="\n".join(evidence_lines) if evidence_lines else "命中已发布正式问答。",
            score=max(0.0, min(1.0, confidence)),
            knowledge_id=getattr(qa_item, "id", None),
            knowledge_name=question or None,
        )
    ]


def _build_draft_knowledge_evidences(
    draft_item: Any,
    confidence: float,
) -> list[KnowledgeEvidenceRead]:
    draft_question = str(getattr(draft_item, "question", "")).strip()
    draft_answer = str(getattr(draft_item, "standard_answer", "")).strip()
    document_name = str(getattr(draft_item, "source_document_name", "")).strip() or None
    evidence_lines: list[str] = []

    if draft_question:
        evidence_lines.append(f"草稿问题：{draft_question}")
    if draft_answer:
        evidence_lines.append(f"草稿答案：{_truncate_evidence_content(draft_answer)}")

    return [
        KnowledgeEvidenceRead(
            source=ConversationSource.DOCUMENT_DRAFT,
            title=f"文档草稿 · {document_name}" if document_name else "文档草稿",
            content="\n".join(evidence_lines) if evidence_lines else "命中文档草稿知识。",
            score=max(0.0, min(1.0, confidence)),
            knowledge_id=getattr(draft_item, "id", None),
            knowledge_name=document_name,
        )
    ]


def _build_rag_knowledge_evidences(
    hotel_code: str,
    retrieved_chunks: list[tuple[Any, float]],
) -> list[KnowledgeEvidenceRead]:
    evidences: list[KnowledgeEvidenceRead] = []
    retrieval_profile = get_rag_retrieval_profile()
    retrieval_mode = retrieval_profile.get("retrieval_mode")
    embedding_provider = retrieval_profile.get("embedding_provider")
    embedding_model = retrieval_profile.get("embedding_model")
    embedding_dimension = retrieval_profile.get("embedding_dimension")

    for chunk, raw_score in retrieved_chunks:
        chunk_content = _truncate_evidence_content(str(getattr(chunk, "content", "")).strip())
        if not chunk_content:
            continue
        chunk_tags = get_document_chunk_effective_tags(hotel_code, str(getattr(chunk, "id", "") or ""))
        if chunk_tags:
            chunk_content = f"标签：{'、'.join(chunk_tags[:10])}\n{chunk_content}"

        document_name = str(getattr(chunk, "document_name", "")).strip() or None
        chunk_index = getattr(chunk, "chunk_index", None)
        title = "RAG 检索片段"
        if document_name and isinstance(chunk_index, int):
            title = f"{document_name} · 片段{chunk_index + 1}"
        elif document_name:
            title = f"{document_name} · 片段"

        score = float(raw_score)
        evidences.append(
            KnowledgeEvidenceRead(
                source=ConversationSource.RAG,
                title=title,
                content=chunk_content,
                score=max(0.0, min(1.0, score)),
                knowledge_id=getattr(chunk, "id", None),
                knowledge_name=document_name,
                retrieval_mode=retrieval_mode if isinstance(retrieval_mode, str) else None,
                embedding_provider=embedding_provider if isinstance(embedding_provider, str) else None,
                embedding_model=embedding_model if isinstance(embedding_model, str) else None,
                embedding_dimension=embedding_dimension if isinstance(embedding_dimension, int) else None,
            )
        )

    return evidences


def _contains_stay_guest(sentence: str) -> bool:
    return bool(re.search(r"(?<!不)住店", _normalize_text(sentence)))


def _contains_non_stay_guest(sentence: str) -> bool:
    normalized = _normalize_text(sentence)
    return "不住店" in normalized or "非住店" in normalized


def _split_rag_candidate_sentences(retrieved_chunks: list[tuple[Any, float]]) -> list[str]:
    candidates: list[str] = []

    for chunk, _score in retrieved_chunks[:3]:
        chunk_content = str(getattr(chunk, "content", "")).strip()
        if not chunk_content:
            continue

        split_items = [
            item.strip()
            for item in re.split(r"[。！？!?；;\n]+", chunk_content)
            if item.strip()
        ]
        if split_items:
            candidates.extend(split_items)
        else:
            candidates.append(chunk_content)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        normalized = _normalize_text(item)
        if not normalized or normalized in seen:
            continue
        deduped.append(item)
        seen.add(normalized)

    return deduped


def _rag_query_variants(ranking_query: str) -> list[str]:
    normalized_query = ranking_query.strip()
    variants: list[str] = []

    if normalized_query:
        variants.append(normalized_query)

    if "补充追问：" in normalized_query:
        follow_up = normalized_query.split("补充追问：", maxsplit=1)[1].strip()
        if follow_up:
            variants.append(follow_up)

    if "；" in normalized_query:
        tail = normalized_query.split("；")[-1].strip()
        if tail:
            variants.append(tail)

    deduped: list[str] = []
    seen: set[str] = set()
    for item in variants:
        normalized = _normalize_text(item)
        if not normalized or normalized in seen:
            continue
        deduped.append(item)
        seen.add(normalized)

    return deduped


def _is_existence_query(hotel_code: str, query: str) -> bool:
    normalized_query = _normalize_text(query)
    if not normalized_query:
        return False
    query_markers = _existence_query_markers_for_hotel(hotel_code)
    if any(marker in normalized_query for marker in query_markers):
        return True

    if "有" in normalized_query and "吗" in normalized_query:
        return True

    if "是否" in normalized_query and ("有" in normalized_query or "提供" in normalized_query):
        return True

    if "能用" in normalized_query or "可以用" in normalized_query or "可用" in normalized_query:
        return True

    return False


def _group_aliases_normalized(hotel_code: str, group: str) -> tuple[str, ...]:
    return _object_alias_groups_normalized_for_hotel(hotel_code).get(group, ())


def _text_mentions_group(hotel_code: str, text: str, group: str) -> bool:
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return False

    aliases = _group_aliases_normalized(hotel_code, group)
    return any(alias in normalized_text for alias in aliases)


def _has_negative_existence_claim(hotel_code: str, text: str, group: str) -> bool:
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return False

    aliases = _group_aliases_normalized(hotel_code, group)
    if not aliases:
        return False

    negative_prefixes = _existence_negative_prefixes_for_hotel(hotel_code)
    for alias in aliases:
        for normalized_prefix in negative_prefixes:
            if f"{normalized_prefix}{alias}" in normalized_text or f"{alias}{normalized_prefix}" in normalized_text:
                return True

    return False


def _has_positive_existence_claim(hotel_code: str, text: str, group: str) -> bool:
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return False

    aliases = _group_aliases_normalized(hotel_code, group)
    if not aliases:
        return False

    if _has_negative_existence_claim(hotel_code, text, group):
        return False

    positive_prefixes = _existence_positive_prefixes_for_hotel(hotel_code)
    positive_hints = _existence_positive_hints_for_hotel(hotel_code)
    for alias in aliases:
        for normalized_prefix in positive_prefixes:
            if f"{normalized_prefix}{alias}" in normalized_text or f"{alias}{normalized_prefix}" in normalized_text:
                return True

        if alias in normalized_text and any(token in normalized_text for token in positive_hints):
            return True

    # ── Relaxed fallback ─────────────────────────────────────────────────────
    # RAG evidence chunks are stored as "问：…\n答：…" pseudo-documents.  The
    # answer part often contains location / time information (e.g. "健身房位于
    # 2楼") which is a strong positive signal but does NOT match the strict
    # prefix patterns above.  If the alias appears anywhere in the evidence
    # text and there is no negative claim, treat it as a positive existence
    # claim so the guard does not incorrectly suppress a correct LLM answer.
    for alias in aliases:
        if alias in normalized_text:
            return True

    return False


def _collect_retrieved_object_groups(hotel_code: str, retrieved_chunks: list[tuple[Any, float]]) -> set[str]:
    groups: set[str] = set()
    for chunk, _score in retrieved_chunks:
        chunk_content = str(getattr(chunk, "content", "")).strip()
        if not chunk_content:
            continue
        groups.update(detect_chunk_object_groups(hotel_code, chunk_content))
    return groups


def _rag_retrieval_focus_is_covered(hotel_code: str, query: str, retrieved_chunks: list[tuple[Any, float]]) -> bool:
    query_groups = detect_query_object_groups(hotel_code, query)
    if not query_groups:
        return True

    evidence_groups = _collect_retrieved_object_groups(hotel_code, retrieved_chunks)
    return bool(query_groups & evidence_groups)


def _rag_answer_has_unsupported_existence_claim(
    *,
    hotel_code: str,
    query: str,
    answer: str,
    retrieved_chunks: list[tuple[Any, float]],
) -> bool:
    if not _is_existence_query(hotel_code, query):
        return False

    query_groups = detect_query_object_groups(hotel_code, query)
    if not query_groups:
        return False

    evidence_text = "。".join(
        str(getattr(chunk, "content", "")).strip()
        for chunk, _score in retrieved_chunks
        if str(getattr(chunk, "content", "")).strip()
    )
    if not evidence_text:
        return False

    for group in sorted(query_groups):
        answer_negative = _has_negative_existence_claim(hotel_code, answer, group)
        answer_positive = _has_positive_existence_claim(hotel_code, answer, group)
        if not answer_negative and not answer_positive:
            continue

        evidence_negative = _has_negative_existence_claim(hotel_code, evidence_text, group)
        evidence_positive = _has_positive_existence_claim(hotel_code, evidence_text, group)
        if answer_negative and not evidence_negative:
            return True
        if answer_positive and not evidence_positive:
            return True
        if answer_negative and evidence_positive and not evidence_negative:
            return True
        if answer_positive and evidence_negative and not evidence_positive:
            return True

    return False


def _build_rag_fallback_answer(ranking_query: str, retrieved_chunks: list[tuple[Any, float]]) -> str:
    if not retrieved_chunks:
        return _knowledge_not_found_answer(ranking_query)

    candidate_sentences = _split_rag_candidate_sentences(retrieved_chunks)
    if not candidate_sentences:
        return _knowledge_not_found_answer(ranking_query)

    normalized_query = _normalize_text(ranking_query)
    query_variants = _rag_query_variants(ranking_query)
    ask_time = any(keyword in normalized_query for keyword in ("几点", "几时", "时间", "到几点", "何时"))
    ask_stay_guest = _contains_stay_guest(ranking_query) and not _contains_non_stay_guest(ranking_query)
    ask_non_stay_guest = _contains_non_stay_guest(ranking_query)

    scored_candidates: list[tuple[float, str, float]] = []
    for sentence in candidate_sentences:
        base_score = max((_score_text_match(variant, sentence) for variant in query_variants), default=0.0)
        score = base_score

        if ask_stay_guest:
            if _contains_stay_guest(sentence):
                score += 0.22
            if _contains_non_stay_guest(sentence):
                score -= 0.25

        if ask_non_stay_guest:
            if _contains_non_stay_guest(sentence):
                score += 0.22
            if _contains_stay_guest(sentence) and not _contains_non_stay_guest(sentence):
                score -= 0.2

        # 用户已明确“收费”时，优先选择包含价格/收费表达的句子
        if "收费" in normalized_query or "多少钱" in normalized_query or "价格" in normalized_query:
            if "收费" in sentence or "免费" in sentence or "元" in sentence:
                score += 0.08

        if ask_time:
            if re.search(r"\d{1,2}\s*[:：点]\s*\d{0,2}", sentence) or "时间" in sentence or "营业" in sentence:
                score += 0.25
            elif "开放" in sentence or "开始" in sentence or "结束" in sentence:
                score += 0.16

        scored_candidates.append((score, sentence, base_score))

    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    best_score, best_sentence, base_score = scored_candidates[0]

    has_time_evidence = bool(
        re.search(r"\d{1,2}\s*[:：点]\s*\d{0,2}", best_sentence)
        or "时间" in best_sentence
        or "营业" in best_sentence
        or "开始" in best_sentence
        or "结束" in best_sentence
    )

    if ask_time and has_time_evidence:
        if best_score < 0.22:
            return _knowledge_not_found_answer(ranking_query)
    elif best_score < 0.28 or base_score < 0.18:
        return _knowledge_not_found_answer(ranking_query)

    if len(best_sentence) > 160:
        best_sentence = f"{best_sentence[:160]}..."

    return f"{best_sentence}。如您需要，我可以为您转人工进一步确认。"


def _rag_consultation_result(
    *,
    hotel_code: str,
    session: ConversationSessionRecord,
    user_message: str,
    retrieval_query: str | None = None,
) -> dict[str, Any] | None:
    retrieval_strategy = _retrieval_strategy_config(hotel_code)
    retrieval_queries = _rag_retrieval_query_candidates(
        session=session,
        user_message=user_message,
        retrieval_query=retrieval_query,
    )
    if not retrieval_queries:
        retrieval_queries = [(retrieval_query or user_message).strip() or user_message]

    effective_query = retrieval_queries[0]
    retrieved_chunks: list[tuple[Any, float]] = []
    for candidate_query in retrieval_queries:
        candidate_chunks = _retrieve_qa_chunks_for_query(hotel_code, candidate_query, limit=5)
        if not candidate_chunks:
            continue

        effective_query = candidate_query
        retrieved_chunks = candidate_chunks
        break

    if not retrieved_chunks:
        return None

    top_chunk, top_score = retrieved_chunks[0]
    normalized_top_score = max(0.01, min(1.0, float(top_score)))
    matched_question = str(getattr(top_chunk, "document_name", "") or "").strip() or None
    # Main-chain strategy: use the top-1 retrieved evidence as primary context
    # for response generation, and keep others for evidence/debug display.
    contexts = [
        f"正式问答《{top_chunk.document_name}》：{top_chunk.content}"
    ]
    knowledge_evidences = _build_rag_knowledge_evidences(hotel_code, retrieved_chunks)

    focus_guard_enabled = bool(getattr(retrieval_strategy, "focus_guard_enabled", True))
    existence_guard_enabled = bool(getattr(retrieval_strategy, "existence_consistency_guard_enabled", True))

    if (
        focus_guard_enabled
        and _is_existence_query(hotel_code, effective_query)
        and not _rag_retrieval_focus_is_covered(hotel_code, effective_query, retrieved_chunks)
    ):
        return _consultation_result(
            session=session,
            user_message=user_message,
            matched_intent="consultation",
            source=ConversationSource.RAG,
            answer=_knowledge_not_found_answer(user_message),
            knowledge_id=top_chunk.id,
            knowledge_name=top_chunk.document_name,
            matched_question=matched_question,
            confidence=min(0.39, normalized_top_score),
            reply_strategy="rag_focus_guard_no_relevant_evidence",
            fallback_reason="rag_focus_not_covered",
            llm_provider=None,
            llm_model=None,
            llm_error=None,
            knowledge_evidences=knowledge_evidences,
        )

    rag_fallback_answer = _build_rag_fallback_answer(effective_query, retrieved_chunks)
    rag_answer_result = generate_consultation_answer_from_context(
        user_message,
        contexts,
        fallback_answer=rag_fallback_answer,
        previous_user_message=session.last_user_message,
        previous_assistant_message=session.last_assistant_message,
        time_context_text=_hotel_local_time_context(),
    )
    answer_text = rag_answer_result.answer
    strategy = f"rag_{rag_answer_result.strategy}"

    if rag_answer_result.error and normalized_top_score < 0.45:
        answer_text = _knowledge_not_found_answer(user_message)
        strategy = f"rag_low_confidence_guard_{rag_answer_result.strategy}"

    if (
        existence_guard_enabled
        and normalized_top_score < 0.75   # ← 新增：高置信度时跳过 guard
        and _rag_answer_has_unsupported_existence_claim(
            hotel_code=hotel_code,
            query=effective_query,
            answer=answer_text,
            retrieved_chunks=retrieved_chunks,
        )
    ):
        answer_text = _knowledge_not_found_answer(user_message)
        strategy = f"rag_existence_consistency_guard_{rag_answer_result.strategy}"
    return _consultation_result(
        session=session,
        user_message=user_message,
        matched_intent="consultation",
        source=ConversationSource.RAG,
        answer=answer_text,
        knowledge_id=top_chunk.id,
        knowledge_name=top_chunk.document_name,
        matched_question=matched_question,
        confidence=normalized_top_score,
        reply_strategy=strategy,
        fallback_reason=None,
        llm_provider=rag_answer_result.provider,
        llm_model=rag_answer_result.model,
        llm_error=rag_answer_result.error,
        knowledge_evidences=knowledge_evidences,
    )


def _looks_affirmative(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    return any(_normalize_text(word) in normalized for word in AFFIRMATIVE_WORDS)


def _looks_negative(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    return any(_normalize_text(word) in normalized for word in NEGATIVE_WORDS)


def _looks_cancel(user_message: str) -> bool:
    normalized = _normalize_text(user_message)
    return any(_normalize_text(word) in normalized for word in ("取消", "不要了", "算了"))


def _looks_like_call_end(user_message: str) -> bool:
    """Detect user's intent to end the call (goodbye / hangup signal)."""
    normalized = _normalize_text(user_message)
    if not normalized:
        return False
    return any(_normalize_text(word) in normalized for word in CALL_END_KEYWORDS)


def _extract_service_slots(
    hotel_code: str,
    intent_code: str,
    user_message: str,
    existing_slot_values: dict[str, Any],
    schema_items: list[dict[str, Any]] | None = None,
    over_limit_context: tuple[str, int] | None = None,
) -> tuple[dict[str, Any], str | None, str | None, str | None]:
    slot_values = deepcopy(existing_slot_values)
    clarification_message = None
    clarification_slot_key = None
    clarification_source = None
    schema_slot_keys = {
        str(item.get("slot_key"))
        for item in (schema_items or [])
        if isinstance(item, dict) and item.get("slot_key")
    }
    supports_item_catalog = _schema_supports_item_catalog(schema_items)

    if supports_item_catalog:
        existing_items_value = slot_values.get("items", [])
        existing_items = existing_items_value if isinstance(existing_items_value, list) else []
        existing_quantity_by_item_id = {
            str(item.get("item_id")): int(item.get("quantity") or 0)
            for item in existing_items
            if isinstance(item, dict) and item.get("item_id")
        }
        extracted_items = _extract_items_from_message(hotel_code, user_message)
        if extracted_items:
            # Always accumulate when same item appears again in the same session
            # (e.g. "2瓶水" then later "再来5瓶水" or just "5瓶水")
            has_overlap = any(
                item.get("item_id") in existing_quantity_by_item_id for item in extracted_items
            )
            if has_overlap and existing_items:
                merged_items = _accumulate_item_quantities(existing_items, extracted_items, cap_to_max=False)
            else:
                merged_items = _merge_items(existing_items, extracted_items)
        else:
            merged_items = deepcopy(slot_values.get("items", []))
        if merged_items:
            quantity_follow_up: int | None = None
            if not extracted_items:
                quantity_follow_up = _extract_item_quantity_follow_up(user_message)
                if quantity_follow_up is not None:
                    if over_limit_context:
                        over_limit_item_id, base_quantity = over_limit_context
                        for item in merged_items:
                            if str(item.get("item_id") or "") != over_limit_item_id:
                                continue
                            item["quantity"] = max(1, base_quantity + quantity_follow_up)
                            item["quantity_explicit"] = True
                    else:
                        for item in merged_items:
                            item["quantity"] = quantity_follow_up
                            item["quantity_explicit"] = True

            merged_items = _apply_item_options_from_message(merged_items, user_message)

            over_limit_items = [item for item in merged_items if item["quantity"] > item.get("max_quantity", 999)]
            if over_limit_items:
                should_auto_cap_to_max = (
                    not extracted_items and quantity_follow_up is None and _looks_affirmative(user_message)
                )
                if should_auto_cap_to_max:
                    # User accepted over-limit reminder (e.g. "好的/可以"), auto fallback to max quantity.
                    for item in over_limit_items:
                        item["quantity"] = item["max_quantity"]
                        item["quantity_explicit"] = True
                else:
                    item = over_limit_items[0]
                    over_limit_item_id = str(item.get("item_id") or "").strip()
                    prev_qty = existing_quantity_by_item_id.get(over_limit_item_id, 0)
                    max_qty = item.get("max_quantity", 999)
                    requested_qty = item["quantity"]
                    # Build a natural over-limit message that includes the accumulated context
                    if prev_qty > 0:
                        clarification_message = (
                            f"您之前已点了{prev_qty}个{item.get('item_name', '')}，"
                            f"加上这次一共{requested_qty}个，"
                            f"单次最多可送{max_qty}个。"
                            f"请问需要调整为{max_qty}个吗？"
                        )
                    else:
                        clarification_message = item.get("over_limit_script") or (
                            f"抱歉，{item.get('item_name', '')}单次最多可送{max_qty}个。"
                        )
                    clarification_slot_key = "quantity"
                    clarification_source = _build_item_over_limit_reason(over_limit_item_id, prev_qty)

            if clarification_message is None and extracted_items:
                extracted_item_ids = {item.get("item_id") for item in extracted_items}
                for item in merged_items:
                    if item.get("item_id") not in extracted_item_ids:
                        continue

                    if _needs_item_option_prompt(item):
                        option_prompt = _render_item_option_prompt(item)
                        if not option_prompt:
                            continue
                        clarification_message = option_prompt
                        clarification_slot_key = "item_name"
                        clarification_source = "item_option_prompt"
                        break

            if clarification_message is None and extracted_items:
                extracted_item_ids = {item.get("item_id") for item in extracted_items}
                for item in merged_items:
                    if item.get("item_id") not in extracted_item_ids:
                        continue

                    guide_script = str(item.get("guide_script") or "").strip()
                    if (
                        guide_script
                        and _should_trigger_item_guide_script(item)
                    ):
                        item["guide_prompted"] = True
                        clarification_message = guide_script
                        clarification_slot_key = "quantity"
                        clarification_source = "item_guide_script"
                        break

            if clarification_message is None:
                for item in merged_items:
                    if not _needs_item_option_prompt(item):
                        continue
                    option_prompt = _render_item_option_prompt(item)
                    if not option_prompt:
                        continue
                    clarification_message = option_prompt
                    clarification_slot_key = "item_name"
                    clarification_source = "item_option_prompt"
                    break

            slot_values["items"] = merged_items

        delivery_method = _extract_delivery_method(user_message)
        if delivery_method and "delivery_method" in schema_slot_keys:
            slot_values["delivery_method"] = delivery_method

        delivery_time = _extract_delivery_time(user_message)
        if delivery_time and "delivery_time" in schema_slot_keys:
            slot_values["delivery_time"] = delivery_time

        placement_location = _extract_placement_location(user_message)
        if placement_location and "placement_location" in schema_slot_keys:
            slot_values["placement_location"] = placement_location

    if intent_code == "repair":
        device_name = _extract_repair_device(user_message)
        if device_name:
            slot_values["device_name"] = device_name

        issue_description = _extract_repair_issue(user_message)
        if issue_description:
            slot_values["issue_description"] = issue_description

        allow_entry = _extract_allow_entry(user_message)
        if allow_entry:
            slot_values["allow_entry"] = allow_entry

    if intent_code == "wakeup_appointment":
        wakeup_time = _extract_wakeup_time(user_message)
        if wakeup_time:
            slot_values["wakeup_time"] = wakeup_time
    
    # ── 新增：housekeeping_appointment 专属时间提取 ──
    if intent_code == "housekeeping_appointment":
        request_time = _extract_time_expression(user_message)
        if request_time and "request_time" in schema_slot_keys:
            if slot_values.get("request_time") in (None, "", []):
                slot_values["request_time"] = request_time

    
    extracted_time = _extract_time_expression(user_message)
    if extracted_time:
        for datetime_slot_key in (
            "wakeup_time",
            "request_time",
            "delivery_time",
            "extended_checkout_time",
            "plate_pickup_time",
            "checkout_time",
        ):
            if datetime_slot_key not in schema_slot_keys:
                continue
            if slot_values.get(datetime_slot_key) not in (None, "", []):
                continue
            slot_values[datetime_slot_key] = extracted_time

    contact_phone = _extract_contact_phone(user_message)
    if contact_phone and "contact_phone" in schema_slot_keys:
        slot_values["contact_phone"] = contact_phone
    car_plate_number = _extract_car_plate_number(user_message)
    if car_plate_number and "car_plate_number" in schema_slot_keys:
        slot_values["car_plate_number"] = car_plate_number
    room_slot_keys = [slot_key for slot_key in ("target_room_number", "room_number") if slot_key in schema_slot_keys]
    if room_slot_keys:
        room_number = _extract_room_number(
            user_message,
            allow_bare=bool(re.fullmatch(r"\s*[A-Za-z]?[0-9零〇○Ｏ一二两三四五六七八九]{2,6}[A-Za-z]?\s*", user_message)),
        )
        if room_number:
            slot_values[room_slot_keys[0]] = room_number

    return slot_values, clarification_message, clarification_slot_key, clarification_source


def _build_simulated_action(intent: ServiceIntentRead, slot_values: dict[str, Any]) -> SimulatedActionRead:
    return SimulatedActionRead(
        action_type=f"simulate_{intent.intent_code}",
        status="queued",
        payload={
            "service_intent_id": intent.id,
            "service_intent_name": intent.intent_name,
            "slot_values": slot_values,
        },
    )


def _build_queued_intent(
    *,
    intent: ServiceIntentRead,
    slot_values: dict[str, Any],
    missing_slots: list[str],
) -> QueuedIntentRead:
    return QueuedIntentRead(
        intent_id=intent.id,
        intent_code=intent.intent_code,
        intent_name=intent.intent_name,
        slot_values=slot_values,
        missing_slots=missing_slots,
    )


def _build_queued_intents(
    hotel_code: str,
    user_message: str,
    service_candidates: list[tuple[ServiceIntentRead, float]],
) -> list[QueuedIntentRead]:
    queued_items: list[QueuedIntentRead] = []

    for intent, _score in service_candidates:
        schema_items = _service_schema(hotel_code, intent.id)
        slot_values, _clarification_message, _clarification_slot_key, _clarification_source = _extract_service_slots(
            hotel_code,
            intent.intent_code,
            user_message,
            {},
            schema_items,
        )
        missing_slots = _required_missing_slots(intent.intent_code, schema_items, slot_values)
        queued_items.append(
            _build_queued_intent(
                intent=intent,
                slot_values=slot_values,
                missing_slots=missing_slots,
            )
        )

    return queued_items


def _render_next_intent_prompt(
    hotel_code: str,
    queued_intent: QueuedIntentRead,
) -> tuple[str, ServiceIntentRead, dict[str, Any], list[str], ServiceDialogueState, BotQuestionType]:
    intent = get_service_intent(hotel_code, queued_intent.intent_id)
    schema_items = _service_schema(hotel_code, intent.id)
    slot_values = deepcopy(queued_intent.slot_values)
    missing_slots = _required_missing_slots(intent.intent_code, schema_items, slot_values)

    if missing_slots:
        follow_up_prompt, _prompt_source = _slot_prompt(
            schema_items,
            missing_slots[0],
            hotel_code=hotel_code,
            intent_code=intent.intent_code,
            seed_text=f"{queued_intent.intent_id}:{queued_intent.slot_values}",
            clarify=False,
        )
        return (
            follow_up_prompt,
            intent,
            slot_values,
            missing_slots,
            ServiceDialogueState.SLOT_FILLING,
            BotQuestionType.SLOT_FOLLOW_UP,
        )

    # deliver_items: skip confirmation, go straight to COMPLETED
    if intent.intent_code == "deliver_items":
        completion_message = _render_completion_message(intent, slot_values, schema_items)
        return (
            completion_message.strip(),
            intent,
            slot_values,
            [],
            ServiceDialogueState.COMPLETED,
            BotQuestionType.NONE,
        )

    summary = _render_service_summary(intent.intent_code, slot_values, schema_items)
    return (
        _service_confirmation_message(summary),
        intent,
        slot_values,
        [],
        ServiceDialogueState.CONFIRMING,
        BotQuestionType.CONFIRMATION,
    )


def _service_result(
    *,
    session: ConversationSessionRecord,
    user_message: str,
    intent: ServiceIntentRead,
    assistant_message: str,
    dialogue_state: ServiceDialogueState,
    status_value: ConversationStatus,
    slot_values: dict[str, Any],
    missing_slots: list[str],
    last_bot_question_type: BotQuestionType,
    confidence: float,
    queued_intents: list[QueuedIntentRead] | None = None,
    clarification_reason: str | None = None,
    slot_prompt_source: str | None = None,
    slot_prompt_slot_key: str | None = None,
    slot_prompt_type: str | None = None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_error: str | None = None,
    simulated_action: SimulatedActionRead | None = None,
    reply_strategy: str | None = None,
    session_update_override: dict[str, Any] | None = None,
    debug_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    queued_items = deepcopy(queued_intents if queued_intents is not None else session.queued_intents)
    effective_reply_strategy = reply_strategy or f"service_fsm_{intent.intent_code}"
    naturalized = _naturalize_service_reply(user_message, assistant_message)
    effective_assistant_message = naturalized.answer or assistant_message
    if naturalized.strategy:
        effective_reply_strategy = f"{effective_reply_strategy}_{naturalized.strategy}"
    if llm_provider is None:
        llm_provider = naturalized.provider
    if llm_model is None:
        llm_model = naturalized.model
    if llm_error is None:
        llm_error = naturalized.error

    session_update = {
        "status": status_value,
        "current_intent": intent.intent_name,
        "current_intent_type": ConversationIntentType.SERVICE,
        "dialogue_state": dialogue_state,
        "last_source": ConversationSource.SERVICE_FSM,
        "current_service_intent_id": intent.id,
        "current_service_intent_name": intent.intent_name,
        "slot_values": slot_values,
        "missing_slots": missing_slots,
        "queued_intents": queued_items,
        "last_bot_question_type": last_bot_question_type,
        "clarification_reason": clarification_reason,
        "last_simulated_action": simulated_action,
        "last_user_message": user_message,
        "last_assistant_message": effective_assistant_message,
    }

    if session_update_override:
        session_update.update(session_update_override)

    debug_payload = {
        "matched_intent": intent.intent_name,
        "matched_intent_type": ConversationIntentType.SERVICE,
        "source": ConversationSource.SERVICE_FSM,
        "matched_question": None,
        "knowledge_id": intent.id,
        "knowledge_name": intent.intent_name,
        "confidence": confidence,
        "reply_strategy": effective_reply_strategy,
        "fallback_reason": None,
        "llm_provider": llm_provider,
        "llm_model": llm_model,
        "llm_error": llm_error,
        "service_state": dialogue_state,
        "current_service_intent_id": intent.id,
        "current_service_intent_name": intent.intent_name,
        "collected_slots": slot_values,
        "missing_slots": missing_slots,
        "queued_intents": queued_items,
        "clarification_reason": clarification_reason,
        "service_periodic_summary_text": session.service_periodic_summary_text,
        "service_periodic_summary_turn": session.service_periodic_summary_turn,
        "slot_prompt_source": slot_prompt_source,
        "slot_prompt_slot_key": slot_prompt_slot_key,
        "slot_prompt_type": slot_prompt_type,
        "simulated_action": simulated_action,
        "knowledge_evidences": [],
    }

    if debug_override:
        debug_payload.update(debug_override)

    return {
        "assistant_message": effective_assistant_message,
        "matched_intent": intent.intent_name,
        "matched_intent_type": ConversationIntentType.SERVICE,
        "source": ConversationSource.SERVICE_FSM,
        "knowledge_id": intent.id,
        "knowledge_name": intent.intent_name,
        "confidence": confidence,
        "service_state": dialogue_state,
        "slot_values": slot_values,
        "missing_slots": missing_slots,
        "clarification_reason": clarification_reason,
        "simulated_action": simulated_action,
        "reply_strategy": effective_reply_strategy,
        "fallback_reason": None,
        "session_update": session_update,
        "debug": debug_payload,
    }


def _handle_more_help_turn(
    session: ConversationSessionRecord,
    user_message: str,
    intent: ServiceIntentRead,
) -> dict[str, Any] | None:
    if session.last_bot_question_type != BotQuestionType.MORE_HELP:
        return None

    if any(keyword in user_message for keyword in MORE_HELP_ENDING_WORDS):
        answer = "如有需要随时告诉我。"
        return _service_result(
            session=session,
            user_message=user_message,
            intent=intent,
            assistant_message=answer,
            dialogue_state=ServiceDialogueState.COMPLETED,
            status_value=ConversationStatus.COMPLETED,
            slot_values=deepcopy(session.slot_values),
            missing_slots=[],
            last_bot_question_type=BotQuestionType.NONE,
            confidence=0.95,
        )

    if _looks_negative(user_message):
        answer = "请确认一下，您是想取消本次服务，还是只是表示暂时不需要更多帮助？"
        return _service_result(
            session=session,
            user_message=user_message,
            intent=intent,
            assistant_message=answer,
            dialogue_state=ServiceDialogueState.CLARIFYING,
            status_value=ConversationStatus.ACTIVE,
            slot_values=deepcopy(session.slot_values),
            missing_slots=[],
            last_bot_question_type=BotQuestionType.POST_COMPLETION_CLARIFY,
            confidence=0.82,
            clarification_reason="post_completion_ambiguous_stop",
        )

    return None


def _handle_post_completion_clarify_turn(
    session: ConversationSessionRecord,
    user_message: str,
    intent: ServiceIntentRead,
) -> dict[str, Any] | None:
    if session.last_bot_question_type != BotQuestionType.POST_COMPLETION_CLARIFY:
        return None

    if _contains_any(user_message, MORE_HELP_ENDING_WORDS):
        answer = "明白了。如有需要随时告诉我。"
        return _service_result(
            session=session,
            user_message=user_message,
            intent=intent,
            assistant_message=answer,
            dialogue_state=ServiceDialogueState.COMPLETED,
            status_value=ConversationStatus.COMPLETED,
            slot_values=deepcopy(session.slot_values),
            missing_slots=[],
            last_bot_question_type=BotQuestionType.NONE,
            confidence=0.94,
        )

    if _looks_cancel(user_message) or _contains_any(user_message, ("不需要送", "不要送", "取消维修", "不用修")):
        answer = _service_cancel_message(intent)
        return _service_result(
            session=session,
            user_message=user_message,
            intent=intent,
            assistant_message=answer,
            dialogue_state=ServiceDialogueState.FALLBACK,
            status_value=ConversationStatus.CANCELLED,
            slot_values={},
            missing_slots=[],
            last_bot_question_type=BotQuestionType.NONE,
            confidence=0.9,
        )

    answer = "我还没完全确认您的意思。您是要取消当前服务，还是只是没有其他帮助需求了？"
    return _service_result(
        session=session,
        user_message=user_message,
        intent=intent,
        assistant_message=answer,
        dialogue_state=ServiceDialogueState.CLARIFYING,
        status_value=ConversationStatus.ACTIVE,
        slot_values=deepcopy(session.slot_values),
        missing_slots=[],
        last_bot_question_type=BotQuestionType.POST_COMPLETION_CLARIFY,
        confidence=0.7,
        clarification_reason="post_completion_ambiguous_stop",
    )


def _transition_to_next_queued_intent(
    hotel_code: str,
    session: ConversationSessionRecord,
    user_message: str,
    current_intent: ServiceIntentRead,
    *,
    preface_message: str,
    confidence: float,
    simulated_action: SimulatedActionRead | None,
) -> dict[str, Any]:
    next_queued_intent = session.queued_intents[0]
    remaining_queued_intents = deepcopy(session.queued_intents[1:])
    (
        next_prompt,
        next_intent,
        next_slot_values,
        next_missing_slots,
        next_dialogue_state,
        next_bot_question_type,
    ) = _render_next_intent_prompt(hotel_code, next_queued_intent)

    assistant_message = (
        f"{preface_message} 另外，继续处理您刚才的{next_intent.intent_name}需求。{next_prompt}"
    ).strip()

    return _service_result(
        session=session,
        user_message=user_message,
        intent=current_intent,
        assistant_message=assistant_message,
        dialogue_state=ServiceDialogueState.COMPLETED,
        status_value=ConversationStatus.ACTIVE,
        slot_values=deepcopy(session.slot_values),
        missing_slots=[],
        last_bot_question_type=BotQuestionType.NONE,
        confidence=confidence,
        queued_intents=remaining_queued_intents,
        simulated_action=simulated_action,
        session_update_override={
            "status": ConversationStatus.ACTIVE,
            "current_intent": next_intent.intent_name,
            "current_intent_type": ConversationIntentType.SERVICE,
            "dialogue_state": next_dialogue_state,
            "current_service_intent_id": next_intent.id,
            "current_service_intent_name": next_intent.intent_name,
            "slot_values": next_slot_values,
            "missing_slots": next_missing_slots,
            "queued_intents": remaining_queued_intents,
            "last_bot_question_type": next_bot_question_type,
            "clarification_reason": None,
            "last_assistant_message": assistant_message,
        },
        debug_override={
            "current_service_intent_id": next_intent.id,
            "current_service_intent_name": next_intent.intent_name,
            "queued_intents": remaining_queued_intents,
        },
    )


def _handle_service_turn(
    hotel_code: str,
    session: ConversationSessionRecord,
    user_message: str,
    intent: ServiceIntentRead,
    *,
    confidence: float,
    queued_intents: list[QueuedIntentRead] | None = None,
) -> dict[str, Any]:
    schema_items = _service_schema(hotel_code, intent.id)
    slot_values = deepcopy(session.slot_values)
    queued_items = deepcopy(queued_intents if queued_intents is not None else session.queued_intents)

    follow_up_result = _handle_more_help_turn(session, user_message, intent)
    if follow_up_result is not None:
        return follow_up_result

    post_completion_result = _handle_post_completion_clarify_turn(session, user_message, intent)
    if post_completion_result is not None:
        return post_completion_result

    is_continuing_same_intent = (
        session.current_intent_type == ConversationIntentType.SERVICE
        and session.current_service_intent_id == intent.id
        and session.dialogue_state in SERVICE_CONTINUE_STATES
    )
    if not is_continuing_same_intent:
        # New round of the same service intent should not inherit stale slot values
        # from previous completed flows in this session.
        slot_values = {}
    if not is_continuing_same_intent:
        execution_mode, matched_rule = _service_execution_mode_and_rule(intent)
        if execution_mode == SERVICE_EXECUTION_MODE_MANUAL_TRANSFER:
            assistant_message = _build_service_manual_transfer_answer(intent, matched_rule)
            simulated_action = _build_service_manual_transfer_action(intent, matched_rule=matched_rule)
            return _service_result(
                session=session,
                user_message=user_message,
                intent=intent,
                assistant_message=assistant_message,
                dialogue_state=ServiceDialogueState.COMPLETED,
                status_value=ConversationStatus.COMPLETED,
                slot_values={},
                missing_slots=[],
                last_bot_question_type=BotQuestionType.NONE,
                confidence=confidence,
                queued_intents=[],
                simulated_action=simulated_action,
                reply_strategy=f"service_fsm_{intent.intent_code}_manual_transfer_window",
            )

    # Deliver-items: if this call already has a confirmed list and user raises
    # a new deliver-items request, ask whether to cancel previous list first.
    if (
        intent.intent_code == "deliver_items"
        and not is_continuing_same_intent
        and isinstance(session.service_confirmed_slot_values, dict)
        and isinstance(session.service_confirmed_slot_values.get("items"), list)
        and session.service_confirmed_slot_values.get("items")
    ):
        fresh_slot_values, _cmsg, _cslot, _csrc = _extract_service_slots(
            hotel_code,
            intent.intent_code,
            user_message,
            {},
            schema_items,
        )
        fresh_items = fresh_slot_values.get("items", [])
        base_items = session.service_confirmed_slot_values.get("items", [])
        if (
            (not isinstance(fresh_items, list) or not fresh_items)
            and _looks_like_incremental_item_request(user_message)
            and isinstance(base_items, list)
            and len(base_items) == 1
        ):
            quantity_follow_up = _extract_item_quantity_follow_up(user_message)
            if quantity_follow_up is not None and quantity_follow_up > 0:
                base_item = base_items[0]
                if isinstance(base_item, dict):
                    incremental_item = deepcopy(base_item)
                    incremental_item["quantity"] = quantity_follow_up
                    incremental_item["quantity_explicit"] = True
                    fresh_slot_values["items"] = [incremental_item]
                    fresh_items = fresh_slot_values.get("items", [])

        if (
            (not isinstance(fresh_items, list) or not fresh_items)
            and _looks_like_incremental_item_request(user_message)
            and isinstance(base_items, list)
            and len(base_items) > 1
        ):
            item_names = "、".join(
                str(item.get("item_name", "")).strip()
                for item in base_items
                if isinstance(item, dict) and str(item.get("item_name", "")).strip()
            )
            return _service_result(
                session=session,
                user_message=user_message,
                intent=intent,
                assistant_message=(
                    f"您之前已确认了多种物品（{item_names}）。请告诉我要给哪一种加数量？"
                ),
                dialogue_state=ServiceDialogueState.CLARIFYING,
                status_value=ConversationStatus.ACTIVE,
                slot_values=deepcopy(session.service_confirmed_slot_values),
                missing_slots=["item_name"],
                last_bot_question_type=BotQuestionType.SLOT_CLARIFY,
                confidence=confidence,
                queued_intents=queued_items,
                clarification_reason="deliver_items_incremental_item_disambiguation",
                reply_strategy="service_deliver_items_incremental_item_disambiguation",
            )

        if isinstance(fresh_items, list) and fresh_items:
            # Directly accumulate new items onto the confirmed list (no cancel/merge prompt).
            base_sv = deepcopy(session.service_confirmed_slot_values)
            base_items_list = base_sv.get("items", [])
            if not isinstance(base_items_list, list):
                base_items_list = []
            merged_items = _accumulate_item_quantities(base_items_list, fresh_items, cap_to_max=False)

            # Check max_quantity limits
            over_limit = [it for it in merged_items if it.get("quantity", 0) > it.get("max_quantity", 999)]
            if over_limit:
                # Cap each over-limit item and inform the user
                msgs = []
                for it in over_limit:
                    max_q = it.get("max_quantity", 999)
                    it["quantity"] = max_q
                    it["quantity_explicit"] = True
                    msgs.append(f"{it.get('item_name', '')}最多只能送{max_q}个")
                over_note = "，".join(msgs) + "，已为您调整。"
                base_sv["items"] = merged_items
                # Reuse confirmed time/location
                for rk in ("delivery_time", "placement_location"):
                    if fresh_slot_values.get(rk) not in (None, "", []):
                        base_sv[rk] = fresh_slot_values[rk]
                slot_values = base_sv
                # Skip confirmation — complete directly with over-limit note
                simulated_action = _build_simulated_action(intent, slot_values)
                completion_message = _render_completion_message(intent, slot_values, schema_items)
                answer = f"{over_note}{completion_message}".strip()
                return _service_result(
                    session=session,
                    user_message=user_message,
                    intent=intent,
                    assistant_message=answer,
                    dialogue_state=ServiceDialogueState.COMPLETED,
                    status_value=ConversationStatus.COMPLETED,
                    slot_values=slot_values,
                    missing_slots=[],
                    last_bot_question_type=BotQuestionType.NONE,
                    confidence=confidence,
                    queued_intents=queued_items,
                    simulated_action=simulated_action,
                    reply_strategy="service_deliver_items_over_limit_after_accumulate",
                    session_update_override={
                        "service_confirmed_slot_values": deepcopy(slot_values),
                        "service_periodic_summary_slot_values": deepcopy(slot_values),
                        "service_periodic_summary_turn": session.turn_count,
                    },
                )

            # No over-limit: proceed with accumulated items
            base_sv["items"] = merged_items
            for rk in ("delivery_time", "placement_location"):
                if fresh_slot_values.get(rk) not in (None, "", []):
                    base_sv[rk] = fresh_slot_values[rk]
            slot_values = base_sv
                        # user message a second time (which would double-count quantities).
            simulated_action = _build_simulated_action(intent, slot_values)
            completion_message = _render_completion_message(intent, slot_values, schema_items)
            return _service_result(
                session=session,
                user_message=user_message,
                intent=intent,
                assistant_message=completion_message.strip(),
                dialogue_state=ServiceDialogueState.COMPLETED,
                status_value=ConversationStatus.COMPLETED,
                slot_values=slot_values,
                missing_slots=[],
                last_bot_question_type=BotQuestionType.NONE,
                confidence=confidence,
                queued_intents=queued_items,
                simulated_action=simulated_action,
                reply_strategy="service_deliver_items_accumulate_and_complete",
                session_update_override={
                    "service_confirmed_slot_values": deepcopy(slot_values),
                    "service_periodic_summary_slot_values": deepcopy(slot_values),
                    "service_periodic_summary_text": (
                        _render_service_summary(intent.intent_code, slot_values, schema_items).strip() or None
                    ),
                    "service_periodic_summary_turn": session.turn_count,
                },
            )

    # Legacy merge-decision resolution (no longer triggered — kept as fallback).
    if (
        intent.intent_code == "deliver_items"
        and session.clarification_reason == DELIVER_ITEMS_MERGE_DECISION_REASON
        and isinstance(slot_values.get(PENDING_DELIVER_ITEMS_SLOT_VALUES_KEY), dict)
    ):
        pending_slot_values = deepcopy(slot_values.get(PENDING_DELIVER_ITEMS_SLOT_VALUES_KEY))
        base_slot_values = (
            deepcopy(session.service_confirmed_slot_values)
            if isinstance(session.service_confirmed_slot_values, dict)
            else {}
        )
        # Always accumulate (no cancel/merge prompt)
        resolved_slot_values = deepcopy(base_slot_values)
        base_items = resolved_slot_values.get("items", [])
        pending_items = pending_slot_values.get("items", [])
        if not isinstance(base_items, list):
            base_items = []
        if not isinstance(pending_items, list):
            pending_items = []
        resolved_slot_values["items"] = _accumulate_item_quantities(base_items, pending_items)
        for key in ("delivery_time", "placement_location", "delivery_method"):
            if pending_slot_values.get(key) not in (None, "", []):
                resolved_slot_values[key] = pending_slot_values.get(key)

        resolved_slot_values.pop(PENDING_DELIVER_ITEMS_SLOT_VALUES_KEY, None)
        slot_values = resolved_slot_values
        user_message = ""
        session = session.model_copy(update={"clarification_reason": None})

    if session.dialogue_state == ServiceDialogueState.CONFIRMING:
        if _looks_affirmative(user_message):
            simulated_action = _build_simulated_action(intent, slot_values)
            completion_message = _render_completion_message(intent, slot_values, schema_items)

            if queued_items:
                session_with_queue = session.model_copy(update={"queued_intents": queued_items})
                return _transition_to_next_queued_intent(
                    hotel_code,
                    session_with_queue,
                    user_message,
                    intent,
                    preface_message=completion_message,
                    confidence=confidence,
                    simulated_action=simulated_action,
                )

            answer = completion_message.strip()
            return _service_result(
                session=session,
                user_message=user_message,
                intent=intent,
                assistant_message=answer,
                dialogue_state=ServiceDialogueState.COMPLETED,
                status_value=ConversationStatus.COMPLETED,
                slot_values=slot_values,
                missing_slots=[],
                last_bot_question_type=BotQuestionType.NONE,
                confidence=confidence,
                queued_intents=queued_items,
                simulated_action=simulated_action,
                session_update_override={
                    "service_confirmed_slot_values": deepcopy(slot_values),
                    "service_periodic_summary_slot_values": deepcopy(slot_values),
                    "service_periodic_summary_text": (
                        _render_service_summary(intent.intent_code, slot_values, schema_items).strip() or None
                    ),
                    "service_periodic_summary_turn": session.turn_count,
                },
            )

        if _looks_cancel(user_message):
            if queued_items:
                session_with_queue = session.model_copy(update={"queued_intents": queued_items})
                return _transition_to_next_queued_intent(
                    hotel_code,
                    session_with_queue,
                    user_message,
                    intent,
                    preface_message=_service_cancel_message(intent),
                    confidence=confidence,
                    simulated_action=None,
                )

            return _service_result(
                session=session,
                user_message=user_message,
                intent=intent,
                assistant_message=_service_cancel_message(intent),
                dialogue_state=ServiceDialogueState.FALLBACK,
                status_value=ConversationStatus.CANCELLED,
                slot_values={},
                missing_slots=[],
                last_bot_question_type=BotQuestionType.NONE,
                confidence=confidence,
                queued_intents=queued_items,
            )

        return _service_result(
            session=session,
            user_message=user_message,
            intent=intent,
            assistant_message="请直接告诉我是确认当前安排，还是需要取消/修改。",
            dialogue_state=ServiceDialogueState.CLARIFYING,
            status_value=ConversationStatus.ACTIVE,
            slot_values=slot_values,
            missing_slots=[],
            last_bot_question_type=BotQuestionType.SLOT_CLARIFY,
            confidence=0.7,
            queued_intents=queued_items,
            clarification_reason="confirmation_not_clear",
        )

    optional_follow_up_active = (
        session.current_service_intent_id == intent.id
        and session.last_bot_question_type in {BotQuestionType.SLOT_FOLLOW_UP, BotQuestionType.SLOT_CLARIFY}
        and isinstance(session.clarification_reason, str)
        and session.clarification_reason.startswith(OPTIONAL_SLOT_FOLLOW_UP_REASON_PREFIX)
    )
    optional_follow_up_slot_key: str | None = None
    skipped_optional_slot_keys: set[str] = set()
    if optional_follow_up_active:
        optional_follow_up_slot_key, skipped_optional_slot_keys = _parse_optional_follow_up_reason(
            session.clarification_reason
        )
    normalized_user_message = _normalize_text(user_message)
    optional_skip_requested = optional_follow_up_active and any(
        token in normalized_user_message for token in OPTIONAL_SLOT_SKIP_WORDS
    )
    if optional_skip_requested:
        if optional_follow_up_slot_key:
            skipped_optional_slot_keys.add(optional_follow_up_slot_key)
        user_message = ""

    if _looks_cancel(user_message):
        return _service_result(
            session=session,
            user_message=user_message,
            intent=intent,
            assistant_message=_service_cancel_message(intent),
            dialogue_state=ServiceDialogueState.FALLBACK,
            status_value=ConversationStatus.CANCELLED,
            slot_values={},
            missing_slots=[],
            last_bot_question_type=BotQuestionType.NONE,
            confidence=confidence,
            queued_intents=queued_items,
        )

    over_limit_context = _parse_item_over_limit_reason(session.clarification_reason)
    if over_limit_context:
        over_limit_item_id, base_quantity = over_limit_context
        existing_items = slot_values.get("items", [])
        if isinstance(existing_items, list):
            corrected_items: list[dict[str, Any]] = []
            for item in existing_items:
                if not isinstance(item, dict):
                    continue
                copied_item = deepcopy(item)
                if str(copied_item.get("item_id") or "") == over_limit_item_id:
                    copied_item["quantity"] = base_quantity
                    copied_item["quantity_explicit"] = True
                corrected_items.append(copied_item)
            if corrected_items:
                slot_values["items"] = corrected_items

    # When user says "再加/再送" in later rounds, prefer latest periodic summary
    # (or confirmed snapshot) as the base context to avoid drift from stale turns.
    if _looks_like_incremental_item_request(user_message):
        summary_base = (
            session.service_periodic_summary_slot_values
            if isinstance(session.service_periodic_summary_slot_values, dict)
            and session.service_periodic_summary_slot_values
            else session.service_confirmed_slot_values
        )
        if isinstance(summary_base, dict) and summary_base:
            slot_values = deepcopy(summary_base)

    slot_values, clarification_message, clarification_slot_key, clarification_source = _extract_service_slots(
        hotel_code,
        intent.intent_code,
        user_message,
        slot_values,
        schema_items,
        over_limit_context=over_limit_context,
    )

    # ── 2-turn cap ─────────────────────────────────────────────────────────
    # If the bot already asked a follow-up/clarify question once in this flow
    # (= this is the 2nd user turn), we must not ask again.  Skip rule
    # validation clarifications that would otherwise trigger a 3rd round.
    already_asked_follow_up = (
        session.current_service_intent_id == intent.id
        and session.last_bot_question_type
        in {BotQuestionType.SLOT_FOLLOW_UP, BotQuestionType.SLOT_CLARIFY}
    )
    if already_asked_follow_up and clarification_message:
        logger.info(
            "[ServiceTurn] 2-turn cap — dropping clarification %r source=%r",
            clarification_slot_key,
            clarification_source,
        )
        clarification_message = None
        clarification_slot_key = None
        clarification_source = None

    if clarification_message:
        is_guidance_follow_up = clarification_source in {"item_guide_script", "item_option_prompt"}
        return _service_result(
            session=session,
            user_message=user_message,
            intent=intent,
            assistant_message=clarification_message,
            dialogue_state=ServiceDialogueState.SLOT_FILLING if is_guidance_follow_up else ServiceDialogueState.CLARIFYING,
            status_value=ConversationStatus.ACTIVE,
            slot_values=slot_values,
            missing_slots=[clarification_slot_key] if clarification_slot_key else [],
            last_bot_question_type=BotQuestionType.SLOT_FOLLOW_UP if is_guidance_follow_up else BotQuestionType.SLOT_CLARIFY,
            confidence=confidence,
            queued_intents=queued_items,
            clarification_reason=(
                None
                if is_guidance_follow_up
                else (
                    clarification_source
                    if isinstance(clarification_source, str)
                    and clarification_source.startswith(ITEM_OVER_LIMIT_REASON_PREFIX)
                    else "rule_validation_failed"
                )
            ),
            slot_prompt_source=clarification_source,
            slot_prompt_slot_key=clarification_slot_key,
            slot_prompt_type=("follow_up" if is_guidance_follow_up else "clarify"),
        )

    # Reuse confirmed delivery_time / placement_location from prior completions
    # so the user doesn't have to repeat them for every item in the same session.
    if intent.intent_code == "deliver_items" and isinstance(session.service_confirmed_slot_values, dict):
        confirmed = session.service_confirmed_slot_values
        for reuse_key in ("delivery_time", "placement_location"):
            if slot_values.get(reuse_key) in (None, "", []) and confirmed.get(reuse_key) not in (None, "", []):
                slot_values[reuse_key] = confirmed[reuse_key]
                logger.info("[ServiceTurn] reused confirmed %s=%r", reuse_key, confirmed[reuse_key])

    missing_slots = _required_missing_slots(intent.intent_code, schema_items, slot_values)
    llm_slot_result = None

    supports_item_catalog = _schema_supports_item_catalog(schema_items)
    # First-turn fallback: when required slots are still missing, try LLM extraction
    # once before asking follow-up questions. This reduces repetitive prompts like
    # "请问维修什么设备/请问需要送什么物品" when user already mentioned them.
    should_try_llm_first_turn_fallback = bool(missing_slots) and (
        session.current_service_intent_id != intent.id
        or session.last_bot_question_type not in {BotQuestionType.SLOT_FOLLOW_UP, BotQuestionType.SLOT_CLARIFY}
    )
    should_try_llm_slot_fallback = (
        bool(missing_slots)
        and (
            (
                session.current_service_intent_id == intent.id
                and session.last_bot_question_type in {BotQuestionType.SLOT_FOLLOW_UP, BotQuestionType.SLOT_CLARIFY}
            )
            or should_try_llm_first_turn_fallback
        )
    )
    if should_try_llm_slot_fallback:
        llm_slot_result = extract_service_slots_with_llm(
            intent_name=intent.intent_name,
            intent_code=intent.intent_code,
            user_message=user_message,
            schema_items=schema_items,
            existing_slot_values=slot_values,
            history_turns=_recent_turn_pairs_for_context(session.id, max_turns=6),
            semantic_memory_summary=session.semantic_memory_summary,
            item_catalog_entries=(
                _item_catalog_entries_for_llm(hotel_code) if _schema_supports_item_catalog(schema_items) else None
            ),
        )
        slot_values = _merge_llm_extracted_slots(
            hotel_code,
            slot_values,
            llm_slot_result.extracted_slots,
            schema_items,
            user_message=user_message,
        )
        missing_slots = _required_missing_slots(intent.intent_code, schema_items, slot_values)

    llm_item_candidate_names: list[str] = []
    if llm_slot_result is not None and isinstance(llm_slot_result.extracted_slots, dict):
        llm_item_raw_value = llm_slot_result.extracted_slots.get("item_name")
        if llm_item_raw_value in (None, "", []):
            llm_item_raw_value = llm_slot_result.extracted_slots.get("items")
        llm_item_candidate_names = _coerce_llm_item_candidate_names(
            hotel_code,
            llm_item_raw_value,
            max_candidates=5,
        )

    if "item_name" in missing_slots and supports_item_catalog and not llm_item_candidate_names:
        llm_item_candidate_names = _coerce_item_candidate_names_from_user_message(
            hotel_code,
            user_message,
            max_candidates=5,
        )

    if "item_name" in missing_slots and supports_item_catalog and llm_item_candidate_names:
        if len(llm_item_candidate_names) == 1:
            auto_items = _coerce_llm_item_value_to_items(hotel_code, llm_item_candidate_names[0])
            if auto_items:
                existing_items = slot_values.get("items", [])
                if not isinstance(existing_items, list):
                    existing_items = []
                slot_values["items"] = _merge_items(existing_items, auto_items)
                missing_slots = _required_missing_slots(intent.intent_code, schema_items, slot_values)
        elif not _looks_like_explicit_multi_item_request(user_message):
            candidate_text = "、".join(llm_item_candidate_names[:5])
            candidate_prompt = f"我们有{candidate_text}，请问您要哪一种？"
            return _service_result(
                session=session,
                user_message=user_message,
                intent=intent,
                assistant_message=candidate_prompt,
                dialogue_state=ServiceDialogueState.SLOT_FILLING,
                status_value=ConversationStatus.ACTIVE,
                slot_values=slot_values,
                missing_slots=["item_name"],
                last_bot_question_type=BotQuestionType.SLOT_FOLLOW_UP,
                confidence=confidence,
                queued_intents=queued_items,
                slot_prompt_source="item_candidate_prompt",
                slot_prompt_slot_key="item_name",
                slot_prompt_type="follow_up",
                llm_provider=llm_slot_result.provider,
                llm_model=llm_slot_result.model,
                llm_error=llm_slot_result.error,
            )

    if missing_slots and already_asked_follow_up:
        # ── 2-turn cap: apply safe defaults to any still-missing slot rather
        # than asking another follow-up.  The bot already asked once in the
        # previous turn; asking again would violate the 2-turn guarantee.
        _SERVICE_SAFE_DEFAULTS: dict[str, Any] = {
            "delivery_time": "尽快",
            "placement_location": "门口",
            "request_time": "尽快",
            "allow_entry": True,
            "wakeup_time": "尽快",
            "issue_description": "未具体描述",
        }
        for slot_key in list(missing_slots):
            default_value = _SERVICE_SAFE_DEFAULTS.get(slot_key)
            if default_value is not None and slot_values.get(slot_key) in (None, "", []):
                slot_values[slot_key] = default_value
                logger.info(
                    "[ServiceTurn] 2-turn cap — filled %r with safe default %r",
                    slot_key,
                    default_value,
                )
        missing_slots = _required_missing_slots(intent.intent_code, schema_items, slot_values)

        if missing_slots:
            # Still missing something critical (e.g. item_name / device_name)
            # that we cannot safely default.  Log and transfer to a human
            # rather than loop-asking.
            logger.warning(
                "[ServiceTurn] 2-turn cap reached but still missing %r — transferring",
                missing_slots,
            )
            transfer_message = "我先帮您记录下来，稍后由同事跟进与您确认细节。"
            return _service_result(
                session=session,
                user_message=user_message,
                intent=intent,
                assistant_message=transfer_message,
                dialogue_state=ServiceDialogueState.COMPLETED,
                status_value=ConversationStatus.COMPLETED,
                slot_values=slot_values,
                missing_slots=[],
                last_bot_question_type=BotQuestionType.NONE,
                confidence=confidence,
                queued_intents=queued_items,
                simulated_action=SimulatedActionRead(
                    action_type="manual_transfer_incomplete_slots",
                    status="queued",
                    payload={
                        "service_intent_id": intent.id,
                        "service_intent_name": intent.intent_name,
                        "reason": "2turn_cap_missing_slots",
                        "missing_slots": missing_slots,
                        "slot_values": slot_values,
                    },
                ),
                reply_strategy=f"service_{intent.intent_code}_2turn_cap_manual_transfer",
            )

    if missing_slots:
        # Note: the 2-turn-cap branch above already handles the case where
        # already_asked_follow_up is True, so here we're on the first bot
        # question of this flow.
        should_transfer_for_unknown_item = (
            intent.intent_code == "deliver_items"
            and "item_name" in missing_slots
            and not slot_values.get("items")
            and _looks_like_explicit_item_request_message(user_message)
        )
        if should_transfer_for_unknown_item:
            transfer_message = "抱歉，您提到的物品酒店暂不提供，我先为您转接人工同事继续协助，请稍候。"
            return _service_result(
                session=session,
                user_message=user_message,
                intent=intent,
                assistant_message=transfer_message,
                dialogue_state=ServiceDialogueState.COMPLETED,
                status_value=ConversationStatus.COMPLETED,
                slot_values={},
                missing_slots=[],
                last_bot_question_type=BotQuestionType.NONE,
                confidence=confidence,
                queued_intents=queued_items,
                simulated_action=SimulatedActionRead(
                    action_type="manual_transfer_unknown_item",
                    status="queued",
                    payload={
                        "service_intent_id": intent.id,
                        "service_intent_name": intent.intent_name,
                        "reason": "item_not_in_catalog",
                        "user_message": user_message,
                    },
                ),
                reply_strategy="service_deliver_items_unknown_item_manual_transfer",
            )

        # For deliver_items: ask multiple missing slots in one turn
        # e.g. "请问什么时候送达？送到哪里？" instead of two separate turns
        combined_slots = {"delivery_time", "placement_location"}
        ask_together = (
            intent.intent_code == "deliver_items"
            and len(missing_slots) >= 2
            and combined_slots.issubset(set(missing_slots))
        )
        if ask_together:
            prompts = []
            for sk in missing_slots:
                if sk in combined_slots:
                    p, _ = _slot_prompt(
                        schema_items, sk,
                        hotel_code=hotel_code, intent_code=intent.intent_code,
                        seed_text=f"{session.id}:{user_message}", clarify=False,
                    )
                    prompts.append(p)
            answer = "".join(prompts)
            slot_prompt_source = "combined_slot_prompt"
        else:
            answer, slot_prompt_source = _slot_prompt(
                schema_items,
                missing_slots[0],
                hotel_code=hotel_code,
                intent_code=intent.intent_code,
                seed_text=f"{session.id}:{user_message}",
                clarify=False,
            )

        return _service_result(
            session=session,
            user_message=user_message,
            intent=intent,
            assistant_message=answer,
            dialogue_state=ServiceDialogueState.SLOT_FILLING,
            status_value=ConversationStatus.ACTIVE,
            slot_values=slot_values,
            missing_slots=missing_slots,
            last_bot_question_type=BotQuestionType.SLOT_FOLLOW_UP,
            confidence=confidence,
            queued_intents=queued_items,
            clarification_reason=None,
            slot_prompt_source=slot_prompt_source,
            slot_prompt_slot_key=missing_slots[0],
            slot_prompt_type="follow_up",
            llm_provider=(llm_slot_result.provider if llm_slot_result else None),
            llm_model=(llm_slot_result.model if llm_slot_result else None),
            llm_error=(llm_slot_result.error if llm_slot_result else None),
        )

    # 2-turn cap: optional-slot follow-ups are disabled.  Once required slots
    # are collected we complete immediately instead of asking about optional
    # details on a 3rd turn.

    # All service intents: skip final confirmation and complete immediately once
    # required slots are collected.
    simulated_action = _build_simulated_action(intent, slot_values)
    completion_message = _render_completion_message(intent, slot_values, schema_items)

    if queued_items:
        session_with_queue = session.model_copy(update={"queued_intents": queued_items})
        return _transition_to_next_queued_intent(
            hotel_code,
            session_with_queue,
            user_message,
            intent,
            preface_message=completion_message,
            confidence=confidence,
            simulated_action=simulated_action,
        )

    answer = completion_message.strip()
    return _service_result(
        session=session,
        user_message=user_message,
        intent=intent,
        assistant_message=answer,
        dialogue_state=ServiceDialogueState.COMPLETED,
        status_value=ConversationStatus.COMPLETED,
        slot_values=slot_values,
        missing_slots=[],
        last_bot_question_type=BotQuestionType.NONE,
        confidence=confidence,
        queued_intents=queued_items,
        simulated_action=simulated_action,
        reply_strategy=f"service_{intent.intent_code}_auto_complete",
        llm_provider=(llm_slot_result.provider if llm_slot_result else None),
        llm_model=(llm_slot_result.model if llm_slot_result else None),
        llm_error=(llm_slot_result.error if llm_slot_result else None),
        session_update_override={
            "service_confirmed_slot_values": deepcopy(slot_values),
            "service_periodic_summary_slot_values": deepcopy(slot_values),
            "service_periodic_summary_text": (
                _render_service_summary(intent.intent_code, slot_values, schema_items).strip() or None
            ),
            "service_periodic_summary_turn": session.turn_count,
        },
    )


def _consultation_result(
    *,
    session: ConversationSessionRecord,
    user_message: str,
    matched_intent: str,
    intent_type: ConversationIntentType | None = None,
    source: ConversationSource,
    answer: str,
    knowledge_id: str | None,
    knowledge_name: str | None,
    matched_question: str | None,
    confidence: float,
    reply_strategy: str,
    fallback_reason: str | None,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    llm_error: str | None = None,
    knowledge_evidences: list[KnowledgeEvidenceRead] | None = None,
) -> dict[str, Any]:
    resolved_intent_type = intent_type or (
        ConversationIntentType.FALLBACK if matched_intent == "fallback" else ConversationIntentType.CONSULTATION
    )
    session_status = (
        ConversationStatus.FALLBACK if resolved_intent_type == ConversationIntentType.FALLBACK else ConversationStatus.ACTIVE
    )
    dialogue_state = (
        ServiceDialogueState.FALLBACK if resolved_intent_type == ConversationIntentType.FALLBACK else ServiceDialogueState.IDLE
    )
    evidence_payload = [item.model_dump() for item in (knowledge_evidences or [])]

    return {
        "assistant_message": answer,
        "matched_intent": matched_intent,
        "matched_intent_type": resolved_intent_type,
        "source": source,
        "knowledge_id": knowledge_id,
        "knowledge_name": knowledge_name,
        "confidence": confidence,
        "service_state": None,
        "slot_values": {},
        "missing_slots": [],
        "clarification_reason": None,
        "simulated_action": None,
        "reply_strategy": reply_strategy,
        "fallback_reason": fallback_reason,
        "session_update": {
            "status": session_status,
            "current_intent": matched_intent,
            "current_intent_type": resolved_intent_type,
            "dialogue_state": dialogue_state,
            "last_source": source,
            "current_service_intent_id": None,
            "current_service_intent_name": None,
            "slot_values": {},
            "missing_slots": [],
            "queued_intents": [],
            "last_bot_question_type": BotQuestionType.NONE,
            "clarification_reason": None,
            "last_simulated_action": None,
            "last_user_message": user_message,
            "last_assistant_message": answer,
        },
        "debug": {
            "matched_intent": matched_intent,
            "matched_intent_type": resolved_intent_type,
            "source": source,
            "matched_question": matched_question,
            "knowledge_id": knowledge_id,
            "knowledge_name": knowledge_name,
            "confidence": confidence,
            "reply_strategy": reply_strategy,
            "fallback_reason": fallback_reason,
            "llm_provider": llm_provider,
            "llm_model": llm_model,
            "llm_error": llm_error,
            "service_state": None,
            "current_service_intent_id": None,
            "current_service_intent_name": None,
            "collected_slots": {},
            "missing_slots": [],
            "clarification_reason": None,
            "simulated_action": None,
            "knowledge_evidences": evidence_payload,
        },
    }


_CALL_END_GOODBYE_REPLIES = (
    "好的，感谢您的来电，祝您入住愉快，再见。",
    "好嘞，有需要随时再联系我们，祝您一切顺利，再见。",
    "明白，祝您度过愉快的一天，再见。",
)


def _build_call_end_result(
    session: ConversationSessionRecord,
    user_message: str,
) -> dict[str, Any]:
    """Build a response that acknowledges the user's goodbye and marks the
    session as CLOSED so the voice pipeline knows the call is ending."""
    reply_idx = sum(ord(ch) for ch in (user_message or "")) % len(_CALL_END_GOODBYE_REPLIES)
    answer = _CALL_END_GOODBYE_REPLIES[reply_idx]
    return {
        "assistant_message": answer,
        "matched_intent": "call_end",
        "matched_intent_type": ConversationIntentType.CHITCHAT,
        "source": ConversationSource.CHITCHAT,
        "knowledge_id": None,
        "knowledge_name": None,
        "confidence": 0.97,
        "service_state": None,
        "slot_values": {},
        "missing_slots": [],
        "clarification_reason": None,
        "simulated_action": None,
        "reply_strategy": "rule_call_end_detected",
        "fallback_reason": None,
        "session_update": {
            "status": ConversationStatus.CLOSED,
            "current_intent": "call_end",
            "current_intent_type": ConversationIntentType.CHITCHAT,
            "dialogue_state": ServiceDialogueState.COMPLETED,
            "last_source": ConversationSource.CHITCHAT,
            "current_service_intent_id": None,
            "current_service_intent_name": None,
            "slot_values": {},
            "missing_slots": [],
            "queued_intents": [],
            "last_bot_question_type": BotQuestionType.NONE,
            "clarification_reason": None,
            "last_simulated_action": None,
            "last_user_message": user_message,
            "last_assistant_message": answer,
        },
        "debug": {
            "matched_intent": "call_end",
            "matched_intent_type": ConversationIntentType.CHITCHAT,
            "source": ConversationSource.CHITCHAT,
            "matched_question": None,
            "knowledge_id": None,
            "knowledge_name": None,
            "confidence": 0.97,
            "reply_strategy": "rule_call_end_detected",
            "fallback_reason": None,
            "llm_provider": None,
            "llm_model": None,
            "llm_error": None,
            "service_state": None,
            "current_service_intent_id": None,
            "current_service_intent_name": None,
            "collected_slots": {},
            "missing_slots": [],
            "clarification_reason": None,
            "simulated_action": None,
            "knowledge_evidences": [],
            "call_ended": True,
        },
    }


# ── ASR intent hint → service intent_code mapping ────────────────────────────
# When Audio2 (Qwen-Omni) returns a fine-grained intent label, we can skip
# the entire vector-retrieval + LLM-arbitration pipeline and route directly
# to the matching service intent.  This saves 300-800 ms per turn.
#
# Keys must match the intent strings emitted by Audio2/models/asr_intent.py.
# Values must match the intent_code field in _service_intent_store.
_ASR_INTENT_TO_SERVICE_CODE: dict[str, str] = {
    "送物服务": "deliver_items",
    "打扫清洁服务": "housekeeping_appointment",
    "维修服务": "repair",
}

# ASR intent labels that should be routed directly to chitchat (LLM reply),
# bypassing all QA/service matching.
_ASR_CHITCHAT_INTENTS: frozenset[str] = frozenset({"闲聊"})


def _route_new_turn(hotel_code: str, session: ConversationSessionRecord, user_message: str, *, asr_intent_hint: str = "") -> dict[str, Any]:
    # ── Fast-path: ASR fine-grained label → skip retrieval + LLM arbitration ──
    asr_hint_normalized = (asr_intent_hint or "").strip()
    # ── Fast-path: ASR chitchat label → skip all matching, go straight to LLM ──
    if asr_hint_normalized in _ASR_CHITCHAT_INTENTS:
        logger.warning(
            "[RouteDebug] asr_hint chitchat fast-path asr_intent=%r",
            asr_hint_normalized,
        )
        recent_turn_pairs_chitchat = _recent_turn_pairs_for_context(session.id, max_turns=8)
        chitchat_result = generate_chitchat_reply(
            user_message=user_message,
            history_turns=recent_turn_pairs_chitchat,
            semantic_memory_summary=session.semantic_memory_summary,
        )
        return _consultation_result(
            session=session,
            user_message=user_message,
            matched_intent="chitchat",
            intent_type=ConversationIntentType.CHITCHAT,
            source=ConversationSource.CHITCHAT,
            answer=chitchat_result.answer,
            knowledge_id=None,
            knowledge_name=None,
            matched_question=None,
            confidence=0.95,
            reply_strategy=f"asr_chitchat_fast_path_{chitchat_result.strategy}",
            fallback_reason=None,
            llm_provider=chitchat_result.provider,
            llm_model=chitchat_result.model,
            llm_error=chitchat_result.error,
        )
    # ── 物品清单检测：咨询意图但用户提到了物品清单里的物品 → 路由到送物服务 ──
    if asr_hint_normalized in ("咨询", "其他", ""):
        item_candidates = _extract_items_from_message(hotel_code, user_message)
        if item_candidates:
            deliver_intent = next(
                (i for i in _enabled_service_intents(hotel_code) if i.intent_code == "deliver_items"),
                None,
            )
            if deliver_intent is not None:
                logger.warning(
                    "[RouteDebug] item-catalog fast-path: user_message=%r → deliver_items (items=%r)",
                    user_message, [it.get("item_name") for it in item_candidates],
                )
                return _handle_service_turn(hotel_code, session, user_message, deliver_intent, confidence=0.88)
            
    if asr_hint_normalized in _ASR_INTENT_TO_SERVICE_CODE:
        target_code = _ASR_INTENT_TO_SERVICE_CODE[asr_hint_normalized]
        enabled_intents = _enabled_service_intents(hotel_code)
        matched_intent = next(
            (intent for intent in enabled_intents if intent.intent_code == target_code),
            None,
        )
        if matched_intent is not None:
            logger.warning(
                "[RouteDebug] asr_hint fast-path asr_intent=%r → intent_code=%r",
                asr_hint_normalized,
                target_code,
            )
            return _handle_service_turn(
                hotel_code,
                session,
                user_message,
                matched_intent,
                confidence=0.95,
                queued_intents=[],
            )
        logger.warning(
            "[RouteDebug] asr_hint fast-path asr_intent=%r → intent_code=%r not found or disabled, falling through",
            asr_hint_normalized,
            target_code,
        )

    recent_turn_pairs = _recent_turn_pairs_for_context(session.id, max_turns=8)

    explicit_transfer_target = _extract_explicit_transfer_target(hotel_code, user_message)
    if explicit_transfer_target:
        return _consultation_result(
            session=session,
            user_message=user_message,
            matched_intent="transfer",
            intent_type=ConversationIntentType.TRANSFER,
            source=ConversationSource.TRANSFER_RULE,
            answer=_build_explicit_transfer_target_answer(explicit_transfer_target),
            knowledge_id=None,
            knowledge_name=None,
            matched_question=None,
            confidence=0.96,
            reply_strategy="rule_transfer_explicit_target",
            fallback_reason=None,
        )

    if _looks_like_manual_handoff_request(user_message):
        return _consultation_result(
            session=session,
            user_message=user_message,
            matched_intent="transfer",
            intent_type=ConversationIntentType.TRANSFER,
            source=ConversationSource.TRANSFER_RULE,
            answer=_build_manual_handoff_answer(),
            knowledge_id=None,
            knowledge_name=None,
            matched_question=None,
            confidence=0.92,
            reply_strategy="rule_transfer_manual_handoff",
            fallback_reason=None,
        )

    if _looks_like_chitchat(user_message):
        chitchat_result = generate_chitchat_reply(
            user_message=user_message,
            history_turns=recent_turn_pairs,
            semantic_memory_summary=session.semantic_memory_summary,
        )
        return _consultation_result(
            session=session,
            user_message=user_message,
            matched_intent="chitchat",
            intent_type=ConversationIntentType.CHITCHAT,
            source=ConversationSource.CHITCHAT,
            answer=chitchat_result.answer,
            knowledge_id=None,
            knowledge_name=None,
            matched_question=None,
            confidence=0.9,
            reply_strategy=chitchat_result.strategy,
            fallback_reason=None,
            llm_provider=chitchat_result.provider,
            llm_model=chitchat_result.model,
            llm_error=chitchat_result.error,
        )

    contextual_consultation_query = _build_contextual_consultation_query(session, user_message)
    enabled_service_intents = _enabled_service_intents(hotel_code)
    contextual_intent = analyze_contextual_user_intent(
        user_message=user_message,
        history_turns=recent_turn_pairs,
        semantic_memory_summary=session.semantic_memory_summary,
    )

    if (
        contextual_intent.intent_type == ConversationIntentType.CONSULTATION.value
        and contextual_intent.consultation_query
        and contextual_intent.confidence >= 0.72
    ):
        contextual_consultation_query = contextual_intent.consultation_query

    consultation_query_candidates = _consultation_query_candidates_for_matching(
        hotel_code=hotel_code,
        contextual_query=contextual_consultation_query,
        user_message=user_message,
    )
    if not consultation_query_candidates:
        consultation_query_candidates = [contextual_consultation_query]

    consultation_qa_item, consultation_matched_phrase, consultation_qa_score = _best_qa_match_from_queries(
        hotel_code,
        consultation_query_candidates,
        qa_category=QACategory.CONSULTATION.value,
    )
    transfer_qa_item, transfer_matched_phrase, transfer_qa_score = _best_qa_match_from_queries(
        hotel_code,
        consultation_query_candidates,
        qa_category=QACategory.TRANSFER.value,
    )
    draft_item, draft_score = _best_document_draft_match_from_queries(hotel_code, consultation_query_candidates)
    service_candidates = _service_intent_candidates(hotel_code, user_message)
    service_intent, service_score = (service_candidates[0] if service_candidates else (None, 0.0))

    # Supplement n-gram QA score with dense-embedding retrieval score so that
    # semantically-related queries (e.g. "几点开门" ↔ "早餐时间") can influence
    # the routing decision even when lexical overlap is low.
    if consultation_qa_score < 0.55:
        for _cq in consultation_query_candidates:
            _dense_chunks = _retrieve_qa_chunks_for_query(hotel_code, _cq, limit=1)
            if _dense_chunks:
                _dense_score = float(_dense_chunks[0][1])  # normalized 0~1
                # Dense score maps to a routing-compatible value (scale down slightly
                # since it includes answer-side similarity which can be noisy).
                _routing_score = _dense_score * 0.70
                if _routing_score > consultation_qa_score:
                    logger.info(
                        "[RouteDebug] dense retrieval boosted consultation score %.3f → %.3f for query %r",
                        consultation_qa_score, _routing_score, _cq,
                    )
                    consultation_qa_score = _routing_score
                    # Use the QA item from the dense chunk if we don't already have one
                    if consultation_qa_item is None and _dense_chunks[0][0] is not None:
                        _chunk = _dense_chunks[0][0]
                        # Find the matching QA item by id
                        for _qa in list_qa_pairs(hotel_code).items:
                            if str(getattr(_qa, "id", "")) == str(getattr(_chunk, "id", "")):
                                consultation_qa_item = _qa
                                consultation_matched_phrase = str(getattr(_qa, "question", ""))
                                break
                break

    # ── LLM query decomposition for compound queries ───────────────────────────
    # When both n-gram and dense scores are still low AND the message looks like
    # it contains multiple topics, ask a fast LLM to split it into sub-questions
    # and retry RAG matching on each one independently.
    _DECOMPOSE_SCORE_THRESHOLD = 0.30
    if (
        consultation_qa_score < _DECOMPOSE_SCORE_THRESHOLD
        and draft_score < _DECOMPOSE_SCORE_THRESHOLD
        and _looks_like_compound_query(user_message)
    ):
        decompose_result = decompose_consultation_query(user_message)
        if decompose_result.strategy == "llm_decompose" and len(decompose_result.sub_queries) > 1:
            logger.info(
                "[QueryDecompose] triggered for %r → %r",
                user_message, decompose_result.sub_queries,
            )
            extra_candidates = [q for q in decompose_result.sub_queries if q not in consultation_query_candidates]
            if extra_candidates:
                consultation_query_candidates = consultation_query_candidates + extra_candidates
                # Re-run matching with the expanded candidate set
                new_qa_item, new_matched_phrase, new_qa_score = _best_qa_match_from_queries(
                    hotel_code,
                    extra_candidates,
                    qa_category=QACategory.CONSULTATION.value,
                )
                if new_qa_score > consultation_qa_score:
                    logger.info(
                        "[QueryDecompose] improved qa_score %.3f → %.3f via %r",
                        consultation_qa_score, new_qa_score, new_matched_phrase,
                    )
                    consultation_qa_score = new_qa_score
                    if new_qa_item is not None:
                        consultation_qa_item = new_qa_item
                        consultation_matched_phrase = new_matched_phrase
                # Also re-run dense retrieval for the new candidates
                for _cq in extra_candidates:
                    _dense_chunks = _retrieve_qa_chunks_for_query(hotel_code, _cq, limit=1)
                    if _dense_chunks:
                        _routing_score = float(_dense_chunks[0][1]) * 0.70
                        if _routing_score > consultation_qa_score:
                            logger.info(
                                "[QueryDecompose] dense boosted %.3f → %.3f for sub-query %r",
                                consultation_qa_score, _routing_score, _cq,
                            )
                            consultation_qa_score = _routing_score
                            if consultation_qa_item is None and _dense_chunks[0][0] is not None:
                                _chunk = _dense_chunks[0][0]
                                for _qa in list_qa_pairs(hotel_code).items:
                                    if str(getattr(_qa, "id", "")) == str(getattr(_chunk, "id", "")):
                                        consultation_qa_item = _qa
                                        consultation_matched_phrase = str(getattr(_qa, "question", ""))
                                        break
                        break

    segment_route_candidates: list[dict[str, Any]] = []
    service_seen_ids: set[str] = set()
    segments = _split_service_intent_segments(user_message)
    for index, segment in enumerate(segments):
        consultation_segment_query = segment
        if index > 0 and _looks_like_short_attribute_follow_up(segment):
            previous_segment = segments[index - 1].strip()
            if previous_segment and _looks_like_consultation_segment(previous_segment):
                consultation_segment_query = f"{previous_segment}；补充追问：{segment}"

        segment_intent, segment_service_score = _best_service_intent_match(hotel_code, segment)
        consultation_answer, consultation_score = _resolve_consultation_segment_answer(
            hotel_code,
            consultation_segment_query,
        )

        has_service = segment_intent is not None and segment_service_score >= 0.5
        has_consultation = bool(consultation_answer) and consultation_score >= 0.25
        has_consultation_cue = _looks_like_consultation_segment(segment)

        if has_service and has_consultation:
            # Resolve segment route by score to avoid consultation phrases being
            # swallowed by noisy service matches.
            if consultation_score >= segment_service_score + 0.03 or (
                has_consultation_cue and consultation_score >= segment_service_score - 0.05
            ):
                segment_route_candidates.append(
                    {
                        "route": "consultation",
                        "segment_index": index,
                        "segment": segment,
                        "score": consultation_score,
                        "answer": consultation_answer,
                    }
                )
                continue

        if has_service:
            if segment_intent.id in service_seen_ids:
                continue
            service_seen_ids.add(segment_intent.id)
            segment_route_candidates.append(
                {
                    "route": "service",
                    "segment_index": index,
                    "segment": segment,
                    "score": segment_service_score,
                    "intent": segment_intent,
                }
            )
            continue

        if has_consultation:
            segment_route_candidates.append(
                {
                    "route": "consultation",
                    "segment_index": index,
                    "segment": segment,
                    "score": consultation_score,
                    "answer": consultation_answer,
                }
            )

    if len(segment_route_candidates) >= 2:
        segment_route_candidates.sort(key=lambda item: int(item.get("segment_index", 0)))
        service_segment_candidates = [item for item in segment_route_candidates if item.get("route") == "service"]
        consultation_segment_candidates = [
            item for item in segment_route_candidates if item.get("route") == "consultation"
        ]

        if service_segment_candidates:
            first_service = service_segment_candidates[0]
            first_intent = first_service["intent"]
            first_score = float(first_service["score"])
            first_segment = str(first_service["segment"])

            queued_items: list[QueuedIntentRead] = []
            for queued_service in service_segment_candidates[1:]:
                queued_intent = queued_service["intent"]
                queued_segment = str(queued_service["segment"])
                queued_schema_items = _service_schema(hotel_code, queued_intent.id)
                queued_slot_values, _cm, _ck, _cs = _extract_service_slots(
                    hotel_code,
                    queued_intent.intent_code,
                    queued_segment,
                    {},
                    queued_schema_items,
                )
                queued_missing_slots = _required_missing_slots(
                    queued_intent.intent_code,
                    queued_schema_items,
                    queued_slot_values,
                )
                queued_items.append(
                    _build_queued_intent(
                        intent=queued_intent,
                        slot_values=queued_slot_values,
                        missing_slots=queued_missing_slots,
                    )
                )

            routed_result = _handle_service_turn(
                hotel_code,
                session,
                first_segment,
                first_intent,
                confidence=max(0.72, first_score),
                queued_intents=queued_items,
            )

            if consultation_segment_candidates:
                consultation_text = "；".join(
                    str(item.get("answer", "")).strip()
                    for item in consultation_segment_candidates
                    if str(item.get("answer", "")).strip()
                )
                if consultation_text:
                    prefixed_message = f"先回答您提到的咨询：{consultation_text}\n{routed_result['assistant_message']}".strip()
                    routed_result["assistant_message"] = prefixed_message
                    session_update = routed_result.get("session_update")
                    if isinstance(session_update, dict):
                        session_update["last_assistant_message"] = prefixed_message
                    debug_payload = routed_result.get("debug")
                    if isinstance(debug_payload, dict):
                        current_strategy = str(debug_payload.get("reply_strategy") or "")
                        debug_payload["reply_strategy"] = (
                            f"{current_strategy}_multi_intent_segmented"
                            if current_strategy
                            else "multi_intent_segmented"
                        )
            return routed_result

        consultation_answers = [
            str(item.get("answer", "")).strip()
            for item in consultation_segment_candidates
            if str(item.get("answer", "")).strip()
        ]
        if consultation_answers:
            combined_answer = "；".join(consultation_answers)
            top_score = max(float(item.get("score", 0.0)) for item in consultation_segment_candidates)
            return _consultation_result(
                session=session,
                user_message=user_message,
                matched_intent="consultation",
                source=ConversationSource.QA_PAIR,
                answer=combined_answer,
                knowledge_id=None,
                knowledge_name=None,
                matched_question=None,
                confidence=max(0.72, top_score),
                reply_strategy="multi_intent_segmented_consultation",
                fallback_reason=None,
            )

    consultation_bias = 0.0
    service_bias = 0.0
    if contextual_intent.confidence >= 0.72:
        if contextual_intent.intent_type == ConversationIntentType.CONSULTATION.value:
            consultation_bias = 0.08
        elif contextual_intent.intent_type == ConversationIntentType.SERVICE.value:
            service_bias = 0.08

    adjusted_service_score = min(1.0, max(0.0, service_score + service_bias))
    best_consultation_score = min(1.0, max(consultation_qa_score, draft_score) + consultation_bias)
    best_transfer_score = transfer_qa_score
    best_knowledge_score = max(best_consultation_score, best_transfer_score)
    route_scores = _build_route_candidate_scores(
        adjusted_service_score=adjusted_service_score,
        best_transfer_score=best_transfer_score,
        best_consultation_score=best_consultation_score,
    )

    route_arbitration_result = None
    logger.warning(
        "[RouteDebug] msg=%r qa_score=%.3f draft_score=%.3f transfer_score=%.3f "
        "service_score=%.3f service_adj=%.3f knowledge_best=%.3f "
        "qa_hit=%r draft_hit=%r service_hit=%r",
        user_message,
        consultation_qa_score,
        draft_score,
        transfer_qa_score,
        service_score,
        adjusted_service_score,
        best_knowledge_score,
        (str(getattr(consultation_qa_item, "question", "") or "").strip() or None),
        (str(getattr(draft_item, "question", "") or "").strip() or None),
        (str(getattr(service_intent, "intent_name", "") or "").strip() or None),
    )
    if _should_run_route_arbitration(user_message, route_scores):
        arbitration_service_candidates = [
            {
                "intent_code": intent.intent_code,
                "intent_name": intent.intent_name,
                "score": score,
            }
            for intent, score in service_candidates[:6]
        ]
        arbitration_consultation_candidates: list[dict[str, Any]] = []
        if consultation_qa_item is not None:
            arbitration_consultation_candidates.append(
                {
                    "source": "qa_pair",
                    "title": consultation_qa_item.question,
                    "score": consultation_qa_score,
                }
            )
        if draft_item is not None:
            arbitration_consultation_candidates.append(
                {
                    "source": "document_draft",
                    "title": draft_item.question,
                    "score": draft_score,
                }
            )
        arbitration_transfer_candidates: list[dict[str, Any]] = []
        if transfer_qa_item is not None:
            arbitration_transfer_candidates.append(
                {
                    "title": transfer_qa_item.question,
                    "target_name": getattr(transfer_qa_item, "transfer_target_name", None),
                    "score": transfer_qa_score,
                }
            )

        route_arbitration_result = arbitrate_primary_route_with_llm(
            user_message=user_message,
            history_turns=recent_turn_pairs,
            semantic_memory_summary=session.semantic_memory_summary,
            route_scores=route_scores,
            service_candidates=arbitration_service_candidates,
            consultation_candidates=arbitration_consultation_candidates,
            transfer_candidates=arbitration_transfer_candidates,
        )

        if (
            route_arbitration_result.intent_type == ConversationIntentType.TRANSFER.value
            and route_arbitration_result.confidence >= ROUTE_ARBITRATION_MIN_CONFIDENCE
        ):
            target_name = _extract_explicit_transfer_target(hotel_code, user_message)
            if not target_name and transfer_qa_item is not None:
                target_name = str(getattr(transfer_qa_item, "transfer_target_name", "") or "").strip() or None

            transfer_answer = (
                _build_explicit_transfer_target_answer(target_name)
                if target_name
                else _build_manual_handoff_answer()
            )
            return _consultation_result(
                session=session,
                user_message=user_message,
                matched_intent="transfer",
                intent_type=ConversationIntentType.TRANSFER,
                source=ConversationSource.TRANSFER_RULE,
                answer=transfer_answer,
                knowledge_id=None,
                knowledge_name=None,
                matched_question=None,
                confidence=max(ROUTE_ARBITRATION_MIN_CONFIDENCE, route_arbitration_result.confidence),
                reply_strategy=f"{route_arbitration_result.strategy}_transfer",
                fallback_reason=None,
                llm_provider=route_arbitration_result.provider,
                llm_model=route_arbitration_result.model,
                llm_error=route_arbitration_result.error,
            )

        if (
            route_arbitration_result.intent_type == ConversationIntentType.SERVICE.value
            and route_arbitration_result.confidence >= ROUTE_ARBITRATION_MIN_CONFIDENCE
        ):
            arbitration_intent_code = route_arbitration_result.service_intent_code or ""
            arbitration_intent = next(
                (
                    intent
                    for intent in enabled_service_intents
                    if intent.intent_code == arbitration_intent_code
                ),
                None,
            )
            if arbitration_intent is not None:
                remaining_candidates = [
                    (intent, score)
                    for intent, score in service_candidates
                    if intent.id != arbitration_intent.id
                ]
                queued_intents = _build_queued_intents(hotel_code, user_message, remaining_candidates)
                routed_result = _handle_service_turn(
                    hotel_code,
                    session,
                    user_message,
                    arbitration_intent,
                    confidence=max(ROUTE_ARBITRATION_MIN_CONFIDENCE, route_arbitration_result.confidence),
                    queued_intents=queued_intents,
                )
                debug_payload = routed_result.get("debug")
                if isinstance(debug_payload, dict):
                    if not debug_payload.get("llm_provider"):
                        debug_payload["llm_provider"] = route_arbitration_result.provider
                    if not debug_payload.get("llm_model"):
                        debug_payload["llm_model"] = route_arbitration_result.model
                    if route_arbitration_result.error and not debug_payload.get("llm_error"):
                        debug_payload["llm_error"] = route_arbitration_result.error
                    current_strategy = str(debug_payload.get("reply_strategy") or "")
                    strategy_suffix = route_arbitration_result.strategy
                    if route_arbitration_result.reason:
                        strategy_suffix = f"{strategy_suffix}_reasoned"
                    debug_payload["reply_strategy"] = (
                        f"{current_strategy}_{strategy_suffix}"
                        if current_strategy
                        else strategy_suffix
                    )
                return routed_result

    should_force_consultation = (
        route_arbitration_result is not None
        and route_arbitration_result.intent_type == ConversationIntentType.CONSULTATION.value
        and route_arbitration_result.confidence >= ROUTE_ARBITRATION_MIN_CONFIDENCE
    )
    if route_arbitration_result is not None:
        logger.warning(
            "[RouteDebug] arbitration intent=%r confidence=%.3f strategy=%r reason=%r",
            route_arbitration_result.intent_type,
            route_arbitration_result.confidence,
            route_arbitration_result.strategy,
            route_arbitration_result.reason,
        )

    if service_intent is not None and adjusted_service_score >= best_knowledge_score and not should_force_consultation:
        logger.warning("[RouteDebug] final_route=service")
        queued_intents = _build_queued_intents(hotel_code, user_message, service_candidates[1:])
        return _handle_service_turn(
            hotel_code,
            session,
            user_message,
            service_intent,
            confidence=adjusted_service_score,
            queued_intents=queued_intents,
        )

    should_try_llm_service_routing = (
        bool(enabled_service_intents)
        and best_knowledge_score < 0.62
        and (service_intent is None or adjusted_service_score < 0.55)
    )
    if should_try_llm_service_routing:
        intent_schemas: list[dict[str, Any]] = []
        intent_by_code: dict[str, ServiceIntentRead] = {}

        for item in enabled_service_intents:
            schema_items = _service_schema(hotel_code, item.id)
            intent_schemas.append(
                {
                    "intent_code": item.intent_code,
                    "intent_name": item.intent_name,
                    "description": item.description,
                    "example_utterances": item.example_utterances,
                    "schema_items": schema_items,
                }
            )
            intent_by_code[item.intent_code] = item

        llm_routing_result = detect_service_intent_and_slots_with_llm(
            user_message=user_message,
            intent_schemas=intent_schemas,
            history_turns=recent_turn_pairs,
            semantic_memory_summary=session.semantic_memory_summary,
        )
        if llm_routing_result.intent_code and llm_routing_result.confidence >= 0.72:
            matched_llm_intent = intent_by_code.get(llm_routing_result.intent_code)
            if matched_llm_intent is not None:
                matched_schema_items = _service_schema(hotel_code, matched_llm_intent.id)
                prefilled_slot_values = _merge_llm_extracted_slots(
                    hotel_code,
                    {},
                    llm_routing_result.extracted_slots,
                    matched_schema_items,
                    user_message=user_message,
                )
                session_for_service = (
                    session.model_copy(update={"slot_values": prefilled_slot_values})
                    if prefilled_slot_values
                    else session
                )
                routed_result = _handle_service_turn(
                    hotel_code,
                    session_for_service,
                    user_message,
                    matched_llm_intent,
                    confidence=max(0.72, llm_routing_result.confidence),
                    queued_intents=[],
                )
                debug_payload = routed_result.get("debug")
                if isinstance(debug_payload, dict):
                    debug_payload["llm_provider"] = llm_routing_result.provider
                    debug_payload["llm_model"] = llm_routing_result.model
                    debug_payload["llm_error"] = llm_routing_result.error
                    current_strategy = str(debug_payload.get("reply_strategy") or "")
                    debug_payload["reply_strategy"] = (
                        f"{current_strategy}_{llm_routing_result.strategy}"
                        if current_strategy
                        else llm_routing_result.strategy
                    )
                return routed_result

    if transfer_qa_item is not None and transfer_qa_score >= best_consultation_score:
        logger.warning("[RouteDebug] final_route=transfer_qa")
        transfer_answer_result = _consultation_answer_result(
            user_message=user_message,
            standard_answer=transfer_qa_item.standard_answer,
            answer_mode=transfer_qa_item.answer_mode,
            source=ConversationSource.QA_PAIR,
        )
        transfer_evidences = _build_qa_knowledge_evidences(transfer_qa_item, transfer_matched_phrase, transfer_qa_score)

        assistant_message = transfer_answer_result.answer
        reply_strategy = transfer_answer_result.strategy
        transfer_threshold, is_manual_transfer_round = _resolve_qa_transfer_threshold(transfer_qa_item)
        if transfer_threshold is not None:
            current_hit_round = _qa_previous_hit_count(session, transfer_qa_item.id) + 1
            if current_hit_round >= transfer_threshold:
                transfer_strategy_suffix = (
                    "manual_transfer_round_execute" if is_manual_transfer_round else "action_transfer_execute"
                )
                assistant_message = _build_qa_transfer_answer(transfer_answer_result.answer, transfer_qa_item)
                reply_strategy = f"{transfer_answer_result.strategy}_{transfer_strategy_suffix}"

        return _consultation_result(
            session=session,
            user_message=user_message,
            matched_intent="transfer",
            intent_type=ConversationIntentType.TRANSFER,
            source=ConversationSource.QA_PAIR,
            answer=assistant_message,
            knowledge_id=transfer_qa_item.id,
            knowledge_name=transfer_qa_item.question,
            matched_question=transfer_matched_phrase,
            confidence=transfer_qa_score,
            reply_strategy=reply_strategy,
            fallback_reason=None,
            llm_provider=transfer_answer_result.provider,
            llm_model=transfer_answer_result.model,
            llm_error=transfer_answer_result.error,
            knowledge_evidences=transfer_evidences,
        )

    if consultation_qa_item is not None and consultation_qa_score >= draft_score:
        logger.warning("[RouteDebug] final_route=consultation_qa")
        qa_answer_result = generate_consultation_answer_from_context(
            user_message,
            [str(consultation_qa_item.standard_answer or "").strip()],
            fallback_answer=str(consultation_qa_item.standard_answer or "").strip(),
            previous_user_message=session.last_user_message,
            previous_assistant_message=session.last_assistant_message,
            time_context_text=_hotel_local_time_context(),
        )
        qa_evidences = _build_qa_knowledge_evidences(
            consultation_qa_item,
            consultation_matched_phrase,
            consultation_qa_score,
        )

        transfer_threshold, is_manual_transfer_round = _resolve_qa_transfer_threshold(consultation_qa_item)
        if transfer_threshold is not None:
            current_hit_round = _qa_previous_hit_count(session, consultation_qa_item.id) + 1
            if current_hit_round >= transfer_threshold:
                transfer_strategy_suffix = (
                    "manual_transfer_round_execute" if is_manual_transfer_round else "action_transfer_execute"
                )
                return _consultation_result(
                    session=session,
                    user_message=user_message,
                    matched_intent="consultation",
                    source=ConversationSource.QA_PAIR,
                    answer=_build_qa_transfer_answer(qa_answer_result.answer, consultation_qa_item),
                    knowledge_id=consultation_qa_item.id,
                    knowledge_name=consultation_qa_item.question,
                    matched_question=consultation_matched_phrase,
                    confidence=consultation_qa_score,
                    reply_strategy=f"qa_primary_context_{qa_answer_result.strategy}_{transfer_strategy_suffix}",
                    fallback_reason=None,
                    llm_provider=qa_answer_result.provider,
                    llm_model=qa_answer_result.model,
                    llm_error=qa_answer_result.error,
                    knowledge_evidences=qa_evidences,
                )

        return _consultation_result(
            session=session,
            user_message=user_message,
            matched_intent="consultation",
            source=ConversationSource.QA_PAIR,
            answer=qa_answer_result.answer,
            knowledge_id=consultation_qa_item.id,
            knowledge_name=consultation_qa_item.question,
            matched_question=consultation_matched_phrase,
            confidence=consultation_qa_score,
            reply_strategy=f"qa_primary_context_{qa_answer_result.strategy}",
            fallback_reason=None,
            llm_provider=qa_answer_result.provider,
            llm_model=qa_answer_result.model,
            llm_error=qa_answer_result.error,
            knowledge_evidences=qa_evidences,
        )

    if draft_item is not None:
        logger.warning("[RouteDebug] final_route=consultation_draft")
        draft_answer_result = generate_consultation_answer_from_context(
            user_message,
            [str(draft_item.standard_answer or "").strip()],
            fallback_answer=str(draft_item.standard_answer or "").strip(),
            previous_user_message=session.last_user_message,
            previous_assistant_message=session.last_assistant_message,
            time_context_text=_hotel_local_time_context(),
        )
        draft_evidences = _build_draft_knowledge_evidences(draft_item, draft_score)
        return _consultation_result(
            session=session,
            user_message=user_message,
            matched_intent="consultation",
            source=ConversationSource.DOCUMENT_DRAFT,
            answer=draft_answer_result.answer,
            knowledge_id=draft_item.id,
            knowledge_name=draft_item.source_document_name,
            matched_question=draft_item.question,
            confidence=draft_score,
            reply_strategy=f"draft_primary_context_{draft_answer_result.strategy}",
            fallback_reason=None,
            llm_provider=draft_answer_result.provider,
            llm_model=draft_answer_result.model,
            llm_error=draft_answer_result.error,
            knowledge_evidences=draft_evidences,
        )

    rag_result = _rag_consultation_result(
        hotel_code=hotel_code,
        session=session,
        user_message=user_message,
        retrieval_query=contextual_consultation_query,
    )
    if rag_result is not None:
        logger.warning("[RouteDebug] final_route=consultation_rag")
        return rag_result

    logger.warning("[RouteDebug] final_route=fallback")
    return _consultation_result(
        session=session,
        user_message=user_message,
        matched_intent="fallback",
        source=ConversationSource.FALLBACK,
        answer=_knowledge_not_found_answer(user_message),
        knowledge_id=None,
        knowledge_name=None,
        matched_question=None,
        confidence=0.0,
        reply_strategy="fallback_manual",
        fallback_reason="no_consultation_or_service_hit",
    )


# Question-style markers that strongly suggest the user is asking a new
# consultation question rather than answering a slot prompt. Short slot
# answers like "两瓶水" / "101房间" / "一次性的" do not contain these.
_TOPIC_SWITCH_QUESTION_MARKERS: tuple[str, ...] = (
    "在哪", "哪里", "哪儿", "哪个", "几点", "多少钱", "怎么走", "怎么去", "怎么办",
    "怎么用", "为什么", "什么时候", "能不能", "可不可以", "是不是", "有没有",
    "吗?", "吗？", "呢?", "呢？",
)


def _looks_like_topic_switch_during_slot_filling(
    user_message: str,
    asr_intent_hint: str,
) -> bool:
    """
    Heuristic to detect when a slot-filling turn should actually be routed as a
    brand-new consultation instead of being fed into the current service FSM.

    True only when the client-side ASR labelled the turn as consultation / other
    AND the text looks like a real question (long enough + question marker).
    This avoids spuriously escaping on short slot answers like "两瓶水".
    """
    text = (user_message or "").strip()
    if len(text) < 4:
        return False

    normalized_intent = (asr_intent_hint or "").strip()
    # Only 咨询 / 其他 signal a possible topic switch. '服务' or empty stays
    # in the FSM so that restating the order doesn't break the flow.
    if normalized_intent not in ("咨询", "其他"):
        return False

    return any(marker in text for marker in _TOPIC_SWITCH_QUESTION_MARKERS)


def run_test_message(hotel_code: str, payload: TestMessageRequest) -> TestMessageResponse:
    user_message = payload.user_message.strip()
    asr_intent_hint = (payload.asr_intent or "").strip()

    if payload.session_id:
        session = _find_session(hotel_code, payload.session_id)
    else:
        session = build_conversation_session_record(hotel_code)

    # Fast call-end detection: only fires outside active slot-filling so we
    # don't swallow words like "再见" that might legitimately appear as part of
    # a service answer.  During slot-filling, _looks_cancel still handles
    # explicit aborts ("取消", "算了").
    in_active_service_flow = (
        session.current_intent_type == ConversationIntentType.SERVICE
        and session.dialogue_state in SERVICE_CONTINUE_STATES
    )
    if not in_active_service_flow and _looks_like_call_end(user_message):
        logger.info("[RouteDebug] call_end detected msg=%r", user_message)
        result = _build_call_end_result(session, user_message)
    else:
        result = _try_handle_pending_action_turn(session, user_message)
    if result is None:
        should_continue_more_help_branch = (
            session.last_bot_question_type == BotQuestionType.MORE_HELP
            and (_contains_any(user_message, MORE_HELP_ENDING_WORDS) or _looks_negative(user_message))
        )
        in_service_continue_path = (
            session.current_intent_type == ConversationIntentType.SERVICE
            and session.current_service_intent_id
            and (
                session.dialogue_state in SERVICE_CONTINUE_STATES
                or session.last_bot_question_type == BotQuestionType.POST_COMPLETION_CLARIFY
                or should_continue_more_help_branch
            )
        )
        # Topic-switch escape: during slot-filling the FSM normally swallows
        # every utterance as a slot answer. If the client-side ASR tagged the
        # message as a consultation and the message looks like a real question
        # ("早餐在哪里吃"), let _route_new_turn take over instead — otherwise
        # the user gets trapped in the service flow for several turns.
        if in_service_continue_path and _looks_like_topic_switch_during_slot_filling(
            user_message, asr_intent_hint
        ):
            logger.warning(
                "[RouteDebug] slot_filling topic_switch escape asr_intent=%r msg=%r",
                asr_intent_hint,
                user_message,
            )
            in_service_continue_path = False

        # Service-intent switch escape: if ASR explicitly tagged a *different*
        # service intent (e.g. user says "马桶堵了" → 维修服务 while still in
        # housekeeping_appointment slot_filling), force a new routing turn so
        # the fast-path can route to the correct service intent.
        if in_service_continue_path and asr_intent_hint in _ASR_INTENT_TO_SERVICE_CODE:
            target_code = _ASR_INTENT_TO_SERVICE_CODE[asr_intent_hint]
            try:
                current_intent = get_service_intent(hotel_code, session.current_service_intent_id)
                if current_intent.intent_code != target_code:
                    logger.warning(
                        "[RouteDebug] asr_hint service_switch escape asr_intent=%r current=%r → target=%r",
                        asr_intent_hint,
                        current_intent.intent_code,
                        target_code,
                    )
                    in_service_continue_path = False
            except Exception:
                in_service_continue_path = False

        if in_service_continue_path:
            service_intent = get_service_intent(hotel_code, session.current_service_intent_id)
            result = _handle_service_turn(
                hotel_code,
                session,
                user_message,
                service_intent,
                confidence=0.9,
            )
        else:
            result = _route_new_turn(hotel_code, session, user_message, asr_intent_hint=asr_intent_hint)

    if "pending_action" not in result["session_update"]:
        next_pending_action: PendingActionRead | None
        if result["matched_intent_type"] == ConversationIntentType.SERVICE:
            next_pending_action = None
        else:
            extracted_pending_action = _extract_pending_action_from_result(result)
            if extracted_pending_action is not None:
                next_pending_action = extracted_pending_action
            elif session.pending_action and result["source"] == ConversationSource.FALLBACK:
                next_pending_action = session.pending_action
            else:
                next_pending_action = None

        result["session_update"]["pending_action"] = next_pending_action

    # Ensure every turn has a non-empty assistant message for voice streaming.
    # If an upstream branch produced an empty string unexpectedly, regenerate from
    # the same service intent + collected slots (not a generic fallback sentence).
    if not str(result.get("assistant_message", "")).strip():
        session_update = result.get("session_update") if isinstance(result.get("session_update"), dict) else {}
        matched_intent_type = result.get("matched_intent_type")
        service_intent_id = str(session_update.get("current_service_intent_id") or "").strip()
        slot_values = result.get("slot_values") if isinstance(result.get("slot_values"), dict) else {}
        try:
            if matched_intent_type == ConversationIntentType.SERVICE and service_intent_id:
                regen_intent = get_service_intent(hotel_code, service_intent_id)
                regen_schema_items = _service_schema(hotel_code, regen_intent.id)
                regen_message = _render_completion_message(regen_intent, slot_values, regen_schema_items).strip()
                if regen_message:
                    regen_naturalized = _naturalize_service_reply(user_message, regen_message)
                    result["assistant_message"] = (regen_naturalized.answer or regen_message).strip()
                    debug_payload = result.get("debug") if isinstance(result.get("debug"), dict) else {}
                    debug_payload["reply_strategy"] = (
                        f"{debug_payload.get('reply_strategy', 'service_recover')}_empty_message_recovered"
                    )
                    if not debug_payload.get("llm_provider"):
                        debug_payload["llm_provider"] = regen_naturalized.provider
                    if not debug_payload.get("llm_model"):
                        debug_payload["llm_model"] = regen_naturalized.model
                    if not debug_payload.get("llm_error"):
                        debug_payload["llm_error"] = regen_naturalized.error
                    result["debug"] = debug_payload
                    session_update["last_assistant_message"] = result["assistant_message"]
                    result["session_update"] = session_update
        except Exception:
            logger.exception("assistant_message regeneration failed")

    debug_payload_raw = result.get("debug")
    debug_payload = debug_payload_raw if isinstance(debug_payload_raw, dict) else {}
    knowledge_evidences_payload = debug_payload.get("knowledge_evidences")
    turn_knowledge_evidences: list[KnowledgeEvidenceRead] = []
    if isinstance(knowledge_evidences_payload, list):
        for item in knowledge_evidences_payload:
            if not isinstance(item, dict):
                continue
            try:
                turn_knowledge_evidences.append(KnowledgeEvidenceRead(**item))
            except Exception:
                continue

    turn = build_conversation_turn_record(
        session_id=session.id,
        user_message=user_message,
        assistant_message=result["assistant_message"],
        matched_intent=result["matched_intent"],
        matched_intent_type=result["matched_intent_type"],
        source=result["source"],
        knowledge_id=result["knowledge_id"],
        knowledge_name=result["knowledge_name"],
        confidence=result["confidence"],
        service_state=result["service_state"],
        slot_values=result["slot_values"],
        missing_slots=result["missing_slots"],
        clarification_reason=result["clarification_reason"],
        simulated_action=result["simulated_action"],
        reply_strategy=result.get("reply_strategy"),
        fallback_reason=result.get("fallback_reason"),
        llm_provider=(debug_payload.get("llm_provider") if isinstance(debug_payload.get("llm_provider"), str) else None),
        llm_model=(debug_payload.get("llm_model") if isinstance(debug_payload.get("llm_model"), str) else None),
        llm_error=(debug_payload.get("llm_error") if isinstance(debug_payload.get("llm_error"), str) else None),
        slot_prompt_source=(
            debug_payload.get("slot_prompt_source")
            if isinstance(debug_payload.get("slot_prompt_source"), str)
            else None
        ),
        slot_prompt_slot_key=(
            debug_payload.get("slot_prompt_slot_key")
            if isinstance(debug_payload.get("slot_prompt_slot_key"), str)
            else None
        ),
        slot_prompt_type=(
            debug_payload.get("slot_prompt_type") if isinstance(debug_payload.get("slot_prompt_type"), str) else None
        ),
        knowledge_evidences=turn_knowledge_evidences,
    )
    _turn_store.setdefault(session.id, []).append(turn)

    updated_session = session.model_copy(
        update={
            **result["session_update"],
            "turn_count": len(_turn_store[session.id]),
            "updated_at": turn.created_at,
            "semantic_memory_summary": _build_semantic_memory_summary(
                current_summary=session.semantic_memory_summary,
                user_message=user_message,
                source=result["source"],
                knowledge_name=result["knowledge_name"],
            ),
        }
    )

    periodic_summary_update = _periodic_service_summary_payload(
        session=updated_session,
        service_turn_count=_service_turn_count(session.id),
    )
    if periodic_summary_update:
        updated_session = updated_session.model_copy(update=periodic_summary_update)

    # Use periodic summary as the only rolling context for subsequent rounds.
    if (
        updated_session.current_intent_type == ConversationIntentType.SERVICE
        and isinstance(updated_session.service_periodic_summary_text, str)
        and updated_session.service_periodic_summary_text.strip()
    ):
        updated_session = updated_session.model_copy(
            update={"semantic_memory_summary": updated_session.service_periodic_summary_text.strip()}
        )

    _upsert_session(hotel_code, updated_session)
    _persist_conversation_state()

    if isinstance(debug_payload, dict):
        debug_payload["service_periodic_summary_text"] = updated_session.service_periodic_summary_text
        debug_payload["service_periodic_summary_turn"] = updated_session.service_periodic_summary_turn

    debug_info = ConversationDebugInfo(**result["debug"])

    return TestMessageResponse(
        session=updated_session,
        turn=turn,
        assistant_message=result["assistant_message"],
        debug=debug_info,
    )


def list_conversations(
    hotel_code: str,
    *,
    page: int = 1,
    page_size: int = 20,
    search: str | None = None,
    intent_type: ConversationIntentType | None = None,
    source: ConversationSource | None = None,
) -> ConversationListResponse:
    items = sorted(
        _session_store.get(hotel_code, []),
        key=lambda item: item.updated_at,
        reverse=True,
    )

    normalized_search = (search or "").strip().casefold()
    if normalized_search:
        filtered_items: list[ConversationSessionRecord] = []
        for item in items:
            searchable_fields = (
                item.id,
                item.current_intent,
                item.current_service_intent_name or "",
                item.last_user_message or "",
                item.last_assistant_message or "",
            )
            if any(normalized_search in field.casefold() for field in searchable_fields):
                filtered_items.append(item)
        items = filtered_items

    if intent_type is not None:
        items = [item for item in items if item.current_intent_type == intent_type]

    if source is not None:
        items = [item for item in items if item.last_source == source]

    total = len(items)
    safe_page_size = max(1, page_size)
    total_pages = (total + safe_page_size - 1) // safe_page_size if total > 0 else 0
    safe_page = max(1, page)
    if total_pages > 0 and safe_page > total_pages:
        safe_page = total_pages

    start = (safe_page - 1) * safe_page_size
    end = start + safe_page_size
    paged_items = items[start:end]

    return ConversationListResponse(
        items=paged_items,
        total=total,
        page=safe_page,
        page_size=safe_page_size,
        total_pages=total_pages,
        has_more=safe_page < total_pages,
    )


def get_conversation_detail(hotel_code: str, session_id: str) -> ConversationDetailRead:
    session = _find_session(hotel_code, session_id)
    turns = _turn_store.get(session_id, [])
    return ConversationDetailRead(**session.model_dump(), turns=turns)


def list_conversation_details(hotel_code: str) -> list[ConversationDetailRead]:
    return [
        ConversationDetailRead(**session.model_dump(), turns=_turn_store.get(session.id, []))
        for session in _session_store.get(hotel_code, [])
    ]
