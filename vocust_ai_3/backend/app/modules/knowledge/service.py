import html as html_module
import ipaddress
import re
import socket
from datetime import date, datetime, time
from io import BytesIO
import json
import logging
import math
from pathlib import Path
import threading
import time as time_module
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urldefrag, urljoin, urlparse
from urllib.request import Request, urlopen
from uuid import uuid4
import xml.etree.ElementTree as ET
import zipfile

from fastapi import HTTPException, UploadFile, status
from openpyxl import Workbook, load_workbook
from pydantic import ValidationError

from app.core.config import settings
from app.modules.service_config.service import (
    create_item_catalog_item,
    create_service_intent,
    ensure_service_intent_slot_bindings_from_hotel_preset,
    get_retrieval_strategy_config,
    list_item_catalog,
    list_service_intents,
    update_item_catalog_item,
    update_service_intent,
)
from app.schemas.service_config import (
    ItemCatalogCreate,
    ItemCatalogRead,
    ItemCatalogUpdate,
    ServiceIntentCreate,
    ServiceIntentRead,
    ServiceIntentUpdate,
)
from app.services.llm_gateway import (
    clean_document_text_with_llm,
    extract_document_chunk_tags_with_llm,
    extract_document_qa_pairs,
    extract_document_qa_pairs_from_facts,
    polish_document_qa_pairs,
)
from app.schemas.knowledge import (
    ActionType,
    AnswerMode,
    CollectionImportError,
    CollectionImportResponse,
    DocumentContentRead,
    DocumentChunkRecord,
    DocumentChunkTagListResponse,
    DocumentChunkTagLlmLabelPayload,
    DocumentChunkTagLlmLabelResponse,
    DocumentChunkTagRead,
    DocumentChunkTagDelete,
    DocumentChunkTagDeleteSource,
    DocumentListResponse,
    DocumentParseStatus,
    DocumentRead,
    DocumentRecord,
    DocumentUrlImportPayload,
    DraftBatchPublishFailure,
    DraftBatchPublishResponse,
    DraftListResponse,
    DraftRead,
    DraftRecord,
    DraftStatus,
    DraftUpdate,
    DocumentChunkTagUpdate,
    QACategory,
    QABase,
    QACreate,
    QAImportError,
    QAImportResponse,
    QAListResponse,
    QARead,
    QARecord,
    QAUpdate,
    KnowledgeStatus,
    ValidityType,
    build_document_chunk_record,
    build_document_record,
    build_draft_record,
    build_qa_record,
)
from app.storage.state_store import get_state_store, model_dump_jsonable

BACKEND_ROOT = Path(__file__).resolve().parents[3]
DOCUMENT_STORAGE_DIR = BACKEND_ROOT / "storage" / "documents"
SUPPORTED_EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xltx", ".xltm"}
SUPPORTED_WORD_SUFFIXES = {".docx"}
SUPPORTED_PDF_SUFFIXES = {".pdf"}
TEXT_DECODE_ENCODINGS = ("utf-8-sig", "utf-8", "gb18030", "gbk", "big5")
MAX_DOCUMENT_TEXT_CHARS = 300000
MAX_INDEX_CHUNKS_PER_DOCUMENT = 300
DOCUMENT_INDEX_VERSION = 6
MAX_CHUNK_TAG_COUNT = 20
MAX_CHUNK_TAG_LENGTH = 24
CHUNK_TAG_FACILITY_SUFFIXES: tuple[str, ...] = (
    "馆",
    "室",
    "池",
    "场",
    "房",
    "厅",
    "中心",
    "乐园",
    "吧",
    "店",
    "区",
    "桩",
    "服务",
)
CHUNK_TAG_NOISE_PREFIXES: tuple[str, ...] = (
    "咨询有无",
    "咨询有没有",
    "咨询是否有",
    "咨询问题",
    "咨询有",
    "酒店有无",
    "酒店有没有",
    "酒店是否有",
    "酒店有",
    "请问有无",
    "请问有没有",
    "请问是否有",
    "请问有",
    "是否有",
    "有没有",
    "有无",
)
CHUNK_TAG_TEXT_STOPWORDS: set[str] = {
    "酒店",
    "客房",
    "房间",
    "前台",
    "大堂",
    "餐厅",
    "服务",
    "设施",
    "服务中心",
    "客房服务中心",
    "咨询问题",
    "回复答案",
    "原始数据",
    "必填",
    "选填",
}
MAX_WEB_IMPORT_BYTES = 2 * 1024 * 1024
MAX_WEB_IMPORT_TOTAL_BYTES = 6 * 1024 * 1024
WEB_IMPORT_TIMEOUT_SECONDS = 18
WEB_IMPORT_DETAIL_TIMEOUT_SECONDS = 8
MAX_WEB_IMPORT_DETAIL_PAGES = 10
WEB_IMPORT_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 VocustAI-KnowledgeBot/1.0"
)
WEB_DETAIL_LINK_KEYWORDS = (
    "查看详情",
    "详情",
    "更多",
    "展开",
    "了解更多",
    "详细信息",
    "detail",
    "more",
)
WEB_IMPORT_NOISE_LINE_PATTERNS = (
    r"^(查看详情|展开更多|点击展开|点击查看|立即预订|在线预订|更多)$",
    r"^(首页|上一页|下一页|尾页|返回顶部)$",
    r"^(登录|注册|下载app|下载APP|扫码下载|立即下载)$",
    r"^(微信|微博|QQ|分享|收藏)$",
    r"^(隐私政策|用户协议|版权声明|免责声明)$",
)
MAX_WEB_STRUCTURED_JSON_CHARS = 700000
MAX_WEB_STRUCTURED_LINES = 600
WEB_STRUCTURED_SKIP_KEYS = {
    "id",
    "uid",
    "uuid",
    "url",
    "href",
    "link",
    "src",
    "image",
    "images",
    "icon",
    "logo",
    "code",
    "key",
    "class",
    "style",
    "lat",
    "lng",
    "latitude",
    "longitude",
    "timestamp",
    "createtime",
    "updatetime",
}
CTRIP_STRUCTURED_STATE_MARKERS = (
    "window.__INITIAL_STATE__",
    "window.__PRELOADED_STATE__",
    "window.__NEXT_DATA__",
)
LLM_EXTRACT_PAIRS_HINT = 300
FACT_TO_QA_BATCH_SIZE = 40
POLISH_QA_BATCH_SIZE = 30
ANSWER_ONLY_HEADER_ALIASES = {"回复答案", "标准答案", "answer", "答案"}
EMBEDDING_PROVIDER_LOCAL = "local"
EMBEDDING_PROVIDER_BAILIAN = "bailian"
EMBEDDING_INDEX_SIGNATURE_VERSION = 1
DEFAULT_COLLECTION_TEMPLATE_FILENAME = "酒店行业信息采集表模版.xlsx"
LEGACY_COLLECTION_TEMPLATE_FILENAME = "酒店行业信息采集表_xxx酒店.xlsx"
COLLECTION_SHEET_CONSULTATION = "咨询类问题"
COLLECTION_SHEET_SERVICE = "服务类意图"
COLLECTION_SHEET_TRANSFER = "转接类意图"
COLLECTION_SHEET_ITEM_CATALOG = "词典配置"
COLLECTION_TEMPLATE_REQUIRED_SHEETS = (
    COLLECTION_SHEET_CONSULTATION,
    COLLECTION_SHEET_SERVICE,
    COLLECTION_SHEET_TRANSFER,
)
COLLECTION_IMPORT_HEADER_ALIASES: dict[str, set[str]] = {
    "question": {"咨询问题（原始数据）", "问题（必填）", "问题", "question", "意图名称（必填）", "意图名称"},
    "intent_code": {"意图编码（选填）", "意图编码", "编码", "intent_code"},
    "standard_answer": {"回复答案（必填）", "回复答案", "标准答案", "answer"},
    "transfer_target_name": {"号码名称", "号码名称（必填）", "转人工号码名称"},
    "transfer_target_number": {"号码", "号码（必填）", "转人工号码"},
    "work_order_type_id": {"工单类型id", "工单id", "工单类型"},
    "required_slot_keys": {
        "必填槽位（一定要收集的信息）",
        "必填槽位",
        "必选槽位（中文）",
        "必选槽位",
        "required_slot_keys",
        "required_slots",
    },
    "optional_slot_keys": {
        "选填槽位（收集但不强制收集的信息）",
        "选填槽位",
        "选填槽位（中文）",
        "optional_slot_keys",
        "optional_slots",
    },
    "slot_keys": {"槽位", "槽位列表", "槽位key", "槽位keys", "slot_keys", "slot_key", "slots"},
}
COLLECTION_ITEM_IMPORT_HEADER_ALIASES: dict[str, set[str]] = {
    "item_name": {"物品名称（必填）", "物品名称", "词典值", "名称", "item_name"},
    "aliases": {"别称（选填）", "别称", "别名", "aliases"},
    "guide_script": {"引导话术（选填）", "引导话术", "guide_script"},
    "option_values": {"可选值（选填）", "可选值", "选项", "option_values"},
    "default_quantity": {"默认数量（必填）", "默认数量", "默认值", "default_quantity"},
    "max_quantity": {"最大数量（必填）", "最大数量", "最大值", "max_quantity"},
    "over_limit_script": {"超量播报话术（选填）", "超量播报话术", "超量话术", "over_limit_script"},
    "out_of_stock_script": {"缺货播报话术（选填）", "缺货播报话术", "缺货话术", "out_of_stock_script"},
}

OBJECT_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "in_room_refreshment": (
        "咖啡",
        "咖啡包",
        "速溶咖啡",
        "胶囊咖啡",
        "茶包",
        "饮品",
        "饮料",
        "矿泉水",
        "饮用水",
        "水",
        "小吃",
        "零食",
        "迷你吧",
        "minibar",
    ),
    "parking": ("停车", "停车场", "泊车", "车位"),
    "breakfast": ("早餐", "早饭", "早茶"),
    "laundry": ("洗衣", "洗衣房", "洗衣服务", "洗衣单"),
    "swimming_pool": ("泳池", "游泳池", "室内泳池", "恒温泳池", "泳馆"),
    "luggage": ("寄存", "寄放", "行李", "行李寄存"),
    "umbrella": ("雨伞", "借伞", "伞"),
    "spa_wellness": (
        "spa",
        "spa养生馆",
        "spa馆",
        "水疗",
        "水疗中心",
        "养生馆",
        "养生中心",
        "康体中心",
        "理疗",
        "按摩",
    ),
    "gym_fitness": (
        "健身房",
        "健身室",
        "健身中心",
        "健身",
        "fitness",
        "gym",
    ),
    "chess_room": (
        "棋牌室",
        "棋牌",
        "麻将",
        "麻将房",
        "桌游室",
    ),
    "food_heating": (
        "食品加热",
        "加热服务",
        "热饭",
        "热菜",
        "微波炉",
    ),
    "smoking_area": (
        "吸烟区",
        "抽烟区",
        "吸烟",
        "抽烟",
        "禁烟",
        "无烟",
    ),
    "ev_charging": (
        "充电桩",
        "充电车位",
        "电车充电",
        "新能源充电",
    ),
}
OBJECT_GROUP_LABELS: dict[str, str] = {
    "in_room_refreshment": "客房饮品和小吃",
    "parking": "停车服务",
    "breakfast": "早餐服务",
    "laundry": "洗衣服务",
    "swimming_pool": "泳池服务",
    "luggage": "行李寄存",
    "umbrella": "雨伞借用",
    "spa_wellness": "SPA水疗",
    "gym_fitness": "健身服务",
    "chess_room": "棋牌娱乐",
    "food_heating": "食品加热",
    "smoking_area": "吸烟政策",
    "ev_charging": "新能源充电",
}
OBJECT_QUERY_EXPANSION_TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "in_room_refreshment": {
        "price": (
            "房间里的水和小吃是否免费",
            "客房迷你吧饮品是否收费",
            "客房饮品和小吃是否收费",
        ),
        "general": ("客房饮品和小吃政策",),
    },
    "parking": {
        "price": ("停车场怎么收费", "停车是否免费"),
        "general": ("停车场规则",),
    },
    "breakfast": {
        "time": ("早餐几点开始", "早餐供应时间"),
        "location": ("早餐厅在几楼", "早餐在哪里"),
        "price": ("早餐是否免费",),
    },
    "laundry": {
        "price": ("洗衣服务是否收费",),
        "general": ("洗衣服务说明",),
    },
    "swimming_pool": {
        "time": ("泳池开放时间", "游泳池几点开放", "泳池营业时间"),
        "location": ("泳池在哪里", "游泳池在几楼"),
        "price": ("泳池是否免费", "游泳池是否收费"),
        "general": ("酒店是否有泳池", "游泳池使用规则"),
    },
    "spa_wellness": {
        "time": ("SPA营业时间", "SPA几点开放", "水疗中心开放时间"),
        "location": ("SPA在哪里", "SPA养生馆在几楼", "水疗中心在哪里"),
        "price": ("SPA是否收费", "SPA多少钱", "水疗是否收费"),
        "general": ("酒店有SPA吗", "酒店有水疗吗", "酒店有养生馆吗"),
    },
    "gym_fitness": {
        "time": ("健身房营业时间", "健身房几点开放"),
        "location": ("健身房在哪里", "健身房在几楼"),
        "price": ("健身房是否收费",),
        "general": ("酒店有健身房吗",),
    },
    "chess_room": {
        "time": ("棋牌室营业时间", "棋牌室几点开放"),
        "location": ("棋牌室在哪里", "棋牌室在几楼"),
        "price": ("棋牌室收费吗", "棋牌室怎么收费"),
        "general": ("酒店有棋牌室吗",),
    },
    "food_heating": {
        "general": ("酒店可以加热食物吗", "酒店有食品加热服务吗"),
        "location": ("食品加热在哪里处理",),
    },
    "smoking_area": {
        "general": ("酒店可以吸烟吗", "酒店有吸烟区吗", "酒店禁烟吗"),
        "location": ("吸烟区在哪里",),
    },
    "ev_charging": {
        "general": ("酒店有充电桩吗",),
        "location": ("充电桩在哪里",),
        "price": ("充电桩怎么收费", "电车充电是否收费"),
    },
}
CONTEXT_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "room": ("房间", "客房", "房内", "房里", "客房内", "房间内"),
    "restaurant": ("餐厅", "早餐厅", "自助餐厅"),
    "lobby": ("前台", "大堂", "礼宾"),
}
CONTEXT_GROUP_LABELS: dict[str, str] = {
    "room": "客房内",
    "restaurant": "餐厅",
    "lobby": "前台/大堂",
}
ATTRIBUTE_ALIAS_GROUPS: dict[str, tuple[str, ...]] = {
    "price": ("免费", "收费", "价格", "多少钱", "费用", "付费", "要钱", "押金", "收费标准"),
    "time": ("几点", "时间", "什么时候", "开始", "结束", "营业", "开放"),
    "location": ("在哪", "哪里", "哪儿", "几楼", "位置"),
    "contact": ("电话", "联系方式", "联系", "热线"),
}
PRICE_CHARGED_HINTS = ("收费", "收取", "付费", "押金", "每小时", "每位", "元", "人民币", "价格")

logger = logging.getLogger(__name__)


_qa_store: dict[str, list[QARecord]] = {
    "demo-hotel": [
        QARecord(
            id="qa-demo-001",
            hotel_code="demo-hotel",
            source_type="manual",
            question="wifi 密码是多少",
            similar_questions=["无线网密码是多少", "房间 wifi 怎么连"],
            standard_answer="您好，房间 Wi-Fi 名称为 Hotel-Guest，密码是 12345678。",
            qa_category=QACategory.CONSULTATION,
            answer_mode="fixed_script",
            action_type="broadcast",
            manual_transfer_round=None,
            transfer_target_name=None,
            transfer_target_number=None,
            work_order_type_id=None,
            validity_type="permanent",
            valid_from=None,
            valid_to=None,
            tags=["wifi", "网络"],
            status="published",
        )
    ]
}

_document_store: dict[str, list[DocumentRecord]] = {"demo-hotel": []}
_draft_store: dict[str, list[DraftRecord]] = {"demo-hotel": []}
_document_chunk_store: dict[str, list[DocumentChunkRecord]] = {"demo-hotel": []}
_document_chunk_vector_store: dict[str, dict[str, dict[str, float]]] = {"demo-hotel": {}}
_document_chunk_embedding_store: dict[str, dict[str, list[float]]] = {"demo-hotel": {}}
_document_chunk_fact_store: dict[str, dict[str, list[dict[str, str]]]] = {"demo-hotel": {}}
_document_chunk_topic_store: dict[str, dict[str, list[str]]] = {"demo-hotel": {}}
_document_chunk_auto_tag_store: dict[str, dict[str, list[str]]] = {"demo-hotel": {}}
_document_chunk_llm_tag_store: dict[str, dict[str, list[str]]] = {"demo-hotel": {}}
_document_chunk_manual_tag_store: dict[str, dict[str, list[str]]] = {"demo-hotel": {}}
_document_chunk_index_version_store: dict[str, dict[str, int]] = {"demo-hotel": {}}
_document_chunk_index_signature_store: dict[str, dict[str, str]] = {"demo-hotel": {}}
_document_content_override_store: dict[str, dict[str, str]] = {"demo-hotel": {}}

_STATE_STORE = get_state_store()
_KNOWLEDGE_STATE_NAMESPACE = "knowledge"
_KNOWLEDGE_STATE_LOCK = threading.RLock()
_QA_STORE_KEY = "qa_store"
_DOCUMENT_STORE_KEY = "document_store"
_DRAFT_STORE_KEY = "draft_store"
_DOCUMENT_CHUNK_STORE_KEY = "document_chunk_store"
_DOCUMENT_CHUNK_VECTOR_STORE_KEY = "document_chunk_vector_store"
_DOCUMENT_CHUNK_EMBEDDING_STORE_KEY = "document_chunk_embedding_store"
_DOCUMENT_CHUNK_FACT_STORE_KEY = "document_chunk_fact_store"
_DOCUMENT_CHUNK_TOPIC_STORE_KEY = "document_chunk_topic_store"
_DOCUMENT_CHUNK_AUTO_TAG_STORE_KEY = "document_chunk_auto_tag_store"
_DOCUMENT_CHUNK_LLM_TAG_STORE_KEY = "document_chunk_llm_tag_store"
_DOCUMENT_CHUNK_MANUAL_TAG_STORE_KEY = "document_chunk_manual_tag_store"
_DOCUMENT_CHUNK_INDEX_VERSION_STORE_KEY = "document_chunk_index_version_store"
_DOCUMENT_CHUNK_INDEX_SIGNATURE_STORE_KEY = "document_chunk_index_signature_store"
_DOCUMENT_CONTENT_OVERRIDE_STORE_KEY = "document_content_override_store"


def _infer_qa_category_from_legacy_item(item: dict[str, Any]) -> QACategory:
    transfer_target_name = str(item.get("transfer_target_name") or "").strip()
    transfer_target_number = str(item.get("transfer_target_number") or "").strip()
    work_order_type_id = str(item.get("work_order_type_id") or "").strip()
    if transfer_target_name or transfer_target_number or work_order_type_id:
        return QACategory.TRANSFER

    question = str(item.get("question") or "").strip()
    if question:
        normalized_question = re.sub(r"[\s，。！？；：、,.!?;:（）()\"'“”_\-—–]+", "", question).casefold()
        transfer_hints = (
            "转接",
            "转人工",
            "人工客服",
            "真人客服",
            "转宾客",
            "转客服",
            "前台接线",
        )
        if any(
            re.sub(r"[\s，。！？；：、,.!?;:（）()\"'“”_\-—–]+", "", hint).casefold() in normalized_question
            for hint in transfer_hints
        ):
            return QACategory.TRANSFER

    return QACategory.CONSULTATION


def _hydrate_knowledge_state() -> None:
    global _qa_store
    global _document_store
    global _draft_store
    global _document_chunk_store
    global _document_chunk_vector_store
    global _document_chunk_embedding_store
    global _document_chunk_fact_store
    global _document_chunk_topic_store
    global _document_chunk_auto_tag_store
    global _document_chunk_llm_tag_store
    global _document_chunk_manual_tag_store
    global _document_chunk_index_version_store
    global _document_chunk_index_signature_store
    global _document_content_override_store

    raw_qa_store = _STATE_STORE.load_json(_KNOWLEDGE_STATE_NAMESPACE, _QA_STORE_KEY, default=None)
    if isinstance(raw_qa_store, dict):
        loaded_qa_store: dict[str, list[QARecord]] = {}
        for hotel_code, items in raw_qa_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[QARecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    normalized_item = dict(item)
                    if not normalized_item.get("qa_category"):
                        normalized_item["qa_category"] = _infer_qa_category_from_legacy_item(normalized_item).value
                    parsed_items.append(QARecord(**normalized_item))
                except Exception:
                    continue
            loaded_qa_store[hotel_code] = parsed_items
        _qa_store = loaded_qa_store

    raw_document_store = _STATE_STORE.load_json(_KNOWLEDGE_STATE_NAMESPACE, _DOCUMENT_STORE_KEY, default=None)
    if isinstance(raw_document_store, dict):
        loaded_document_store: dict[str, list[DocumentRecord]] = {}
        for hotel_code, items in raw_document_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[DocumentRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(DocumentRecord(**item))
                except Exception:
                    continue
            loaded_document_store[hotel_code] = parsed_items
        _document_store = loaded_document_store

    raw_draft_store = _STATE_STORE.load_json(_KNOWLEDGE_STATE_NAMESPACE, _DRAFT_STORE_KEY, default=None)
    if isinstance(raw_draft_store, dict):
        loaded_draft_store: dict[str, list[DraftRecord]] = {}
        for hotel_code, items in raw_draft_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[DraftRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(DraftRecord(**item))
                except Exception:
                    continue
            loaded_draft_store[hotel_code] = parsed_items
        _draft_store = loaded_draft_store

    raw_chunk_store = _STATE_STORE.load_json(_KNOWLEDGE_STATE_NAMESPACE, _DOCUMENT_CHUNK_STORE_KEY, default=None)
    if isinstance(raw_chunk_store, dict):
        loaded_chunk_store: dict[str, list[DocumentChunkRecord]] = {}
        for hotel_code, items in raw_chunk_store.items():
            if not isinstance(hotel_code, str) or not isinstance(items, list):
                continue
            parsed_items: list[DocumentChunkRecord] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    parsed_items.append(DocumentChunkRecord(**item))
                except Exception:
                    continue
            loaded_chunk_store[hotel_code] = parsed_items
        _document_chunk_store = loaded_chunk_store

    raw_chunk_vector_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CHUNK_VECTOR_STORE_KEY,
        default=None,
    )
    if isinstance(raw_chunk_vector_store, dict):
        _document_chunk_vector_store = raw_chunk_vector_store

    raw_chunk_embedding_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CHUNK_EMBEDDING_STORE_KEY,
        default=None,
    )
    if isinstance(raw_chunk_embedding_store, dict):
        _document_chunk_embedding_store = raw_chunk_embedding_store

    raw_chunk_fact_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CHUNK_FACT_STORE_KEY,
        default=None,
    )
    if isinstance(raw_chunk_fact_store, dict):
        _document_chunk_fact_store = raw_chunk_fact_store

    raw_chunk_topic_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CHUNK_TOPIC_STORE_KEY,
        default=None,
    )
    if isinstance(raw_chunk_topic_store, dict):
        _document_chunk_topic_store = raw_chunk_topic_store

    raw_chunk_auto_tag_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CHUNK_AUTO_TAG_STORE_KEY,
        default=None,
    )
    if isinstance(raw_chunk_auto_tag_store, dict):
        _document_chunk_auto_tag_store = raw_chunk_auto_tag_store

    raw_chunk_llm_tag_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CHUNK_LLM_TAG_STORE_KEY,
        default=None,
    )
    if isinstance(raw_chunk_llm_tag_store, dict):
        _document_chunk_llm_tag_store = raw_chunk_llm_tag_store

    raw_chunk_manual_tag_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CHUNK_MANUAL_TAG_STORE_KEY,
        default=None,
    )
    if isinstance(raw_chunk_manual_tag_store, dict):
        _document_chunk_manual_tag_store = raw_chunk_manual_tag_store

    raw_chunk_index_version_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CHUNK_INDEX_VERSION_STORE_KEY,
        default=None,
    )
    if isinstance(raw_chunk_index_version_store, dict):
        _document_chunk_index_version_store = raw_chunk_index_version_store

    raw_chunk_index_signature_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CHUNK_INDEX_SIGNATURE_STORE_KEY,
        default=None,
    )
    if isinstance(raw_chunk_index_signature_store, dict):
        _document_chunk_index_signature_store = raw_chunk_index_signature_store

    raw_document_content_override_store = _STATE_STORE.load_json(
        _KNOWLEDGE_STATE_NAMESPACE,
        _DOCUMENT_CONTENT_OVERRIDE_STORE_KEY,
        default=None,
    )
    if isinstance(raw_document_content_override_store, dict):
        _document_content_override_store = raw_document_content_override_store


def _persist_knowledge_state() -> None:
    with _KNOWLEDGE_STATE_LOCK:
        _STATE_STORE.save_json(_KNOWLEDGE_STATE_NAMESPACE, _QA_STORE_KEY, model_dump_jsonable(_qa_store))
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_STORE_KEY,
            model_dump_jsonable(_document_store),
        )
        _STATE_STORE.save_json(_KNOWLEDGE_STATE_NAMESPACE, _DRAFT_STORE_KEY, model_dump_jsonable(_draft_store))
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_STORE_KEY,
            model_dump_jsonable(_document_chunk_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_VECTOR_STORE_KEY,
            model_dump_jsonable(_document_chunk_vector_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_EMBEDDING_STORE_KEY,
            model_dump_jsonable(_document_chunk_embedding_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_FACT_STORE_KEY,
            model_dump_jsonable(_document_chunk_fact_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_TOPIC_STORE_KEY,
            model_dump_jsonable(_document_chunk_topic_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_AUTO_TAG_STORE_KEY,
            model_dump_jsonable(_document_chunk_auto_tag_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_LLM_TAG_STORE_KEY,
            model_dump_jsonable(_document_chunk_llm_tag_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_MANUAL_TAG_STORE_KEY,
            model_dump_jsonable(_document_chunk_manual_tag_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_INDEX_VERSION_STORE_KEY,
            model_dump_jsonable(_document_chunk_index_version_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CHUNK_INDEX_SIGNATURE_STORE_KEY,
            model_dump_jsonable(_document_chunk_index_signature_store),
        )
        _STATE_STORE.save_json(
            _KNOWLEDGE_STATE_NAMESPACE,
            _DOCUMENT_CONTENT_OVERRIDE_STORE_KEY,
            model_dump_jsonable(_document_content_override_store),
        )


_hydrate_knowledge_state()


def _normalize_header(value: str) -> str:
    normalized = value.strip().casefold()
    for token in (" ", "\n", "\t", "（", "）", "(", ")", "：", ":", "_", "-", "“", "”", "\""):
        normalized = normalized.replace(token, "")
    return normalized


def _normalize_text(value: str) -> str:
    return re.sub(r"[\s，。！？；：、,.!?;:（）()\"'“”_\-—–]+", "", value).casefold()


def _normalized_aliases(values: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(normalized for normalized in (_normalize_text(item) for item in values) if normalized)


CHUNK_TAG_TEXT_STOPWORDS_NORMALIZED: set[str] = {
    _normalize_text(item) for item in CHUNK_TAG_TEXT_STOPWORDS if item.strip()
}


def _sanitize_chunk_tags(tags: list[str] | tuple[str, ...] | None) -> list[str]:
    if not tags:
        return []

    normalized_items: list[str] = []
    seen: set[str] = set()
    for raw in tags:
        text = str(raw).strip()
        if not text:
            continue
        if len(text) > MAX_CHUNK_TAG_LENGTH:
            text = text[:MAX_CHUNK_TAG_LENGTH]
        normalized_key = _normalize_text(text)
        if not normalized_key or normalized_key in seen:
            continue
        seen.add(normalized_key)
        normalized_items.append(text)
        if len(normalized_items) >= MAX_CHUNK_TAG_COUNT:
            break
    return normalized_items


def _clean_candidate_chunk_tag(value: str) -> str | None:
    text = str(value).strip()
    if not text:
        return None

    text = text.strip("，。！？；:：,.!?（）()[]【】\"'` ")
    if not text:
        return None

    for prefix in CHUNK_TAG_NOISE_PREFIXES:
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
            break

    text = re.sub(r"^(?:关于|有关|是否|有无|有没有)", "", text).strip()
    text = re.sub(r"[吗呢呀啊吧]$", "", text).strip()
    text = text.strip("，。！？；:：,.!?（）()[]【】\"'` ")
    if not text:
        return None

    normalized_text = _normalize_text(text)
    if not normalized_text:
        return None
    if normalized_text in CHUNK_TAG_TEXT_STOPWORDS_NORMALIZED:
        return None
    if len(text) > MAX_CHUNK_TAG_LENGTH:
        text = text[:MAX_CHUNK_TAG_LENGTH]

    return text


def _extract_chunk_keyword_tags(content: str) -> list[str]:
    if not content.strip():
        return []

    keyword_tags: list[str] = []

    def append_tag(value: str) -> None:
        nonlocal keyword_tags
        cleaned = _clean_candidate_chunk_tag(value)
        if not cleaned:
            return
        keyword_tags = _sanitize_chunk_tags([*keyword_tags, cleaned])

    for token in re.findall(r"[A-Za-z][A-Za-z0-9_\-]{1,20}", content):
        normalized_token = token.strip()
        if not normalized_token:
            continue
        upper_token = normalized_token.upper()
        if upper_token in {"SPA", "WIFI", "WI-FI", "WLAN"}:
            append_tag(upper_token)

    facility_suffix_pattern = "|".join(re.escape(suffix) for suffix in CHUNK_TAG_FACILITY_SUFFIXES)
    for sentence in _split_sentences_for_fact(content):
        for phrase in re.split(r"[，,、|｜/\\\t ]+", sentence):
            normalized_phrase = phrase.strip()
            if not normalized_phrase:
                continue
            for matched in re.findall(
                rf"[\u4e00-\u9fffA-Za-z0-9]{{2,18}}?(?:{facility_suffix_pattern})",
                normalized_phrase,
            ):
                append_tag(matched)

    return _sanitize_chunk_tags(keyword_tags)


def _build_chunk_auto_tags(
    *,
    content: str,
    chunk_facts: list[dict[str, str]],
    chunk_topics: set[str],
    object_group_labels: dict[str, str],
) -> list[str]:
    auto_tags: list[str] = []

    def append_tag(value: str) -> None:
        nonlocal auto_tags
        auto_tags = _sanitize_chunk_tags([*auto_tags, value])

    for group in sorted(chunk_topics):
        append_tag(group)
        label = object_group_labels.get(group)
        if label:
            append_tag(label)

    attribute_map = {
        "price": "价格",
        "time": "时间",
        "location": "位置",
        "contact": "联系方式",
        "general": "通用",
    }
    for fact in chunk_facts:
        attribute_group = str(fact.get("attribute_group") or "").strip()
        if attribute_group in attribute_map:
            append_tag(attribute_map[attribute_group])

    normalized_content = _normalize_text(content)
    if "spa" in normalized_content:
        append_tag("spa")
        append_tag("SPA")
    if "水疗" in content:
        append_tag("水疗")
    if "wifi" in normalized_content or "wi fi" in normalized_content:
        append_tag("Wi-Fi")
        append_tag("WIFI")

    for keyword_tag in _extract_chunk_keyword_tags(content):
        append_tag(keyword_tag)

    return _sanitize_chunk_tags(auto_tags)


def _effective_chunk_tags(
    hotel_code: str,
    chunk_id: str,
) -> list[str]:
    auto_tags = _sanitize_chunk_tags(_document_chunk_auto_tag_store.setdefault(hotel_code, {}).get(chunk_id, []))
    llm_tags = _sanitize_chunk_tags(_document_chunk_llm_tag_store.setdefault(hotel_code, {}).get(chunk_id, []))
    manual_tags = _sanitize_chunk_tags(_document_chunk_manual_tag_store.setdefault(hotel_code, {}).get(chunk_id, []))
    # Keep manual intent explicit: when effective tag count reaches limit, preserve manual tags first.
    return _sanitize_chunk_tags([*manual_tags, *llm_tags, *auto_tags])


def _chunk_tag_match_score(query: str, tags: list[str]) -> float:
    if not tags:
        return 0.0
    return max((_score_text_match(query, tag) for tag in tags), default=0.0)


OBJECT_ALIAS_GROUPS_NORMALIZED: dict[str, tuple[str, ...]] = {
    group: _normalized_aliases(values) for group, values in OBJECT_ALIAS_GROUPS.items()
}
CONTEXT_ALIAS_GROUPS_NORMALIZED: dict[str, tuple[str, ...]] = {
    group: _normalized_aliases(values) for group, values in CONTEXT_ALIAS_GROUPS.items()
}
ATTRIBUTE_ALIAS_GROUPS_NORMALIZED: dict[str, tuple[str, ...]] = {
    group: _normalized_aliases(values) for group, values in ATTRIBUTE_ALIAS_GROUPS.items()
}


def _retrieval_strategy_for_hotel(hotel_code: str):
    return get_retrieval_strategy_config(hotel_code)


def _object_alias_groups_normalized_for_hotel(hotel_code: str) -> dict[str, tuple[str, ...]]:
    config = _retrieval_strategy_for_hotel(hotel_code)

    normalized: dict[str, tuple[str, ...]] = {}
    for group, aliases in config.object_alias_groups.items():
        group_key = group.strip()
        if not group_key:
            continue
        normalized_aliases = tuple(
            item
            for item in (_normalize_text(alias) for alias in aliases)
            if item
        )
        if normalized_aliases:
            normalized[group_key] = normalized_aliases

    if not normalized:
        return OBJECT_ALIAS_GROUPS_NORMALIZED

    merged = dict(OBJECT_ALIAS_GROUPS_NORMALIZED)
    merged.update(normalized)
    return merged


def _object_group_labels_for_hotel(hotel_code: str) -> dict[str, str]:
    config = _retrieval_strategy_for_hotel(hotel_code)

    normalized: dict[str, str] = {}
    for group, label in config.object_group_labels.items():
        group_key = group.strip()
        label_value = label.strip()
        if not group_key or not label_value:
            continue
        normalized[group_key] = label_value

    if not normalized:
        return OBJECT_GROUP_LABELS

    merged = dict(OBJECT_GROUP_LABELS)
    merged.update(normalized)
    return merged


def _object_query_expansion_templates_for_hotel(hotel_code: str) -> dict[str, dict[str, tuple[str, ...]]]:
    config = _retrieval_strategy_for_hotel(hotel_code)

    normalized: dict[str, dict[str, tuple[str, ...]]] = {}
    for group, templates in config.object_query_expansion_templates.items():
        group_key = group.strip()
        if not group_key:
            continue
        normalized_templates: dict[str, tuple[str, ...]] = {}
        for template_key, values in templates.items():
            key = template_key.strip()
            if not key:
                continue
            normalized_values = tuple(item for item in (value.strip() for value in values) if item)
            if normalized_values:
                normalized_templates[key] = normalized_values
        if normalized_templates:
            normalized[group_key] = normalized_templates

    if not normalized:
        return OBJECT_QUERY_EXPANSION_TEMPLATES

    merged: dict[str, dict[str, tuple[str, ...]]] = {
        group: dict(templates) for group, templates in OBJECT_QUERY_EXPANSION_TEMPLATES.items()
    }
    for group, templates in normalized.items():
        merged_group = merged.setdefault(group, {})
        merged_group.update(templates)
    return merged


def _detect_groups(normalized_text: str, alias_groups: dict[str, tuple[str, ...]]) -> set[str]:
    if not normalized_text:
        return set()

    detected: set[str] = set()
    for group, aliases in alias_groups.items():
        if any(alias in normalized_text for alias in aliases):
            detected.add(group)
    return detected


def _detect_primary_attribute_group(normalized_text: str) -> str | None:
    for group in ("price", "time", "location", "contact"):
        aliases = ATTRIBUTE_ALIAS_GROUPS_NORMALIZED[group]
        if any(alias in normalized_text for alias in aliases):
            return group
    return None


def _split_sentences_for_fact(text: str) -> list[str]:
    if not text.strip():
        return []
    return [item.strip() for item in re.split(r"[。！？!?；;\n]+", text) if item.strip()]


def _infer_attribute_value(normalized_sentence: str, attribute_group: str | None) -> str:
    if attribute_group == "price":
        has_free = "免费" in normalized_sentence
        has_charge = any(token in normalized_sentence for token in PRICE_CHARGED_HINTS)
        if has_free and not has_charge:
            return "free"
        if has_free and has_charge:
            return "rule"
        if has_charge:
            return "charged"
    if attribute_group == "time":
        if re.search(r"\d{1,2}", normalized_sentence):
            return "time_specified"
        return "time_mentioned"
    if attribute_group == "location":
        return "location_mentioned"
    if attribute_group == "contact":
        return "contact_mentioned"
    return "unknown"


def _extract_chunk_facts(
    content: str,
    *,
    object_alias_groups_normalized: dict[str, tuple[str, ...]] | None = None,
) -> list[dict[str, str]]:
    facts: list[dict[str, str]] = []
    seen: set[tuple[str, str, str, str, str]] = set()
    alias_groups = object_alias_groups_normalized or OBJECT_ALIAS_GROUPS_NORMALIZED

    for sentence in _split_sentences_for_fact(content):
        normalized_sentence = _normalize_text(sentence)
        if not normalized_sentence:
            continue

        object_groups = _detect_groups(normalized_sentence, alias_groups)
        if not object_groups:
            continue

        context_groups = _detect_groups(normalized_sentence, CONTEXT_ALIAS_GROUPS_NORMALIZED)
        attribute_group = _detect_primary_attribute_group(normalized_sentence) or "general"
        value = _infer_attribute_value(normalized_sentence, attribute_group if attribute_group != "general" else None)
        context_text = "|".join(sorted(context_groups))

        for object_group in sorted(object_groups):
            key = (object_group, attribute_group, value, context_text, normalized_sentence[:180])
            if key in seen:
                continue
            seen.add(key)
            facts.append(
                {
                    "object_group": object_group,
                    "attribute_group": attribute_group,
                    "value": value,
                    "context_groups": context_text,
                    "sentence": sentence,
                }
            )

    return facts


def _build_structured_fact_index_text(
    content: str,
    facts: list[dict[str, str]],
    *,
    object_group_labels: dict[str, str] | None = None,
) -> str:
    segments: list[str] = [content.strip()]
    group_labels = object_group_labels or OBJECT_GROUP_LABELS

    for fact in facts:
        object_group = fact.get("object_group")
        if not object_group:
            continue

        object_label = group_labels.get(object_group, object_group)
        attribute_group = fact.get("attribute_group", "general")
        value = fact.get("value", "unknown")
        context_groups = [item for item in fact.get("context_groups", "").split("|") if item]
        context_labels = [CONTEXT_GROUP_LABELS.get(item, item) for item in context_groups]

        if attribute_group == "price":
            if value == "free":
                segments.append(f"{object_label} 免费")
            elif value in {"charged", "rule"}:
                segments.append(f"{object_label} 收费")
            segments.append(f"{object_label} 价格政策")
        elif attribute_group == "time":
            segments.append(f"{object_label} 时间")
        elif attribute_group == "location":
            segments.append(f"{object_label} 位置")
        elif attribute_group == "contact":
            segments.append(f"{object_label} 联系方式")
        else:
            segments.append(f"{object_label} 说明")

        if context_labels:
            segments.append(f"{' '.join(context_labels)} {object_label}")

    deduped: list[str] = []
    seen: set[str] = set()
    for segment in segments:
        normalized = _normalize_text(segment)
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(segment.strip())

    return "；".join(deduped)


def _build_query_expansion_candidates(
    query: str,
    *,
    max_candidates: int = 10,
    object_alias_groups_normalized: dict[str, tuple[str, ...]] | None = None,
    object_query_expansion_templates: dict[str, dict[str, tuple[str, ...]]] | None = None,
    object_group_labels: dict[str, str] | None = None,
) -> list[str]:
    normalized_query = _normalize_text(query)
    if not normalized_query:
        return []

    alias_groups = object_alias_groups_normalized or OBJECT_ALIAS_GROUPS_NORMALIZED
    query_expansion_templates = object_query_expansion_templates or OBJECT_QUERY_EXPANSION_TEMPLATES
    group_labels = object_group_labels or OBJECT_GROUP_LABELS

    object_groups = _detect_groups(normalized_query, alias_groups)
    context_groups = _detect_groups(normalized_query, CONTEXT_ALIAS_GROUPS_NORMALIZED)
    attribute_group = _detect_primary_attribute_group(normalized_query)

    candidates: list[str] = [query.strip()]

    for object_group in sorted(object_groups):
        templates = query_expansion_templates.get(object_group, {})
        if attribute_group and attribute_group in templates:
            candidates.extend(templates[attribute_group])
        candidates.extend(templates.get("general", ()))

        object_label = group_labels.get(object_group)
        if object_label and attribute_group == "price":
            candidates.append(f"{object_label} 免费吗")
            candidates.append(f"{object_label} 收费吗")
        elif object_label and attribute_group == "location":
            candidates.append(f"{object_label} 在哪里")
        elif object_label and attribute_group == "time":
            candidates.append(f"{object_label} 开放时间")

    if "in_room_refreshment" in object_groups and "room" not in context_groups:
        candidates.append("房间里的水和小吃是否免费")
        candidates.append("客房内饮品和小吃是否收费")

    deduped: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        normalized = _normalize_text(candidate)
        if not normalized or normalized in seen:
            continue
        deduped.append(candidate.strip())
        seen.add(normalized)
        if len(deduped) >= max_candidates:
            break

    return deduped


def _build_query_signals(
    query: str,
    *,
    object_alias_groups_normalized: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    normalized_query = _normalize_text(query)
    alias_groups = object_alias_groups_normalized or OBJECT_ALIAS_GROUPS_NORMALIZED
    return {
        "normalized_query": normalized_query,
        "object_groups": _detect_groups(normalized_query, alias_groups),
        "context_groups": _detect_groups(normalized_query, CONTEXT_ALIAS_GROUPS_NORMALIZED),
        "attribute_group": _detect_primary_attribute_group(normalized_query),
    }


def _topic_aware_rerank_score(
    *,
    query_signals: dict[str, Any],
    chunk_content: str,
    base_score: float,
    chunk_facts: list[dict[str, str]],
    chunk_topics: set[str],
) -> float:
    score = base_score
    query_objects: set[str] = query_signals["object_groups"]
    query_contexts: set[str] = query_signals["context_groups"]
    query_attribute: str | None = query_signals["attribute_group"]
    normalized_query: str = query_signals["normalized_query"]

    if query_objects:
        overlap = query_objects & chunk_topics
        if overlap:
            score += 0.2 + min(0.06, 0.03 * len(overlap))
        elif chunk_topics:
            score -= 0.18

    chunk_contexts: set[str] = set()
    for fact in chunk_facts:
        chunk_contexts.update(item for item in fact.get("context_groups", "").split("|") if item)

    if query_contexts and chunk_contexts:
        if query_contexts & chunk_contexts:
            score += 0.06
        else:
            score -= 0.03

    if query_attribute == "price":
        has_price_fact = False
        has_query_object_price_fact = False
        for fact in chunk_facts:
            if fact.get("attribute_group") != "price":
                continue
            has_price_fact = True
            if fact.get("object_group") in query_objects:
                has_query_object_price_fact = True
                if fact.get("value") == "free":
                    score += 0.12
                elif fact.get("value") in {"charged", "rule"}:
                    score += 0.09
                else:
                    score += 0.05

        if query_objects and has_price_fact and not has_query_object_price_fact:
            score -= 0.08

    normalized_chunk = _normalize_text(chunk_content)
    if query_objects and query_attribute == "price":
        if "免费" in normalized_chunk and not (query_objects & chunk_topics):
            score -= 0.08
        if any(token in normalized_query for token in ("收费", "价格", "多少钱")) and "免费" in normalized_chunk:
            score += 0.02

    return max(0.0, min(1.0, score))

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


QA_IMPORT_HEADER_ALIASES: dict[str, set[str]] = {
    "question": {"问题", "问题示例", "question"},
    "standard_answer": {"回复答案", "回复答案示例", "标准答案", "answer", "standardanswer"},
    "qa_category": {"问答类别", "类别", "qacategory", "qa_category"},
    "similar_questions": {"相似问法", "相似问题", "similarquestions"},
    "answer_mode": {"回复方式", "answermode"},
    "manual_transfer_round": {"n次转人工", "第n次转人工", "manualtransferround"},
    "action_type": {"动作类型", "actiontype"},
    "transfer_target_name": {"号码名称", "转人工号码名称", "transfertargetname"},
    "transfer_target_number": {"号码", "转人工号码", "transfertargetnumber"},
    "work_order_type_id": {"工单类型id", "工单类型", "workordertypeid"},
    "validity_type": {"答案有效期", "答案有效期0永久生效1固定时效2循环时效", "validitytype"},
    "valid_from": {"答案有效期开始时间", "有效期开始时间", "validfrom"},
    "valid_to": {"答案有效期结束时间", "有效期结束时间", "validto"},
    "tags": {"标签", "tags"},
}

QA_IMPORT_REQUIRED_FIELDS = {"question", "standard_answer"}

QA_IMPORT_FIELD_LABELS: dict[str, str] = {
    "question": "问题",
    "standard_answer": "回复答案",
    "qa_category": "问答类别",
    "similar_questions": "相似问法",
    "answer_mode": "回复方式",
    "manual_transfer_round": "n次转人工",
    "action_type": "动作类型",
    "transfer_target_name": "号码名称",
    "transfer_target_number": "号码",
    "work_order_type_id": "工单类型id",
    "validity_type": "答案有效期",
    "valid_from": "答案有效期开始时间",
    "valid_to": "答案有效期结束时间",
    "tags": "标签",
}

QA_CATEGORY_MAPPING: dict[str, QACategory] = {
    "1": QACategory.CONSULTATION,
    "咨询": QACategory.CONSULTATION,
    "咨询类": QACategory.CONSULTATION,
    "consultation": QACategory.CONSULTATION,
    "2": QACategory.TRANSFER,
    "转接": QACategory.TRANSFER,
    "转接类": QACategory.TRANSFER,
    "transfer": QACategory.TRANSFER,
}

ANSWER_MODE_MAPPING: dict[str, AnswerMode] = {
    "0": AnswerMode.REWRITE_BY_LLM,
    "大模型": AnswerMode.REWRITE_BY_LLM,
    "大模型回复": AnswerMode.REWRITE_BY_LLM,
    "改写": AnswerMode.REWRITE_BY_LLM,
    "rewritebyllm": AnswerMode.REWRITE_BY_LLM,
    "rewrite_by_llm": AnswerMode.REWRITE_BY_LLM,
    "1": AnswerMode.FIXED_SCRIPT,
    "固定话术": AnswerMode.FIXED_SCRIPT,
    "固定播报": AnswerMode.FIXED_SCRIPT,
    "fixedscript": AnswerMode.FIXED_SCRIPT,
    "fixed_script": AnswerMode.FIXED_SCRIPT,
}

ACTION_TYPE_MAPPING: dict[str, ActionType] = {
    "1": ActionType.BROADCAST,
    "播报": ActionType.BROADCAST,
    "broadcast": ActionType.BROADCAST,
    "2": ActionType.BROADCAST_AND_MANUAL,
    "播报转人工": ActionType.BROADCAST_AND_MANUAL,
    "broadcastandmanual": ActionType.BROADCAST_AND_MANUAL,
    "broadcast_and_manual": ActionType.BROADCAST_AND_MANUAL,
    "3": ActionType.BROADCAST_AND_END,
    "播报挂断": ActionType.BROADCAST_AND_END,
    "broadcastandend": ActionType.BROADCAST_AND_END,
    "broadcast_and_end": ActionType.BROADCAST_AND_END,
}

VALIDITY_TYPE_MAPPING: dict[str, ValidityType] = {
    "0": ValidityType.PERMANENT,
    "永久生效": ValidityType.PERMANENT,
    "永久": ValidityType.PERMANENT,
    "permanent": ValidityType.PERMANENT,
    "1": ValidityType.FIXED_TIME,
    "固定时效": ValidityType.FIXED_TIME,
    "固定时间": ValidityType.FIXED_TIME,
    "fixedtime": ValidityType.FIXED_TIME,
    "fixed_time": ValidityType.FIXED_TIME,
    "2": ValidityType.CYCLE_TIME,
    "循环时效": ValidityType.CYCLE_TIME,
    "循环时间": ValidityType.CYCLE_TIME,
    "cycletime": ValidityType.CYCLE_TIME,
    "cycle_time": ValidityType.CYCLE_TIME,
}


def _ensure_document_storage() -> Path:
    DOCUMENT_STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    return DOCUMENT_STORAGE_DIR


def _document_type_from_name(document_name: str) -> str:
    suffix = Path(document_name).suffix.lower().lstrip(".")
    return suffix or "unknown"


def _decode_text_bytes(content: bytes) -> str:
    for encoding in TEXT_DECODE_ENCODINGS:
        try:
            decoded = content.decode(encoding)
            if decoded.strip():
                return decoded
        except UnicodeDecodeError:
            continue

    return content.decode("utf-8", errors="ignore")


def _is_public_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
    )


def _validate_import_url(raw_url: str) -> str:
    normalized_url = raw_url.strip()
    if not normalized_url:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="网页地址不能为空。")

    parsed = urlparse(normalized_url)
    if parsed.scheme not in {"http", "https"}:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="仅支持 http/https 网页地址。")

    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="网页地址缺少域名。")
    if host == "localhost":
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="不允许导入本地地址。")

    try:
        direct_ip = ipaddress.ip_address(host)
    except ValueError:
        direct_ip = None

    if direct_ip is not None and not _is_public_ip(direct_ip):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="不允许导入内网地址。")

    if direct_ip is None:
        try:
            resolved = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
        except OSError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="域名解析失败，请检查地址。") from exc

        for item in resolved:
            address = item[4][0]
            try:
                ip_value = ipaddress.ip_address(address)
            except ValueError:
                continue
            if not _is_public_ip(ip_value):
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="不允许导入内网地址。")

    return normalized_url


def _normalize_html_to_text(html_text: str) -> str:
    if not html_text.strip():
        return ""

    text = html_text
    text = re.sub(r"(?is)<!--.*?-->", " ", text)
    text = re.sub(r"(?is)<(script|style|noscript|svg).*?>.*?</\1>", " ", text)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</(p|div|li|h1|h2|h3|h4|h5|h6|tr|table|section|article|ul|ol|a)>", "\n", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = html_module.unescape(text)

    lines: list[str] = []
    for line in text.splitlines():
        normalized_line = re.sub(r"[ \t\r\f\v]+", " ", line).strip()
        if not normalized_line:
            continue
        lines.append(normalized_line)

    normalized_text = "\n".join(lines).strip()
    if len(normalized_text) > MAX_DOCUMENT_TEXT_CHARS:
        return normalized_text[:MAX_DOCUMENT_TEXT_CHARS]
    return normalized_text


def _is_supported_web_content_type(content_type: str) -> bool:
    if not content_type:
        return True
    normalized = content_type.strip().lower()
    return "html" in normalized or "text" in normalized or "json" in normalized


def _normalize_web_line_key(value: str) -> str:
    return re.sub(r"\s+", "", value).casefold()


def _is_noise_web_line(value: str) -> bool:
    normalized = value.strip()
    if not normalized:
        return True

    if len(normalized) <= 1 and not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", normalized):
        return True

    for pattern in WEB_IMPORT_NOISE_LINE_PATTERNS:
        if re.match(pattern, normalized, flags=re.IGNORECASE):
            return True

    return False


def _rule_clean_document_text(content: str) -> str:
    lines: list[str] = []
    seen: set[str] = set()
    in_review_section = False
    started_content = False

    content_start_markers = (
        "酒店设施",
        "酒店简介",
        "设施服务",
        "酒店政策",
        "入离时间",
        "交通服务",
        "前台服务",
        "餐饮服务",
        "亲子设施",
        "安全与安保",
        "选择房间",
        "显示地图",
    )
    review_start_markers = (
        "真实住客点评",
        "热门提及",
        "显示所有",
        "条点评",
        "条评论",
    )
    review_end_markers = (
        "设施服务",
        "酒店政策",
        "入离时间",
        "交通服务",
        "前台服务",
        "餐饮服务",
        "亲子设施",
        "安全与安保",
        "开业：",
        "装修：",
        "客房数：",
        "电话：",
    )
    stop_markers = (
        "热门城市",
        "品牌推荐",
        "旅游资讯",
        "加盟合作",
        "关于携程",
        "Copyright",
        "ICP证",
        "沪ICP备",
        "违法和不良信息举报电话",
        "网信算备",
        "携程网为您推荐",
    )
    hard_drop_patterns = (
        r"^\d{4}年\d{1,2}月\d{1,2}日$",
        r"^[\d,]+\s*条点评$",
        r"^[\d,]+\s*条评论$",
        r"^[A-Za-z0-9_*\-]{2,}$",
    )

    for raw_line in content.splitlines():
        normalized_line = re.sub(r"\s+", " ", raw_line).strip()
        if not normalized_line:
            continue

        if any(marker in normalized_line for marker in stop_markers):
            break

        if not started_content:
            if any(marker in normalized_line for marker in content_start_markers):
                started_content = True
            elif re.search(r"酒店.*(地址|电话|政策|设施)", normalized_line):
                started_content = True
            else:
                continue

        if any(marker in normalized_line for marker in review_start_markers):
            in_review_section = True
            continue

        if in_review_section:
            if any(marker in normalized_line for marker in review_end_markers):
                in_review_section = False
            else:
                continue

        if _is_noise_web_line(normalized_line):
            continue
        if any(re.match(pattern, normalized_line, flags=re.IGNORECASE) for pattern in hard_drop_patterns):
            continue
        if re.search(r"[*‍]{3,}", normalized_line):
            continue
        if normalized_line in {"酒店", "机票", "旅游", "搜索", "携程"}:
            continue

        line_key = _normalize_web_line_key(normalized_line)
        if not line_key or line_key in seen:
            continue

        seen.add(line_key)
        lines.append(normalized_line)

    return "\n".join(lines).strip()


def _is_clean_result_effective(source: str, cleaned: str) -> bool:
    source_lines = [line.strip() for line in source.splitlines() if line.strip()]
    cleaned_lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    if not source_lines or not cleaned_lines:
        return False

    if cleaned.strip() == source.strip():
        return False

    reduction_ratio = 1.0 - (len(cleaned_lines) / max(1, len(source_lines)))
    if reduction_ratio >= 0.12:
        return True

    noisy_line_hits = 0
    for line in cleaned_lines:
        if _is_noise_web_line(line):
            noisy_line_hits += 1
        if any(token in line for token in ("热门城市", "品牌推荐", "Copyright", "真实住客点评", "条点评")):
            noisy_line_hits += 1

    return noisy_line_hits <= 3


def _normalize_structured_text_line(value: str) -> str:
    text = html_module.unescape(value)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _is_useful_structured_line(value: str) -> bool:
    normalized = value.strip()
    if not normalized:
        return False

    if _is_noise_web_line(normalized):
        return False

    normalized_lower = normalized.lower()
    if normalized_lower.startswith(("http://", "https://", "//")):
        return False

    if re.fullmatch(r"[A-Za-z0-9_./:-]{1,40}", normalized):
        return False

    if not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", normalized):
        return False

    return True


def _append_structured_line(line: str, lines: list[str], seen: set[str]) -> None:
    normalized_line = _normalize_structured_text_line(line)
    if not _is_useful_structured_line(normalized_line):
        return

    line_key = _normalize_web_line_key(normalized_line)
    if not line_key or line_key in seen:
        return

    seen.add(line_key)
    lines.append(normalized_line)


def _collect_structured_json_lines(
    payload: Any,
    *,
    lines: list[str],
    seen: set[str],
    max_lines: int,
    parent_key: str | None = None,
) -> None:
    if len(lines) >= max_lines:
        return

    if isinstance(payload, dict):
        for key, value in payload.items():
            key_text = _normalize_structured_text_line(str(key))
            key_normalized = re.sub(r"[\s_]+", "", key_text).casefold()
            if key_normalized in WEB_STRUCTURED_SKIP_KEYS:
                continue

            _collect_structured_json_lines(
                value,
                lines=lines,
                seen=seen,
                max_lines=max_lines,
                parent_key=key_text or parent_key,
            )
            if len(lines) >= max_lines:
                return
        return

    if isinstance(payload, list):
        for item in payload:
            _collect_structured_json_lines(
                item,
                lines=lines,
                seen=seen,
                max_lines=max_lines,
                parent_key=parent_key,
            )
            if len(lines) >= max_lines:
                return
        return

    if isinstance(payload, str):
        text = _normalize_structured_text_line(payload)
        if not _is_useful_structured_line(text):
            return

        if parent_key and re.search(r"[\u4e00-\u9fff]", parent_key):
            text = f"{parent_key}：{text}"
        _append_structured_line(text, lines, seen)
        return

    if isinstance(payload, (int, float)) and parent_key and re.search(r"[\u4e00-\u9fff]", parent_key):
        _append_structured_line(f"{parent_key}：{payload}", lines, seen)


def _extract_json_payload_from_index(value: str, start_index: int) -> str | None:
    cursor = start_index
    while cursor < len(value) and value[cursor] in " \t\r\n=:;":
        cursor += 1

    if cursor >= len(value) or value[cursor] not in "{[":
        return None

    stack: list[str] = []
    in_string = False
    is_escaped = False

    for index in range(cursor, len(value)):
        char = value[index]
        if in_string:
            if is_escaped:
                is_escaped = False
                continue
            if char == "\\":
                is_escaped = True
                continue
            if char == "\"":
                in_string = False
            continue

        if char == "\"":
            in_string = True
            continue
        if char == "{":
            stack.append("}")
            continue
        if char == "[":
            stack.append("]")
            continue
        if char in "}]":
            if not stack or stack[-1] != char:
                return None
            stack.pop()
            if not stack:
                return value[cursor : index + 1]

    return None


def _extract_json_payloads_by_marker(value: str, marker: str) -> list[str]:
    payloads: list[str] = []
    cursor = 0

    while cursor < len(value):
        marker_index = value.find(marker, cursor)
        if marker_index < 0:
            break

        payload = _extract_json_payload_from_index(value, marker_index + len(marker))
        if payload and len(payload) <= MAX_WEB_STRUCTURED_JSON_CHARS:
            payloads.append(payload)
            cursor = marker_index + len(marker)
        else:
            cursor = marker_index + len(marker)

    return payloads


def _extract_json_ld_payloads(html_text: str) -> list[str]:
    payloads: list[str] = []
    pattern = re.compile(
        r"(?is)<script[^>]*type\s*=\s*[\"']application/ld\+json[\"'][^>]*>(?P<body>.*?)</script>"
    )
    for match in pattern.finditer(html_text):
        payload = (match.group("body") or "").strip()
        if not payload:
            continue
        if len(payload) > MAX_WEB_STRUCTURED_JSON_CHARS:
            continue
        payloads.append(payload)
    return payloads


def _extract_meta_description(html_text: str) -> str | None:
    patterns = (
        r"(?is)<meta[^>]+(?:name|property)\s*=\s*[\"'](?:description|og:description)[\"'][^>]*content\s*=\s*[\"'](.*?)[\"'][^>]*>",
        r"(?is)<meta[^>]+content\s*=\s*[\"'](.*?)[\"'][^>]+(?:name|property)\s*=\s*[\"'](?:description|og:description)[\"'][^>]*>",
    )
    for pattern in patterns:
        match = re.search(pattern, html_text)
        if not match:
            continue
        value = _normalize_structured_text_line(match.group(1))
        if _is_useful_structured_line(value):
            return value
    return None


def _extract_structured_lines_from_json_payload(payload_text: str) -> list[str]:
    try:
        payload = json.loads(payload_text)
    except Exception:  # noqa: BLE001
        return []

    lines: list[str] = []
    seen: set[str] = set()
    _collect_structured_json_lines(
        payload,
        lines=lines,
        seen=seen,
        max_lines=MAX_WEB_STRUCTURED_LINES,
    )
    return lines


def _extract_ctrip_structured_lines(html_text: str) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()

    for marker in CTRIP_STRUCTURED_STATE_MARKERS:
        marker_payloads = _extract_json_payloads_by_marker(html_text, marker)
        for payload_text in marker_payloads:
            extracted_lines = _extract_structured_lines_from_json_payload(payload_text)
            for line in extracted_lines:
                _append_structured_line(line, lines, seen)
                if len(lines) >= MAX_WEB_STRUCTURED_LINES:
                    return lines
    return lines


def _extract_structured_text_sections(url: str, html_text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    parsed = urlparse(url)
    host = (parsed.hostname or "").strip().lower()

    meta_description = _extract_meta_description(html_text)
    if meta_description:
        sections.append(("页面描述", meta_description))

    json_ld_lines: list[str] = []
    json_ld_seen: set[str] = set()
    for payload_text in _extract_json_ld_payloads(html_text):
        extracted_lines = _extract_structured_lines_from_json_payload(payload_text)
        for line in extracted_lines:
            _append_structured_line(line, json_ld_lines, json_ld_seen)
            if len(json_ld_lines) >= MAX_WEB_STRUCTURED_LINES:
                break
        if len(json_ld_lines) >= MAX_WEB_STRUCTURED_LINES:
            break

    if json_ld_lines:
        sections.append(("结构化信息", "\n".join(json_ld_lines)))

    if "ctrip.com" in host:
        ctrip_lines = _extract_ctrip_structured_lines(html_text)
        if ctrip_lines:
            sections.append(("携程结构化详情", "\n".join(ctrip_lines)))

    return sections


def _merge_web_text_sections(sections: list[tuple[str | None, str]]) -> str:
    lines: list[str] = []
    seen: set[str] = set()
    current_length = 0

    for index, (section_title, section_text) in enumerate(sections, start=1):
        normalized_section_text = section_text.strip()
        if not normalized_section_text:
            continue

        title = (section_title or "").strip()
        if title:
            title_line = f"【{title}】"
        else:
            title_line = f"【网页片段{index}】"

        title_key = _normalize_web_line_key(title_line)
        if title_key and title_key not in seen:
            lines.append(title_line)
            seen.add(title_key)
            current_length += len(title_line) + 1
            if current_length >= MAX_DOCUMENT_TEXT_CHARS:
                break

        for line in normalized_section_text.splitlines():
            normalized_line = line.strip()
            if _is_noise_web_line(normalized_line):
                continue

            line_key = _normalize_web_line_key(normalized_line)
            if not line_key or line_key in seen:
                continue

            lines.append(normalized_line)
            seen.add(line_key)
            current_length += len(normalized_line) + 1
            if current_length >= MAX_DOCUMENT_TEXT_CHARS:
                break

        if current_length >= MAX_DOCUMENT_TEXT_CHARS:
            break

    return "\n".join(lines).strip()


def _extract_detail_links_from_html(base_url: str, html_text: str) -> list[str]:
    if not html_text.strip():
        return []

    base_parsed = urlparse(base_url)
    base_host = (base_parsed.hostname or "").strip().lower()
    if not base_host:
        return []

    detail_links: list[str] = []
    seen: set[str] = set()

    anchor_pattern = re.compile(
        r"(?is)<a\b(?P<attrs>[^>]*?)href\s*=\s*(?P<quote>[\"'])(?P<href>.*?)(?P=quote)(?P<tail>[^>]*)>(?P<text>.*?)</a>"
    )

    for match in anchor_pattern.finditer(html_text):
        href_raw = (match.group("href") or "").strip()
        if not href_raw:
            continue

        href_lower = href_raw.lower()
        if href_lower.startswith(("javascript:", "mailto:", "tel:", "#")):
            continue

        resolved_url, _ = urldefrag(urljoin(base_url, href_raw))
        if not resolved_url:
            continue

        parsed_url = urlparse(resolved_url)
        target_host = (parsed_url.hostname or "").strip().lower()
        if not target_host or target_host != base_host:
            continue

        text_raw = re.sub(r"(?is)<[^>]+>", " ", match.group("text") or "")
        text_raw = html_module.unescape(text_raw)
        text_raw = re.sub(r"\s+", " ", text_raw).strip()

        attrs_text = f"{match.group('attrs') or ''} {match.group('tail') or ''}".lower()
        keywords_probe = f"{text_raw.lower()} {attrs_text} {href_lower}"
        if not any(keyword in keywords_probe for keyword in WEB_DETAIL_LINK_KEYWORDS):
            continue

        if resolved_url in seen:
            continue

        seen.add(resolved_url)
        detail_links.append(resolved_url)
        if len(detail_links) >= MAX_WEB_IMPORT_DETAIL_PAGES:
            break

    return detail_links


def _extract_title_from_html(html_text: str) -> str | None:
    title_match = re.search(r"(?is)<title[^>]*>(.*?)</title>", html_text)
    if title_match is None:
        return None
    title = html_module.unescape(title_match.group(1))
    title = re.sub(r"\s+", " ", title).strip()
    return title or None


def _sanitize_web_name(value: str, *, fallback: str) -> str:
    normalized = re.sub(r"[\\/:*?\"<>|]+", "_", value).strip()
    normalized = re.sub(r"\s+", "_", normalized)
    normalized = normalized.strip("._")
    if not normalized:
        normalized = fallback
    return normalized[:90]


def _build_web_document_name(url: str, title: str | None) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "web").replace(".", "_")
    path_tail = Path(parsed.path).name.strip()
    if path_tail:
        path_tail = path_tail.split("?")[0].split("#")[0]

    base_name = title or path_tail or host or "web_page"
    safe_name = _sanitize_web_name(base_name, fallback="web_page")
    return f"网页导入_{safe_name}.html"


def _read_web_page_payload(
    url: str,
    *,
    timeout_seconds: int,
    max_bytes: int,
) -> tuple[bytes, str]:
    request = Request(
        url,
        headers={
            "User-Agent": WEB_IMPORT_USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.8",
        },
        method="GET",
    )

    with urlopen(request, timeout=timeout_seconds) as response:
        raw_content = response.read(max_bytes + 1)
        content_type = str(response.headers.get("Content-Type", "")).lower()

    if not raw_content:
        raise ValueError("empty_content")

    if len(raw_content) > max_bytes:
        raise ValueError("content_too_large")

    if not _is_supported_web_content_type(content_type):
        raise ValueError("unsupported_content_type")

    return raw_content, content_type


def _fetch_web_page(url: str) -> tuple[bytes, str | None, str]:
    try:
        raw_content, _content_type = _read_web_page_payload(
            url,
            timeout_seconds=WEB_IMPORT_TIMEOUT_SECONDS,
            max_bytes=MAX_WEB_IMPORT_BYTES,
        )
    except HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"网页抓取失败，HTTP {exc.code}。",
        ) from exc
    except URLError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"网页抓取失败：{exc.reason}",
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="网页抓取超时，请稍后重试。",
        ) from exc
    except ValueError as exc:
        reason = str(exc)
        if reason == "empty_content":
            detail = "网页内容为空，无法导入。"
        elif reason == "content_too_large":
            detail = "网页内容过大，请换一个更精简的页面。"
        elif reason == "unsupported_content_type":
            detail = "该地址不是可解析的文本网页。"
        else:
            detail = f"网页抓取失败：{reason}"
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"网页抓取失败：{exc}",
        ) from exc

    decoded = _decode_text_bytes(raw_content)
    title = _extract_title_from_html(decoded)
    normalized_main_text = _normalize_html_to_text(decoded)

    if not normalized_main_text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="网页正文为空，无法导入。")

    sections: list[tuple[str | None, str]] = [(title or "主页面", normalized_main_text)]
    sections.extend(_extract_structured_text_sections(url, decoded))
    consumed_bytes = len(raw_content)
    detail_links = _extract_detail_links_from_html(url, decoded)

    for detail_url in detail_links:
        if consumed_bytes >= MAX_WEB_IMPORT_TOTAL_BYTES:
            break

        try:
            validated_detail_url = _validate_import_url(detail_url)
            remaining = min(MAX_WEB_IMPORT_BYTES, MAX_WEB_IMPORT_TOTAL_BYTES - consumed_bytes)
            if remaining <= 0:
                break
            detail_raw_content, _detail_content_type = _read_web_page_payload(
                validated_detail_url,
                timeout_seconds=WEB_IMPORT_DETAIL_TIMEOUT_SECONDS,
                max_bytes=remaining,
            )
            consumed_bytes += len(detail_raw_content)
            detail_decoded = _decode_text_bytes(detail_raw_content)
            detail_title = _extract_title_from_html(detail_decoded)
            detail_text = _normalize_html_to_text(detail_decoded)
            if detail_text:
                sections.append((detail_title or "详情页", detail_text))
            detail_structured_sections = _extract_structured_text_sections(validated_detail_url, detail_decoded)
            for section_title, section_text in detail_structured_sections:
                sections.append((f"{detail_title or '详情页'}-{section_title}", section_text))
        except Exception as exc:  # noqa: BLE001
            logger.info("Skip detail page during web import: %s (%s)", detail_url, exc)

    merged_text = _merge_web_text_sections(sections)
    if not merged_text:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="网页正文为空，无法导入。")

    return raw_content, title, merged_text


def _extract_excel_text(content: bytes) -> str:
    workbook = load_workbook(filename=BytesIO(content), read_only=True, data_only=True)
    rows_text: list[str] = []
    current_length = 0

    try:
        stop = False
        for sheet in workbook.worksheets:
            for row in sheet.iter_rows(values_only=True):
                cells = [_stringify_cell(value) for value in row]
                normalized_cells = [cell for cell in cells if cell]
                if not normalized_cells:
                    continue

                row_text = " | ".join(normalized_cells)
                rows_text.append(row_text)
                current_length += len(row_text) + 1

                if current_length >= MAX_DOCUMENT_TEXT_CHARS:
                    stop = True
                    break

            if stop:
                break
    finally:
        workbook.close()

    return "\n".join(rows_text).strip()


def _extract_docx_text(content: bytes) -> str:
    rows_text: list[str] = []
    current_line_parts: list[str] = []
    current_length = 0

    with zipfile.ZipFile(BytesIO(content)) as archive:
        if "word/document.xml" not in archive.namelist():
            return ""

        xml_payload = archive.read("word/document.xml")
        root = ET.fromstring(xml_payload)

        for element in root.iter():
            tag = element.tag if isinstance(element.tag, str) else ""
            is_text_tag = tag.endswith("}t") or tag.endswith(":t") or tag == "t"
            is_paragraph_tag = tag.endswith("}p") or tag.endswith(":p") or tag == "p"

            if is_text_tag and element.text:
                token = element.text.strip()
                if token:
                    current_line_parts.append(token)

            if is_paragraph_tag:
                line = "".join(current_line_parts).strip()
                current_line_parts = []
                if not line:
                    continue

                rows_text.append(line)
                current_length += len(line) + 1
                if current_length >= MAX_DOCUMENT_TEXT_CHARS:
                    break

    if current_line_parts and current_length < MAX_DOCUMENT_TEXT_CHARS:
        line = "".join(current_line_parts).strip()
        if line:
            rows_text.append(line)

    return "\n".join(rows_text).strip()


def _extract_pdf_text(content: bytes) -> str:
    try:
        from pypdf import PdfReader
    except Exception:  # noqa: BLE001
        logger.warning("PDF parser dependency is unavailable; skip PDF text extraction.")
        return ""

    try:
        reader = PdfReader(BytesIO(content))
    except Exception as exc:  # noqa: BLE001
        logger.warning("PDF text extraction failed while opening PDF: %s", exc)
        return ""

    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:  # noqa: BLE001
            logger.warning("PDF text extraction failed because PDF is encrypted: %s", exc)
            return ""

    rows_text: list[str] = []
    current_length = 0

    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception as exc:  # noqa: BLE001
            logger.warning("PDF page text extraction failed: %s", exc)
            continue

        normalized_page_text = "\n".join(
            line.strip() for line in page_text.splitlines() if line and line.strip()
        ).strip()
        if not normalized_page_text:
            continue

        remained = MAX_DOCUMENT_TEXT_CHARS - current_length
        if remained <= 0:
            break

        if len(normalized_page_text) > remained:
            rows_text.append(normalized_page_text[:remained])
            current_length = MAX_DOCUMENT_TEXT_CHARS
            break

        rows_text.append(normalized_page_text)
        current_length += len(normalized_page_text) + 1

    return "\n".join(rows_text).strip()


def _extract_excel_answer_only_facts(content: bytes) -> list[str]:
    workbook = load_workbook(filename=BytesIO(content), read_only=True, data_only=True)
    facts: list[str] = []
    seen: set[str] = set()

    try:
        for sheet in workbook.worksheets:
            rows: list[list[str]] = []
            for row in sheet.iter_rows(values_only=True):
                cells = [_stringify_cell(value) for value in row]
                normalized_cells = [cell for cell in cells if cell]
                if normalized_cells:
                    rows.append(normalized_cells)

            if not rows:
                continue

            header = rows[0]
            if len(header) != 1 or _normalize_header(header[0]) not in {
                _normalize_header(item) for item in ANSWER_ONLY_HEADER_ALIASES
            }:
                continue

            for row_cells in rows[1:]:
                if not row_cells:
                    continue
                fact = "；".join(cell.strip() for cell in row_cells if cell.strip()).strip()
                if not fact:
                    continue
                normalized_key = _normalize_text(fact)
                if not normalized_key or normalized_key in seen:
                    continue
                facts.append(fact)
                seen.add(normalized_key)
    finally:
        workbook.close()

    return facts


def _extract_document_text(document_name: str, content: bytes) -> str:
    suffix = Path(document_name).suffix.lower()
    if suffix in SUPPORTED_PDF_SUFFIXES:
        try:
            return _extract_pdf_text(content)
        except Exception as exc:  # noqa: BLE001
            logger.warning("PDF text extraction failed for %s: %s", document_name, exc)
            return ""

    try:
        if suffix in SUPPORTED_EXCEL_SUFFIXES:
            return _extract_excel_text(content)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Excel text extraction failed for %s: %s", document_name, exc)

    try:
        if suffix in SUPPORTED_WORD_SUFFIXES:
            return _extract_docx_text(content)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Word text extraction failed for %s: %s", document_name, exc)

    return _decode_text_bytes(content).strip()


def _build_preview(document_name: str, content: bytes) -> str:
    extracted_text = _extract_document_text(document_name, content).strip()

    if extracted_text:
        return extracted_text[:200]

    return "该文件暂不支持直接预览，将在后续接入正式文档解析器。"


def _looks_like_header_pair(question: str, answer: str) -> bool:
    header_question_keys = {"问题", "question", "问题示例", "问法"}
    header_answer_keys = {"答案", "回复答案", "标准答案", "answer"}
    return (
        _normalize_header(question) in {_normalize_header(key) for key in header_question_keys}
        and _normalize_header(answer) in {_normalize_header(key) for key in header_answer_keys}
    )


def _is_sheet_marker_line(value: str) -> bool:
    return bool(re.match(r"^\s*工作表\s*[:：]\s*sheet\d*\s*$", value, flags=re.IGNORECASE))


def _split_question_answer_pairs(
    document_name: str,
    text: str,
    *,
    max_pairs: int | None = None,
) -> list[tuple[str, str]]:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    pairs: list[tuple[str, str]] = []

    for index, line in enumerate(lines):
        if _is_sheet_marker_line(line):
            continue

        if "|" in line:
            cells = [item.strip() for item in line.split("|") if item.strip()]
            if len(cells) >= 2:
                question = cells[0]
                answer = "；".join(cells[1:])
                if question and answer and not _looks_like_header_pair(question, answer):
                    pairs.append((question, answer))
                    continue

        if "：" in line:
            question, answer = line.split("：", 1)
            if question.strip() and answer.strip():
                pairs.append((question.strip(), answer.strip()))
                continue

        ascii_colon_match = re.search(r"(?<!\d):(?!\d)", line)
        if ascii_colon_match is not None:
            question = line[: ascii_colon_match.start()]
            answer = line[ascii_colon_match.end() :]
            if question.strip() and answer.strip():
                pairs.append((question.strip(), answer.strip()))
                continue

        if line.endswith(("？", "?")) and index + 1 < len(lines):
            pairs.append((line, lines[index + 1]))

    if not pairs:
        preview = lines[0] if lines else f"{document_name} 内容待进一步解析。"
        pairs.append((f"{Path(document_name).stem} 相关问题", preview))

    unique_pairs: list[tuple[str, str]] = []
    seen_questions: set[str] = set()

    for question, answer in pairs:
        normalized_question = question.strip()

        if normalized_question in seen_questions:
            continue

        if _normalize_header(normalized_question) in {"工作表", "sheet"}:
            continue

        unique_pairs.append((normalized_question, answer.strip()))
        seen_questions.add(normalized_question)

        if max_pairs is not None and len(unique_pairs) >= max_pairs:
            break

    return unique_pairs


def _merge_pairs(
    primary_pairs: list[tuple[str, str]],
    secondary_pairs: list[tuple[str, str]],
    *,
    max_pairs: int | None = None,
) -> list[tuple[str, str]]:
    merged: list[tuple[str, str]] = []
    seen: set[str] = set()

    for pairs in (primary_pairs, secondary_pairs):
        for question, answer in pairs:
            key = _normalize_header(question)
            if not key or key in seen:
                continue
            merged.append((question.strip(), answer.strip()))
            seen.add(key)
            if max_pairs is not None and len(merged) >= max_pairs:
                return merged

    return merged


def _heuristic_question_from_fact(fact: str) -> str:
    normalized_fact = fact.strip()
    if not normalized_fact:
        return "这项服务具体是什么？"

    transfer_target_match = re.search(
        r"转接(?:到)?[^，。；;、]{0,12}?(前台|客房中心|礼宾部|总机)",
        normalized_fact,
    )
    if transfer_target_match is not None:
        return f"可以帮我转接{transfer_target_match.group(1)}吗？"

    address_match = re.search(r"(?:酒店|地址).{0,12}位于", normalized_fact)
    if address_match is not None:
        return "酒店地址在哪里？"

    if "客房服务中心" in normalized_fact:
        return "客房服务中心在哪里？"

    if "寄存" in normalized_fact and "行李" in normalized_fact:
        return "酒店可以免费寄存行李吗？"

    location_subject_match = re.search(r"(.{2,20}?)(?:位于|存放在|在).{1,20}(?:楼|层|馆|区|大堂|前台|里|内)", normalized_fact)
    if location_subject_match is not None:
        subject = location_subject_match.group(1).strip("，。；;、 ")
        if subject:
            return f"{subject}在哪里？"

    topic = re.split(r"[，。；;、]", normalized_fact, maxsplit=1)[0].strip()
    if not topic:
        topic = normalized_fact[:18]

    if "时间" in normalized_fact or re.search(r"\d+\s*点|\d+:\d+", normalized_fact):
        prefix_match = re.search(r"(.{2,30}?时间)(?:是|为)?\s*\d{1,2}(?::\d{1,2})?", topic)
        if prefix_match is not None:
            return f"{prefix_match.group(1)}是什么时候？"
        return f"{topic}是什么时候？"
    if "位于" in normalized_fact or "在" in normalized_fact and "楼" in normalized_fact:
        return f"{topic}在哪里？"
    if "收费" in normalized_fact or "价格" in normalized_fact:
        return f"{topic}怎么收费？"
    provide_match = re.search(r"提供.{0,20}?(免费)?(.{1,18}?)(?:服务|用品|物品|项目|。|，|,|$)", normalized_fact)
    if provide_match is not None:
        object_text = provide_match.group(2).strip("，。；;、 ")
        object_text = re.sub(r"^的+", "", object_text)
        if object_text:
            return f"酒店会提供{object_text}吗？"
        return f"{topic}有哪些服务内容？"

    if "使用" in normalized_fact or "连接" in normalized_fact or "操作" in normalized_fact:
        usage_subject_match = re.search(r"(.{2,20}?)(?:怎么|如何|即可使用|使用)", normalized_fact)
        if usage_subject_match is not None:
            subject = usage_subject_match.group(1).strip("，。；;、 ")
            if subject:
                return f"{subject}怎么使用？"
        return f"{topic}怎么使用？"

    return f"{topic}具体是什么？"


def _extract_pairs_from_answer_facts_with_llm(
    document_name: str,
    facts: list[str],
) -> list[tuple[str, str]]:
    merged_pairs: list[tuple[str, str]] = []
    seen_pairs: set[str] = set()

    for start in range(0, len(facts), FACT_TO_QA_BATCH_SIZE):
        batch = facts[start : start + FACT_TO_QA_BATCH_SIZE]
        llm_result = extract_document_qa_pairs_from_facts(
            document_name,
            batch,
            max_pairs=max(len(batch) + 10, 60),
        )

        # 无论 LLM 返回多少条，都叠加“逐条保底问题生成”，避免因 LLM 短返回导致条数骤减。
        heuristic_pairs = [(_heuristic_question_from_fact(fact), fact) for fact in batch]
        batch_pairs = _merge_pairs(llm_result.pairs, heuristic_pairs, max_pairs=None)

        for question, answer in batch_pairs:
            normalized_question = _normalize_header(question)
            normalized_answer = _normalize_text(answer)
            if not normalized_question or not normalized_answer:
                continue
            normalized_key = f"{normalized_question}|{normalized_answer}"
            if normalized_key in seen_pairs:
                continue
            merged_pairs.append((question, answer))
            seen_pairs.add(normalized_key)

    return merged_pairs


def _polish_pairs_with_llm(
    document_name: str,
    pairs: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    if not pairs:
        return []

    polished: list[tuple[str, str]] = []
    seen: set[str] = set()

    for start in range(0, len(pairs), POLISH_QA_BATCH_SIZE):
        batch = pairs[start : start + POLISH_QA_BATCH_SIZE]
        result = polish_document_qa_pairs(
            document_name,
            batch,
            max_pairs=len(batch),
        )
        candidate_pairs = _merge_pairs(result.pairs, batch, max_pairs=None) if result.pairs else batch
        for question, answer in candidate_pairs:
            normalized_question = _normalize_header(question)
            normalized_answer = _normalize_text(answer)
            if not normalized_question or not normalized_answer:
                continue
            key = f"{normalized_question}|{normalized_answer}"
            if key in seen:
                continue
            polished.append((question, answer))
            seen.add(key)

    return polished


def _split_document_chunks(document_name: str, text: str) -> list[str]:
    normalized_text = text.strip()

    if not normalized_text:
        return [f"{Path(document_name).stem} 内容为空，待补充。"]

    paragraphs = [line.strip() for line in normalized_text.splitlines() if line.strip()]

    if not paragraphs:
        paragraphs = [segment.strip() for segment in re.split(r"(?<=[。！？!?])", normalized_text) if segment.strip()]

    max_chunk_size = 180
    chunks: list[str] = []

    def append_paragraph_as_chunks(paragraph: str) -> None:
        if len(paragraph) > max_chunk_size:
            sentence_parts = [item.strip() for item in re.split(r"(?<=[。！？!?])", paragraph) if item.strip()]
            if not sentence_parts:
                sentence_parts = [paragraph[index : index + max_chunk_size] for index in range(0, len(paragraph), max_chunk_size)]
        else:
            sentence_parts = [paragraph]

        for part in sentence_parts:
            normalized_part = part.strip()
            if normalized_part:
                chunks.append(normalized_part)

    for paragraph in paragraphs:
        append_paragraph_as_chunks(paragraph)

    deduped_chunks: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        normalized_chunk = chunk.strip()
        if not normalized_chunk or normalized_chunk in seen:
            continue
        deduped_chunks.append(normalized_chunk)
        seen.add(normalized_chunk)

    return deduped_chunks or [f"{Path(document_name).stem} 内容待进一步解析。"]


def _text_vector(value: str, *, size: int = 2) -> dict[str, float]:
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


def _cosine_similarity(vector_a: dict[str, float], vector_b: dict[str, float]) -> float:
    if not vector_a or not vector_b:
        return 0.0

    dot_product = sum(weight * vector_b.get(token, 0.0) for token, weight in vector_a.items())
    norm_a = math.sqrt(sum(weight * weight for weight in vector_a.values()))
    norm_b = math.sqrt(sum(weight * weight for weight in vector_b.values()))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot_product / (norm_a * norm_b)


def _cosine_similarity_dense(vector_a: list[float], vector_b: list[float]) -> float:
    if not vector_a or not vector_b:
        return 0.0

    length = min(len(vector_a), len(vector_b))
    if length <= 0:
        return 0.0

    dot_product = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for index in range(length):
        value_a = float(vector_a[index])
        value_b = float(vector_b[index])
        dot_product += value_a * value_b
        norm_a += value_a * value_a
        norm_b += value_b * value_b

    if norm_a <= 0 or norm_b <= 0:
        return 0.0

    return max(0.0, min(1.0, dot_product / (math.sqrt(norm_a) * math.sqrt(norm_b))))


def _embedding_provider() -> str:
    provider = str(getattr(settings, "embedding_provider", EMBEDDING_PROVIDER_LOCAL) or "").strip().casefold()
    if provider == EMBEDDING_PROVIDER_BAILIAN:
        return EMBEDDING_PROVIDER_BAILIAN
    return EMBEDDING_PROVIDER_LOCAL


def _embedding_retry_backoff_sleep(attempt: int) -> None:
    base = max(0.05, float(getattr(settings, "embedding_retry_backoff_seconds", 0.4) or 0.4))
    delay = base * (2 ** max(0, attempt - 1))
    time_module.sleep(delay)


def _is_retryable_embedding_http_status(code: int) -> bool:
    return code in {408, 409, 425, 429, 500, 502, 503, 504}


def _bailian_embeddings_endpoint() -> str:
    base_url = str(getattr(settings, "bailian_base_url", "") or "").rstrip("/")
    return f"{base_url}/embeddings"


def _embedding_dimension() -> int:
    raw_value = int(getattr(settings, "bailian_embedding_dimension", 768) or 768)
    if raw_value <= 0:
        return 768
    return raw_value


def _is_bailian_embedding_enabled() -> bool:
    if _embedding_provider() != EMBEDDING_PROVIDER_BAILIAN:
        return False

    api_key = str(getattr(settings, "bailian_api_key", "") or "").strip()
    model = str(getattr(settings, "bailian_embedding_model", "") or "").strip()
    base_url = str(getattr(settings, "bailian_base_url", "") or "").strip()
    return bool(api_key and model and base_url)


def _current_embedding_index_signature() -> str:
    if _is_bailian_embedding_enabled():
        model = str(getattr(settings, "bailian_embedding_model", "text-embedding-v4") or "text-embedding-v4").strip()
        dimension = _embedding_dimension()
        return (
            f"{EMBEDDING_PROVIDER_BAILIAN}:"
            f"{EMBEDDING_INDEX_SIGNATURE_VERSION}:"
            f"{model}:{dimension}"
        )

    return f"{EMBEDDING_PROVIDER_LOCAL}:{EMBEDDING_INDEX_SIGNATURE_VERSION}"


def _call_bailian_embeddings(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []

    if not _is_bailian_embedding_enabled():
        raise RuntimeError("bailian_embedding_disabled")

    request_payload: dict[str, Any] = {
        "model": str(getattr(settings, "bailian_embedding_model", "text-embedding-v4") or "text-embedding-v4").strip(),
        "input": texts,
        "dimension": _embedding_dimension(),
    }

    max_attempts = max(1, int(getattr(settings, "embedding_retry_max_attempts", 2) or 2))
    timeout_seconds = float(getattr(settings, "embedding_timeout_seconds", 6.0) or 6.0)
    payload: dict[str, Any] | None = None

    for attempt in range(1, max_attempts + 1):
        request = Request(
            _bailian_embeddings_endpoint(),
            data=json.dumps(request_payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {str(getattr(settings, 'bailian_api_key', '') or '').strip()}",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
                break
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")
            if _is_retryable_embedding_http_status(exc.code) and attempt < max_attempts:
                logger.warning(
                    "Bailian embedding failed with HTTP %s, retrying (%s/%s).",
                    exc.code,
                    attempt,
                    max_attempts,
                )
                _embedding_retry_backoff_sleep(attempt)
                continue
            raise RuntimeError(f"bailian_embedding_http_{exc.code}:{detail[:200]}") from exc
        except URLError as exc:
            if attempt < max_attempts:
                logger.warning(
                    "Bailian embedding network error, retrying (%s/%s): %s",
                    attempt,
                    max_attempts,
                    exc.reason,
                )
                _embedding_retry_backoff_sleep(attempt)
                continue
            raise RuntimeError(f"bailian_embedding_network_error:{exc.reason}") from exc
        except TimeoutError as exc:
            if attempt < max_attempts:
                logger.warning(
                    "Bailian embedding timeout, retrying (%s/%s).",
                    attempt,
                    max_attempts,
                )
                _embedding_retry_backoff_sleep(attempt)
                continue
            raise RuntimeError("bailian_embedding_timeout") from exc

    if payload is None:
        raise RuntimeError("bailian_embedding_empty_response")

    data = payload.get("data")
    if not isinstance(data, list) or not data:
        raise RuntimeError("bailian_embedding_invalid_response")

    ordered_vectors: list[list[float] | None] = [None] * len(texts)
    fallback_vectors: list[list[float]] = []

    for item in data:
        if not isinstance(item, dict):
            continue
        embedding = item.get("embedding")
        if not isinstance(embedding, list):
            continue
        vector = [float(value) for value in embedding if isinstance(value, (int, float))]
        if not vector:
            continue

        item_index = item.get("index")
        if isinstance(item_index, int) and 0 <= item_index < len(ordered_vectors):
            ordered_vectors[item_index] = vector
        else:
            fallback_vectors.append(vector)

    if any(vector is None for vector in ordered_vectors):
        fallback_iter = iter(fallback_vectors)
        for index, vector in enumerate(ordered_vectors):
            if vector is not None:
                continue
            ordered_vectors[index] = next(fallback_iter, None)

    if any(vector is None for vector in ordered_vectors):
        raise RuntimeError("bailian_embedding_invalid_response")

    return [vector or [] for vector in ordered_vectors]


def _build_bailian_embeddings(texts: list[str]) -> list[list[float]] | None:
    if not texts:
        return []

    if not _is_bailian_embedding_enabled():
        return None

    normalized_texts = [text.strip() for text in texts]
    indexed_non_empty = [(index, text) for index, text in enumerate(normalized_texts) if text]
    if not indexed_non_empty:
        return [[] for _ in texts]

    batch_size = max(1, int(getattr(settings, "bailian_embedding_batch_size", 24) or 24))
    vectors_by_index: dict[int, list[float]] = {}

    for start in range(0, len(indexed_non_empty), batch_size):
        batch = indexed_non_empty[start : start + batch_size]
        batch_vectors = _call_bailian_embeddings([text for _index, text in batch])
        if len(batch_vectors) != len(batch):
            raise RuntimeError("bailian_embedding_size_mismatch")
        for (index, _text), vector in zip(batch, batch_vectors):
            vectors_by_index[index] = vector

    return [vectors_by_index.get(index, []) for index in range(len(texts))]


def _upsert_document_chunk_index(
    hotel_code: str,
    document: DocumentRecord,
    document_text: str,
) -> None:
    object_alias_groups_normalized = _object_alias_groups_normalized_for_hotel(hotel_code)
    object_group_labels = _object_group_labels_for_hotel(hotel_code)

    chunks = _split_document_chunks(document.document_name, document_text)[:MAX_INDEX_CHUNKS_PER_DOCUMENT]
    hotel_chunks = _document_chunk_store.setdefault(hotel_code, [])
    previous_document_chunks = [item for item in hotel_chunks if item.document_id == document.id]
    removed_chunk_ids = [item.id for item in hotel_chunks if item.document_id == document.id]

    created_chunks = [
        build_document_chunk_record(
            hotel_code=hotel_code,
            document_id=document.id,
            document_name=document.document_name,
            chunk_index=index,
            content=chunk_text,
        )
        for index, chunk_text in enumerate(chunks)
    ]
    _document_chunk_store[hotel_code] = [
        item for item in hotel_chunks if item.document_id != document.id
    ] + created_chunks

    hotel_vectors = _document_chunk_vector_store.setdefault(hotel_code, {})
    hotel_embeddings = _document_chunk_embedding_store.setdefault(hotel_code, {})
    hotel_facts = _document_chunk_fact_store.setdefault(hotel_code, {})
    hotel_topics = _document_chunk_topic_store.setdefault(hotel_code, {})
    hotel_auto_tags = _document_chunk_auto_tag_store.setdefault(hotel_code, {})
    hotel_llm_tags = _document_chunk_llm_tag_store.setdefault(hotel_code, {})
    hotel_manual_tags = _document_chunk_manual_tag_store.setdefault(hotel_code, {})
    previous_llm_tags_by_chunk_index: dict[int, list[str]] = {}
    previous_manual_tags_by_chunk_index: dict[int, list[str]] = {}
    for chunk in previous_document_chunks:
        existing_llm_tags = _sanitize_chunk_tags(hotel_llm_tags.get(chunk.id, []))
        if existing_llm_tags:
            previous_llm_tags_by_chunk_index[chunk.chunk_index] = existing_llm_tags
        existing_tags = _sanitize_chunk_tags(hotel_manual_tags.get(chunk.id, []))
        if existing_tags:
            previous_manual_tags_by_chunk_index[chunk.chunk_index] = existing_tags
    for chunk_id in removed_chunk_ids:
        hotel_vectors.pop(chunk_id, None)
        hotel_embeddings.pop(chunk_id, None)
        hotel_facts.pop(chunk_id, None)
        hotel_topics.pop(chunk_id, None)
        hotel_auto_tags.pop(chunk_id, None)
        hotel_llm_tags.pop(chunk_id, None)
        hotel_manual_tags.pop(chunk_id, None)

    chunk_index_texts: list[str] = []
    for chunk in created_chunks:
        chunk_facts = _extract_chunk_facts(
            chunk.content,
            object_alias_groups_normalized=object_alias_groups_normalized,
        )
        hotel_facts[chunk.id] = chunk_facts
        chunk_topics = {fact["object_group"] for fact in chunk_facts if fact.get("object_group")}
        if not chunk_topics:
            chunk_topics = _detect_groups(_normalize_text(chunk.content), object_alias_groups_normalized)
        hotel_topics[chunk.id] = sorted(chunk_topics)
        hotel_auto_tags[chunk.id] = _build_chunk_auto_tags(
            content=chunk.content,
            chunk_facts=chunk_facts,
            chunk_topics=chunk_topics,
            object_group_labels=object_group_labels,
        )
        inherited_llm_tags = previous_llm_tags_by_chunk_index.get(chunk.chunk_index, [])
        if inherited_llm_tags:
            hotel_llm_tags[chunk.id] = inherited_llm_tags
        inherited_manual_tags = previous_manual_tags_by_chunk_index.get(chunk.chunk_index, [])
        if inherited_manual_tags:
            hotel_manual_tags[chunk.id] = inherited_manual_tags
        index_text = _build_structured_fact_index_text(
            chunk.content,
            chunk_facts,
            object_group_labels=object_group_labels,
        )
        chunk_index_texts.append(index_text)
        hotel_vectors[chunk.id] = _text_vector(index_text)

    try:
        chunk_embeddings = _build_bailian_embeddings(chunk_index_texts)
    except RuntimeError as exc:
        logger.warning(
            "Failed to build Bailian embeddings for document %s, fallback to local retrieval only: %s",
            document.id,
            exc,
        )
        chunk_embeddings = None

    if chunk_embeddings is not None and len(chunk_embeddings) == len(created_chunks):
        for chunk, embedding in zip(created_chunks, chunk_embeddings):
            if embedding:
                hotel_embeddings[chunk.id] = embedding
            else:
                hotel_embeddings.pop(chunk.id, None)
    else:
        for chunk in created_chunks:
            hotel_embeddings.pop(chunk.id, None)

    _document_chunk_index_version_store.setdefault(hotel_code, {})[document.id] = DOCUMENT_INDEX_VERSION
    _document_chunk_index_signature_store.setdefault(hotel_code, {})[document.id] = _current_embedding_index_signature()

    _touch_document_chunk_count(hotel_code, document.id)
    _persist_knowledge_state()


def _materialize_document_text_for_index(hotel_code: str, document: DocumentRecord) -> str | None:
    override_text = _get_document_override_text(hotel_code, document.id)
    if override_text is not None:
        return override_text

    try:
        file_content = _read_document_bytes(document)
    except HTTPException:
        logger.warning("Skip indexing document because file is missing: %s", document.id)
        return None

    return _extract_document_text(document.document_name, file_content)


def _ensure_document_chunk_index_for_hotel(hotel_code: str) -> None:
    indexed_document_ids = {item.document_id for item in _document_chunk_store.get(hotel_code, [])}
    index_versions = _document_chunk_index_version_store.setdefault(hotel_code, {})
    index_signatures = _document_chunk_index_signature_store.setdefault(hotel_code, {})
    current_signature = _current_embedding_index_signature()

    for document in _document_store.get(hotel_code, []):
        is_indexed = document.id in indexed_document_ids
        is_current_version = index_versions.get(document.id) == DOCUMENT_INDEX_VERSION
        is_current_signature = index_signatures.get(document.id) == current_signature
        if is_indexed and is_current_version and is_current_signature:
            continue

        document_text = _materialize_document_text_for_index(hotel_code, document)
        if not document_text:
            continue

        _upsert_document_chunk_index(hotel_code, document, document_text)


def _touch_document_draft_count(hotel_code: str, document_id: str) -> None:
    draft_count = len(
        [
            draft
            for draft in _draft_store.get(hotel_code, [])
            if draft.source_document_id == document_id and draft.status != DraftStatus.DELETED
        ]
    )

    for index, document in enumerate(_document_store.get(hotel_code, [])):
        if document.id == document_id:
            _document_store[hotel_code][index] = document.model_copy(update={"draft_count": draft_count})
            return


def _touch_document_chunk_count(hotel_code: str, document_id: str) -> None:
    chunk_count = len(
        [
            chunk
            for chunk in _document_chunk_store.get(hotel_code, [])
            if chunk.document_id == document_id
        ]
    )

    for index, document in enumerate(_document_store.get(hotel_code, [])):
        if document.id == document_id:
            parse_status = document.parse_status
            if chunk_count > 0 and document.parse_status == DocumentParseStatus.UPLOADED:
                parse_status = DocumentParseStatus.INDEXED
            elif chunk_count == 0 and document.parse_status == DocumentParseStatus.INDEXED:
                parse_status = DocumentParseStatus.UPLOADED
            _document_store[hotel_code][index] = document.model_copy(
                update={
                    "chunk_count": chunk_count,
                    "parse_status": parse_status,
                }
            )
            return


def _stringify_cell(value: Any) -> str:
    if value is None:
        return ""

    if isinstance(value, str):
        return value.strip()

    if isinstance(value, float) and value.is_integer():
        return str(int(value))

    if isinstance(value, (datetime, date)):
        return value.isoformat(sep=" ")

    return str(value).strip()


def _optional_text(value: Any) -> str | None:
    text = _stringify_cell(value)
    return text or None


def _normalize_choice_value(value: Any) -> str:
    normalized = _stringify_cell(value).casefold()
    for token in (" ", "\n", "\t", "（", "）", "(", ")", "：", ":", "_", "-"):
        normalized = normalized.replace(token, "")
    return normalized


def _parse_string_list(value: Any) -> list[str]:
    text = _stringify_cell(value)

    if not text:
        return []

    return [item.strip() for item in re.split(r"[\n,，;；、]+", text) if item.strip()]


def _parse_optional_int(value: Any, *, field_name: str) -> int | None:
    text = _stringify_cell(value)

    if not text:
        return None

    try:
        number = int(float(text))
    except ValueError as exc:
        raise ValueError(f"{QA_IMPORT_FIELD_LABELS[field_name]} 必须是正整数。") from exc

    if number <= 0:
        raise ValueError(f"{QA_IMPORT_FIELD_LABELS[field_name]} 必须是正整数。")

    return number


def _parse_optional_datetime(value: Any, *, field_name: str) -> datetime | None:
    if value is None:
        return None

    if isinstance(value, datetime):
        return value

    if isinstance(value, date):
        return datetime.combine(value, time.min)

    text = _stringify_cell(value)

    if not text:
        return None

    try:
        return datetime.fromisoformat(text.replace("/", "-").replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(
            f"{QA_IMPORT_FIELD_LABELS[field_name]} 格式不正确，建议使用 YYYY-MM-DD 或 YYYY-MM-DD HH:MM:SS。"
        ) from exc


def _parse_answer_mode(value: Any) -> AnswerMode:
    normalized = _normalize_choice_value(value)

    if not normalized:
        return AnswerMode.REWRITE_BY_LLM

    mapped = ANSWER_MODE_MAPPING.get(normalized)

    if mapped is None:
        raise ValueError("回复方式仅支持 0/1、大模型/固定话术 或系统枚举值。")

    return mapped


def _parse_qa_category(value: Any) -> QACategory:
    normalized = _normalize_choice_value(value)

    if not normalized:
        return QACategory.CONSULTATION

    mapped = QA_CATEGORY_MAPPING.get(normalized)
    if mapped is None:
        raise ValueError("问答类别仅支持 咨询/转接 或系统枚举值。")

    return mapped


def _parse_action_type(value: Any) -> ActionType:
    normalized = _normalize_choice_value(value)

    if not normalized:
        return ActionType.BROADCAST

    mapped = ACTION_TYPE_MAPPING.get(normalized)

    if mapped is None:
        raise ValueError("动作类型仅支持 1/2/3、播报/播报转人工/播报挂断 或系统枚举值。")

    return mapped


def _parse_validity_type(value: Any) -> ValidityType:
    normalized = _normalize_choice_value(value)

    if not normalized:
        return ValidityType.PERMANENT

    mapped = VALIDITY_TYPE_MAPPING.get(normalized)

    if mapped is None:
        raise ValueError("答案有效期仅支持 0/1/2、永久生效/固定时效/循环时效 或系统枚举值。")

    return mapped


def _resolve_import_headers(header_row: tuple[Any, ...]) -> dict[str, int]:
    normalized_headers: dict[str, int] = {}

    for index, header in enumerate(header_row):
        header_text = _stringify_cell(header)

        if not header_text:
            continue

        normalized_headers.setdefault(_normalize_header(header_text), index)

    if not normalized_headers:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Excel 第一行不能为空，请使用模板表头上传。",
        )

    resolved: dict[str, int] = {}
    missing_labels: list[str] = []

    for field_name, aliases in QA_IMPORT_HEADER_ALIASES.items():
        match_index = next(
            (
                normalized_headers[alias]
                for alias in (_normalize_header(item) for item in aliases)
                if alias in normalized_headers
            ),
            None,
        )

        if match_index is None:
            if field_name in QA_IMPORT_REQUIRED_FIELDS:
                missing_labels.append(QA_IMPORT_FIELD_LABELS[field_name])
            continue

        resolved[field_name] = match_index

    if missing_labels:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Excel 模板缺少必填列：{', '.join(missing_labels)}。",
        )

    return resolved


def _get_row_value(row: tuple[Any, ...], header_map: dict[str, int], field_name: str) -> Any:
    index = header_map.get(field_name)

    if index is None or index >= len(row):
        return None

    return row[index]


def _build_import_error(
    *,
    row_number: int,
    field_name: str,
    message: str,
    raw_value: Any,
) -> QAImportError:
    return QAImportError(
        row_number=row_number,
        field=field_name,
        message=message,
        raw_value=_optional_text(raw_value),
    )


def _build_import_payload(
    row: tuple[Any, ...],
    *,
    row_number: int,
    header_map: dict[str, int],
) -> tuple[QABase | None, list[QAImportError]]:
    errors: list[QAImportError] = []

    question_raw = _get_row_value(row, header_map, "question")
    question = _optional_text(question_raw)
    if not question:
        errors.append(
            _build_import_error(
                row_number=row_number,
                field_name="question",
                message="问题不能为空。",
                raw_value=question_raw,
            )
        )

    answer_raw = _get_row_value(row, header_map, "standard_answer")
    standard_answer = _optional_text(answer_raw)
    if not standard_answer:
        errors.append(
            _build_import_error(
                row_number=row_number,
                field_name="standard_answer",
                message="回复答案不能为空。",
                raw_value=answer_raw,
            )
        )

    qa_category = QACategory.CONSULTATION
    answer_mode = AnswerMode.REWRITE_BY_LLM
    action_type = ActionType.BROADCAST
    manual_transfer_round: int | None = None
    validity_type = ValidityType.PERMANENT
    valid_from: datetime | None = None
    valid_to: datetime | None = None

    try:
        qa_category = _parse_qa_category(_get_row_value(row, header_map, "qa_category"))
    except ValueError as exc:
        errors.append(
            _build_import_error(
                row_number=row_number,
                field_name="qa_category",
                message=str(exc),
                raw_value=_get_row_value(row, header_map, "qa_category"),
            )
        )

    try:
        answer_mode = _parse_answer_mode(_get_row_value(row, header_map, "answer_mode"))
    except ValueError as exc:
        errors.append(
            _build_import_error(
                row_number=row_number,
                field_name="answer_mode",
                message=str(exc),
                raw_value=_get_row_value(row, header_map, "answer_mode"),
            )
        )

    try:
        action_type = _parse_action_type(_get_row_value(row, header_map, "action_type"))
    except ValueError as exc:
        errors.append(
            _build_import_error(
                row_number=row_number,
                field_name="action_type",
                message=str(exc),
                raw_value=_get_row_value(row, header_map, "action_type"),
            )
        )

    try:
        manual_transfer_round = _parse_optional_int(
            _get_row_value(row, header_map, "manual_transfer_round"),
            field_name="manual_transfer_round",
        )
    except ValueError as exc:
        errors.append(
            _build_import_error(
                row_number=row_number,
                field_name="manual_transfer_round",
                message=str(exc),
                raw_value=_get_row_value(row, header_map, "manual_transfer_round"),
            )
        )

    try:
        validity_type = _parse_validity_type(_get_row_value(row, header_map, "validity_type"))
    except ValueError as exc:
        errors.append(
            _build_import_error(
                row_number=row_number,
                field_name="validity_type",
                message=str(exc),
                raw_value=_get_row_value(row, header_map, "validity_type"),
            )
        )

    try:
        valid_from = _parse_optional_datetime(
            _get_row_value(row, header_map, "valid_from"),
            field_name="valid_from",
        )
    except ValueError as exc:
        errors.append(
            _build_import_error(
                row_number=row_number,
                field_name="valid_from",
                message=str(exc),
                raw_value=_get_row_value(row, header_map, "valid_from"),
            )
        )

    try:
        valid_to = _parse_optional_datetime(
            _get_row_value(row, header_map, "valid_to"),
            field_name="valid_to",
        )
    except ValueError as exc:
        errors.append(
            _build_import_error(
                row_number=row_number,
                field_name="valid_to",
                message=str(exc),
                raw_value=_get_row_value(row, header_map, "valid_to"),
            )
        )

    if errors:
        return None, errors

    payload_data = {
        "question": question,
        "similar_questions": _parse_string_list(_get_row_value(row, header_map, "similar_questions")),
        "standard_answer": standard_answer,
        "qa_category": qa_category,
        "answer_mode": answer_mode,
        "action_type": action_type,
        "manual_transfer_round": manual_transfer_round,
        "transfer_target_name": _optional_text(_get_row_value(row, header_map, "transfer_target_name")),
        "transfer_target_number": _optional_text(
            _get_row_value(row, header_map, "transfer_target_number")
        ),
        "work_order_type_id": _optional_text(_get_row_value(row, header_map, "work_order_type_id")),
        "validity_type": validity_type,
        "valid_from": valid_from,
        "valid_to": valid_to,
        "tags": _parse_string_list(_get_row_value(row, header_map, "tags")),
    }

    try:
        return QABase(**payload_data), []
    except ValidationError as exc:
        validation_errors: list[QAImportError] = []

        for error in exc.errors():
            field_name = str(error["loc"][0]) if error.get("loc") else None
            validation_errors.append(
                QAImportError(
                    row_number=row_number,
                    field=field_name,
                    message=error["msg"],
                    raw_value=_optional_text(
                        _get_row_value(row, header_map, field_name) if field_name else None
                    ),
                )
            )

        return None, validation_errors


def list_qa_pairs(hotel_code: str) -> QAListResponse:
    items = _qa_store.get(hotel_code, [])
    return QAListResponse(items=items, total=len(items))


async def import_qa_pairs_from_excel(hotel_code: str, upload_file: UploadFile) -> QAImportResponse:
    file_name = upload_file.filename or "qa-import.xlsx"
    file_suffix = Path(file_name).suffix.lower()

    if file_suffix not in SUPPORTED_EXCEL_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="当前仅支持导入 .xlsx/.xlsm Excel 文件。",
        )

    file_content = await upload_file.read()

    if not file_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="上传文件为空，请检查 Excel 内容后重试。",
        )

    try:
        workbook = load_workbook(filename=BytesIO(file_content), read_only=True, data_only=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Excel 文件读取失败，请确认文件未损坏且使用标准模板。",
        ) from exc

    try:
        worksheet = workbook.active
        rows = worksheet.iter_rows(values_only=True)
        header_row = next(rows, None)

        if header_row is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Excel 文件没有内容，请至少保留表头。",
            )

        header_map = _resolve_import_headers(header_row)
        imported_items: list[QARecord] = []
        errors: list[QAImportError] = []
        total_rows = 0

        for row_number, row in enumerate(rows, start=2):
            if not any(_stringify_cell(value) for value in row):
                continue

            total_rows += 1
            payload, row_errors = _build_import_payload(row, row_number=row_number, header_map=header_map)

            if row_errors:
                errors.extend(row_errors)
                continue

            if payload is None:
                continue

            record = build_qa_record(hotel_code, payload).model_copy(update={"source_type": "excel_import"})
            _qa_store.setdefault(hotel_code, []).append(record)
            imported_items.append(record)

        failure_count = len({error.row_number for error in errors})
        _persist_knowledge_state()

        return QAImportResponse(
            total_rows=total_rows,
            success_count=len(imported_items),
            failure_count=failure_count,
            imported_items=imported_items,
            errors=errors,
        )
    finally:
        workbook.close()


def _find_collection_template_source_file() -> Path:
    repo_root = Path(__file__).resolve().parents[4]
    candidates = (
        repo_root / DEFAULT_COLLECTION_TEMPLATE_FILENAME,
        repo_root / LEGACY_COLLECTION_TEMPLATE_FILENAME,
        repo_root / "backend" / DEFAULT_COLLECTION_TEMPLATE_FILENAME,
        repo_root / "backend" / LEGACY_COLLECTION_TEMPLATE_FILENAME,
    )

    for candidate in candidates:
        if candidate.exists() and candidate.is_file():
            return candidate

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"信息采集模板不存在：{DEFAULT_COLLECTION_TEMPLATE_FILENAME}",
    )


def _build_fallback_collection_template_content() -> bytes:
    workbook = Workbook()
    explain_sheet = workbook.active
    explain_sheet.title = "配置说明"
    explain_sheet.append(["说明"])
    explain_sheet.append(["请填写咨询类问题、服务类意图、转接类意图三个工作表。"])
    explain_sheet.append(["每个工作表第 1 列和第 2 列为必填。"])

    consultation_sheet = workbook.create_sheet(COLLECTION_SHEET_CONSULTATION)
    consultation_sheet.append(["咨询问题（原始数据）", "类型（分类）", "回复答案（必填）", "号码"])

    service_sheet = workbook.create_sheet(COLLECTION_SHEET_SERVICE)
    service_sheet.append(
        [
            "意图名称（必填）",
            "意图编码（选填）",
            "回复答案（必填）",
            "号码名称",
            "号码",
            "工单类型id",
            "必填槽位（一定要收集的信息）",
            "选填槽位（收集但不强制收集的信息）",
        ]
    )

    transfer_sheet = workbook.create_sheet(COLLECTION_SHEET_TRANSFER)
    transfer_sheet.append(["意图名称（必填）", "回复答案（必填）", "号码名称", "号码"])

    item_sheet = workbook.create_sheet(COLLECTION_SHEET_ITEM_CATALOG)
    item_sheet.append(
        [
            "物品名称（必填）",
            "别称（选填）",
            "引导话术（选填）",
            "可选值（选填）",
            "默认数量（必填）",
            "最大数量（必填）",
            "超量播报话术（选填）",
            "缺货播报话术（选填）",
        ]
    )

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)
    return file_stream.getvalue()


def get_collection_template_file() -> tuple[str, bytes]:
    try:
        source_file = _find_collection_template_source_file()
    except HTTPException:
        return DEFAULT_COLLECTION_TEMPLATE_FILENAME, _build_fallback_collection_template_content()

    return source_file.name, source_file.read_bytes()


def _build_collection_import_error(
    *,
    sheet_name: str,
    row_number: int,
    field: str | None,
    message: str,
    raw_value: Any,
) -> CollectionImportError:
    return CollectionImportError(
        sheet_name=sheet_name,
        row_number=row_number,
        field=field,
        message=message,
        raw_value=_optional_text(raw_value),
    )


def _sheet_cell(row: tuple[Any, ...], index: int) -> Any:
    if index < len(row):
        return row[index]
    return None


def _sheet_has_data(row: tuple[Any, ...]) -> bool:
    return any(_stringify_cell(value) for value in row)


def _split_collection_values(value: str | None) -> list[str]:
    if not value:
        return []

    items: list[str] = []
    seen: set[str] = set()
    for part in re.split(r"[\n,，、;/；|]+", value):
        normalized = part.strip()
        if not normalized:
            continue
        key = normalized.casefold()
        if key in seen:
            continue
        seen.add(key)
        items.append(normalized)
    return items


def _parse_collection_positive_int(value: Any, *, default: int) -> int:
    text = _optional_text(value)
    if not text:
        return default
    try:
        parsed = int(float(text))
    except ValueError:
        return default
    if parsed < 1:
        return default
    return parsed


def _resolve_collection_header_map(
    header_row: tuple[Any, ...],
    aliases_map: dict[str, set[str]],
) -> dict[str, int]:
    normalized_headers: dict[str, int] = {}
    for index, header in enumerate(header_row):
        header_text = _stringify_cell(header)
        if not header_text:
            continue
        normalized_headers.setdefault(_normalize_header(header_text), index)

    resolved: dict[str, int] = {}
    for field_name, aliases in aliases_map.items():
        match_index = next(
            (
                normalized_headers[alias]
                for alias in (_normalize_header(item) for item in aliases)
                if alias in normalized_headers
            ),
            None,
        )
        if match_index is not None:
            resolved[field_name] = match_index
    return resolved


def _sheet_row_field_value(
    row: tuple[Any, ...],
    header_map: dict[str, int],
    field_name: str,
    *,
    fallback_index: int | None = None,
) -> Any:
    index = header_map.get(field_name)
    if index is None:
        index = fallback_index
    if index is None:
        return None
    return _sheet_cell(row, index)


def _resolve_collection_sheet(workbook: Any, expected_name: str, fallback_index: int) -> Any:
    if expected_name in workbook.sheetnames:
        return workbook[expected_name]

    worksheets = workbook.worksheets
    if 0 <= fallback_index < len(worksheets):
        return worksheets[fallback_index]

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"采集表缺少工作表：{expected_name}",
    )


def _upsert_collection_qa_record(hotel_code: str, payload: QABase) -> None:
    records = _qa_store.setdefault(hotel_code, [])
    normalized_question = _normalize_text(payload.question)

    for index, existing in enumerate(records):
        if existing.qa_category != payload.qa_category:
            continue
        if _normalize_text(existing.question) != normalized_question:
            continue

        records[index] = QARecord(
            id=existing.id,
            hotel_code=hotel_code,
            source_type=existing.source_type,
            status=existing.status,
            **payload.model_dump(),
        )
        return

    records.append(build_qa_record(hotel_code, payload).model_copy(update={"source_type": "collection_excel_import"}))


def _build_collection_service_intent_code(
    intent_name: str,
    *,
    existing_codes: set[str],
) -> str:
    base = _normalize_header(intent_name)[:50]
    if not base:
        base = uuid4().hex[:8]

    raw_candidate = f"import_{base}"
    candidate = raw_candidate[:64]
    if candidate not in existing_codes:
        return candidate

    suffix_index = 2
    while True:
        suffix = f"_{suffix_index}"
        candidate = f"{raw_candidate[: max(1, 64 - len(suffix))]}{suffix}"
        if candidate not in existing_codes:
            return candidate
        suffix_index += 1


def _build_collection_service_intent_create_payload(
    *,
    intent_code: str,
    intent_name: str,
    standard_answer: str | None,
    transfer_target_name: str | None,
    transfer_target_number: str | None,
    work_order_type_id: str | None,
) -> ServiceIntentCreate:
    completion_template = (standard_answer or "").strip() or f"好的，已为您安排{intent_name}，请稍候。"
    action_type = ActionType.BROADCAST_AND_MANUAL if transfer_target_number else ActionType.BROADCAST
    return ServiceIntentCreate(
        intent_code=intent_code,
        intent_name=intent_name,
        description="来自信息采集表导入",
        example_utterances=[intent_name],
        priority=100,
        confirmation_template=f"请确认是否需要为您安排{intent_name}？",
        completion_template=completion_template,
        more_help_template="请问还需要其他帮助吗？",
        cancel_template="好的，本次需求已取消。",
        action_type=action_type,
        manual_transfer_round=None,
        transfer_target_name=transfer_target_name,
        transfer_target_number=transfer_target_number,
        work_order_type_id=work_order_type_id,
        validity_type=ValidityType.PERMANENT,
        valid_from=None,
        valid_to=None,
        execution_windows=[],
        is_enabled=True,
    )


def _build_collection_service_intent_update_payload(
    *,
    existing: ServiceIntentRead,
    intent_code: str | None,
    standard_answer: str | None,
    transfer_target_name: str | None,
    transfer_target_number: str | None,
    work_order_type_id: str | None,
) -> ServiceIntentUpdate:
    completion_template = (standard_answer or "").strip() or existing.completion_template
    action_type = ActionType.BROADCAST_AND_MANUAL if transfer_target_number else ActionType.BROADCAST
    return ServiceIntentUpdate(
        intent_code=intent_code or existing.intent_code,
        intent_name=existing.intent_name,
        description=existing.description,
        example_utterances=existing.example_utterances,
        priority=existing.priority,
        confirmation_template=existing.confirmation_template or f"请确认是否需要为您安排{existing.intent_name}？",
        completion_template=completion_template,
        more_help_template=existing.more_help_template or "请问还需要其他帮助吗？",
        cancel_template=existing.cancel_template or "好的，本次需求已取消。",
        action_type=action_type,
        manual_transfer_round=existing.manual_transfer_round,
        transfer_target_name=transfer_target_name,
        transfer_target_number=transfer_target_number,
        work_order_type_id=work_order_type_id,
        validity_type=existing.validity_type,
        valid_from=existing.valid_from,
        valid_to=existing.valid_to,
        execution_windows=existing.execution_windows,
        is_enabled=existing.is_enabled,
    )


def _import_collection_qa_sheet(
    *,
    hotel_code: str,
    sheet: Any,
    sheet_name: str,
    qa_category: QACategory,
    errors: list[CollectionImportError],
) -> tuple[int, int]:
    rows = sheet.iter_rows(values_only=True)
    header_row = next(rows, None)
    if header_row is None:
        return 0, 0
    header_map = _resolve_collection_header_map(header_row, COLLECTION_IMPORT_HEADER_ALIASES)

    processed_rows = 0
    success_count = 0
    seen_questions: set[str] = set()

    for row_number, row in enumerate(rows, start=2):
        if not _sheet_has_data(row):
            continue

        question_raw = _sheet_row_field_value(row, header_map, "question", fallback_index=0)
        question = _optional_text(question_raw)
        if not question:
            continue

        processed_rows += 1
        normalized_question = _normalize_text(question)
        if qa_category == QACategory.CONSULTATION and normalized_question:
            if normalized_question in seen_questions:
                continue
            seen_questions.add(normalized_question)

        answer_raw = _sheet_row_field_value(row, header_map, "standard_answer", fallback_index=1)
        standard_answer = _optional_text(answer_raw)
        if not standard_answer:
            errors.append(
                _build_collection_import_error(
                    sheet_name=sheet_name,
                    row_number=row_number,
                    field="standard_answer",
                    message="回复答案不能为空。",
                    raw_value=answer_raw,
                )
            )
            continue

        default_number_name_index = 2 if qa_category == QACategory.TRANSFER else None
        default_number_index = 3
        transfer_target_name = _optional_text(
            _sheet_row_field_value(
                row,
                header_map,
                "transfer_target_name",
                fallback_index=default_number_name_index,
            )
        )
        transfer_target_number = _optional_text(
            _sheet_row_field_value(
                row,
                header_map,
                "transfer_target_number",
                fallback_index=default_number_index,
            )
        )
        work_order_type_id = _optional_text(_sheet_row_field_value(row, header_map, "work_order_type_id"))
        action_type = ActionType.BROADCAST_AND_MANUAL if transfer_target_number else ActionType.BROADCAST

        try:
            payload = QABase(
                question=question,
                similar_questions=[],
                standard_answer=standard_answer,
                qa_category=qa_category,
                answer_mode=AnswerMode.FIXED_SCRIPT,
                action_type=action_type,
                manual_transfer_round=None,
                transfer_target_name=transfer_target_name,
                transfer_target_number=transfer_target_number,
                work_order_type_id=work_order_type_id,
                validity_type=ValidityType.PERMANENT,
                valid_from=None,
                valid_to=None,
                tags=[],
            )
        except ValidationError as exc:
            for error in exc.errors():
                field_name = str(error["loc"][0]) if error.get("loc") else None
                errors.append(
                    _build_collection_import_error(
                        sheet_name=sheet_name,
                        row_number=row_number,
                        field=field_name,
                        message=str(error["msg"]),
                        raw_value=_sheet_cell(row, 0 if field_name == "question" else 1),
                    )
                )
            continue

        _upsert_collection_qa_record(hotel_code, payload)
        success_count += 1

    return processed_rows, success_count


def _import_collection_service_sheet(
    *,
    hotel_code: str,
    sheet: Any,
    sheet_name: str,
    errors: list[CollectionImportError],
) -> tuple[int, int]:
    rows = sheet.iter_rows(values_only=True)
    header_row = next(rows, None)
    if header_row is None:
        return 0, 0
    header_map = _resolve_collection_header_map(header_row, COLLECTION_IMPORT_HEADER_ALIASES)

    processed_rows = 0
    success_count = 0
    service_intents = list_service_intents(hotel_code).items
    service_by_name = {_normalize_text(item.intent_name): item for item in service_intents}
    service_by_code = {_normalize_text(item.intent_code): item for item in service_intents}
    service_codes = {item.intent_code for item in service_intents}
    has_intent_code_column = "intent_code" in header_map

    for row_number, row in enumerate(rows, start=2):
        if not _sheet_has_data(row):
            continue

        intent_name_raw = _sheet_row_field_value(row, header_map, "question", fallback_index=0)
        intent_name = _optional_text(intent_name_raw)
        if not intent_name:
            continue
        intent_code = _optional_text(
            _sheet_row_field_value(row, header_map, "intent_code", fallback_index=1 if has_intent_code_column else None)
        )

        processed_rows += 1
        answer_raw = _sheet_row_field_value(
            row,
            header_map,
            "standard_answer",
            fallback_index=2 if has_intent_code_column else 1,
        )
        standard_answer = _optional_text(answer_raw)

        transfer_target_name = _optional_text(
            _sheet_row_field_value(
                row,
                header_map,
                "transfer_target_name",
                fallback_index=3 if has_intent_code_column else 2,
            )
        )
        transfer_target_number = _optional_text(
            _sheet_row_field_value(
                row,
                header_map,
                "transfer_target_number",
                fallback_index=4 if has_intent_code_column else 3,
            )
        )
        work_order_type_id = _optional_text(
            _sheet_row_field_value(
                row,
                header_map,
                "work_order_type_id",
                fallback_index=5 if has_intent_code_column else 4,
            )
        )
        required_slot_keys = _split_collection_values(
            _optional_text(
                _sheet_row_field_value(
                    row,
                    header_map,
                    "required_slot_keys",
                    fallback_index=6 if has_intent_code_column else None,
                )
            )
        )
        optional_slot_keys = _split_collection_values(
            _optional_text(
                _sheet_row_field_value(
                    row,
                    header_map,
                    "optional_slot_keys",
                    fallback_index=7 if has_intent_code_column else None,
                )
            )
        )
        slot_keys = _split_collection_values(_optional_text(_sheet_row_field_value(row, header_map, "slot_keys")))
        normalized_name = _normalize_text(intent_name)
        normalized_code = _normalize_text(intent_code or "")
        existing = service_by_code.get(normalized_code) if normalized_code else service_by_name.get(normalized_name)
        imported_intent: ServiceIntentRead | None = None

        try:
            if existing is None:
                effective_intent_code = intent_code or _build_collection_service_intent_code(
                    intent_name,
                    existing_codes=service_codes,
                )
                payload = _build_collection_service_intent_create_payload(
                    intent_code=effective_intent_code,
                    intent_name=intent_name,
                    standard_answer=standard_answer,
                    transfer_target_name=transfer_target_name,
                    transfer_target_number=transfer_target_number,
                    work_order_type_id=work_order_type_id,
                )
                created = create_service_intent(hotel_code, payload)
                imported_intent = created
                service_by_name[normalized_name] = created
                service_by_code[_normalize_text(created.intent_code)] = created
                service_codes.add(created.intent_code)
            else:
                payload = _build_collection_service_intent_update_payload(
                    existing=existing,
                    intent_code=intent_code,
                    standard_answer=standard_answer,
                    transfer_target_name=transfer_target_name,
                    transfer_target_number=transfer_target_number,
                    work_order_type_id=work_order_type_id,
                )
                updated = update_service_intent(hotel_code, existing.id, payload)
                imported_intent = updated
                service_by_name[normalized_name] = updated
                service_by_code[_normalize_text(updated.intent_code)] = updated
                service_codes.add(updated.intent_code)
        except (HTTPException, ValidationError) as exc:
            errors.append(
                _build_collection_import_error(
                    sheet_name=sheet_name,
                    row_number=row_number,
                    field="intent_name",
                    message=str(getattr(exc, "detail", exc)),
                    raw_value=intent_name,
                )
            )
            continue

        should_bind_slots = bool(required_slot_keys or optional_slot_keys or slot_keys)
        if imported_intent is not None and should_bind_slots:
            try:
                ensure_service_intent_slot_bindings_from_hotel_preset(
                    hotel_code,
                    service_intent_id=imported_intent.id,
                    service_intent_name=imported_intent.intent_name,
                    service_intent_code=imported_intent.intent_code,
                    preferred_slot_keys=slot_keys or None,
                    required_slot_keys=required_slot_keys or None,
                    optional_slot_keys=optional_slot_keys or None,
                )
            except HTTPException as exc:
                errors.append(
                    _build_collection_import_error(
                        sheet_name=sheet_name,
                        row_number=row_number,
                        field="slot_keys",
                        message=str(getattr(exc, "detail", exc)),
                        raw_value=_sheet_row_field_value(row, header_map, "slot_keys"),
                    )
                )
                continue

        success_count += 1

    return processed_rows, success_count


def _import_collection_item_catalog_sheet(
    *,
    hotel_code: str,
    sheet: Any,
) -> tuple[int, int]:
    rows = sheet.iter_rows(values_only=True)
    header_row = next(rows, None)
    if header_row is None:
        return 0, 0

    header_map = _resolve_collection_header_map(header_row, COLLECTION_ITEM_IMPORT_HEADER_ALIASES)
    processed_rows = 0
    success_count = 0
    existing_items = list_item_catalog(hotel_code).items
    item_by_name = {_normalize_text(item.item_name): item for item in existing_items}
    seen_item_names: set[str] = set()

    for row in rows:
        if not _sheet_has_data(row):
            continue

        item_name_raw = _sheet_row_field_value(row, header_map, "item_name", fallback_index=0)
        item_name = _optional_text(item_name_raw)
        if not item_name:
            continue

        normalized_item_name = _normalize_text(item_name)
        if not normalized_item_name:
            continue
        if normalized_item_name in seen_item_names:
            continue
        seen_item_names.add(normalized_item_name)

        processed_rows += 1
        aliases = _split_collection_values(
            _optional_text(_sheet_row_field_value(row, header_map, "aliases", fallback_index=1))
        )
        guide_script = _optional_text(_sheet_row_field_value(row, header_map, "guide_script", fallback_index=2))
        option_values = _split_collection_values(
            _optional_text(_sheet_row_field_value(row, header_map, "option_values", fallback_index=3))
        )
        default_quantity = _parse_collection_positive_int(
            _sheet_row_field_value(row, header_map, "default_quantity", fallback_index=4),
            default=1,
        )
        max_quantity = _parse_collection_positive_int(
            _sheet_row_field_value(row, header_map, "max_quantity", fallback_index=5),
            default=default_quantity,
        )
        if max_quantity < default_quantity:
            max_quantity = default_quantity

        over_limit_script = _optional_text(
            _sheet_row_field_value(row, header_map, "over_limit_script", fallback_index=6)
        )
        if not over_limit_script:
            over_limit_script = f"抱歉，{item_name}单次最多可送 {max_quantity} 份。"

        out_of_stock_script = _optional_text(
            _sheet_row_field_value(row, header_map, "out_of_stock_script", fallback_index=7)
        )
        if not out_of_stock_script:
            out_of_stock_script = f"抱歉，当前{item_name}暂时缺货，我可以帮您联系人工处理。"

        option_prompt = "我们有{options}，请问您要哪一种？" if option_values else None

        payload = ItemCatalogCreate(
            item_name=item_name,
            aliases=aliases,
            guide_script=guide_script,
            guide_trigger_mode="first_hit_always",
            option_values=option_values,
            option_prompt=option_prompt,
            default_quantity=default_quantity,
            max_quantity=max_quantity,
            over_limit_script=over_limit_script,
            out_of_stock_script=out_of_stock_script,
            is_enabled=True,
        )

        existing_item = item_by_name.get(normalized_item_name)
        if existing_item is None:
            created = create_item_catalog_item(hotel_code, payload)
            item_by_name[normalized_item_name] = created
            success_count += 1
            continue

        updated = update_item_catalog_item(
            hotel_code,
            existing_item.id,
            ItemCatalogUpdate(**payload.model_dump()),
        )
        item_by_name[normalized_item_name] = updated
        success_count += 1

    return processed_rows, success_count


async def import_collection_form_from_excel(
    hotel_code: str,
    upload_file: UploadFile,
) -> CollectionImportResponse:
    file_name = upload_file.filename or DEFAULT_COLLECTION_TEMPLATE_FILENAME
    file_suffix = Path(file_name).suffix.lower()

    if file_suffix not in SUPPORTED_EXCEL_SUFFIXES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="当前仅支持导入 .xlsx/.xlsm Excel 文件。",
        )

    file_content = await upload_file.read()
    if not file_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="上传文件为空，请检查 Excel 内容后重试。",
        )

    try:
        workbook = load_workbook(filename=BytesIO(file_content), read_only=True, data_only=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Excel 文件读取失败，请确认文件未损坏且使用标准模板。",
        ) from exc

    try:
        consultation_sheet = _resolve_collection_sheet(workbook, COLLECTION_SHEET_CONSULTATION, 1)
        service_sheet = _resolve_collection_sheet(workbook, COLLECTION_SHEET_SERVICE, 2)
        transfer_sheet = _resolve_collection_sheet(workbook, COLLECTION_SHEET_TRANSFER, 3)
        item_catalog_sheet = None
        if COLLECTION_SHEET_ITEM_CATALOG in workbook.sheetnames:
            item_catalog_sheet = workbook[COLLECTION_SHEET_ITEM_CATALOG]
        elif len(workbook.worksheets) > 4:
            item_catalog_sheet = workbook.worksheets[4]
        errors: list[CollectionImportError] = []

        consultation_rows, consultation_success = _import_collection_qa_sheet(
            hotel_code=hotel_code,
            sheet=consultation_sheet,
            sheet_name=consultation_sheet.title,
            qa_category=QACategory.CONSULTATION,
            errors=errors,
        )
        service_rows, service_success = _import_collection_service_sheet(
            hotel_code=hotel_code,
            sheet=service_sheet,
            sheet_name=service_sheet.title,
            errors=errors,
        )
        transfer_rows, transfer_success = _import_collection_qa_sheet(
            hotel_code=hotel_code,
            sheet=transfer_sheet,
            sheet_name=transfer_sheet.title,
            qa_category=QACategory.TRANSFER,
            errors=errors,
        )
        item_catalog_rows = 0
        item_catalog_success = 0
        if item_catalog_sheet is not None:
            item_catalog_rows, item_catalog_success = _import_collection_item_catalog_sheet(
                hotel_code=hotel_code,
                sheet=item_catalog_sheet,
            )

        total_rows = consultation_rows + service_rows + transfer_rows + item_catalog_rows
        _persist_knowledge_state()
        failure_count = len({(item.sheet_name, item.row_number) for item in errors})
        success_count = consultation_success + service_success + transfer_success + item_catalog_success

        return CollectionImportResponse(
            total_rows=total_rows,
            success_count=success_count,
            failure_count=failure_count,
            consultation_success_count=consultation_success,
            transfer_success_count=transfer_success,
            service_success_count=service_success,
            item_catalog_success_count=item_catalog_success,
            errors=errors,
        )
    finally:
        workbook.close()


def create_qa_pair(hotel_code: str, payload: QACreate) -> QARead:
    record = build_qa_record(hotel_code, payload)
    _qa_store.setdefault(hotel_code, []).append(record)
    _persist_knowledge_state()
    return record


def get_qa_pair(hotel_code: str, qa_id: str) -> QARecord:
    for item in _qa_store.get(hotel_code, []):
        if item.id == qa_id:
            return item

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="QA pair not found.")


def update_qa_pair(hotel_code: str, qa_id: str, payload: QAUpdate) -> QARead:
    items = _qa_store.get(hotel_code, [])

    for index, item in enumerate(items):
        if item.id == qa_id:
            updated = QARecord(
                id=item.id,
                hotel_code=hotel_code,
                source_type=item.source_type,
                status=item.status,
                **payload.model_dump(),
            )
            items[index] = updated
            _persist_knowledge_state()
            return updated

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="QA pair not found.")


def delete_qa_pair(hotel_code: str, qa_id: str) -> None:
    items = _qa_store.get(hotel_code, [])
    filtered = [item for item in items if item.id != qa_id]

    if len(filtered) == len(items):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="QA pair not found.")

    _qa_store[hotel_code] = filtered
    _persist_knowledge_state()


def set_qa_status(hotel_code: str, qa_id: str, status_value: KnowledgeStatus) -> QARead:
    items = _qa_store.get(hotel_code, [])

    for index, item in enumerate(items):
        if item.id == qa_id:
            updated = item.model_copy(update={"status": status_value})
            items[index] = updated
            _persist_knowledge_state()
            return updated

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="QA pair not found.")


async def upload_document(hotel_code: str, upload_file: UploadFile) -> DocumentRead:
    file_content = await upload_file.read()
    storage_dir = _ensure_document_storage() / hotel_code
    storage_dir.mkdir(parents=True, exist_ok=True)

    document_id = str(uuid4())
    safe_name = upload_file.filename or "unnamed-document"
    stored_path = storage_dir / f"{document_id}_{safe_name}"
    stored_path.write_bytes(file_content)

    document_record = build_document_record(
        hotel_code=hotel_code,
        document_name=safe_name,
        document_type=_document_type_from_name(safe_name),
        size_bytes=len(file_content),
        content_preview=_build_preview(safe_name, file_content),
        storage_path=str(stored_path),
    ).model_copy(update={"id": document_id})

    _document_store.setdefault(hotel_code, []).append(document_record)
    extracted_text = _extract_document_text(safe_name, file_content)
    _upsert_document_chunk_index(hotel_code, document_record, extracted_text)
    _persist_knowledge_state()
    return get_document(hotel_code, document_id)


def import_document_from_url(hotel_code: str, payload: DocumentUrlImportPayload) -> DocumentRead:
    normalized_url = _validate_import_url(payload.url)
    raw_content, page_title, normalized_text = _fetch_web_page(normalized_url)

    storage_dir = _ensure_document_storage() / hotel_code
    storage_dir.mkdir(parents=True, exist_ok=True)

    document_id = str(uuid4())
    document_name = _build_web_document_name(normalized_url, page_title)
    stored_path = storage_dir / f"{document_id}_{document_name}"
    stored_path.write_bytes(raw_content)

    preview = normalized_text[:200]
    document_record = (
        build_document_record(
            hotel_code=hotel_code,
            document_name=document_name,
            document_type="html",
            size_bytes=len(raw_content),
            content_preview=preview,
            storage_path=str(stored_path),
        )
        .model_copy(
            update={
                "id": document_id,
                "source_type": "web_import",
            }
        )
    )

    _document_store.setdefault(hotel_code, []).append(document_record)
    _set_document_override_text(hotel_code, document_id, normalized_text)
    _upsert_document_chunk_index(hotel_code, document_record, normalized_text)
    _persist_knowledge_state()
    return get_document(hotel_code, document_id)


def list_documents(hotel_code: str) -> DocumentListResponse:
    items = _document_store.get(hotel_code, [])
    return DocumentListResponse(items=items, total=len(items))


def retrieve_document_chunks_for_query(
    hotel_code: str,
    query: str,
    *,
    limit: int = 5,
    min_score: float = 0.24,
) -> list[tuple[DocumentChunkRecord, float]]:
    normalized_query = query.strip()
    if not normalized_query:
        return []

    _ensure_document_chunk_index_for_hotel(hotel_code)
    object_alias_groups_normalized = _object_alias_groups_normalized_for_hotel(hotel_code)
    object_group_labels = _object_group_labels_for_hotel(hotel_code)
    object_query_expansion_templates = _object_query_expansion_templates_for_hotel(hotel_code)

    expanded_queries = _build_query_expansion_candidates(
        normalized_query,
        object_alias_groups_normalized=object_alias_groups_normalized,
        object_query_expansion_templates=object_query_expansion_templates,
        object_group_labels=object_group_labels,
    )
    if not expanded_queries:
        expanded_queries = [normalized_query]

    query_signals = _build_query_signals(
        normalized_query,
        object_alias_groups_normalized=object_alias_groups_normalized,
    )
    hotel_chunks = _document_chunk_store.get(hotel_code, [])
    if not hotel_chunks:
        return []

    hotel_vectors = _document_chunk_vector_store.setdefault(hotel_code, {})
    hotel_embeddings = _document_chunk_embedding_store.setdefault(hotel_code, {})
    hotel_facts = _document_chunk_fact_store.setdefault(hotel_code, {})
    hotel_topics = _document_chunk_topic_store.setdefault(hotel_code, {})

    query_embedding_by_expanded_query: dict[str, list[float]] = {}
    try:
        query_embeddings = _build_bailian_embeddings(expanded_queries)
    except RuntimeError as exc:
        logger.warning("Failed to build Bailian query embeddings, fallback to local retrieval scoring: %s", exc)
        query_embeddings = None
    if query_embeddings is not None:
        for expanded_query, query_embedding in zip(expanded_queries, query_embeddings):
            if query_embedding:
                query_embedding_by_expanded_query[expanded_query] = query_embedding

    base_scores: dict[str, float] = {}
    chunk_map: dict[str, DocumentChunkRecord] = {}

    for index, expanded_query in enumerate(expanded_queries):
        expanded_vector = _text_vector(expanded_query)
        expanded_ngrams = _build_ngrams(expanded_query)
        if not expanded_vector and not expanded_ngrams:
            continue

        query_weight = 1.0 if index == 0 else max(0.72, 0.94 - 0.05 * index)

        for chunk in hotel_chunks:
            chunk_map[chunk.id] = chunk

            chunk_facts = hotel_facts.get(chunk.id)
            if chunk_facts is None:
                chunk_facts = _extract_chunk_facts(
                    chunk.content,
                    object_alias_groups_normalized=object_alias_groups_normalized,
                )
                hotel_facts[chunk.id] = chunk_facts

            chunk_topics = hotel_topics.get(chunk.id)
            if chunk_topics is None:
                detected_topics = {fact["object_group"] for fact in chunk_facts if fact.get("object_group")}
                if not detected_topics:
                    detected_topics = _detect_groups(_normalize_text(chunk.content), object_alias_groups_normalized)
                chunk_topics = sorted(detected_topics)
                hotel_topics[chunk.id] = chunk_topics

            chunk_vector = hotel_vectors.get(chunk.id)
            if chunk_vector is None:
                chunk_vector = _text_vector(
                    _build_structured_fact_index_text(
                        chunk.content,
                        chunk_facts,
                        object_group_labels=object_group_labels,
                    )
                )
                hotel_vectors[chunk.id] = chunk_vector

            vector_score = _cosine_similarity(expanded_vector, chunk_vector) if expanded_vector else 0.0
            semantic_vector_score = _cosine_similarity_dense(
                query_embedding_by_expanded_query.get(expanded_query, []),
                hotel_embeddings.get(chunk.id, []),
            )
            text_score = _score_text_match(expanded_query, chunk.content)
            chunk_tags = _effective_chunk_tags(hotel_code, chunk.id)
            tag_score = _chunk_tag_match_score(expanded_query, chunk_tags)
            overlap_ratio = 0.0
            if expanded_ngrams:
                chunk_ngrams = _build_ngrams(chunk.content)
                if chunk_ngrams:
                    overlap_ratio = len(expanded_ngrams & chunk_ngrams) / len(expanded_ngrams)

            lexical_score = max(vector_score, text_score, overlap_ratio, tag_score)
            if semantic_vector_score > 0:
                hybrid_dense_score = min(1.0, semantic_vector_score * 0.78 + lexical_score * 0.22)
                raw_score = max(lexical_score, hybrid_dense_score)
            else:
                raw_score = lexical_score

            if tag_score >= 0.72:
                raw_score = min(1.0, raw_score + 0.08)
            elif tag_score >= 0.52:
                raw_score = min(1.0, raw_score + 0.04)
            weighted_score = raw_score * query_weight

            previous = base_scores.get(chunk.id, 0.0)
            if weighted_score > previous:
                base_scores[chunk.id] = weighted_score

    results: list[tuple[DocumentChunkRecord, float]] = []
    for chunk_id, base_score in base_scores.items():
        chunk = chunk_map[chunk_id]
        chunk_facts = hotel_facts.get(chunk_id, [])
        chunk_topics = set(hotel_topics.get(chunk_id, []))
        reranked_score = _topic_aware_rerank_score(
            query_signals=query_signals,
            chunk_content=chunk.content,
            base_score=base_score,
            chunk_facts=chunk_facts,
            chunk_topics=chunk_topics,
        )
        if reranked_score < min_score:
            continue
        results.append((chunk, round(reranked_score, 4)))

    results.sort(key=lambda item: item[1], reverse=True)
    if not results:
        return []

    top_score = results[0][1]
    threshold_ratio = 0.76 if query_signals["object_groups"] else 0.72
    dynamic_threshold = max(min_score, round(top_score * threshold_ratio, 4))
    filtered = [item for item in results if item[1] >= dynamic_threshold]
    return filtered[: max(1, limit)]


def get_rag_retrieval_profile() -> dict[str, Any]:
    provider = _embedding_provider()

    if provider == EMBEDDING_PROVIDER_BAILIAN:
        model_name = str(
            getattr(settings, "bailian_embedding_model", "text-embedding-v4") or "text-embedding-v4"
        ).strip()
        dimension = _embedding_dimension()
        if _is_bailian_embedding_enabled():
            return {
                "retrieval_mode": "hybrid_semantic",
                "embedding_provider": EMBEDDING_PROVIDER_BAILIAN,
                "embedding_model": model_name,
                "embedding_dimension": dimension,
            }
        return {
            "retrieval_mode": "local_fallback",
            "embedding_provider": EMBEDDING_PROVIDER_LOCAL,
            "embedding_model": "char-ngram-local",
            "embedding_dimension": None,
        }

    return {
        "retrieval_mode": "local_lexical",
        "embedding_provider": EMBEDDING_PROVIDER_LOCAL,
        "embedding_model": "char-ngram-local",
        "embedding_dimension": None,
    }


def detect_query_object_groups(hotel_code: str, query: str) -> set[str]:
    return _detect_groups(_normalize_text(query), _object_alias_groups_normalized_for_hotel(hotel_code))


def detect_chunk_object_groups(hotel_code: str, content: str) -> set[str]:
    normalized_content = _normalize_text(content)
    if not normalized_content:
        return set()

    object_alias_groups_normalized = _object_alias_groups_normalized_for_hotel(hotel_code)
    groups = _detect_groups(normalized_content, object_alias_groups_normalized)
    if groups:
        return groups

    facts = _extract_chunk_facts(content, object_alias_groups_normalized=object_alias_groups_normalized)
    return {fact["object_group"] for fact in facts if fact.get("object_group")}


def get_document_chunk_effective_tags(hotel_code: str, chunk_id: str) -> list[str]:
    return _effective_chunk_tags(hotel_code, chunk_id)


def _build_document_chunk_tag_read(
    *,
    chunk: DocumentChunkRecord,
    auto_tags: list[str],
    llm_tags: list[str],
    manual_tags: list[str],
) -> DocumentChunkTagRead:
    # Keep manual intent explicit: when effective tag count reaches limit, preserve manual tags first.
    effective_tags = _sanitize_chunk_tags([*manual_tags, *llm_tags, *auto_tags])
    return DocumentChunkTagRead(
        chunk_id=chunk.id,
        hotel_code=chunk.hotel_code,
        document_id=chunk.document_id,
        document_name=chunk.document_name,
        chunk_index=chunk.chunk_index,
        content_preview=chunk.content_preview,
        auto_tags=auto_tags,
        llm_tags=llm_tags,
        manual_tags=manual_tags,
        effective_tags=effective_tags,
    )


def _find_document_chunk(hotel_code: str, document_id: str, chunk_id: str) -> DocumentChunkRecord:
    target_chunk = next(
        (
            item
            for item in _document_chunk_store.get(hotel_code, [])
            if item.id == chunk_id and item.document_id == document_id
        ),
        None,
    )
    if target_chunk is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="文档片段不存在。")
    return target_chunk


def list_document_chunk_tags(hotel_code: str, document_id: str) -> DocumentChunkTagListResponse:
    _ = get_document(hotel_code, document_id)
    _ensure_document_chunk_index_for_hotel(hotel_code)
    object_alias_groups_normalized = _object_alias_groups_normalized_for_hotel(hotel_code)
    object_group_labels = _object_group_labels_for_hotel(hotel_code)
    hotel_facts = _document_chunk_fact_store.setdefault(hotel_code, {})
    hotel_topics = _document_chunk_topic_store.setdefault(hotel_code, {})
    chunks = sorted(
        [item for item in _document_chunk_store.get(hotel_code, []) if item.document_id == document_id],
        key=lambda item: item.chunk_index,
    )
    hotel_auto_tags = _document_chunk_auto_tag_store.setdefault(hotel_code, {})
    hotel_llm_tags = _document_chunk_llm_tag_store.setdefault(hotel_code, {})
    hotel_manual_tags = _document_chunk_manual_tag_store.setdefault(hotel_code, {})

    items: list[DocumentChunkTagRead] = []
    for chunk in chunks:
        chunk_facts = hotel_facts.get(chunk.id)
        if chunk_facts is None:
            chunk_facts = _extract_chunk_facts(
                chunk.content,
                object_alias_groups_normalized=object_alias_groups_normalized,
            )
            hotel_facts[chunk.id] = chunk_facts

        chunk_topics = set(hotel_topics.get(chunk.id, []))
        if not chunk_topics:
            chunk_topics = {fact["object_group"] for fact in chunk_facts if fact.get("object_group")}
            if not chunk_topics:
                chunk_topics = _detect_groups(_normalize_text(chunk.content), object_alias_groups_normalized)
            hotel_topics[chunk.id] = sorted(chunk_topics)

        auto_tags_exists = chunk.id in hotel_auto_tags
        auto_tags = _sanitize_chunk_tags(hotel_auto_tags.get(chunk.id, []))
        if not auto_tags_exists:
            auto_tags = _build_chunk_auto_tags(
                content=chunk.content,
                chunk_facts=chunk_facts,
                chunk_topics=chunk_topics,
                object_group_labels=object_group_labels,
            )
        llm_tags = _sanitize_chunk_tags(hotel_llm_tags.get(chunk.id, []))
        manual_tags = _sanitize_chunk_tags(hotel_manual_tags.get(chunk.id, []))
        hotel_auto_tags[chunk.id] = auto_tags
        if llm_tags:
            hotel_llm_tags[chunk.id] = llm_tags
        else:
            hotel_llm_tags.pop(chunk.id, None)
        if manual_tags:
            hotel_manual_tags[chunk.id] = manual_tags
        else:
            hotel_manual_tags.pop(chunk.id, None)
        items.append(_build_document_chunk_tag_read(chunk=chunk, auto_tags=auto_tags, llm_tags=llm_tags, manual_tags=manual_tags))

    return DocumentChunkTagListResponse(items=items, total=len(items))


def update_document_chunk_tags(
    hotel_code: str,
    document_id: str,
    chunk_id: str,
    payload: DocumentChunkTagUpdate,
) -> DocumentChunkTagRead:
    _ = get_document(hotel_code, document_id)
    _ensure_document_chunk_index_for_hotel(hotel_code)
    target_chunk = _find_document_chunk(hotel_code, document_id, chunk_id)

    hotel_auto_tags = _document_chunk_auto_tag_store.setdefault(hotel_code, {})
    hotel_llm_tags = _document_chunk_llm_tag_store.setdefault(hotel_code, {})
    hotel_manual_tags = _document_chunk_manual_tag_store.setdefault(hotel_code, {})
    manual_tags = _sanitize_chunk_tags(payload.tags)
    if manual_tags:
        hotel_manual_tags[chunk_id] = manual_tags
    else:
        hotel_manual_tags.pop(chunk_id, None)

    auto_tags = _sanitize_chunk_tags(hotel_auto_tags.get(chunk_id, []))
    llm_tags = _sanitize_chunk_tags(hotel_llm_tags.get(chunk_id, []))
    hotel_auto_tags[chunk_id] = auto_tags
    if llm_tags:
        hotel_llm_tags[chunk_id] = llm_tags
    else:
        hotel_llm_tags.pop(chunk_id, None)
    _persist_knowledge_state()

    return _build_document_chunk_tag_read(
        chunk=target_chunk,
        auto_tags=auto_tags,
        llm_tags=llm_tags,
        manual_tags=manual_tags,
    )


def delete_document_chunk_tag(
    hotel_code: str,
    document_id: str,
    chunk_id: str,
    payload: DocumentChunkTagDelete,
) -> DocumentChunkTagRead:
    _ = get_document(hotel_code, document_id)
    _ensure_document_chunk_index_for_hotel(hotel_code)
    target_chunk = _find_document_chunk(hotel_code, document_id, chunk_id)

    normalized_tag = _normalize_text(payload.tag)
    if not normalized_tag:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="标签不能为空。")

    hotel_auto_tags = _document_chunk_auto_tag_store.setdefault(hotel_code, {})
    hotel_llm_tags = _document_chunk_llm_tag_store.setdefault(hotel_code, {})
    hotel_manual_tags = _document_chunk_manual_tag_store.setdefault(hotel_code, {})

    source_to_store = {
        DocumentChunkTagDeleteSource.AUTO: hotel_auto_tags,
        DocumentChunkTagDeleteSource.LLM: hotel_llm_tags,
        DocumentChunkTagDeleteSource.MANUAL: hotel_manual_tags,
    }
    if payload.source == DocumentChunkTagDeleteSource.EFFECTIVE:
        for source, target_store in source_to_store.items():
            current_tags = _sanitize_chunk_tags(target_store.get(chunk_id, []))
            remained_tags = [item for item in current_tags if _normalize_text(item) != normalized_tag]
            if source == DocumentChunkTagDeleteSource.AUTO:
                target_store[chunk_id] = remained_tags
            elif remained_tags:
                target_store[chunk_id] = remained_tags
            else:
                target_store.pop(chunk_id, None)
    else:
        target_store = source_to_store[payload.source]
        current_tags = _sanitize_chunk_tags(target_store.get(chunk_id, []))
        remained_tags = [item for item in current_tags if _normalize_text(item) != normalized_tag]
        if payload.source == DocumentChunkTagDeleteSource.AUTO:
            target_store[chunk_id] = remained_tags
        elif remained_tags:
            target_store[chunk_id] = remained_tags
        else:
            target_store.pop(chunk_id, None)

    auto_tags = _sanitize_chunk_tags(hotel_auto_tags.get(chunk_id, []))
    llm_tags = _sanitize_chunk_tags(hotel_llm_tags.get(chunk_id, []))
    manual_tags = _sanitize_chunk_tags(hotel_manual_tags.get(chunk_id, []))
    _persist_knowledge_state()
    return _build_document_chunk_tag_read(
        chunk=target_chunk,
        auto_tags=auto_tags,
        llm_tags=llm_tags,
        manual_tags=manual_tags,
    )


def llm_label_document_chunk_tags(
    hotel_code: str,
    document_id: str,
    payload: DocumentChunkTagLlmLabelPayload,
) -> DocumentChunkTagLlmLabelResponse:
    _ = get_document(hotel_code, document_id)
    _ensure_document_chunk_index_for_hotel(hotel_code)
    chunks = sorted(
        [item for item in _document_chunk_store.get(hotel_code, []) if item.document_id == document_id],
        key=lambda item: item.chunk_index,
    )
    hotel_auto_tags = _document_chunk_auto_tag_store.setdefault(hotel_code, {})
    hotel_llm_tags = _document_chunk_llm_tag_store.setdefault(hotel_code, {})
    hotel_manual_tags = _document_chunk_manual_tag_store.setdefault(hotel_code, {})

    items: list[DocumentChunkTagRead] = []
    updated_chunks = 0
    failed_chunks = 0

    for chunk in chunks:
        llm_result = extract_document_chunk_tags_with_llm(chunk.content)
        previous_llm_tags = _sanitize_chunk_tags(hotel_llm_tags.get(chunk.id, []))
        next_llm_tags = _sanitize_chunk_tags(llm_result.tags)

        # Decouple label maintenance from unstable LLM calls:
        # if this round has model/provider error, keep existing labels unchanged.
        if llm_result.error is None:
            if payload.overwrite or not previous_llm_tags:
                if next_llm_tags:
                    hotel_llm_tags[chunk.id] = next_llm_tags
                else:
                    hotel_llm_tags.pop(chunk.id, None)
                if next_llm_tags != previous_llm_tags:
                    updated_chunks += 1
        else:
            failed_chunks += 1
            logger.warning(
                "LLM chunk tag labeling failed, keep previous labels. hotel=%s document_id=%s chunk_id=%s strategy=%s error=%s",
                hotel_code,
                document_id,
                chunk.id,
                llm_result.strategy,
                llm_result.error,
            )

        llm_tags = _sanitize_chunk_tags(hotel_llm_tags.get(chunk.id, []))

        auto_tags = _sanitize_chunk_tags(hotel_auto_tags.get(chunk.id, []))
        manual_tags = _sanitize_chunk_tags(hotel_manual_tags.get(chunk.id, []))
        items.append(
            _build_document_chunk_tag_read(
                chunk=chunk,
                auto_tags=auto_tags,
                llm_tags=llm_tags,
                manual_tags=manual_tags,
            )
        )

    _persist_knowledge_state()
    return DocumentChunkTagLlmLabelResponse(
        document_id=document_id,
        total_chunks=len(chunks),
        updated_chunks=updated_chunks,
        failed_chunks=failed_chunks,
        items=items,
    )


def get_document(hotel_code: str, document_id: str) -> DocumentRecord:
    for item in _document_store.get(hotel_code, []):
        if item.id == document_id:
            return item

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")


def _read_document_bytes(document: DocumentRecord) -> bytes:
    try:
        return Path(document.storage_path).read_bytes()
    except OSError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Document file not found.",
        ) from exc


def _get_document_override_text(hotel_code: str, document_id: str) -> str | None:
    return _document_content_override_store.get(hotel_code, {}).get(document_id)


def _set_document_override_text(hotel_code: str, document_id: str, content: str) -> None:
    overrides = _document_content_override_store.setdefault(hotel_code, {})
    overrides[document_id] = content
    _persist_knowledge_state()


def get_document_content(hotel_code: str, document_id: str) -> DocumentContentRead:
    document = get_document(hotel_code, document_id)
    override_text = _get_document_override_text(hotel_code, document_id)

    if override_text is not None:
        return DocumentContentRead(
            document_id=document.id,
            hotel_code=document.hotel_code,
            document_name=document.document_name,
            content=override_text,
            is_edited=True,
        )

    file_content = _read_document_bytes(document)
    text = _extract_document_text(document.document_name, file_content)
    return DocumentContentRead(
        document_id=document.id,
        hotel_code=document.hotel_code,
        document_name=document.document_name,
        content=text,
        is_edited=False,
    )


def update_document_content(hotel_code: str, document_id: str, content: str) -> DocumentContentRead:
    document = get_document(hotel_code, document_id)
    normalized_content = content.strip()

    if not normalized_content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Document content cannot be empty.",
        )

    _set_document_override_text(hotel_code, document_id, normalized_content)
    _upsert_document_chunk_index(hotel_code, document, normalized_content)

    for index, item in enumerate(_document_store.get(hotel_code, [])):
        if item.id == document_id:
            _document_store[hotel_code][index] = item.model_copy(
                update={"content_preview": normalized_content[:200]}
            )
            break

    _persist_knowledge_state()

    return DocumentContentRead(
        document_id=document.id,
        hotel_code=document.hotel_code,
        document_name=document.document_name,
        content=normalized_content,
        is_edited=True,
    )


def clean_document_content_by_llm(hotel_code: str, document_id: str) -> DocumentContentRead:
    current_content = get_document_content(hotel_code, document_id)
    normalized_current = current_content.content.strip()
    if not normalized_current:
        logger.warning(
            "Skip document cleaning because content is empty. hotel=%s document_id=%s document_name=%s",
            hotel_code,
            document_id,
            current_content.document_name,
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="当前文档内容为空，无法执行清洗。")

    logger.info(
        "Start document LLM cleaning. hotel=%s document_id=%s document_name=%s content_len=%s",
        hotel_code,
        document_id,
        current_content.document_name,
        len(normalized_current),
    )

    try:
        clean_result = clean_document_text_with_llm(
            document_name=current_content.document_name,
            document_text=normalized_current,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "Document LLM cleaning crashed. hotel=%s document_id=%s document_name=%s",
            hotel_code,
            document_id,
            current_content.document_name,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"大模型清洗调用异常：{exc}",
        ) from exc

    logger.info(
        "Document LLM cleaning result. hotel=%s document_id=%s strategy=%s provider=%s model=%s error=%s",
        hotel_code,
        document_id,
        clean_result.strategy,
        clean_result.provider,
        clean_result.model,
        clean_result.error,
    )
    cleaned_content = clean_result.cleaned_text.strip()
    if not cleaned_content:
        logger.error(
            "Document LLM cleaning returned empty result. hotel=%s document_id=%s strategy=%s provider=%s model=%s error=%s",
            hotel_code,
            document_id,
            clean_result.strategy,
            clean_result.provider,
            clean_result.model,
            clean_result.error,
        )
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="大模型清洗结果为空，请稍后重试。")

    if not _is_clean_result_effective(normalized_current, cleaned_content):
        rule_cleaned = _rule_clean_document_text(normalized_current)
        if _is_clean_result_effective(normalized_current, rule_cleaned):
            logger.warning(
                "LLM cleaning effect is weak, switched to rule-cleaned result. hotel=%s document_id=%s strategy=%s provider=%s model=%s",
                hotel_code,
                document_id,
                clean_result.strategy,
                clean_result.provider,
                clean_result.model,
            )
            cleaned_content = rule_cleaned
        else:
            logger.warning(
                "LLM cleaning effect is weak and rule fallback is also limited. hotel=%s document_id=%s strategy=%s provider=%s model=%s",
                hotel_code,
                document_id,
                clean_result.strategy,
                clean_result.provider,
                clean_result.model,
            )

    if clean_result.error and cleaned_content == normalized_current:
        rule_cleaned = _rule_clean_document_text(normalized_current)
        if rule_cleaned and rule_cleaned != normalized_current:
            logger.warning(
                "LLM cleaning failed, fallback to rule cleaning. hotel=%s document_id=%s strategy=%s provider=%s model=%s error=%s",
                hotel_code,
                document_id,
                clean_result.strategy,
                clean_result.provider,
                clean_result.model,
                clean_result.error,
            )
            return update_document_content(hotel_code, document_id, rule_cleaned)

        logger.error(
            "LLM cleaning failed without effective fallback. hotel=%s document_id=%s strategy=%s provider=%s model=%s error=%s",
            hotel_code,
            document_id,
            clean_result.strategy,
            clean_result.provider,
            clean_result.model,
            clean_result.error,
        )
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "大模型清洗失败："
                f"{clean_result.error or 'unknown_error'}"
                f"（provider={clean_result.provider or 'unknown'}"
                f", model={clean_result.model or 'unknown'}"
                f", strategy={clean_result.strategy}）"
            ),
        )

    logger.info(
        "Document LLM cleaning succeeded. hotel=%s document_id=%s cleaned_len=%s",
        hotel_code,
        document_id,
        len(cleaned_content),
    )
    return update_document_content(hotel_code, document_id, cleaned_content)


def delete_document(hotel_code: str, document_id: str) -> None:
    items = _document_store.get(hotel_code, [])
    document = get_document(hotel_code, document_id)

    try:
        Path(document.storage_path).unlink(missing_ok=True)
    except OSError:
        pass

    _document_store[hotel_code] = [item for item in items if item.id != document_id]
    hotel_chunks = _document_chunk_store.setdefault(hotel_code, [])
    removed_chunk_ids = [item.id for item in hotel_chunks if item.document_id == document_id]
    _document_chunk_store[hotel_code] = [item for item in hotel_chunks if item.document_id != document_id]
    hotel_vectors = _document_chunk_vector_store.setdefault(hotel_code, {})
    hotel_embeddings = _document_chunk_embedding_store.setdefault(hotel_code, {})
    hotel_facts = _document_chunk_fact_store.setdefault(hotel_code, {})
    hotel_topics = _document_chunk_topic_store.setdefault(hotel_code, {})
    hotel_auto_tags = _document_chunk_auto_tag_store.setdefault(hotel_code, {})
    hotel_llm_tags = _document_chunk_llm_tag_store.setdefault(hotel_code, {})
    hotel_manual_tags = _document_chunk_manual_tag_store.setdefault(hotel_code, {})
    for chunk_id in removed_chunk_ids:
        hotel_vectors.pop(chunk_id, None)
        hotel_embeddings.pop(chunk_id, None)
        hotel_facts.pop(chunk_id, None)
        hotel_topics.pop(chunk_id, None)
        hotel_auto_tags.pop(chunk_id, None)
        hotel_llm_tags.pop(chunk_id, None)
        hotel_manual_tags.pop(chunk_id, None)
    _document_chunk_index_version_store.setdefault(hotel_code, {}).pop(document_id, None)
    _document_chunk_index_signature_store.setdefault(hotel_code, {}).pop(document_id, None)
    _draft_store[hotel_code] = [
        item for item in _draft_store.get(hotel_code, []) if item.source_document_id != document_id
    ]
    _document_content_override_store.setdefault(hotel_code, {}).pop(document_id, None)
    _persist_knowledge_state()


def list_drafts(hotel_code: str) -> DraftListResponse:
    items = [item for item in _draft_store.get(hotel_code, []) if item.status != DraftStatus.DELETED]
    return DraftListResponse(items=items, total=len(items))


def create_external_draft(
    hotel_code: str,
    *,
    source_document_id: str,
    source_document_name: str,
    question: str,
    standard_answer: str,
    tags: list[str] | None = None,
) -> DraftRead:
    existing = next(
        (
            item
            for item in _draft_store.get(hotel_code, [])
            if item.source_document_id == source_document_id
            and item.question == question
            and item.status != DraftStatus.DELETED
        ),
        None,
    )

    if existing is not None:
        return existing

    record = build_draft_record(
        hotel_code=hotel_code,
        source_document_id=source_document_id,
        source_document_name=source_document_name,
        question=question,
        standard_answer=standard_answer,
        tags=tags,
    )
    _draft_store.setdefault(hotel_code, []).append(record)
    _touch_document_draft_count(hotel_code, source_document_id)
    _persist_knowledge_state()
    return record


def update_draft(hotel_code: str, draft_id: str, payload: DraftUpdate) -> DraftRead:
    items = _draft_store.get(hotel_code, [])

    for index, item in enumerate(items):
        if item.id == draft_id:
            updated = item.model_copy(update=payload.model_dump())
            items[index] = updated
            _persist_knowledge_state()
            return updated

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft not found.")


def delete_draft(hotel_code: str, draft_id: str) -> None:
    items = _draft_store.get(hotel_code, [])

    for index, item in enumerate(items):
        if item.id == draft_id:
            items[index] = item.model_copy(update={"status": DraftStatus.DELETED})
            _touch_document_draft_count(hotel_code, item.source_document_id)
            _persist_knowledge_state()
            return

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft not found.")


def extract_document_drafts(hotel_code: str, document_id: str) -> DraftListResponse:
    document = get_document(hotel_code, document_id)
    override_text = _get_document_override_text(hotel_code, document_id)

    if override_text is not None:
        rule_pairs = _split_question_answer_pairs(
            document.document_name,
            override_text,
            max_pairs=None,
        )
        llm_max_pairs_hint = max(LLM_EXTRACT_PAIRS_HINT, len(rule_pairs))
        llm_result = extract_document_qa_pairs(
            document.document_name,
            override_text,
            max_pairs=llm_max_pairs_hint,
        )
        extracted_pairs = _merge_pairs(llm_result.pairs, rule_pairs, max_pairs=None) if llm_result.pairs else rule_pairs
    else:
        file_content = _read_document_bytes(document)
        suffix = Path(document.document_name).suffix.lower()

        answer_only_facts: list[str] = []
        if suffix in SUPPORTED_EXCEL_SUFFIXES:
            answer_only_facts = _extract_excel_answer_only_facts(file_content)

        if answer_only_facts:
            llm_fact_pairs = _extract_pairs_from_answer_facts_with_llm(
                document.document_name,
                answer_only_facts,
            )
            rule_pairs = _split_question_answer_pairs(
                document.document_name,
                "\n".join(answer_only_facts),
                max_pairs=None,
            )
            extracted_pairs = _merge_pairs(
                llm_fact_pairs,
                rule_pairs,
                max_pairs=None,
            )
            extracted_pairs = _polish_pairs_with_llm(document.document_name, extracted_pairs)
        else:
            text = _extract_document_text(document.document_name, file_content)
            rule_pairs = _split_question_answer_pairs(
                document.document_name,
                text,
                max_pairs=None,
            )
            llm_max_pairs_hint = max(LLM_EXTRACT_PAIRS_HINT, len(rule_pairs))
            llm_result = extract_document_qa_pairs(
                document.document_name,
                text,
                max_pairs=llm_max_pairs_hint,
            )

            if llm_result.pairs:
                extracted_pairs = _merge_pairs(
                    llm_result.pairs,
                    rule_pairs,
                    max_pairs=None,
                )
            else:
                extracted_pairs = rule_pairs

    preserved_drafts = [
        draft
        for draft in _draft_store.get(hotel_code, [])
        if not (
            draft.source_document_id == document_id and draft.status == DraftStatus.PENDING_REVIEW
        )
    ]

    new_drafts = [
        build_draft_record(
            hotel_code=hotel_code,
            source_document_id=document_id,
            source_document_name=document.document_name,
            question=question,
            standard_answer=answer,
            tags=[document.document_type],
        )
        for question, answer in extracted_pairs
    ]

    _draft_store[hotel_code] = preserved_drafts + new_drafts

    for index, item in enumerate(_document_store.get(hotel_code, [])):
        if item.id == document_id:
            _document_store[hotel_code][index] = item.model_copy(
                update={
                    "parse_status": DocumentParseStatus.EXTRACTED,
                    "draft_count": len(new_drafts),
                }
            )
            break

    _persist_knowledge_state()

    return DraftListResponse(items=new_drafts, total=len(new_drafts))


def publish_draft(hotel_code: str, draft_id: str) -> QARead:
    items = _draft_store.get(hotel_code, [])

    for index, item in enumerate(items):
        if item.id == draft_id:
            if item.status == DraftStatus.DELETED:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Draft already deleted.")
            if item.status == DraftStatus.PUBLISHED:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Draft already published.")

            return _publish_draft_record(hotel_code, items, index, item)

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Draft not found.")


def publish_drafts_batch(hotel_code: str, draft_ids: list[str]) -> DraftBatchPublishResponse:
    normalized_ids = [draft_id.strip() for draft_id in draft_ids if isinstance(draft_id, str) and draft_id.strip()]

    if not normalized_ids:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="draft_ids 不能为空。",
        )

    items = _draft_store.get(hotel_code, [])
    id_to_index = {item.id: index for index, item in enumerate(items)}
    unique_ids = list(dict.fromkeys(normalized_ids))
    published_items: list[QARead] = []
    failures: list[DraftBatchPublishFailure] = []

    for draft_id in unique_ids:
        index = id_to_index.get(draft_id)
        if index is None:
            failures.append(DraftBatchPublishFailure(draft_id=draft_id, reason="not_found"))
            continue

        item = items[index]
        if item.status == DraftStatus.DELETED:
            failures.append(DraftBatchPublishFailure(draft_id=draft_id, reason="deleted"))
            continue
        if item.status == DraftStatus.PUBLISHED:
            failures.append(DraftBatchPublishFailure(draft_id=draft_id, reason="already_published"))
            continue

        qa_record = _publish_draft_record(hotel_code, items, index, item)
        published_items.append(qa_record)

    return DraftBatchPublishResponse(
        success_count=len(published_items),
        failure_count=len(failures),
        published_items=published_items,
        failures=failures,
    )


def _publish_draft_record(
    hotel_code: str,
    items: list[DraftRecord],
    index: int,
    item: DraftRecord,
) -> QARead:
    qa_payload = QABase(
        question=item.question,
        similar_questions=[],
        standard_answer=item.standard_answer,
        qa_category=QACategory.CONSULTATION,
        answer_mode=item.answer_mode,
        action_type=item.action_type,
        manual_transfer_round=None,
        transfer_target_name=None,
        transfer_target_number=None,
        work_order_type_id=None,
        validity_type="permanent",
        valid_from=None,
        valid_to=None,
        tags=item.tags,
    )
    qa_record = build_qa_record(hotel_code, qa_payload).model_copy(
        update={
            "source_type": "document_extract",
            "status": KnowledgeStatus.PUBLISHED,
        }
    )
    _qa_store.setdefault(hotel_code, []).append(qa_record)
    items[index] = item.model_copy(update={"status": DraftStatus.PUBLISHED})
    _touch_document_draft_count(hotel_code, item.source_document_id)
    _persist_knowledge_state()
    return qa_record
