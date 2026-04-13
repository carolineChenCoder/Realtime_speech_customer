"""
Lightweight service slot-filling handler.

Handles 服务 intents (deliver_items, repair, etc.) directly from Qwen-Omni
extracted slots, without going through the vocust_ai_2 backend.

Flow:
  1. Qwen-Omni extracts intent + items[{name, amount}] + time
  2. If all items have amounts + time present → immediate completion
  3. If any item missing amount → ask for that item's quantity
  4. User answers → fill slot → next missing or complete
"""
import logging
import re
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

# Chinese number map for parsing follow-up answers
_CN_NUM = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _parse_chinese_number(s: str) -> Optional[int]:
    s = s.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    if s in _CN_NUM:
        return _CN_NUM[s]
    if len(s) == 2 and s[0] == "十" and s[1] in _CN_NUM:
        return 10 + _CN_NUM[s[1]]
    if len(s) == 2 and s[1] == "十" and s[0] in _CN_NUM:
        return _CN_NUM[s[0]] * 10
    return None


def _extract_quantity_from_text(text: str) -> Optional[int]:
    """Try to extract a quantity number from a short user reply."""
    cleaned = re.sub(r"[\s，。！？、,.!?;:]+", "", text)
    cleaned = re.sub(r"^(?:嗯+|哦+|好的|好|那就|那|就|要|来|给我|帮我|想要?|需要)", "", cleaned)
    if not cleaned:
        return None
    m = re.match(r"^([零一二两三四五六七八九十\d]+)\s*(?:瓶|双|个|根|份|条|包|杯|张|支|件)", cleaned)
    if m:
        return _parse_chinese_number(m.group(1))
    m = re.match(r"^([零一二两三四五六七八九十\d]+)$", cleaned)
    if m:
        return _parse_chinese_number(m.group(1))
    return None


def _extract_time_from_text(text: str) -> Optional[str]:
    """Try to extract a time expression from a short user reply."""
    cleaned = re.sub(r"[\s，。！？、,.!?;:]+", "", text)
    cleaned = re.sub(r"^(?:嗯+|哦+|好的|好|那就|那|就|要)", "", cleaned)
    if not cleaned:
        return None
    patterns = [
        r"(现在|马上|立刻|尽快|越快越好)",
        r"((?:上午|下午|晚上|今天|明天|中午)?[零一二两三四五六七八九十\d]{1,2}[点时:：][零一二两三四五六七八九十半\d]*分?)",
        r"(\d{1,2}[点时:：]\d{0,2}分?)",
        r"(半小时后|一小时后|\d+分钟后|\d+小时后)",
        r"(等一下|等会儿?|待会儿?|稍后|一会儿?)",
    ]
    for p in patterns:
        m = re.search(p, cleaned)
        if m:
            return m.group(1)
    if len(cleaned) <= 8:
        return cleaned
    return None


@dataclass
class ItemSlot:
    """One item in a delivery request."""
    name: str
    amount: Optional[int] = None


class ServiceHandler:
    """
    Lightweight slot-filling for service intents.
    Supports multiple items, each tracked with its own quantity.
    """

    def __init__(self):
        self._items: list[ItemSlot] = []
        self._time: Optional[str] = None
        self._device: Optional[str] = None  # for repair
        self._asking: Optional[str] = None   # "amount:毛巾" / "time" / "item" / "device"
        self._active = False
        self._service_type: Optional[str] = None

    @property
    def in_service_flow(self) -> bool:
        return self._active

    # ── Keywords for repair detection ──

    _REPAIR_KEYWORDS = ("维修", "修", "坏了", "不工作", "不能用", "故障", "漏水", "报修")

    def _is_repair_request(self, text: str) -> bool:
        return any(kw in text for kw in self._REPAIR_KEYWORDS)

    def _can_extract_current_slot(self, text: str, items: list[dict],
                                  time: Optional[str]) -> bool:
        """Check if the user's text can fill the slot we're currently asking for."""
        asking = self._asking
        if not asking:
            return False

        if asking.startswith("amount:"):
            item_name = asking[len("amount:"):]
            # Check Omni extracted amount for this item
            for it in items:
                if it.get("name") == item_name and it.get("amount") is not None:
                    return True
            # Check if text contains a number
            return _extract_quantity_from_text(text) is not None

        if asking == "time":
            if time:
                return True
            return _extract_time_from_text(text) is not None

        if asking == "item":
            if items:
                return True
            # Short text likely naming an item
            cleaned = re.sub(r"[\s，。！？、,.!?;:]+", "", text)
            return 1 <= len(cleaned) <= 10

        if asking == "device":
            if items:  # Omni might put device in items
                return True
            cleaned = re.sub(r"[\s，。！？、]+", "", text)
            return 1 <= len(cleaned) <= 10

        return False

    # ── Public entry point ──

    def handle(self, text: str, intent: str, items: list[dict] = None,
               device: Optional[str] = None, time: Optional[str] = None) -> Optional[str]:
        items = items or []

        # If in slot filling, try to extract the expected answer first.
        # Only abort if extraction fails AND intent is clearly not service-related.
        if self._active and self._asking:
            if intent == "服务" or intent == "_slot_answer":
                # Clearly still in service context
                return self._handle_answer(text, items, time)

            # Intent is not 服务 — but user might still be answering our question
            # (e.g. "下午六点" might be classified as 咨询/其他 by Omni)
            # Try to extract the slot we're asking for; if it works, stay in flow.
            if self._can_extract_current_slot(text, items, time):
                logger.info("[ServiceHandler] intent=%r but text matches slot %r, staying in flow",
                            intent, self._asking)
                return self._handle_answer(text, items, time)

            # Truly switched topic
            logger.info("[ServiceHandler] user switched to intent=%r, aborting", intent)
            self.reset()
            return None

        if intent == "服务":
            return self._start_service(text, items, device, time)

        self.reset()
        return None

    # ── Start a new service ──

    def _start_service(self, text: str, items: list[dict],
                       device: Optional[str], time: Optional[str]) -> str:
        self._active = True
        self._time = time

        if self._is_repair_request(text):
            self._service_type = "repair"
            self._device = device
            # If Omni put device name in items instead
            if not self._device and items:
                self._device = items[0].get("name")
        else:
            self._service_type = "deliver"
            for it in items:
                name = it.get("name")
                if name:
                    self._items.append(ItemSlot(name=name, amount=it.get("amount")))

        logger.info("[ServiceHandler] start %s: items=%s device=%s time=%s",
                    self._service_type,
                    [(i.name, i.amount) for i in self._items],
                    self._device, self._time)
        return self._next_question_or_complete()

    # ── Handle slot-filling answer ──

    def _handle_answer(self, text: str, items: list[dict], time: Optional[str]) -> str:
        asking = self._asking
        self._asking = None

        if asking and asking.startswith("amount:"):
            # Answering quantity for a specific item
            item_name = asking[len("amount:"):]
            # Try Omni items first (user might say "两条毛巾")
            omni_amt = None
            for it in items:
                if it.get("name") == item_name and it.get("amount") is not None:
                    omni_amt = it["amount"]
                    break
            extracted = omni_amt or _extract_quantity_from_text(text)
            if extracted:
                for slot in self._items:
                    if slot.name == item_name:
                        slot.amount = extracted
                        break

        elif asking == "time":
            extracted = time or _extract_time_from_text(text)
            if extracted:
                self._time = extracted
            skip_words = ("不用", "不需要", "跳过", "没有", "算了", "不要", "直接送")
            cleaned = re.sub(r"[\s，。！？]+", "", text)
            if any(w in cleaned for w in skip_words):
                self._time = "马上"

        elif asking == "item":
            # User telling us what items they want
            if items:
                for it in items:
                    name = it.get("name")
                    if name:
                        self._items.append(ItemSlot(name=name, amount=it.get("amount")))
            else:
                # Regex fallback: extract item name from text
                cleaned = re.sub(r"[\s，。！？、,.!?;:]+", "", text)
                cleaned = re.sub(r"^(?:嗯+|好的|好|要|来|送|帮我送|给我|想要?|需要|我要|请)", "", cleaned)
                cleaned = re.sub(r"^[零一二两三四五六七八九十\d]+\s*(?:瓶|双|个|根|份|条|包|杯|张|支|件)?", "", cleaned)
                if cleaned and 1 <= len(cleaned) <= 10:
                    self._items.append(ItemSlot(name=cleaned, amount=None))

        elif asking == "device":
            self._device = device
            if not self._device:
                cleaned = re.sub(r"[\s，。！？、]+", "", text)
                cleaned = re.sub(r"^(?:嗯+|好的|好|是|就是)", "", cleaned)
                if cleaned and len(cleaned) <= 10:
                    self._device = cleaned

        return self._next_question_or_complete()

    # ── Decide next step ──

    def _next_question_or_complete(self) -> str:
        if self._service_type == "deliver":
            # Need at least one item
            if not self._items:
                self._asking = "item"
                return "请问您需要什么物品？"

            # Check each item for missing quantity
            for slot in self._items:
                if slot.amount is None:
                    self._asking = f"amount:{slot.name}"
                    return f"请问您需要几份{slot.name}？"

            # Optional: time
            if not self._time:
                self._asking = "time"
                return "请问什么时候需要送到？如果现在就要可以说马上。"

            return self._complete_deliver()

        elif self._service_type == "repair":
            if not self._device:
                self._asking = "device"
                return "请问需要维修什么设备？"

            if not self._time:
                self._asking = "time"
                return f"请问什么时候方便上门维修{self._device}？如果现在就可以说马上。"

            return self._complete_repair()

        return "好的，已收到您的需求。"

    # ── Completion messages ──

    def _format_items(self) -> str:
        """Format all items into natural Chinese, e.g. '2份毛巾、3瓶水、1份浴巾'"""
        parts = []
        for slot in self._items:
            amt = slot.amount if slot.amount else 1
            parts.append(f"{amt}份{slot.name}")
        return "、".join(parts)

    def _complete_deliver(self) -> str:
        items_str = self._format_items()
        time = self._time

        if time in ("马上", "现在", "立刻", "尽快", "越快越好"):
            msg = f"好的，马上帮您送{items_str}到您房间，请稍等。"
        else:
            msg = f"好的，{time}帮您送{items_str}到您房间，请稍等。"

        logger.info("[ServiceHandler] complete: %s", msg)
        self.reset()
        return msg

    def _complete_repair(self) -> str:
        device = self._device
        time = self._time

        if time in ("马上", "现在", "立刻", "尽快", "越快越好"):
            msg = f"好的，马上安排工程部上门维修{device}，请稍等。"
        else:
            msg = f"好的，{time}安排工程部上门维修{device}，请稍等。"

        logger.info("[ServiceHandler] complete: %s", msg)
        self.reset()
        return msg

    def reset(self):
        self._items = []
        self._time = None
        self._device = None
        self._asking = None
        self._active = False
        self._service_type = None
