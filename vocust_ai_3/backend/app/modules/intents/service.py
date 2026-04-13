from fastapi import HTTPException, status

from app.schemas.intent import IntentCreate, IntentListResponse, IntentRead, IntentRecord, IntentUpdate, build_intent_record
from app.storage.state_store import get_state_store, model_dump_jsonable

_intent_store: dict[str, list[IntentRecord]] = {
    "demo-hotel": [
        IntentRecord(
            id="intent-demo-001",
            hotel_code="demo-hotel",
            intent_name="咨询类",
            intent_type="consultation",
            description="酒店政策、信息、规则类咨询",
            example_utterances=["wifi 密码是多少", "早餐几点开始"],
            priority=10,
            confidence_threshold=75,
            handler_type="consultation",
            is_enabled=True,
        ),
        IntentRecord(
            id="intent-demo-002",
            hotel_code="demo-hotel",
            intent_name="送物",
            intent_type="service",
            description="需要送水、拖鞋、毛巾等物品",
            example_utterances=["送两瓶水", "帮我拿拖鞋"],
            priority=20,
            confidence_threshold=72,
            handler_type="service",
            is_enabled=True,
        ),
    ]
}

_STATE_STORE = get_state_store()
_INTENTS_STATE_NAMESPACE = "intents"
_INTENTS_STATE_KEY = "intent_store"


def _hydrate_intent_state() -> None:
    global _intent_store
    raw_store = _STATE_STORE.load_json(_INTENTS_STATE_NAMESPACE, _INTENTS_STATE_KEY, default=None)
    if not isinstance(raw_store, dict):
        return

    loaded_store: dict[str, list[IntentRecord]] = {}
    for hotel_code, items in raw_store.items():
        if not isinstance(hotel_code, str) or not isinstance(items, list):
            continue
        parsed_items: list[IntentRecord] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            try:
                parsed_items.append(IntentRecord(**item))
            except Exception:
                continue
        loaded_store[hotel_code] = parsed_items

    _intent_store = loaded_store


def _persist_intent_state() -> None:
    _STATE_STORE.save_json(_INTENTS_STATE_NAMESPACE, _INTENTS_STATE_KEY, model_dump_jsonable(_intent_store))


_hydrate_intent_state()


def list_intents(hotel_code: str) -> IntentListResponse:
    items = _intent_store.get(hotel_code, [])
    return IntentListResponse(items=items, total=len(items))


def create_intent(hotel_code: str, payload: IntentCreate) -> IntentRead:
    record = build_intent_record(hotel_code, payload)
    _intent_store.setdefault(hotel_code, []).append(record)
    _persist_intent_state()
    return record


def get_intent(hotel_code: str, intent_id: str) -> IntentRecord:
    for item in _intent_store.get(hotel_code, []):
        if item.id == intent_id:
            return item

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Intent not found.")


def update_intent(hotel_code: str, intent_id: str, payload: IntentUpdate) -> IntentRead:
    items = _intent_store.get(hotel_code, [])

    for index, item in enumerate(items):
        if item.id == intent_id:
            updated = IntentRecord(id=item.id, hotel_code=hotel_code, **payload.model_dump())
            items[index] = updated
            _persist_intent_state()
            return updated

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Intent not found.")


def delete_intent(hotel_code: str, intent_id: str) -> None:
    items = _intent_store.get(hotel_code, [])
    filtered = [item for item in items if item.id != intent_id]

    if len(filtered) == len(items):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Intent not found.")

    _intent_store[hotel_code] = filtered
    _persist_intent_state()
