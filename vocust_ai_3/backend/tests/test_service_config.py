import copy
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from app.main import app
from app.modules.service_config import service as service_config

client = TestClient(app)

BASE_SERVICE_INTENTS = copy.deepcopy(service_config._service_intent_store.get("demo-hotel", []))
BASE_SLOT_DEFINITIONS = copy.deepcopy(service_config._slot_definition_store.get("demo-hotel", []))
BASE_INTENT_SLOT_BINDINGS = copy.deepcopy(service_config._intent_slot_binding_store.get("demo-hotel", []))
BASE_ITEM_CATALOG = copy.deepcopy(service_config._item_catalog_store.get("demo-hotel", []))
BASE_RETRIEVAL_STRATEGY = copy.deepcopy(service_config._retrieval_strategy_store.get("demo-hotel"))


@pytest.fixture(autouse=True)
def reset_demo_hotel_service_config_state() -> None:
    service_config._service_intent_store["demo-hotel"] = copy.deepcopy(BASE_SERVICE_INTENTS)
    service_config._slot_definition_store["demo-hotel"] = copy.deepcopy(BASE_SLOT_DEFINITIONS)
    service_config._intent_slot_binding_store["demo-hotel"] = copy.deepcopy(BASE_INTENT_SLOT_BINDINGS)
    service_config._item_catalog_store["demo-hotel"] = copy.deepcopy(BASE_ITEM_CATALOG)
    if BASE_RETRIEVAL_STRATEGY is not None:
        service_config._retrieval_strategy_store["demo-hotel"] = copy.deepcopy(BASE_RETRIEVAL_STRATEGY)


def auth_headers(hotel_code: str = "demo-hotel") -> dict[str, str]:
    response = client.post(
        "/api/v1/auth/login",
        json={"email": "demo@vocust.ai", "password": "Demo@123456"},
    )
    token = response.json()["access_token"]
    return {"Authorization": f"Bearer {token}", "X-Hotel-Code": hotel_code}


def test_list_service_config_defaults() -> None:
    service_intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers())
    bindings_response = client.get("/api/v1/service-config/bindings", headers=auth_headers())
    items_response = client.get("/api/v1/service-config/items", headers=auth_headers())

    assert service_intents_response.status_code == 200
    assert service_intents_response.json()["total"] >= 2
    first_intent = service_intents_response.json()["items"][0]
    assert "action_type" in first_intent
    assert "validity_type" in first_intent
    assert "work_order_type_id" in first_intent
    assert "execution_windows" in first_intent
    assert slots_response.status_code == 200
    assert slots_response.json()["total"] >= 4
    assert bindings_response.status_code == 200
    assert bindings_response.json()["total"] >= 2
    assert items_response.status_code == 200
    assert items_response.json()["total"] >= 2


def test_create_update_and_delete_service_config_entities() -> None:
    create_intent_response = client.post(
        "/api/v1/service-config/intents",
        headers=auth_headers(),
        json={
            "intent_code": "laundry",
            "intent_name": "洗衣",
            "description": "收衣、送洗和归还衣物。",
            "example_utterances": ["我要洗衣服", "帮我把衣服拿去洗"],
            "priority": 40,
            "confirmation_template": "好的，已为您记录 {summary}，请确认是否安排洗衣。",
            "completion_template": "好的，洗衣需求已登记，请稍候。",
            "more_help_template": "请问还需要其他帮助吗？",
            "cancel_template": "好的，本次洗衣需求已取消。",
            "is_enabled": True,
        },
    )
    assert create_intent_response.status_code == 201
    service_intent_id = create_intent_response.json()["id"]
    assert create_intent_response.json()["action_type"] == "broadcast"
    assert create_intent_response.json()["validity_type"] == "permanent"
    assert create_intent_response.json()["execution_windows"] == []

    update_intent_response = client.put(
        f"/api/v1/service-config/intents/{service_intent_id}",
        headers=auth_headers(),
        json={
            "intent_code": "laundry",
            "intent_name": "洗衣服务",
            "description": "收衣、送洗和归还衣物。",
            "example_utterances": ["我要洗衣服"],
            "priority": 45,
            "confirmation_template": "请确认是否安排洗衣：{summary}",
            "completion_template": "洗衣需求已为您安排。",
            "more_help_template": "还需要我继续帮您处理其他事情吗？",
            "cancel_template": "好的，本次洗衣服务已取消。",
            "execution_windows": [
                {
                    "rule_name": "周末转人工",
                    "mode": "manual_transfer",
                    "weekdays": [6, 7],
                    "start_time": "00:00",
                    "end_time": "23:59",
                    "priority": 10,
                    "is_enabled": True,
                }
            ],
            "is_enabled": True,
        },
    )
    assert update_intent_response.status_code == 200
    assert update_intent_response.json()["intent_name"] == "洗衣服务"
    assert update_intent_response.json()["execution_windows"][0]["mode"] == "manual_transfer"

    create_slot_response = client.post(
        "/api/v1/service-config/slots",
        headers=auth_headers(),
        json={
            "slot_key": "pickup_time",
            "slot_name": "取衣时间",
            "slot_type": "datetime",
            "is_multi_value": False,
            "default_value": None,
            "enum_options": [],
            "allow_llm_guess": True,
            "validation_rules": [],
            "follow_up_prompt": "请问希望什么时候上门取衣？",
            "clarify_prompt": "请再确认一下具体取衣时间。",
            "confirm_label": "取衣时间",
            "is_enabled": True,
        },
    )
    assert create_slot_response.status_code == 201
    slot_id = create_slot_response.json()["id"]

    create_binding_response = client.post(
        "/api/v1/service-config/bindings",
        headers=auth_headers(),
        json={
            "service_intent_id": service_intent_id,
            "slot_id": slot_id,
            "display_order": 1,
            "is_required": True,
            "override_default_value": None,
            "override_follow_up_prompt": "请问希望几点上门取衣？",
            "override_clarify_prompt": None,
            "override_validation_rules": [],
            "is_enabled": True,
        },
    )
    assert create_binding_response.status_code == 201
    binding_id = create_binding_response.json()["id"]

    create_item_response = client.post(
        "/api/v1/service-config/items",
        headers=auth_headers(),
        json={
            "item_name": "洗衣袋",
            "aliases": ["洗衣包装袋"],
            "guide_script": None,
            "option_values": ["小号", "大号"],
            "option_prompt": "我们有{options}，请问您要哪一种？",
            "default_quantity": 1,
            "max_quantity": 2,
            "over_limit_script": "抱歉，洗衣袋单次最多可送 2 个。",
            "out_of_stock_script": "抱歉，当前洗衣袋暂时缺货，我可以帮您联系前台。",
            "is_enabled": True,
        },
    )
    assert create_item_response.status_code == 201
    item_id = create_item_response.json()["id"]
    assert create_item_response.json()["guide_script"] is None
    assert create_item_response.json()["guide_trigger_mode"] == "first_hit_always"
    assert create_item_response.json()["option_values"] == ["小号", "大号"]

    get_binding_response = client.get(
        "/api/v1/service-config/bindings",
        headers=auth_headers(),
        params={"service_intent_id": service_intent_id},
    )
    assert get_binding_response.status_code == 200
    assert get_binding_response.json()["total"] == 1

    delete_slot_response = client.delete(
        f"/api/v1/service-config/slots/{slot_id}",
        headers=auth_headers(),
    )
    assert delete_slot_response.status_code == 204

    get_binding_after_delete_response = client.get(
        "/api/v1/service-config/bindings",
        headers=auth_headers(),
        params={"service_intent_id": service_intent_id},
    )
    assert get_binding_after_delete_response.status_code == 200
    assert get_binding_after_delete_response.json()["total"] == 0

    delete_item_response = client.delete(
        f"/api/v1/service-config/items/{item_id}",
        headers=auth_headers(),
    )
    assert delete_item_response.status_code == 204

    delete_intent_response = client.delete(
        f"/api/v1/service-config/intents/{service_intent_id}",
        headers=auth_headers(),
    )
    assert delete_intent_response.status_code == 204

    get_deleted_binding_response = client.get(
        f"/api/v1/service-config/bindings/{binding_id}",
        headers=auth_headers(),
    )
    assert get_deleted_binding_response.status_code == 404


def test_get_and_update_retrieval_strategy_config() -> None:
    get_response = client.get("/api/v1/service-config/retrieval-strategy", headers=auth_headers())
    assert get_response.status_code == 200
    get_payload = get_response.json()

    assert get_payload["focus_guard_enabled"] is True
    assert get_payload["existence_consistency_guard_enabled"] is True
    assert "wifi" in get_payload["object_alias_groups"]
    assert "swimming_pool" in get_payload["object_alias_groups"]
    assert "wifi" in get_payload["object_query_expansion_templates"]
    assert "breakfast" in get_payload["object_query_expansion_templates"]
    assert "deliver_items.placement_location" in get_payload["service_slot_follow_up_templates"]

    update_payload = {
        "focus_guard_enabled": False,
        "existence_consistency_guard_enabled": True,
        "object_alias_groups": {
            "swimming_pool": ["泳池", "游泳池", "恒温泳池"],
            "parking": ["停车场", "停车位"],
        },
        "object_group_labels": {
            "swimming_pool": "泳池服务",
            "parking": "停车服务",
        },
        "object_query_expansion_templates": {
            "swimming_pool": {
                "general": ["酒店是否有泳池", "泳池是否开放"],
                "time": ["泳池开放时间"],
            },
            "parking": {
                "price": ["停车怎么收费"],
            },
        },
        "existence_query_markers": ["有吗", "有没有", "是否提供"],
        "existence_negative_prefixes": ["没有", "不提供", "暂无"],
        "existence_positive_prefixes": ["有", "提供", "开放"],
        "existence_positive_hints": ["开放时间", "可使用"],
        "service_slot_follow_up_templates": {
            "deliver_items.placement_location": ["请告诉我放置位置。"],
            "deliver_items.delivery_time": ["请告诉我送达时间。"],
        },
        "service_slot_clarify_templates": {
            "deliver_items.placement_location": ["抱歉没听清，麻烦再说一下放置位置。"],
        },
    }

    update_response = client.put(
        "/api/v1/service-config/retrieval-strategy",
        headers=auth_headers(),
        json=update_payload,
    )
    assert update_response.status_code == 200
    updated_payload = update_response.json()

    assert updated_payload["focus_guard_enabled"] is False
    assert updated_payload["object_alias_groups"]["swimming_pool"] == ["泳池", "游泳池", "恒温泳池"]
    assert updated_payload["object_query_expansion_templates"]["parking"]["price"] == ["停车怎么收费"]
    assert updated_payload["existence_positive_hints"] == ["开放时间", "可使用"]
    assert updated_payload["service_slot_follow_up_templates"]["deliver_items.delivery_time"] == ["请告诉我送达时间。"]
    assert updated_payload["service_slot_clarify_templates"]["deliver_items.placement_location"] == [
        "抱歉没听清，麻烦再说一下放置位置。"
    ]


def test_get_hotel_industry_preset_preview() -> None:
    response = client.get(
        "/api/v1/service-config/industry-presets/hotel",
        headers=auth_headers(),
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["industry_code"] == "hotel"

    intents_by_code = {item["intent_code"]: item for item in payload["intents"]}
    assert "laundry_service_request" in intents_by_code
    assert "dryer_service_request" in intents_by_code
    assert "deliver_items" in intents_by_code
    assert "reserve_room" in intents_by_code

    deliver_slots = {slot["slot_key"]: slot for slot in intents_by_code["deliver_items"]["slots"]}
    assert deliver_slots["delivery_time"]["is_required_default"] is False
    assert deliver_slots["placement_location"]["is_required_default"] is False

    reserve_room_slot_keys = {slot["slot_key"] for slot in intents_by_code["reserve_room"]["slots"]}
    assert reserve_room_slot_keys == {"check_in_date", "check_out_date", "guest_count", "contact_phone"}


def test_apply_hotel_industry_preset_selected_and_idempotent() -> None:
    apply_payload = {
        "intents": [
            {
                "intent_code": "deliver_items",
                "enabled": True,
                "slot_selections": [
                    {"slot_key": "item_name", "enabled": True, "is_required": True},
                    {"slot_key": "quantity", "enabled": True, "is_required": True},
                    {"slot_key": "delivery_time", "enabled": True, "is_required": True},
                    {"slot_key": "placement_location", "enabled": True, "is_required": True},
                ],
            },
            {
                "intent_code": "laundry_service_request",
                "enabled": True,
                "slot_selections": [
                    {"slot_key": "laundry_service_mode", "enabled": True, "is_required": True},
                    {"slot_key": "request_time", "enabled": True, "is_required": False},
                    {"slot_key": "target_room_number", "enabled": True, "is_required": False},
                ],
            },
            {
                "intent_code": "reserve_room",
                "enabled": True,
                "slot_selections": [
                    {"slot_key": "check_in_date", "enabled": True, "is_required": True},
                    {"slot_key": "check_out_date", "enabled": True, "is_required": True},
                    {"slot_key": "guest_count", "enabled": True, "is_required": True},
                    {"slot_key": "contact_phone", "enabled": True, "is_required": True},
                ],
            },
        ]
    }

    first_apply_response = client.post(
        "/api/v1/service-config/industry-presets/hotel/apply",
        headers=auth_headers(),
        json=apply_payload,
    )
    assert first_apply_response.status_code == 200
    first_payload = first_apply_response.json()
    assert first_payload["industry_code"] == "hotel"
    assert first_payload["applied_intent_count"] == 3
    assert first_payload["created_intent_count"] >= 2
    assert first_payload["created_binding_count"] >= 8

    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    intent_items = intents_response.json()["items"]
    intent_by_code = {item["intent_code"]: item for item in intent_items}
    assert "laundry_service_request" in intent_by_code
    assert "reserve_room" in intent_by_code
    assert "deliver_items" in intent_by_code

    slots_response = client.get("/api/v1/service-config/slots", headers=auth_headers())
    assert slots_response.status_code == 200
    slot_by_key = {item["slot_key"]: item for item in slots_response.json()["items"]}
    assert "laundry_service_mode" in slot_by_key
    assert "check_in_date" in slot_by_key
    assert "contact_phone" in slot_by_key

    bindings_response = client.get("/api/v1/service-config/bindings", headers=auth_headers())
    assert bindings_response.status_code == 200
    binding_items = bindings_response.json()["items"]

    deliver_intent_id = intent_by_code["deliver_items"]["id"]
    delivery_time_slot_id = slot_by_key["delivery_time"]["id"]
    placement_location_slot_id = slot_by_key["placement_location"]["id"]

    deliver_binding_by_slot_id = {
        item["slot_id"]: item
        for item in binding_items
        if item["service_intent_id"] == deliver_intent_id and item["is_enabled"]
    }
    assert deliver_binding_by_slot_id[delivery_time_slot_id]["is_required"] is True
    assert deliver_binding_by_slot_id[placement_location_slot_id]["is_required"] is True

    second_apply_response = client.post(
        "/api/v1/service-config/industry-presets/hotel/apply",
        headers=auth_headers(),
        json=apply_payload,
    )
    assert second_apply_response.status_code == 200
    second_payload = second_apply_response.json()
    assert second_payload["applied_intent_count"] == 3
    assert second_payload["created_intent_count"] == 0
    assert second_payload["created_slot_count"] == 0
    assert second_payload["created_binding_count"] == 0


def test_applied_preset_intent_uses_summary_templates() -> None:
    apply_payload = {
        "intents": [
            {
                "intent_code": "deliver_room_card",
                "enabled": True,
                "slot_selections": [
                    {"slot_key": "card_count", "enabled": True, "is_required": True},
                    {"slot_key": "dropoff_location", "enabled": True, "is_required": True},
                ],
            },
        ]
    }

    apply_response = client.post(
        "/api/v1/service-config/industry-presets/hotel/apply",
        headers=auth_headers(),
        json=apply_payload,
    )
    assert apply_response.status_code == 200

    intents_response = client.get("/api/v1/service-config/intents", headers=auth_headers())
    assert intents_response.status_code == 200
    intent_by_code = {item["intent_code"]: item for item in intents_response.json()["items"]}
    deliver_room_card_intent = intent_by_code["deliver_room_card"]

    assert "{summary}" in deliver_room_card_intent["confirmation_template"]
    assert "{summary}" in deliver_room_card_intent["completion_template"]


def test_get_and_apply_item_catalog_template() -> None:
    template_response = client.get(
        "/api/v1/service-config/item-templates/hotel-items-default",
        headers=auth_headers(),
    )
    assert template_response.status_code == 200
    template_payload = template_response.json()
    assert template_payload["template_code"] == "hotel-items-default"
    assert template_payload["total"] > 100
    assert template_payload["items"][0]["item_name"]

    target_hotel = "item-template-hotel"
    before_response = client.get("/api/v1/service-config/items", headers=auth_headers(target_hotel))
    assert before_response.status_code == 200
    assert before_response.json()["total"] == 0

    apply_response = client.post(
        "/api/v1/service-config/item-templates/hotel-items-default/apply",
        headers=auth_headers(target_hotel),
    )
    assert apply_response.status_code == 200
    apply_payload = apply_response.json()
    assert apply_payload["template_code"] == "hotel-items-default"
    assert apply_payload["applied_count"] == template_payload["total"]
    assert apply_payload["created_count"] == template_payload["total"]

    after_response = client.get("/api/v1/service-config/items", headers=auth_headers(target_hotel))
    assert after_response.status_code == 200
    assert after_response.json()["total"] == template_payload["total"]

    second_apply_response = client.post(
        "/api/v1/service-config/item-templates/hotel-items-default/apply",
        headers=auth_headers(target_hotel),
    )
    assert second_apply_response.status_code == 200
    second_payload = second_apply_response.json()
    assert second_payload["created_count"] == 0


def test_import_item_catalog_from_excel_with_partial_failures() -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["词典值", "最大值", "可选值", "默认值", "物品缺失回复"])
    worksheet.append(["电池", "6", "5号电池,7号电池", "1", "抱歉，当前电池缺货。"])
    worksheet.append(["", "6", "", "1", ""])
    worksheet.append(["浴袍", "abc", "", "1", ""])
    worksheet.append(["拖鞋", "4", "", "2", ""])

    file_stream = BytesIO()
    workbook.save(file_stream)
    file_stream.seek(0)

    hotel_code = "item-import-hotel"
    import_response = client.post(
        "/api/v1/service-config/items/import",
        headers=auth_headers(hotel_code),
        files={
            "file": (
                "item-import.xlsx",
                file_stream.getvalue(),
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
        },
    )
    assert import_response.status_code == 200
    payload = import_response.json()
    assert payload["total_rows"] == 4
    assert payload["success_count"] == 2
    assert payload["failure_count"] == 2
    assert len(payload["errors"]) == 2

    imported_by_name = {item["item_name"]: item for item in payload["imported_items"]}
    assert "电池" in imported_by_name
    assert imported_by_name["电池"]["guide_trigger_mode"] == "first_hit_always"
    assert imported_by_name["电池"]["option_values"] == ["5号电池", "7号电池"]
    assert imported_by_name["电池"]["option_prompt"] == "我们有{options}，请问您要哪一种？"
    assert imported_by_name["拖鞋"]["max_quantity"] == 4

    items_response = client.get("/api/v1/service-config/items", headers=auth_headers(hotel_code))
    assert items_response.status_code == 200
    assert items_response.json()["total"] == 2
